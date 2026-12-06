"""Wire contract between independently-upgraded front and back stages.

A tensor crossing a stage boundary is identified by a *full format*:

    shape   -- number of logical elements per axis (``numel`` is what a naive
               router looks at)
    layout  -- how those elements are arranged in the payload
    dtype   -- storage type of the payload (u8 / i8 / i16 / f32)
    scale   -- exact dequantisation factor; stored integers ``q`` mean
               ``q * scale``.  Kept as ``Fraction`` so comparisons never
               suffer float drift.

The failure this module exists to prevent: two tensors with identical shape,
identical byte length and identical raw integers can still hold different
values, because layout and/or scale differ between versions.  Shape-only
routing therefore delivers garbage to a back stage.  Payloads are always
written and read *with* their descriptor; receiving stages validate the
descriptor before touching the bytes.

Pure standard library only (no numpy) so the demo is reproducible on a
bare CPython 3.11.
"""

from __future__ import annotations

import itertools
import struct
from dataclasses import dataclass
from fractions import Fraction
from typing import Sequence, Tuple
# Axis-iteration orders, slowest axis first.  A layout is a permutation of
# logical axes; ``row`` reproduces logical C order.  Note that for rank 2
# tensors every swap below collapses to ``(1, 0)``; the interesting, distinct
# layouts need rank >= 3.  Rank-2 row-vs-col is still the classic same-shape,
# same-byte-count trap.
ROW = "row"
COL = "col"
BLOCK = "block"
TRANSPOSED_ROW = "transposed_row"

LAYOUTS: Tuple[str, ...] = (ROW, COL, BLOCK, TRANSPOSED_ROW)

# dtype -> (itemsize, struct code, min, max); ``None`` bounds mean "float,
# store exactly what is given".
DTYPES = {
    "u8": (1, "B", 0, 255),
    "i8": (1, "b", -128, 127),
    "i16": (2, "h", -32768, 32767),
    "f32": (4, "f", None, None),
}


class SpecError(ValueError):
    """A descriptor is malformed, unknown or structurally inconsistent."""


def prod(values: Sequence[int]) -> int:
    n = 1
    for v in values:
        n *= v
    return n


def _checked_shape(shape: Sequence[int]) -> Tuple[int, ...]:
    if not shape:
        raise SpecError("shape must have at least one axis")
    dims = tuple(int(d) for d in shape)
    if any(d <= 0 for d in dims):
        raise SpecError(f"shape dimensions must be positive, got {dims}")
    return dims


def axis_order(layout: str, rank: int) -> Tuple[int, ...]:
    """Axes listed slowest-most-first for physical serialisation."""
    if layout == ROW:
        return tuple(range(rank))
    if layout == COL:
        return tuple(range(rank - 1, -1, -1))
    if layout == BLOCK:
        if rank >= 3:
            return tuple(range(rank - 2)) + (rank - 1, rank - 2)
        return (1, 0) if rank == 2 else (0,)
    if layout == TRANSPOSED_ROW:
        if rank >= 3:
            return (1, 0) + tuple(range(2, rank))
        return (1, 0) if rank == 2 else (0,)
    raise SpecError(f"unknown layout {layout!r}; expected one of {LAYOUTS}")


def row_major_index(coord: Sequence[int], shape: Sequence[int]) -> int:
    idx = 0
    for c, d in zip(coord, shape):
        idx = idx * d + c
    return idx


def logical_indices(shape: Sequence[int], layout: str) -> list[int]:
    """Map every physical slot to the logical row-major index it carries."""
    perm = axis_order(layout, len(shape))
    out: list[int] = []
    for phys in itertools.product(*(range(shape[a]) for a in perm)):
        coord = [0] * len(shape)
        for pos, axis in enumerate(perm):
            coord[axis] = phys[pos]
        out.append(row_major_index(coord, shape))
    return out


def round_half_even(q: Fraction) -> int:
    """Exact banker's rounding of a Fraction to an int."""
    floor = q.numerator // q.denominator
    rem = q - floor
    half = Fraction(1, 2)
    if rem < half:
        return floor
    if rem > half:
        return floor + 1
    return floor if floor % 2 == 0 else floor + 1


def quantise(value: Fraction, scale: Fraction, dtype: str) -> int | float:
    """Turn an exact real value into the stored representation."""
    if dtype == "f32":
        return float(value / scale)
    _, _, lo, hi = DTYPES[dtype]
    q = round_half_even(value / scale)
    return max(lo, min(hi, q))


def dequantise(stored: int | float, scale: Fraction, dtype: str) -> Fraction:
    if dtype == "f32":
        # Exact binary value of the f32 that was actually stored.
        return Fraction.from_float(float(stored)) * scale
    return Fraction(int(stored)) * scale


@dataclass(frozen=True)
class Format:
    """Stage-level capability: layout + storage dtype + exact scale."""

    layout: str
    dtype: str
    scale: Fraction

    def __post_init__(self) -> None:
        if self.layout not in LAYOUTS:
            raise SpecError(f"unknown layout {self.layout!r}")
        if self.dtype not in DTYPES:
            raise SpecError(f"unknown dtype {self.dtype!r}")
        if not isinstance(self.scale, Fraction):
            if isinstance(self.scale, float):
                raise SpecError("scale must be exact; use Fraction, not float")
            object.__setattr__(self, "scale", Fraction(self.scale))
        if self.scale <= 0:
            raise SpecError(f"scale must be positive, got {self.scale}")

    def __str__(self) -> str:
        return f"{self.layout}/{self.dtype}@{self.scale}"


@dataclass(frozen=True)
class TensorSpec:
    shape: Tuple[int, ...]
    layout: str
    dtype: str
    scale: Fraction

    def __post_init__(self) -> None:
        object.__setattr__(self, "shape", _checked_shape(self.shape))
        fmt = Format(self.layout, self.dtype, self.scale)
        object.__setattr__(self, "scale", fmt.scale)

    @property
    def numel(self) -> int:
        return prod(self.shape)

    @property
    def itemsize(self) -> int:
        return DTYPES[self.dtype][0]

    @property
    def nbytes(self) -> int:
        return self.numel * self.itemsize

    @property
    def format(self) -> Format:
        return Format(self.layout, self.dtype, self.scale)

    def with_format(self, fmt: Format) -> "TensorSpec":
        return TensorSpec(self.shape, fmt.layout, fmt.dtype, fmt.scale)

    def header(self) -> bytes:
        """Descriptor that travels alongside the payload."""
        if len(self.shape) > 255:
            raise SpecError("rank above 255 is unsupported")
        raw = struct.pack("<B", len(self.shape))
        raw += b"".join(struct.pack("<Q", d) for d in self.shape)
        raw += self.layout.encode("ascii") + b"\x00"
        raw += self.dtype.encode("ascii") + b"\x00"
        raw += f"{self.scale.numerator}/{self.scale.denominator}".encode("ascii") + b"\x00"
        return raw

    @staticmethod
    def from_header(raw: bytes) -> "TensorSpec":
        try:
            rank = raw[0]
            pos = 1
            dims = []
            for _ in range(rank):
                dims.append(struct.unpack_from("<Q", raw, pos)[0])
                pos += 8
            fields = []
            for _ in range(3):
                end = raw.index(b"\x00", pos)
                fields.append(raw[pos:end].decode("ascii"))
                pos = end + 1
            layout, dtype, scale_text = fields
            num, den = scale_text.split("/")
            return TensorSpec(tuple(dims), layout, dtype, Fraction(int(num), int(den)))
        except (IndexError, struct.error, ValueError, ZeroDivisionError) as exc:
            raise SpecError(f"malformed tensor header {raw!r}: {exc}") from exc

    def __str__(self) -> str:
        dims = "x".join(str(d) for d in self.shape)
        return f"<{self.dtype} {dims} {self.layout} scale={self.scale}>"


@dataclass(frozen=True)
class Tensor:
    """Exact logical values plus their descriptor.

    ``values`` are always held in logical C order regardless of layout; layout
    only affects how they are serialised onto the wire.  This mirrors a stage
    that works on logical coordinates and must emit the wire arrangement its
    peer expects.
    """

    spec: TensorSpec
    values: Tuple[Fraction, ...]

    def __post_init__(self) -> None:
        if len(self.values) != self.spec.numel:
            raise SpecError(
                f"payload has {len(self.values)} values but {self.spec} needs "
                f"{self.spec.numel}"
            )
        object.__setattr__(self, "values", tuple(Fraction(v) for v in self.values))

    @property
    def shape(self) -> Tuple[int, ...]:
        return self.spec.shape

    def encode(self) -> Tuple[bytes, bytes]:
        """Return ``(header, payload)`` with payload in the advertised layout."""
        spec = self.spec
        code = DTYPES[spec.dtype][1]
        index_map = logical_indices(spec.shape, spec.layout)
        chunks = []
        for logical in index_map:
            stored = quantise(self.values[logical], spec.scale, spec.dtype)
            chunks.append(struct.pack("<" + code, stored))
        return spec.header(), b"".join(chunks)

    @staticmethod
    def decode(header: bytes, payload: bytes) -> "Tensor":
        """Recover exact logical values from a wire pair.

        The header is authoritative: bytes are un-permuted according to the
        layout the *producer* declared, not the reader's preference.
        """
        spec = TensorSpec.from_header(header)
        code = DTYPES[spec.dtype][1]
        itemsize = spec.itemsize
        if len(payload) != spec.nbytes:
            raise SpecError(
                f"payload is {len(payload)} bytes but {spec} needs {spec.nbytes}"
            )
        index_map = logical_indices(spec.shape, spec.layout)
        values = [Fraction(0)] * spec.numel
        for slot, logical in enumerate(index_map):
            off = slot * itemsize
            stored = struct.unpack_from("<" + code, payload, off)[0]
            values[logical] = dequantise(stored, spec.scale, spec.dtype)
        return Tensor(spec, tuple(values))

    def reinterpret_as(self, spec: TensorSpec) -> "Tensor":
        """Decode *these* bytes under a different descriptor.

        This is exactly the shape-only-routing bug: the payload is re-read
        using the reader's layout and scale instead of the producer's.  It is
        provided so tests and the demo can reproduce silent corruption; the
        healthy path never calls it.
        """
        _, payload = self.encode()
        code = DTYPES[spec.dtype][1]
        itemsize = spec.itemsize
        if len(payload) != spec.nbytes:
            raise SpecError("reinterpretation requires equal byte length")
        index_map = logical_indices(spec.shape, spec.layout)
        values = [Fraction(0)] * spec.numel
        for slot, logical in enumerate(index_map):
            stored = struct.unpack_from("<" + code, payload, slot * itemsize)[0]
            values[logical] = dequantise(stored, spec.scale, spec.dtype)
        return Tensor(spec, tuple(values))


def roundtrip(value: Fraction, fmt: Format) -> Fraction:
    """Value as it will be observed after storing into ``fmt`` and reading back."""
    return dequantise(quantise(value, fmt.scale, fmt.dtype), fmt.scale, fmt.dtype)


def convert(tensor: Tensor, target: TensorSpec) -> Tensor:
    """Re-layout / re-scale / re-type a tensor, preserving real values.

    The result carries the values a consumer will actually observe after
    quantising into ``target`` -- i.e. rounding loss is applied here rather
    than hidden.  This is the copy the coordinator schedules when a producer's
    format is not consumable by a back stage.  Exactness of the change is
    judged by :func:`runtime.coordinator.exact_conversion`; this function
    simply performs it.
    """
    if tensor.shape != target.shape:
        raise SpecError(
            f"cannot convert shape {tensor.shape} to {target.shape}; conversion "
            "never changes shape"
        )
    values = tuple(roundtrip(v, target.format) for v in tensor.values)
    return Tensor(target, values)

