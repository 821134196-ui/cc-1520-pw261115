"""Coordinator: match independently-upgraded front and back stage versions.

Each stage version advertises, per tensor shape, which wire ``Format`` values
it can natively produce (front) or natively consume (back).  The coordinator's
job is *not* to assume the two agree -- it is to prove a runnable pairing and
schedule whatever conversion is required, or refuse the pairing when no
value-preserving conversion exists.

Key policy: conversions scheduled here are required to be **exact**.  A
conversion is exact when the stored integers can be mapped to the target
layout / dtype / scale with no rounding and no clamping:

    * layout    -- any axis permutation is exact (pure reordering)
    * dtype     -- widening whose range covers the source's scaled values
    * scale     -- target grid must be finer by an integer factor, so
                   ``q_dst = q_src * k`` is an integer; and the scaled source
                   range must still fit the target dtype

Coarsening (e.g. a new front stage emitting ``1/8`` values into a legacy back
stage that only accepts ``1/4``) is *not* exact; the pair is reported as
incompatible instead of silently destroying precision.  That refusal is the
second half of the shape-only-routing bug: shape and bytes match, semantics
do not.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass
from typing import Iterable, Mapping, Sequence

from .protocol import DTYPES, Format, Tensor

Shape = tuple[int, ...]


# ---------------------------------------------------------------------------
# Exactness of a format change
# ---------------------------------------------------------------------------


def exact_conversion(src: Format, dst: Format) -> bool:
    """True iff every value representable in ``src`` survives ``dst`` exactly."""
    if src == dst:
        return True

    if src.dtype == "f32" or dst.dtype == "f32":
        # Floats only pass through to floats unchanged.  A scale change on a
        # float payload is not guaranteed exact, and float -> int rounds.
        return src.dtype == dst.dtype == "f32" and src.scale == dst.scale

    _, _, s_lo, s_hi = DTYPES[src.dtype]
    _, _, d_lo, d_hi = DTYPES[dst.dtype]
    factor = src.scale / dst.scale
    if factor.denominator != 1:
        # Target grid is coarser than the source grid: q_dst would be a
        # fraction for most q_src, so precision is lost.
        return False
    k = factor.numerator
    if k < 1:
        return False
    scaled_lo, scaled_hi = s_lo * k, s_hi * k
    return d_lo <= scaled_lo and scaled_hi <= d_hi


# ---------------------------------------------------------------------------
# Stage capability descriptors
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FrontStage:
    """A front-stage build: versions of it advertise different output formats."""

    name: str
    outputs: Mapping[Shape, tuple[Format, ...]]

    def formats_for(self, shape: Shape) -> tuple[Format, ...]:
        return tuple(self.outputs.get(shape, ()))


@dataclass(frozen=True)
class BackStage:
    """A back-stage build: versions of it accept different input formats."""

    name: str
    accepts: Mapping[Shape, tuple[Format, ...]]

    def formats_for(self, shape: Shape) -> tuple[Format, ...]:
        return tuple(self.accepts.get(shape, ()))


# ---------------------------------------------------------------------------
# Planning a single (front, back) version pairing
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ShapeRoute:
    shape: Shape
    src: Format
    dst: Format
    copies: int          # 0 == formats already match


@dataclass(frozen=True)
class Plan:
    front: str
    back: str
    routes: tuple[ShapeRoute, ...]

    @property
    def copies(self) -> int:
        return sum(r.copies for r in self.routes)

    @property
    def elements_moved(self) -> int:
        return sum(r.copies * _numel(r.shape) for r in self.routes)


def _numel(shape: Shape) -> int:
    n = 1
    for d in shape:
        n *= d
    return n


class IncompatiblePair(Exception):
    """No value-preserving wire exists between these two stage builds."""

    def __init__(self, front: str, back: str, shape: Shape, front_formats, back_formats):
        self.front = front
        self.back = back
        self.shape = shape
        self.front_formats = front_formats
        self.back_formats = back_formats
        super().__init__(
            f"{front} -> {back} cannot carry shape {shape}: front emits "
            f"{[str(f) for f in front_formats]}, back accepts "
            f"{[str(f) for f in back_formats]}, and no exact conversion exists"
        )


def plan_pair(front: FrontStage, back: BackStage, required: Iterable[Shape]) -> Plan:
    """Find the cheapest exact route for every required shape.

    Cheapest means: prefer a format that already matches on both sides (zero
    copies); otherwise one single-pass conversion.  Because every format lives
    on an exact grid by construction, any single conversion costs the same, so
    the tie-break is a stable format sort rather than a cost model.
    """
    routes = []
    for shape in required:
        outs = front.formats_for(shape)
        ins = back.formats_for(shape)
        choices = []
        for src, dst in itertools.product(outs, ins):
            if exact_conversion(src, dst):
                copies = 0 if src == dst else 1
                choices.append((copies, str(src), str(dst), ShapeRoute(shape, src, dst, copies)))
        if not choices:
            raise IncompatiblePair(front.name, back.name, shape, outs, ins)
        # Prefer fewest copies, then deterministic format strings.
        _, _, _, best = min(choices, key=lambda c: (c[0], c[1], c[2]))
        routes.append(best)
    return Plan(front.name, back.name, tuple(routes))


# ---------------------------------------------------------------------------
# Pairings across all stage builds
# ---------------------------------------------------------------------------


def runnable_combinations(fronts, backs, required) -> list[tuple[str, str]]:
    required = tuple(required)
    pairs = []
    for f in fronts:
        for b in backs:
            try:
                plan_pair(f, b, required)
            except IncompatiblePair:
                continue
            pairs.append((f.name, b.name))
    return pairs


# ---------------------------------------------------------------------------
# Cost comparison: one uniform wire vs convert-on-demand
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class StrategyCost:
    strategy: str
    front: str
    back: str
    copies: int | None
    elements: int | None
    note: str = ""

    @property
    def runnable(self) -> bool:
        return self.copies is not None


def on_demand_cost(front: FrontStage, back: BackStage, required: Iterable[Shape]) -> StrategyCost:
    required = tuple(required)
    try:
        plan = plan_pair(front, back, required)
    except IncompatiblePair as exc:
        return StrategyCost("on-demand", front.name, back.name, None, None, str(exc))
    return StrategyCost("on-demand", front.name, back.name, plan.copies, plan.elements_moved)


def unified_cost(front: FrontStage, back: BackStage, canonical: Format, required: Iterable[Shape]) -> StrategyCost:
    """Cost when both stages are forced to speak one fixed wire format.

    Every tensor passes through the canonical format: once at the producer if
    it does not emit canonical natively, and once at the consumer if it does
    not accept canonical natively.  When neither stage is canonical, this pays
    two conversions where an on-demand route needs a single direct one.
    """
    required = tuple(required)
    total_copies = 0
    total_elements = 0
    for shape in required:
        outs = front.formats_for(shape)
        ins = back.formats_for(shape)
        # Producer must be able to reach canonical.
        if any(o == canonical for o in outs):
            front_copies = 0
        elif any(exact_conversion(o, canonical) for o in outs):
            front_copies = 1
        else:
            return StrategyCost(
                "unified", front.name, back.name, None, None,
                f"front cannot emit canonical {canonical} for shape {shape}",
            )
        # Consumer must be able to use canonical.
        if any(i == canonical for i in ins):
            back_copies = 0
        elif any(exact_conversion(canonical, i) for i in ins):
            back_copies = 1
        else:
            return StrategyCost(
                "unified", front.name, back.name, None, None,
                f"back cannot consume canonical {canonical} for shape {shape}",
            )
        total_copies += front_copies + back_copies
        total_elements += (front_copies + back_copies) * _numel(shape)
    return StrategyCost("unified", front.name, back.name, total_copies, total_elements)


def compare_strategies(
    fronts: Sequence[FrontStage],
    backs: Sequence[BackStage],
    required: Iterable[Shape],
    canonical: Format,
) -> list[tuple[StrategyCost, StrategyCost]]:
    rows = []
    for f, b in itertools.product(fronts, backs):
        rows.append((
            unified_cost(f, b, canonical, required),
            on_demand_cost(f, b, required),
        ))
    return rows


# ---------------------------------------------------------------------------
# Executing a plan against real tensors
# ---------------------------------------------------------------------------


def apply_route(tensor: Tensor, route: ShapeRoute) -> Tensor:
    """Convert a front-stage tensor to the format the back stage expects."""
    if tensor.spec.shape != route.shape:
        raise ValueError(f"tensor {tensor.spec} does not match route shape {route.shape}")
    if tensor.spec.format != route.src:
        raise ValueError(
            f"tensor arrived as {tensor.spec.format} but route expects {route.src}"
        )
    if route.copies == 0:
        return tensor
    from .protocol import convert

    return convert(tensor, tensor.spec.with_format(route.dst))


def shape_only_route(tensor: Tensor, dst: Format) -> Tensor:
    """Reproduce the buggy policy: route on shape, assume a destination format.

    Provided to demonstrate *silent* corruption.  A healthy coordinator never
    calls it; it is here so the demo can quantify the damage the correct
    descriptor check prevents.
    """
    return tensor.reinterpret_as(tensor.spec.with_format(dst))
