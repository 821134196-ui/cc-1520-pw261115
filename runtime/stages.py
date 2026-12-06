"""Demo workload: pointwise ops and the wire formats each stage build speaks.

Workload
--------
front (pointwise):  ``f(x) = x + 2``
back  (pointwise):  ``g(y) = y * y - 1``

Inputs are chosen on a 1/4 grid, so *every* wire format below represents the
front output exactly.  The back output lands on a 1/16 grid and is always
written as ``row/i16@1/16`` -- that wire is stable across back builds.  Back
*builds* differ in which input formats they natively consume, which is what
changes during a rolling upgrade.

Rolling-upgrade story
---------------------
* ``front-v1`` emits legacy ``row/u8@1/4``.
* ``front-v2`` emits ``block/i16@1/16`` natively and can also emit legacy
  ``row/u8@1/4`` in compatibility mode (a real build keeps a legacy encoder
  around during rollout).
* ``back-v1`` accepts legacy ``row`` or ``col`` ``u8@1/4``.
* ``back-v2`` accepts ``block`` or ``row`` ``i16@1/16``.

Coordinator consequences (see ``coordinator.py``):

* v1 -> v1 : native, 0 copies
* v1 -> v2 : exact widen ``u8@1/4 -> i16@1/16``, 1 copy
* v2 -> v1 : v2 emits legacy natively, 0 copies (compatibility mode)
* v2 -> v2 : native, 0 copies

Forcing one *unified* wire makes the mismatched pairings pay avoidable
transcoding; the demo's cost table quantifies it.
"""

from __future__ import annotations

from fractions import Fraction
from typing import Sequence

from .coordinator import BackStage, FrontStage
from .protocol import BLOCK, COL, ROW, Format

# ---- wire formats ---------------------------------------------------------

FMT_LEGACY = Format(ROW, "u8", Fraction(1, 4))        # front v1 native
FMT_NEW = Format(BLOCK, "i16", Fraction(1, 16))       # front v2 native
FMT_OUT = Format(ROW, "i16", Fraction(1, 16))         # stable back output

# ---- stage builds ---------------------------------------------------------

FRONT_EMITS: dict[str, tuple[Format, ...]] = {
    "front-v1": (FMT_LEGACY,),
    # New build keeps a legacy compatibility encoder for rolling upgrades.
    "front-v2": (FMT_NEW, FMT_LEGACY),
}

BACK_ACCEPTS: dict[str, tuple[Format, ...]] = {
    "back-v1": (FMT_LEGACY, Format(COL, "u8", Fraction(1, 4))),
    "back-v2": (FMT_NEW, Format(ROW, "i16", Fraction(1, 16))),
}

FRONT_BUILDS = tuple(FRONT_EMITS)
BACK_BUILDS = tuple(BACK_ACCEPTS)


class UniformFormats(dict):
    """``shape -> formats`` mapping that answers every shape the same way.

    The workload is pointwise, so a build's layout/scale support does not
    depend on the concrete shape.  Keeping this explicit keeps builds small.
    """

    def __init__(self, formats: tuple[Format, ...]) -> None:
        super().__init__()
        self._formats = tuple(formats)

    def get(self, shape, default=None):
        return self._formats

    def __getitem__(self, shape):
        return self._formats


def front_stage(version: str) -> FrontStage:
    return FrontStage(version, UniformFormats(FRONT_EMITS[version]))


def back_stage(version: str) -> BackStage:
    return BackStage(version, UniformFormats(BACK_ACCEPTS[version]))


# ---- arithmetic -----------------------------------------------------------


def make_input(numel: int) -> tuple[Fraction, ...]:
    """Deterministic inputs on the 1/4 grid, range [-2, 1.75]."""
    return tuple(Fraction(((i * 7) % 17) - 8, 4) for i in range(numel))


def front_op(x: Fraction) -> Fraction:
    return x + 2


def back_op(y: Fraction) -> Fraction:
    return y * y - 1


def golden(shard_values: Sequence[Fraction]) -> tuple[Fraction, ...]:
    """Ideal end-to-end result with no quantisation error anywhere."""
    return tuple(back_op(front_op(v)) for v in shard_values)
