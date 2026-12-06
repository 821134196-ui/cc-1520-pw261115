"""Reproducible demo: rolling upgrade with per-stage version pairing.

Run ``python3 -m demo.demo`` (or ``python3 demo/demo.py``).

It prints:
 1. the pairings that can run and how many copies each requires;
 2. unified-wire vs convert-on-demand copy cost;
 3. output before/after a version change, checked against a golden reference;
 4. a back-worker failure being recovered.
"""

from __future__ import annotations

from fractions import Fraction

from runtime.coordinator import (
    compare_strategies,
    plan_pair,
)
from runtime.executor import execute
from runtime.protocol import dequantise, quantise
from runtime.stages import (
    BACK_ACCEPTS,
    BACK_BUILDS,
    FMT_LEGACY,
    FMT_OUT,
    FRONT_BUILDS,
    FRONT_EMITS,
    back_stage,
    front_stage,
    golden,
    make_input,
)

SHARD = (6,)          # shape of every tensor that crosses the stage boundary
NUMEL = 36            # total elements; 6 shards of 6


def expected(data):
    return tuple(
        dequantise(quantise(v, FMT_OUT.scale, FMT_OUT.dtype), FMT_OUT.scale, FMT_OUT.dtype)
        for v in golden(data)
    )


def header(title):
    print()
    print(title)
    print("=" * len(title))


def show_capabilities():
    header("1. What each build speaks")
    for name, fmts in FRONT_EMITS.items():
        print(f"  {name:8s} emits    {', '.join(map(str, fmts))}")
    for name, fmts in BACK_ACCEPTS.items():
        print(f"  {name:8s} accepts  {', '.join(map(str, fmts))}")


def show_runnable():
    header("2. Runnable version pairings (shape = 6x1)")
    fronts = [front_stage(v) for v in FRONT_BUILDS]
    backs = [back_stage(v) for v in BACK_BUILDS]
    for f in fronts:
        for b in backs:
            try:
                plan = plan_pair(f, b, [SHARD])
                route = plan.routes[0]
                kind = "native" if route.copies == 0 else f"copy {route.src} -> {route.dst}"
                print(f"  {f.name} -> {b.name}: runnable, {kind}")
            except Exception as exc:  # IncompatiblePair
                print(f"  {f.name} -> {b.name}: REFUSED ({exc})")


def show_costs():
    header("3. Copy cost: one unified wire vs convert-on-demand")
    fronts = [front_stage(v) for v in FRONT_BUILDS]
    backs = [back_stage(v) for v in BACK_BUILDS]
    print(f"  {'pairing':22s} {'unified(legacy)':>18s} {'on-demand':>18s}")
    for (u, o) in compare_strategies(fronts, backs, [SHARD], FMT_LEGACY):
        u_txt = f"{u.copies} copy, {u.elements} elem" if u.runnable else "not runnable"
        o_txt = f"{o.copies} copy, {o.elements} elem" if o.runnable else "not runnable"
        mark = ""
        if u.runnable and o.runnable and u.elements > o.elements:
            mark = "  <- on-demand saves " + str(u.elements - o.elements) + " elem"
        print(f"  {u.front + ' -> ' + u.back:22s} {u_txt:>18s} {o_txt:>18s}{mark}")
    print()
    print("  Note: unified legacy is runnable for every pairing, but the fully")
    print("        upgraded pair pays a copy it does not need. Unified new wire")
    print("        cannot reach back-v1 without lossy coarsening, so it is not a")
    print("        universal option. No single wire is both universal and free.")


def show_upgrade():
    header("4. Output across a version change (golden reference)")
    data = make_input(NUMEL)
    ref = expected(data)
    pairings = [
        ("before upgrade", "front-v1", "back-v1"),
        ("front upgraded ", "front-v2", "back-v1"),
        ("back upgraded  ", "front-v2", "back-v2"),
        ("rolled back    ", "front-v1", "back-v2"),
    ]
    for label, fv, bv in pairings:
        plan = plan_pair(front_stage(fv), back_stage(bv), [SHARD])
        report = execute(plan, data, shard_shape=SHARD, front_workers=2, back_workers=2)
        match = "MATCH" if report.output == ref else "MISMATCH"
        print(
            f"  {label} {fv} -> {bv}: {report.conversions} conversions, "
            f"{report.shards} shards, output {match}"
        )
    # Show the silent corruption a shape-only router would produce on the
    # layout-only handoff (same dtype, same byte length).
    print()
    print("  Shape-only routing (ignoring layout) silently corrupts a same-size handoff:")
    from runtime.coordinator import shape_only_route
    from runtime.protocol import BLOCK, Tensor, TensorSpec

    vals = tuple(Fraction((i * 5) % 24, 4) for i in range(24))
    src = TensorSpec((2, 3, 4), "row", "u8", Fraction(1, 4))
    got = shape_only_route(Tensor(src, vals), type(src)((2, 3, 4), BLOCK, "u8", Fraction(1, 4)).format)
    print(f"    first 6 sent: {list(vals[:6])}")
    print(f"    first 6 read: {list(got.values[:6])}")


def show_recovery():
    header("5. Back-stage worker lost mid-run")
    data = make_input(NUMEL)
    plan = plan_pair(front_stage("front-v1"), back_stage("back-v2"), [SHARD])
    report = execute(
        plan, data, shard_shape=SHARD, front_workers=2, back_workers=2, kill_shard=3
    )
    match = "MATCH" if report.output == expected(data) else "MISMATCH"
    print(f"  killed 1 back worker: deaths={report.worker_deaths}, "
          f"requeued={report.tasks_requeued}, shards={report.shards}, output {match}")
    for line in report.log:
        print(f"    - {line}")


def main():
    show_capabilities()
    show_runnable()
    show_costs()
    show_upgrade()
    show_recovery()


if __name__ == "__main__":
    main()
