# Pointwise multi-process inference runtime

A small, dependency-free (CPython 3.11) runtime for a two-stage inference
pipeline whose **front and back stages are upgraded independently**.

```
[front workers] --(tensor on the wire)--> [coordinator] --(converted tensor)--> [back workers]
```

The coordinator decides, per tensor shape, which front/back version pairings
can run, inserts a format conversion only where one is required, and keeps
working when a back-stage worker disappears mid-run.

Run everything with:

```sh
python3 run.py demo     # reproducible walkthrough
python3 run.py test     # 22 unit tests
```

## Why shape alone is not an identity

A tensor crossing the stage boundary is described by
`(shape, layout, dtype, scale)` — see `runtime/protocol.py`. Two tensors can
share the **same shape**, the **same byte length**, and even the same raw
integers, yet hold **different values**, because their layout and/or
dequantisation scale differ. Routing on shape hands the wrong values to the
back stage.

The demo's section 4 shows this concretely: bytes sent and bytes read under a
shape-only router, for the same shape, disagree. The wire header carries the
full descriptor and a receiving stage decodes under the *producer's* layout and
scale, never a locally assumed one.

## What the coordinator does

`runtime/coordinator.py`

1. **Enumerates runnable pairings.** Each build advertises the formats it
   emits (front) or consumes (back) per shape. A pairing is runnable when some
   emitted format converts *exactly* into some consumed format.
2. **Schedules conversions.** `plan_pair` finds the cheapest exact route:
   native (0 copies) first, otherwise one direct conversion.
3. **Refuses lossy pairings loudly.** A conversion is exact only if the target
   grid is finer by an integer factor and the widened range still fits — e.g.
   `u8@1/4 -> i16@1/16` is exact; `i16@1/16 -> u8@1/4` (coarsening) is refused
   rather than silently truncating.

Demo section 2 prints the runnable matrix; section 3 compares copy cost.

## Unified layout vs convert-on-demand

Section 3 of the demo prints, per pairing, the copies (and elements moved) each
strategy needs:

* **Unified legacy wire** is runnable for every pairing, but the fully-upgraded
  pair (`front-v2 -> back-v2`) pays one copy it does not need on demand.
* **Unified new wire** cannot reach `back-v1` without lossy coarsening, so it
  is not a universal option at all.

So no single wire is both universal and copy-free — hence per-shape on-demand
conversion, which is exactly what the coordinator plans.

## Rolling-upgrade output check

Demo section 4 runs the same input through four pairings spanning the upgrade
and rollback, and checks each result against a golden reference:

| pairing                     | copies  | output |
|-----------------------------|---------|--------|
| front-v1 -> back-v1         | 0       | match  |
| front-v2 -> back-v1         | 0       | match  |
| front-v2 -> back-v2         | 0       | match  |
| front-v1 -> back-v2 (rollback of front) | 1/shard | match |

All four match: version changes rearrange layout and scale, and exact
conversion reproduces the values.

## Recovery after a back-stage worker dies

`runtime/executor.py` runs real `multiprocessing` front/back pools (spawn
context). Every shard has a stable `task_id`; workers return receipts keyed by
id. When a back worker exits (`os._exit`, injected via `kill_shard`):

1. the coordinator notices the missing receipt,
2. replaces the back pool,
3. requeues **only** the shards still without a receipt (receipts already
   recorded are kept), and
4. reassembles to the same output as an uninterrupted run.

Demo section 5 kills a back worker and shows `deaths=1`, the requeue count, and
`output MATCH`.

## Layout

```
runtime/protocol.py     wire contract, layouts, exact quantisation, encode/decode
runtime/coordinator.py  capability matching, exact-conversion planning, cost model
runtime/executor.py     multi-process front/back pools, recovery, reassembly
runtime/stages.py       demo workload (pointwise ops) and stage build matrix
demo/demo.py            reproducible walkthrough (the five sections above)
tests/test_runtime.py   22 tests: protocol traps, coordinator, executor recovery
```
