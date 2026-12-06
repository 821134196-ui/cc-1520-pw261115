"""Multi-process execution with coordinator routing and worker-failure recovery.

Architecture
------------
::

    input values
        |
        v  fan-out into fixed-size shards (final shard zero-padded)
    [front worker pool]  --(header + payload in the front wire format)-->
        |
        v  coordinator: decode with the *producer's* descriptor, convert if
           the shard's route says a copy is required
    [back worker pool]   --(task receipts keyed by task id)--> sink
        |
        v  reassembly (truncate padding, concatenate in shard order)

* Workers compute only; they never decide formats.  The coordinator holds the
  :class:`~runtime.coordinator.Plan` and performs any required conversion once,
  in the middle.
* Every shard has a stable ``task_id``.  A receipt is keyed by that id, so a
  shard whose worker died is resubmitted and only its receipt counts, while a
  late duplicate receipt is ignored.  Dispatch is at-least-once; aggregation is
  exactly-once.
* ``kill_shard`` makes the back worker handling that shard exit immediately
  (``os._exit``), so recovery is exercised by real process death.

The two pools are distinct ``multiprocessing`` pools so front and back
liveness are independent, mirroring two separately deployed stages.
"""

from __future__ import annotations

import multiprocessing as mp
import time
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Sequence

from .coordinator import Plan, ShapeRoute, apply_route
from .protocol import Format, Tensor, TensorSpec, dequantise, quantise
from .stages import FMT_OUT, back_op, front_op


# ---------------------------------------------------------------------------
# Work items (picklable; worker entry points live at module scope)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FrontJob:
    task_id: str
    shape: tuple[int, ...]
    emit: Format
    values: tuple[Fraction, ...]


def front_worker(job: FrontJob) -> tuple[str, bytes, bytes]:
    """Apply the front pointwise op; serialise in the requested wire format."""
    spec = TensorSpec(job.shape, job.emit.layout, job.emit.dtype, job.emit.scale)
    out = tuple(front_op(v) for v in job.values)
    return (job.task_id,) + Tensor(spec, out).encode()


@dataclass(frozen=True)
class BackJob:
    task_id: str
    header: bytes
    payload: bytes
    out_fmt: Format
    die: bool = False


def back_worker(job: BackJob) -> tuple[str, tuple[Fraction, ...]]:
    """Decode under the producer's descriptor, compute, quantise to output.

    ``die`` simulates a crash: the worker exits immediately, leaving the
    coordinator to notice a missing receipt.
    """
    if job.die:
        import os

        os._exit(17)
    tensor = Tensor.decode(job.header, job.payload)
    fmt = job.out_fmt
    out = tuple(
        dequantise(quantise(back_op(v), fmt.scale, fmt.dtype), fmt.scale, fmt.dtype)
        for v in tensor.values
    )
    return job.task_id, out


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------


@dataclass
class RunReport:
    shards: int
    conversions: int
    tasks_requeued: int
    worker_deaths: int
    elapsed_s: float
    output: tuple[Fraction, ...]
    wires: dict[str, str] = field(default_factory=dict)
    log: list[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Scheduling
# ---------------------------------------------------------------------------


class LostWork(Exception):
    def __init__(self, task_id: str, cause: Exception, remaining: list) -> None:
        self.task_id = task_id
        self.cause = cause
        self.remaining = remaining  # jobs still without a receipt, in order
        super().__init__(f"task {task_id} lost: {cause!r}")


def _fan_out(values: Sequence[Fraction], shard_shape: tuple[int, ...]) -> list[tuple[Fraction, ...]]:
    """Split into shards of ``shard_shape`` size; zero-pad the final shard."""
    numel = 1
    for d in shard_shape:
        numel *= d
    chunks = [tuple(values[i : i + numel]) for i in range(0, len(values), numel)]
    pad = [Fraction(0)] * (numel - len(chunks[-1]))
    return [tuple(c) + tuple(pad) if i == len(chunks) - 1 else c for i, c in enumerate(chunks)]


def _run_batch(pool, jobs: list[BackJob], timeout: float, receipts: dict) -> list[BackJob]:
    """Run a batch, recording receipts as they land.

    Returns the jobs that did *not* produce a receipt (the batch is aborted at
    the first lost worker).  Receipts obtained before the loss stay recorded,
    so a later requeue cannot double-count them.
    """
    handles = {job.task_id: pool.apply_async(back_worker, (job,)) for job in jobs}
    remaining = list(jobs)
    for index, job in enumerate(jobs):
        try:
            task_id, values = handles[job.task_id].get(timeout=timeout)
        except Exception as exc:
            remaining = jobs[index:]
            raise LostWork(job.task_id, exc, remaining) from exc
        receipts[task_id] = values
        remaining = jobs[index + 1 :]
    return remaining


def _shutdown(pool) -> None:
    try:
        pool.terminate()
        pool.join()
    except Exception:
        pass


def execute(
    plan: Plan,
    input_values: tuple[Fraction, ...],
    *,
    shard_shape: tuple[int, ...],
    front_workers: int = 2,
    back_workers: int = 2,
    kill_shard: int | None = None,
    timeout_s: float = 30.0,
    verbose: bool = False,
    ctx=None,
) -> RunReport:
    ctx = ctx or mp.get_context("spawn")
    started = time.perf_counter()
    log: list[str] = []

    def note(msg: str) -> None:
        log.append(msg)
        if verbose:
            print(f"[coordinator] {msg}")

    route = _route_for(plan, shard_shape)
    chunks = _fan_out(input_values, shard_shape)
    shard_ids = [f"shard-{i}" for i in range(len(chunks))]

    fpool = ctx.Pool(front_workers)
    bpool = ctx.Pool(back_workers)
    conversions = 0
    requeued = 0
    deaths = 0
    receipts: dict[str, tuple[Fraction, ...]] = {}
    wires: dict[str, str] = {}

    try:
        # ---- front stage ---------------------------------------------------
        front_handles = {
            tid: fpool.apply_async(front_worker, (FrontJob(tid, shard_shape, route.src, chunk),))
            for tid, chunk in zip(shard_ids, chunks)
        }
        wire_tensors: dict[str, tuple[bytes, bytes]] = {}
        for tid in shard_ids:
            _, header, payload = front_handles[tid].get(timeout=timeout_s)
            wires[tid] = str(route.src)
            wire_tensors[tid] = (header, payload)

        # ---- coordinator conversion (once per shard that needs it) ---------
        back_jobs: list[BackJob] = []
        for tid in shard_ids:
            header, payload = wire_tensors[tid]
            if route.copies:
                conversions += 1
                tensor = apply_route(Tensor.decode(header, payload), route)
                header, payload = tensor.encode()
            die = kill_shard is not None and tid == f"shard-{kill_shard}"
            back_jobs.append(BackJob(tid, header, payload, FMT_OUT, die=die))
        note(f"{len(back_jobs)} back jobs queued; {conversions} need conversion")

        # ---- back stage with recovery --------------------------------------
        outstanding = list(back_jobs)
        while outstanding:
            try:
                _run_batch(bpool, outstanding, timeout_s, receipts)
                outstanding = []
            except LostWork as lost:
                deaths += 1
                note(f"back worker died handling {lost.task_id}; replacing pool and requeueing")
                _shutdown(bpool)
                bpool = ctx.Pool(back_workers)
                # Only jobs without a recorded receipt are retried, and the
                # crash flag is cleared.  A receipt that landed right before
                # the failure is already in ``receipts`` and is not redone.
                outstanding = [
                    BackJob(j.task_id, j.header, j.payload, j.out_fmt)
                    for j in lost.remaining
                    if j.task_id not in receipts
                ]
                requeued += len(outstanding)
    finally:
        _shutdown(fpool)
        _shutdown(bpool)

    if len(receipts) != len(shard_ids):
        raise RuntimeError(f"{len(shard_ids) - len(receipts)} shards never completed")

    # ---- reassembly: shard order, then truncate padding --------------------
    numel = len(input_values)
    joined: list[Fraction] = []
    for tid in shard_ids:
        joined.extend(receipts[tid])
    output = tuple(joined[:numel])

    elapsed = time.perf_counter() - started
    note(f"complete: {len(receipts)}/{len(shard_ids)} shards, {requeued} requeued, {deaths} deaths")
    return RunReport(
        shards=len(shard_ids),
        conversions=conversions,
        tasks_requeued=requeued,
        worker_deaths=deaths,
        elapsed_s=elapsed,
        output=output,
        wires=wires,
        log=log,
    )


def _route_for(plan: Plan, shape: tuple[int, ...]) -> ShapeRoute:
    for route in plan.routes:
        if route.shape == shape:
            return route
    raise ValueError(
        f"plan does not declare a route for shard shape {shape}; declared: "
        f"{[r.shape for r in plan.routes]}"
    )
