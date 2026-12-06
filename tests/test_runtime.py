"""Tests for the pointwise runtime: wire contract, coordinator, executor."""

from __future__ import annotations

import unittest
from fractions import Fraction

from runtime.coordinator import (
    IncompatiblePair,
    ShapeRoute,
    exact_conversion,
    on_demand_cost,
    plan_pair,
    runnable_combinations,
    shape_only_route,
    unified_cost,
)
from runtime.executor import execute
from runtime.protocol import (
    BLOCK,
    COL,
    ROW,
    TRANSPOSED_ROW,
    Format,
    SpecError,
    Tensor,
    TensorSpec,
    convert,
    round_half_even,
)
from runtime.stages import (
    BACK_BUILDS,
    FMT_LEGACY,
    FMT_NEW,
    FMT_OUT,
    FRONT_BUILDS,
    back_stage,
    front_stage,
    golden,
    make_input,
)


class ProtocolTests(unittest.TestCase):
    def test_every_layout_roundtrips_exactly(self):
        # u8 storage cannot hold negatives, so keep values on [0, 5.75].
        values = tuple(Fraction((i * 5) % 24, 4) for i in range(24))
        for layout in (ROW, COL, BLOCK, TRANSPOSED_ROW):
            spec = TensorSpec((2, 3, 4), layout, "u8", Fraction(1, 4))
            header, payload = Tensor(spec, values).encode()
            self.assertEqual(len(payload), 24 * 1)
            decoded = Tensor.decode(header, payload)
            self.assertEqual(decoded.values, values, layout)

    def test_header_carries_layout_and_scale_not_just_shape(self):
        a = TensorSpec((2, 3), ROW, "u8", Fraction(1, 4))
        b = TensorSpec((2, 3), BLOCK, "u8", Fraction(1, 4))
        c = TensorSpec((2, 3), ROW, "u8", Fraction(1, 8))
        headers = {a.header(), b.header(), c.header()}
        self.assertEqual(len(headers), 3)
        for spec in (a, b, c):
            self.assertEqual(TensorSpec.from_header(spec.header()), spec)

    def test_same_shape_same_payload_same_bytes_different_values(self):
        # Two producers, same shape, same numel, even same raw integers.
        q = tuple(range(6))
        old = TensorSpec((2, 3), ROW, "u8", Fraction(1, 4))
        new = TensorSpec((2, 3), COL, "u8", Fraction(1, 4))
        old_t = Tensor(old, tuple(Fraction(x) for x in q))
        new_t = Tensor(new, tuple(Fraction(x) for x in q))
        _, old_payload = old_t.encode()
        _, new_payload = new_t.encode()
        # The raw payload can be byte-identical even though the layouts differ
        # on a rank-2 swap only when the data itself is symmetric; here force
        # non-symmetric data to show the payload actually differs...
        asym = tuple(Fraction(x) for x in (0, 5, 4, 3, 2, 1))
        _, old_payload = Tensor(old, asym).encode()
        _, new_payload = Tensor(new, asym).encode()
        self.assertNotEqual(old_payload, new_payload)
        # ...but the *shape* is identical, which is the whole trap.
        self.assertEqual(old.numel, new.numel)
        # And re-reading old bytes under the new descriptor yields wrong values.
        misread = Tensor(old, asym).reinterpret_as(new)
        self.assertNotEqual(misread.values, asym)

    def test_scale_only_difference_corrupts_under_shape_routing(self):
        values = tuple(Fraction(i, 4) for i in range(12))
        old = TensorSpec((12,), ROW, "u8", Fraction(1, 4))
        new = TensorSpec((12,), ROW, "u8", Fraction(1, 8))
        old_t = Tensor(old, values)
        # Same bytes, re-read with half the scale: every value is halved.
        misread = old_t.reinterpret_as(new)
        self.assertEqual(tuple(v / 2 for v in values), misread.values)

    def test_round_half_even_is_exact(self):
        self.assertEqual(round_half_even(Fraction(5, 2)), 2)
        self.assertEqual(round_half_even(Fraction(7, 2)), 4)
        self.assertEqual(round_half_even(Fraction(1, 2)), 0)
        self.assertEqual(round_half_even(Fraction(3, 2)), 2)

    def test_convert_preserves_values_when_exact(self):
        values = tuple(Fraction(i, 4) for i in range(8))
        src = Tensor(TensorSpec((8,), ROW, "u8", Fraction(1, 4)), values)
        dst_spec = TensorSpec((8,), BLOCK, "i16", Fraction(1, 16))
        out = convert(src, dst_spec)
        self.assertEqual(out.values, values)
        self.assertEqual(out.spec.format, Format(BLOCK, "i16", Fraction(1, 16)))

    def test_reject_float_scale(self):
        with self.assertRaises(SpecError):
            TensorSpec((2,), ROW, "u8", 0.25)

    def test_reject_bad_payload_length(self):
        with self.assertRaises(SpecError):
            Tensor(TensorSpec((2, 2), ROW, "u8", Fraction(1, 4)), (Fraction(0),) * 3)


class CoordinatorTests(unittest.TestCase):
    shapes = [(3,)]

    def pair(self, f, b):
        return plan_pair(front_stage(f), back_stage(b), self.shapes)

    def test_all_four_rollout_pairings_are_runnable(self):
        combos = runnable_combinations(
            [front_stage(v) for v in FRONT_BUILDS],
            [back_stage(v) for v in BACK_BUILDS],
            self.shapes,
        )
        self.assertEqual(set(combos), {
            ("front-v1", "back-v1"),
            ("front-v1", "back-v2"),
            ("front-v2", "back-v1"),
            ("front-v2", "back-v2"),
        })

    def test_native_pairs_do_not_copy(self):
        for f, b in (("front-v1", "back-v1"), ("front-v2", "back-v1"), ("front-v2", "back-v2")):
            self.assertEqual(self.pair(f, b).copies, 0, (f, b))

    def test_only_old_front_new_back_needs_a_copy(self):
        self.assertEqual(self.pair("front-v1", "back-v2").copies, 1)

    def test_widening_from_u8_quarter_to_i16_sixteenth_is_exact(self):
        self.assertTrue(exact_conversion(FMT_LEGACY, FMT_NEW))

    def test_coarsening_is_refused(self):
        # a new producer cannot feed a legacy consumer at full precision
        self.assertFalse(exact_conversion(FMT_NEW, FMT_LEGACY))

    def test_gap_in_capabilities_is_loud_not_silent(self):
        # A front that only emits block/i16 versus a back that only eats u8.
        tight_front = front_stage("front-v2")
        # Remove the compatibility encoder to model a strict rollout.
        strict = type(tight_front)(tight_front.name, {s: (FMT_NEW,) for s in self.shapes})
        with self.assertRaises(IncompatiblePair):
            plan_pair(strict, back_stage("back-v1"), self.shapes)

    def test_no_single_unified_wire_covers_every_build_without_extra_copies(self):
        """Either unified wire is workable, but each costs a needless copy somewhere.

        Legacy is consumable by every back only through widening, so v2->v2
        pays a copy it would not pay on demand.  The new wire is not consumable
        by back-v1 at all without coarsening (which is refused), so it cannot
        be the universal wire.  Hence no zero-overhead unified format exists.
        """
        fronts = [front_stage(v) for v in FRONT_BUILDS]
        backs = [back_stage(v) for v in BACK_BUILDS]

        # Legacy unified: runnable everywhere, but converts the upgraded pair.
        legacy_runnable = all(
            unified_cost(f, b, FMT_LEGACY, self.shapes).runnable
            for f in fronts for b in backs
        )
        self.assertTrue(legacy_runnable)
        self.assertGreater(
            unified_cost(front_stage("front-v2"), back_stage("back-v2"), FMT_LEGACY, self.shapes).copies,
            0,
        )

        # New unified: cannot reach back-v1 with a value-preserving conversion.
        self.assertFalse(
            unified_cost(front_stage("front-v1"), back_stage("back-v1"), FMT_NEW, self.shapes).runnable
        )

    def test_on_demand_beats_unified_on_the_upgraded_pair(self):
        f2, b2 = front_stage("front-v2"), back_stage("back-v2")
        self.assertEqual(unified_cost(f2, b2, FMT_LEGACY, self.shapes).copies, 1)
        self.assertEqual(on_demand_cost(f2, b2, self.shapes).copies, 0)

    def test_shape_only_route_corrupts_a_same_size_handoff(self):
        """Silent corruption needs equal byte length: same dtype, different layout/scale.

        A layout-only difference is the purest case: bytes are the same size
        and routable by shape, but the reader un-permutes them wrongly.
        """
        values = tuple(Fraction((i * 7) % 24, 4) for i in range(24))
        src = TensorSpec((2, 3, 4), ROW, "u8", Fraction(1, 4))
        dst = TensorSpec((2, 3, 4), BLOCK, "u8", Fraction(1, 4))
        tensor = Tensor(src, values)
        routed = ShapeRoute((2, 3, 4), FMT_LEGACY, Format(BLOCK, "u8", Fraction(1, 4)), 1)
        from runtime.coordinator import apply_route

        correct = apply_route(tensor, routed)
        self.assertEqual(correct.values, values)  # exact reordering

        # Shape-only: the reader assumes BLOCK and never converts.
        buggy = shape_only_route(tensor, dst.format)
        self.assertNotEqual(buggy.values, values)

    def test_shape_only_route_across_dtype_fails_loudly(self):
        values = make_input(3)
        old = TensorSpec((3,), ROW, "u8", Fraction(1, 4))
        tensor = Tensor(old, values)
        with self.assertRaises(SpecError):
            shape_only_route(tensor, FMT_NEW)  # 3*u8 bytes != 3*i16 bytes


class ExecutorTests(unittest.TestCase):
    shard = (3,)

    def _expected(self, data):
        from runtime.protocol import dequantise, quantise

        return tuple(
            dequantise(quantise(v, FMT_OUT.scale, FMT_OUT.dtype), FMT_OUT.scale, FMT_OUT.dtype)
            for v in golden(data)
        )

    def test_happy_path_matches_reference(self):
        plan = plan_pair(front_stage("front-v2"), back_stage("back-v2"), [self.shard])
        data = make_input(24)
        report = execute(plan, data, shard_shape=self.shard, front_workers=2, back_workers=2)
        self.assertEqual(report.output, self._expected(data))
        self.assertEqual(report.conversions, 0)
        self.assertEqual(report.worker_deaths, 0)

    def test_cross_version_run_converts_and_still_matches(self):
        plan = plan_pair(front_stage("front-v1"), back_stage("back-v2"), [self.shard])
        data = make_input(24)
        report = execute(plan, data, shard_shape=self.shard, front_workers=2, back_workers=2)
        self.assertEqual(report.conversions, 8)  # one per shard
        self.assertEqual(report.output, self._expected(data))

    def test_back_worker_loss_requeues_and_completes(self):
        plan = plan_pair(front_stage("front-v2"), back_stage("back-v2"), [self.shard])
        data = make_input(24)
        report = execute(
            plan, data, shard_shape=self.shard, front_workers=2, back_workers=2, kill_shard=3
        )
        self.assertEqual(report.worker_deaths, 1)
        self.assertGreater(report.tasks_requeued, 0)
        self.assertEqual(report.output, self._expected(data))

    def test_undeclared_shard_shape_is_rejected(self):
        plan = plan_pair(front_stage("front-v1"), back_stage("back-v1"), [self.shard])
        with self.assertRaises(ValueError):
            execute(plan, make_input(9), shard_shape=(4,), front_workers=1, back_workers=1)


if __name__ == "__main__":
    unittest.main()
