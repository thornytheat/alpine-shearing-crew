"""Unit tests for crew_match_accum gradient accumulation, clipping, decay, and fencing."""

from __future__ import annotations

import math
import unittest

from alpine_shearing_crew.crew_match_accum import (
    AccumConfig,
    CrewMatchAccumulator,
    DispatchWeights,
    EpochFenceViolationError,
)
from alpine_shearing_crew.fleece_route_norm import NormalizedCampVector


def _vec(
    camp_id: str,
    z: tuple[float, float, float, float],
    priority: float = 0.8,
    conf: float = 0.9,
    valley_id: str = "kanas",
    active_weight: float = 1.0,
) -> NormalizedCampVector:
    return NormalizedCampVector(
        camp_id=camp_id,
        valley_id=valley_id,
        crew_id="CREW-A1",
        migration_week=28,
        z_features=z,
        confidence_weight=conf,
        priority_label=priority,
        squall_risk_raw=1.2,
        fleece_moisture_pct=15.0,
        active_weight=active_weight,
    )


class TestCrewMatchAccum(unittest.TestCase):
    def test_micro_batch_size_invariance_with_post_accumulation_clipping(self) -> None:
        vectors = (
            _vec("C1", (1.2, -0.8, -0.5, 0.4), priority=0.95, conf=0.92),
            _vec("C2", (-0.9, 1.4, 0.7, -0.6), priority=0.20, conf=0.75),
            _vec("C3", (0.5, -0.3, 1.1, -1.2), priority=0.70, conf=0.88),
            _vec("C4", (-1.1, 0.6, -0.9, 1.3), priority=0.35, conf=0.80),
        )
        cfg = AccumConfig(base_lr=0.1, season_decay=0.9, max_grad_norm=0.08, l2_reg=0.01)

        acc_full = CrewMatchAccumulator(DispatchWeights(), cfg)
        acc_full.accumulate_micro_batch(vectors, epoch_id=0, fence_generation=1, shard_id="full")
        step_full = acc_full.commit_epoch()

        acc_single = CrewMatchAccumulator(DispatchWeights(), cfg)
        for idx, vec in enumerate(vectors):
            acc_single.accumulate_micro_batch(
                (vec,), epoch_id=0, fence_generation=1, shard_id=f"s{idx}"
            )
        step_single = acc_single.commit_epoch()

        self.assertTrue(step_full.was_clipped)
        self.assertTrue(step_single.was_clipped)
        self.assertAlmostEqual(step_full.clipped_grad_norm, 0.08, places=12)
        for w1, w2 in zip(step_full.updated_weights, step_single.updated_weights):
            self.assertAlmostEqual(w1, w2, places=13)

    def test_l2_norm_cap_scales_large_gradient_and_preserves_direction(self) -> None:
        grad = (3.0, 4.0, 0.0, 0.0)
        clipped, raw_norm, clipped_norm, was_clipped = CrewMatchAccumulator.clip_gradient_l2(
            grad, max_norm=1.0
        )
        self.assertTrue(was_clipped)
        self.assertAlmostEqual(raw_norm, 5.0, places=12)
        self.assertAlmostEqual(clipped_norm, 1.0, places=12)
        self.assertAlmostEqual(clipped[0], 0.6, places=12)
        self.assertAlmostEqual(clipped[1], 0.8, places=12)

    def test_season_wave_decay_indexed_by_epoch_not_micro_batch_count(self) -> None:
        cfg = AccumConfig(base_lr=0.1, season_decay=0.5, min_lr=0.01)
        acc = CrewMatchAccumulator(DispatchWeights(epoch_id=0, fence_generation=1), cfg)
        self.assertAlmostEqual(acc.effective_learning_rate(), 0.1, places=12)
        # Multiple micro-batches in epoch 0 must not decay LR early
        acc.accumulate_micro_batch((_vec("C1", (0.5, 0.2, -0.1, 0.3)),), 0, 1, "mb_a")
        acc.accumulate_micro_batch((_vec("C2", (-0.5, -0.2, 0.1, -0.3)),), 0, 1, "mb_b")
        self.assertAlmostEqual(acc.effective_learning_rate(), 0.1, places=12)
        step0 = acc.commit_epoch()
        self.assertAlmostEqual(step0.effective_lr, 0.1, places=12)
        self.assertAlmostEqual(acc.effective_learning_rate(), 0.05, places=12)
        self.assertAlmostEqual(acc.effective_learning_rate(epoch_id=20), 0.01, places=12)

    def test_dispatch_epoch_and_generation_fencing_rejects_stale_updates(self) -> None:
        acc = CrewMatchAccumulator(DispatchWeights(epoch_id=2, fence_generation=3))
        vec = _vec("C1", (0.2, 0.1, -0.3, 0.4))
        with self.assertRaises(EpochFenceViolationError):
            acc.accumulate_micro_batch((vec,), epoch_id=1, fence_generation=3, shard_id="stale_ep")
        with self.assertRaises(EpochFenceViolationError):
            acc.accumulate_micro_batch((vec,), epoch_id=2, fence_generation=2, shard_id="stale_gen")

    def test_retract_pending_camp_matches_clean_accumulation(self) -> None:
        v1 = _vec("C1", (0.8, -0.4, 0.2, -0.1), priority=0.9)
        v2 = _vec("C2", (-0.6, 0.9, -0.5, 0.3), priority=0.3)
        v_bad = _vec("C-BAD", (2.5, 2.5, -2.0, 1.5), priority=0.05)

        acc_clean = CrewMatchAccumulator(DispatchWeights())
        acc_clean.accumulate_micro_batch((v1, v2), 0, 1, "clean")
        step_clean = acc_clean.commit_epoch()

        acc_retract = CrewMatchAccumulator(DispatchWeights())
        acc_retract.accumulate_micro_batch((v1, v_bad, v2), 0, 1, "mixed")
        acc_retract.retract_pending_camps((v_bad,), epoch_id=0, fence_generation=1)
        step_retract = acc_retract.commit_epoch()

        for w1, w2 in zip(step_clean.updated_weights, step_retract.updated_weights):
            self.assertAlmostEqual(w1, w2, places=13)

    def test_sync_to_checkpoint_discards_stale_pending_buffers(self) -> None:
        acc = CrewMatchAccumulator(DispatchWeights(epoch_id=1, fence_generation=1))
        acc.accumulate_micro_batch((_vec("C1", (1.0, 0.0, 0.0, 0.0)),), 1, 1, "dirty")
        self.assertEqual(acc.pending_batch_count, 1)

        acc.sync_to_checkpoint((0.5, -0.2, -0.1, -0.4), epoch_id=0, fence_generation=2)
        self.assertEqual(acc.pending_batch_count, 0)
        self.assertEqual(acc.state.epoch_id, 0)
        self.assertEqual(acc.state.fence_generation, 2)
        score = acc.predict_dispatch_score((1000.0, 0.0, 0.0, 0.0), acc.state.weights)
        self.assertTrue(math.isfinite(score))


if __name__ == "__main__":
    unittest.main()
