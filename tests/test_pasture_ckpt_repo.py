"""Unit tests for pasture_ckpt_repo SQLite WAL concurrency, idempotency, and rollback."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from alpine_shearing_crew.crew_match_accum import (
    AccumCommitStep,
    CrewMatchAccumulator,
    DispatchWeights,
    EpochFenceViolationError,
)
from alpine_shearing_crew.fleece_route_norm import NormalizedCampVector
from alpine_shearing_crew.pasture_ckpt_repo import (
    ConcurrencyConflictError,
    IdempotencyConflictError,
    PastureCheckpointRepo,
)
from alpine_shearing_crew.storm_window_fence import CampStormVerdict
from alpine_shearing_crew.valley_shard_sum import ValleyReductionSummary


def _dummy_step(
    epoch_id: int,
    weights: tuple[float, float, float, float],
    fence_generation: int = 1,
) -> AccumCommitStep:
    summary = ValleyReductionSummary(
        total_active=4,
        total_score=2.8,
        mean_score=0.7,
        total_weight=4.0,
        total_gradients=(0.04, -0.04, 0.02, -0.02),
        mean_gradients=(0.01, -0.01, 0.005, -0.005),
        ranked_camps=(),
        reduction_digest=f"dig-{epoch_id}",
    )
    return AccumCommitStep(
        epoch_id=epoch_id,
        next_epoch_id=epoch_id + 1,
        fence_generation=fence_generation,
        effective_lr=0.08,
        raw_grad_norm=0.02,
        clipped_grad_norm=0.02,
        was_clipped=False,
        applied_gradients=(0.01, -0.01, 0.005, -0.005),
        updated_weights=weights,
        reduction_summary=summary,
    )


class TestPastureCkptRepo(unittest.TestCase):
    def test_file_backed_repo_enables_wal_journal_mode(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_file = Path(tmpdir) / "pasture_ledger.sqlite"
            repo = PastureCheckpointRepo(db_path=db_file)
            try:
                self.assertEqual(repo.journal_mode, "wal")
                head = repo.get_live_head()
                self.assertEqual(head.epoch_id, 0)
                self.assertEqual(head.fence_generation, 1)
            finally:
                repo.close()

    def test_idempotent_batch_key_replay_and_digest_conflict(self) -> None:
        repo = PastureCheckpointRepo(":memory:")
        try:
            step = _dummy_step(0, (0.46, -0.34, -0.24, -0.29))
            first = repo.commit_epoch_batch(
                batch_key="k-001",
                payload_digest="sha-aaa",
                expected_epoch=0,
                expected_generation=1,
                step=step,
            )
            self.assertFalse(first.idempotent_replay)
            self.assertEqual(first.committed_epoch, 1)

            replay = repo.commit_epoch_batch(
                batch_key="k-001",
                payload_digest="sha-aaa",
                expected_epoch=0,
                expected_generation=1,
                step=step,
            )
            self.assertTrue(replay.idempotent_replay)
            self.assertEqual(replay.committed_epoch, 1)
            self.assertEqual(repo.get_live_head().epoch_id, 1)

            with self.assertRaises(IdempotencyConflictError):
                repo.commit_epoch_batch(
                    batch_key="k-001",
                    payload_digest="sha-DIFFERENT",
                    expected_epoch=1,
                    expected_generation=1,
                    step=step,
                )
        finally:
            repo.close()

    def test_optimistic_concurrency_rejects_stale_epoch_or_generation(self) -> None:
        repo = PastureCheckpointRepo(":memory:")
        try:
            step0 = _dummy_step(0, (0.50, -0.30, -0.20, -0.25))
            repo.commit_epoch_batch("k-ep0", "d0", 0, 1, step0)

            step_stale = _dummy_step(0, (0.51, -0.29, -0.19, -0.24))
            with self.assertRaises(ConcurrencyConflictError):
                repo.commit_epoch_batch("k-stale-ep", "d-stale", 0, 1, step_stale)

            with self.assertRaises(ConcurrencyConflictError):
                repo.commit_epoch_batch("k-stale-gen", "d-gen", 1, 99, _dummy_step(1, (0.5, 0, 0, 0)))
        finally:
            repo.close()

    def test_storm_holds_persisted_and_queryable_by_epoch(self) -> None:
        repo = PastureCheckpointRepo(":memory:")
        try:
            verdicts = (
                CampStormVerdict("C-OK", "v1", "K1", 28, "clear", 1.0, 0.1, "clear_window"),
                CampStormVerdict("C-BLZ", "v1", "K2", 28, "quarantined", 0.0, 0.99, "blizzard_quarantine"),
                CampStormVerdict("C-WET", "v2", "K3", 28, "attenuated", 0.4, 0.65, "wet_fleece_attenuation"),
            )
            receipt = repo.commit_epoch_batch(
                batch_key="k-storm",
                payload_digest="d-storm",
                expected_epoch=0,
                expected_generation=1,
                step=_dummy_step(0, (0.44, -0.36, -0.26, -0.31)),
                storm_verdicts=verdicts,
            )
            self.assertEqual(receipt.storm_holds_recorded, 2)
            holds = repo.list_storm_holds(epoch_id=1)
            self.assertEqual([h.camp_id for h in holds], ["C-BLZ", "C-WET"])
        finally:
            repo.close()

    def test_rollback_advances_fence_generation_and_isolates_stale_accumulator(self) -> None:
        repo = PastureCheckpointRepo(":memory:")
        try:
            w1 = (0.52, -0.31, -0.22, -0.27)
            w2 = (0.61, -0.28, -0.18, -0.21)
            repo.commit_epoch_batch("b1", "d1", 0, 1, _dummy_step(0, w1))
            repo.commit_epoch_batch("b2", "d2", 1, 1, _dummy_step(1, w2))

            stale_acc = CrewMatchAccumulator(DispatchWeights(weights=w1, epoch_id=1, fence_generation=1))
            rb = repo.rollback_to_epoch(target_epoch=1, reason="bad_telemetry")
            self.assertEqual(rb.target_epoch, 1)
            self.assertEqual(rb.new_fence_generation, 2)
            self.assertEqual(rb.restored_weights, w1)
            self.assertEqual(rb.invalidated_epochs, (2,))

            live = repo.get_live_head()
            vec = NormalizedCampVector("C1", "v1", "K1", 28, (0.1, 0.2, 0.3, 0.4), 0.9, 0.8, 1.0, 15.0)
            with self.assertRaises(EpochFenceViolationError):
                stale_acc.accumulate_micro_batch(
                    (vec,), epoch_id=live.epoch_id, fence_generation=live.fence_generation
                )
        finally:
            repo.close()

    def test_late_camp_retraction_restores_prior_epoch_and_is_idempotent(self) -> None:
        repo = PastureCheckpointRepo(":memory:")
        try:
            w0 = repo.get_live_head().weights
            w1 = (0.55, -0.29, -0.20, -0.25)
            repo.commit_epoch_batch("late-b1", "d-late", 0, 1, _dummy_step(0, w1))

            ret1 = repo.retract_camp_batch("late-b1", camp_id="ALT-S02", valley_id="burqin")
            self.assertFalse(ret1.already_retracted)
            self.assertEqual(ret1.restored_epoch, 0)
            self.assertEqual(ret1.restored_weights, w0)
            self.assertEqual(ret1.new_fence_generation, 2)

            ret2 = repo.retract_camp_batch("late-b1", camp_id="ALT-S02", valley_id="burqin")
            self.assertTrue(ret2.already_retracted)
            self.assertEqual(ret2.new_fence_generation, 2)

            holds = repo.list_storm_holds()
            self.assertTrue(any(h.status == "retracted" and h.camp_id == "ALT-S02" for h in holds))
        finally:
            repo.close()


if __name__ == "__main__":
    unittest.main()
