"""Regression tests for rollback audit lineage, voided replays, isolation fences, and resume."""

from __future__ import annotations

import os
from pathlib import Path
import tempfile
import time
import tracemalloc
import unittest

from alpine_shearing_crew.crew_match_accum import AccumCommitStep
from alpine_shearing_crew.flock_pasture_in import PastureCrewPair, PastureIngestionService
from alpine_shearing_crew.pasture_ckpt_repo import (
    ConcurrencyConflictError,
    IdempotencyConflictError,
    PastureCheckpointRepo,
    VoidedBatchReplayError,
)
from alpine_shearing_crew.pipeline import AlpineShearingPipeline
from alpine_shearing_crew.shearing_replay import ShearingReplayVerifier


def _dummy_step(epoch_id: int, weights: tuple[float, float, float, float]) -> AccumCommitStep:
    from tests.test_pasture_ckpt_repo import _dummy_step as build

    return build(epoch_id, weights)


class _PipelineFixture(unittest.TestCase):
    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self.db_path = Path(self._tmpdir.name) / "ledger.sqlite"
        ingestion = PastureIngestionService()
        sample = Path(__file__).resolve().parents[1] / "sample_data" / "altai_ridge_camps.json"
        self.cutoff, self.records = ingestion.load_records_from_json(sample)
        self.clear_records = tuple(r for r in self.records if r.camp_id != "ALT-BLZ")
        self.mild_blizzard = PastureCrewPair(
            "ALT-BLZ", "burqin_south", "CREW-C2", 28, 320, 20.0, 3210.0, 3.9, 1.0, 0.15
        )

    def tearDown(self) -> None:
        self._tmpdir.cleanup()

    def _pipeline(self, name: str = "ledger") -> AlpineShearingPipeline:
        return AlpineShearingPipeline(Path(self._tmpdir.name) / f"{name}.sqlite")


class TestRollbackAuditLineage(_PipelineFixture):
    def test_rollback_preserves_original_published_revision(self) -> None:
        pipe = self._pipeline()
        try:
            pipe.commit_dispatch_batch("b1", self.records, self.cutoff, 3)
            pipe.commit_dispatch_batch("b2", self.records, self.cutoff, 3)
            pipe.rollback_epoch(1)
            # A subsequent dispatch recycles epoch 2 but must not erase the original version.
            pipe.commit_dispatch_batch("b3", self.records[:4], self.cutoff, 2)

            revisions = pipe.repo.list_epoch_revisions(2)
            self.assertEqual(len(revisions), 2)
            original, replacement = revisions
            self.assertEqual(original.batch_key, "b2")
            self.assertEqual(original.fence_generation, 1)
            self.assertEqual(original.status, "rolled_back")
            self.assertEqual(replacement.batch_key, "b3")
            self.assertEqual(replacement.status, "active")

            # The published version is directly retrievable by its original fence generation.
            traced = pipe.repo.get_revision(2, 1)
            self.assertIsNotNone(traced)
            self.assertEqual(traced.reduction_digest, original.reduction_digest)
        finally:
            pipe.close()

    def test_rollback_voids_alert_audit_but_keeps_it_queryable(self) -> None:
        pipe = self._pipeline()
        try:
            pipe.commit_dispatch_batch("b1", self.records, self.cutoff, 3)
            pipe.rollback_epoch(0)
            live_holds = pipe.repo.list_storm_holds(include_voided=False)
            self.assertEqual(live_holds, [])
            history = pipe.repo.list_storm_holds(include_voided=True)
            self.assertTrue(any(h.camp_id == "ALT-BLZ" and h.voided for h in history))
            self.assertTrue(any(h.status == "quarantined" for h in history))
        finally:
            pipe.close()


class TestVoidedBatchReplay(_PipelineFixture):
    def test_replaying_voided_batch_after_restart_is_rejected(self) -> None:
        pipe = self._pipeline()
        try:
            pipe.commit_dispatch_batch("b1", self.records, self.cutoff, 3)
            pipe.commit_dispatch_batch("b2", self.records, self.cutoff, 3)
            pipe.rollback_epoch(1)
        finally:
            pipe.close()

        restarted = self._pipeline()
        try:
            with self.assertRaises(VoidedBatchReplayError):
                restarted.commit_dispatch_batch("b2", self.records, self.cutoff, 3)
            # The conflict also surfaces to callers keyed on either base conflict type.
            self.assertTrue(issubclass(VoidedBatchReplayError, ConcurrencyConflictError))
            self.assertTrue(issubclass(VoidedBatchReplayError, IdempotencyConflictError))
            # The live head and accumulator are untouched by the rejected replay.
            head = restarted.repo.get_live_head()
            self.assertEqual((head.epoch_id, head.fence_generation), (1, 2))
            self.assertEqual(restarted.accumulator.state.epoch_id, 1)
        finally:
            restarted.close()

    def test_replaying_retracted_batch_is_rejected(self) -> None:
        pipe = self._pipeline()
        try:
            pipe.commit_dispatch_batch("b1", self.records, self.cutoff, 3)
            pipe.retract_camp("b1", "ALT-N01")
            with self.assertRaises(VoidedBatchReplayError):
                pipe.commit_dispatch_batch("b1", self.records, self.cutoff, 3)
        finally:
            pipe.close()

    def test_live_batch_replay_still_idempotent(self) -> None:
        pipe = self._pipeline()
        try:
            first = pipe.commit_dispatch_batch("b1", self.records, self.cutoff, 3)
            replay = pipe.commit_dispatch_batch("b1", self.records, self.cutoff, 3)
            self.assertTrue(replay["receipt"]["idempotent_replay"])
            self.assertEqual(replay["receipt"]["weights"], first["receipt"]["weights"])
        finally:
            pipe.close()


class TestIsolationFence(_PipelineFixture):
    def test_unreleased_quarantine_blocks_new_assignments(self) -> None:
        pipe = self._pipeline()
        try:
            pipe.commit_dispatch_batch("b1", self.records, self.cutoff, 3)
            self.assertIn("ALT-BLZ", {h.camp_id for h in pipe.repo.active_camp_holds().values()})

            # The next round reports clean telemetry for the camp, but isolation is not released yet.
            result = pipe.commit_dispatch_batch(
                "b2", self.clear_records + (self.mild_blizzard,), self.cutoff, 3
            )
            self.assertIn("ALT-BLZ", result["pending_isolation_camps"])
            self.assertIn("ALT-BLZ", result["quarantined_camps"])
            self.assertNotIn("ALT-BLZ", {c["camp_id"] for c in result["ranked_camps"]})
            # The rest of the shift still dispatches so the next crew round is not stalled.
            self.assertGreater(len(result["ranked_camps"]), 0)
        finally:
            pipe.close()

    def test_confirmed_release_allows_assignment(self) -> None:
        pipe = self._pipeline()
        try:
            pipe.commit_dispatch_batch("b1", self.records, self.cutoff, 3)
            release = pipe.release_camp_isolation("ALT-BLZ")
            self.assertGreaterEqual(release["released_count"], 1)
            self.assertEqual(pipe.repo.active_camp_holds(), {})

            result = pipe.commit_dispatch_batch(
                "b2", self.clear_records + (self.mild_blizzard,), self.cutoff, 3
            )
            self.assertNotIn("ALT-BLZ", result["pending_isolation_camps"])
            self.assertIn("ALT-BLZ", {c["camp_id"] for c in result["ranked_camps"]})
        finally:
            pipe.close()

    def test_confirmed_release_survives_restart(self) -> None:
        pipe = self._pipeline()
        try:
            pipe.commit_dispatch_batch("b1", self.records, self.cutoff, 3)
            pipe.release_camp_isolation("ALT-BLZ")
        finally:
            pipe.close()
        restarted = self._pipeline()
        try:
            self.assertEqual(restarted.repo.active_camp_holds(), {})
        finally:
            restarted.close()

    def test_rollback_of_quarantining_batch_clears_its_isolation(self) -> None:
        pipe = self._pipeline()
        try:
            pipe.commit_dispatch_batch("b1", self.records, self.cutoff, 3)
            pipe.rollback_epoch(0)
            self.assertEqual(pipe.repo.active_camp_holds(), {})
            result = pipe.commit_dispatch_batch(
                "b2", self.clear_records + (self.mild_blizzard,), self.cutoff, 3
            )
            self.assertNotIn("ALT-BLZ", result["pending_isolation_camps"])
        finally:
            pipe.close()


class TestResumableBatch(_PipelineFixture):
    def test_resume_across_restart_matches_full_batch(self) -> None:
        reference = self._pipeline("full")
        try:
            full = reference.commit_dispatch_batch("full", self.records, self.cutoff, 3)
        finally:
            reference.close()

        pipe = self._pipeline("split")
        try:
            staged = pipe.stage_dispatch_part("split", 0, 2, self.records[:3], self.cutoff, 3)
            self.assertEqual(staged["parts_recorded"], 1)
        finally:
            pipe.close()

        restarted = self._pipeline("split")
        try:
            resumed = restarted.commit_dispatch_batch(
                "split", self.records[3:], self.cutoff, 3, total_parts=2
            )
        finally:
            restarted.close()

        self.assertEqual(resumed["receipt"]["committed_epoch"], full["receipt"]["committed_epoch"])
        self.assertEqual(resumed["receipt"]["total_parts"], 2)
        for a, b in zip(full["receipt"]["weights"], resumed["receipt"]["weights"]):
            self.assertAlmostEqual(a, b, places=14)
        self.assertEqual(
            full["step"]["reduction_digest"], resumed["step"]["reduction_digest"]
        )

    def test_three_part_resume_across_two_restarts(self) -> None:
        reference = self._pipeline("full3")
        try:
            full = reference.commit_dispatch_batch("full", self.records, self.cutoff, 3)
        finally:
            reference.close()

        pipe = self._pipeline("split3")
        try:
            pipe.stage_dispatch_part("split", 0, 3, self.records[:2], self.cutoff, 3)
        finally:
            pipe.close()
        pipe = self._pipeline("split3")
        try:
            pipe.stage_dispatch_part("split", 1, 3, self.records[2:5], self.cutoff, 3)
        finally:
            pipe.close()
        pipe = self._pipeline("split3")
        try:
            resumed = pipe.commit_dispatch_batch("split", self.records[5:], self.cutoff, 3, total_parts=3)
        finally:
            pipe.close()
        for a, b in zip(full["receipt"]["weights"], resumed["receipt"]["weights"]):
            self.assertAlmostEqual(a, b, places=14)

    def test_staged_part_digest_conflict_rejected(self) -> None:
        pipe = self._pipeline()
        try:
            pipe.stage_dispatch_part("split", 0, 2, self.records[:3], self.cutoff, 3)
            with self.assertRaises(IdempotencyConflictError):
                pipe.stage_dispatch_part("split", 0, 2, self.records[3:6], self.cutoff, 3)
            replay = pipe.stage_dispatch_part("split", 0, 2, self.records[:3], self.cutoff, 3)
            self.assertTrue(replay["idempotent_replay"])
        finally:
            pipe.close()

    def test_staged_parts_dropped_after_rollback(self) -> None:
        pipe = self._pipeline()
        try:
            pipe.commit_dispatch_batch("b1", self.records, self.cutoff, 3)
            pipe.stage_dispatch_part("split", 0, 2, self.records[:3], self.cutoff, 3)
            pipe.rollback_epoch(0)
            self.assertEqual(pipe.repo.list_batch_parts("split"), [])
        finally:
            pipe.close()


class TestRejectedCommitDoesNotCorruptNextBatch(_PipelineFixture):
    def test_failed_commit_leaves_accumulator_clean(self) -> None:
        clean_db = Path(self._tmpdir.name) / "clean.sqlite"
        clean = AlpineShearingPipeline(clean_db)
        try:
            clean.commit_dispatch_batch("b1", self.records, self.cutoff, 3)
            expected = clean.commit_dispatch_batch("b2", self.records, self.cutoff, 3)
        finally:
            clean.close()

        dirty_db = Path(self._tmpdir.name) / "dirty.sqlite"
        dirty = AlpineShearingPipeline(dirty_db)
        try:
            dirty.commit_dispatch_batch("b1", self.records, self.cutoff, 3)
            with self.assertRaises(Exception):
                dirty.commit_dispatch_batch(
                    "stale", self.records, self.cutoff, 3, expected_epoch=0, expected_generation=1
                )
            recovered = dirty.commit_dispatch_batch("b2", self.records, self.cutoff, 3)
        finally:
            dirty.close()
        for a, b in zip(expected["receipt"]["weights"], recovered["receipt"]["weights"]):
            self.assertAlmostEqual(a, b, places=14)


class TestRollbackPerformanceAndMemory(unittest.TestCase):
    def test_hundred_epoch_rollback_under_two_seconds_and_sixteen_megabytes(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            repo = PastureCheckpointRepo(Path(tmpdir) / "perf.sqlite")
            try:
                for idx in range(100):
                    repo.commit_epoch_batch(
                        f"k{idx}", f"d{idx}", idx, 1,
                        _dummy_step(idx, (0.45 + idx * 1e-6, -0.35, -0.25, -0.30)),
                    )
                was_tracing = tracemalloc.is_tracing()
                if not was_tracing:
                    tracemalloc.start()
                tracemalloc.reset_peak()
                start = time.perf_counter()
                receipt = repo.rollback_to_epoch(0)
                elapsed = time.perf_counter() - start
                _, peak_bytes = tracemalloc.get_traced_memory()
                if not was_tracing:
                    tracemalloc.stop()
            finally:
                repo.close()

        self.assertEqual(len(receipt.invalidated_epochs), 100)
        self.assertLess(elapsed, 2.0)
        self.assertLess(peak_bytes, 16 * 1024 * 1024)


class TestReplayVerifierStillPasses(unittest.TestCase):
    def test_fault_replay_and_parity_unaffected(self) -> None:
        verifier = ShearingReplayVerifier()
        records = verifier.synthesize_alpine_records(30, cutoff_week=30)
        self.assertTrue(verifier.run_topology_parity(records, cutoff_week=30).passed)
        self.assertTrue(verifier.run_fault_replay(records, cutoff_week=30).all_passed)


class TestConcurrentVoidedReplay(_PipelineFixture):
    def test_concurrent_voided_resubmission_is_rejected(self) -> None:
        import threading

        pipe = self._pipeline()
        try:
            pipe.commit_dispatch_batch("b1", self.records, self.cutoff, 3)
            pipe.commit_dispatch_batch("b2", self.records, self.cutoff, 3)
            pipe.rollback_epoch(1)
        finally:
            pipe.close()

        repo = PastureCheckpointRepo(self.db_path)
        outcomes: list[object] = []
        lock = threading.Lock()

        def attempt() -> None:
            # Distinct connections simulate concurrent API workers replaying the voided batch.
            worker = PastureCheckpointRepo(self.db_path)
            try:
                step = _dummy_step(1, (0.46, -0.34, -0.24, -0.29))
                worker.commit_epoch_batch("b2", "d-any", 1, 2, step)
                with lock:
                    outcomes.append("committed")
            except (VoidedBatchReplayError, ConcurrencyConflictError, IdempotencyConflictError) as exc:
                with lock:
                    outcomes.append(type(exc).__name__)
            finally:
                worker.close()

        threads = [threading.Thread(target=attempt) for _ in range(6)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=10.0)
        repo.close()

        self.assertEqual(len(outcomes), 6)
        self.assertTrue(all(o != "committed" for o in outcomes), outcomes)


if __name__ == "__main__":
    unittest.main()
