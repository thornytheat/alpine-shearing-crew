"""Unit tests for shearing_replay multi-topology parity, fault replay, and memory probe."""

from __future__ import annotations

from pathlib import Path
import unittest

from alpine_shearing_crew.flock_pasture_in import PastureIngestionService
from alpine_shearing_crew.shearing_replay import ShearingReplayVerifier


class TestShearingReplay(unittest.TestCase):
    def setUp(self) -> None:
        self.verifier = ShearingReplayVerifier()
        self.ingestion = PastureIngestionService()
        self.sample_dir = Path(__file__).resolve().parents[1] / "sample_data"

    def test_six_topology_parity_on_altai_ridge_dataset(self) -> None:
        cutoff, records = self.ingestion.load_records_from_json(
            self.sample_dir / "altai_ridge_camps.json"
        )
        report = self.verifier.run_topology_parity(records, cutoff_week=cutoff, tolerance=1e-12)
        self.assertTrue(report.passed)
        self.assertTrue(report.rank_order_identical)
        self.assertLessEqual(report.max_score_diff, 1e-12)
        self.assertLessEqual(report.max_grad_diff, 1e-12)
        self.assertLessEqual(report.max_weight_diff, 1e-12)
        self.assertIn("ALT-BLZ", report.quarantined_camps)
        self.assertEqual(len(report.topologies), 6)

    def test_six_topology_parity_on_tianshan_meadow_dataset(self) -> None:
        cutoff, records = self.ingestion.load_records_from_json(
            self.sample_dir / "tianshan_meadow_camps.json"
        )
        report = self.verifier.run_topology_parity(records, cutoff_week=cutoff, tolerance=1e-12)
        self.assertTrue(report.passed)
        self.assertTrue(report.rank_order_identical)
        self.assertEqual(
            report.topologies["single_item"].reduction_digest,
            report.topologies["full_batch"].reduction_digest,
        )
        self.assertEqual(
            report.topologies["multi_valley_sharded"].reduction_digest,
            report.topologies["padded_with_future"].reduction_digest,
        )

    def test_fault_replay_validates_stale_idempotency_retraction_and_rollback(self) -> None:
        cutoff, records = self.ingestion.load_records_from_json(
            self.sample_dir / "altai_ridge_camps.json"
        )
        report = self.verifier.run_fault_replay(records, cutoff_week=cutoff)
        self.assertTrue(report.stale_epoch_rejected)
        self.assertTrue(report.idempotent_replay_exact)
        self.assertTrue(report.retraction_exact_cancelled)
        self.assertLessEqual(report.retraction_max_residual, 1e-12)
        self.assertTrue(report.rollback_isolated_stale_accum)
        self.assertTrue(report.post_sync_recovery_passed)
        self.assertTrue(report.all_passed)

    def test_linear_memory_probe_within_expected_bound(self) -> None:
        probe = self.verifier.probe_linear_memory(small_n=60, large_n=240)
        self.assertTrue(probe.linear_bound_passed)
        self.assertGreater(probe.large_peak_kb, 0.0)
        self.assertGreater(probe.small_peak_kb, 0.0)

    def test_synthetic_generator_is_deterministic_and_parity_clean(self) -> None:
        recs_a = self.verifier.synthesize_alpine_records(24, cutoff_week=30)
        recs_b = self.verifier.synthesize_alpine_records(24, cutoff_week=30)
        self.assertEqual(recs_a, recs_b)
        parity = self.verifier.run_topology_parity(recs_a, cutoff_week=30)
        self.assertTrue(parity.passed)

    def test_report_serialization_contains_expected_keys(self) -> None:
        recs = self.verifier.synthesize_alpine_records(12, cutoff_week=30)
        parity = self.verifier.run_topology_parity(recs, cutoff_week=30).to_dict()
        fault = self.verifier.run_fault_replay(recs, cutoff_week=30).to_dict()
        self.assertIn("topologies", parity)
        self.assertIn("rank_order_identical", parity)
        self.assertIn("rollback_isolated_stale_accum", fault)


if __name__ == "__main__":
    unittest.main()
