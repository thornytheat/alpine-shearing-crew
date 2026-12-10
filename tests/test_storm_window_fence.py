"""Unit tests for storm_window_fence outlier attenuation, quarantine, and epoch gating."""

from __future__ import annotations

import math
import unittest

from alpine_shearing_crew.fleece_route_norm import NormalizedCampVector
from alpine_shearing_crew.storm_window_fence import (
    StaleEpochFenceError,
    StormFencePolicy,
    StormWindowFenceService,
)


def _norm_vec(
    camp_id: str,
    moisture: float = 15.0,
    squall: float = 1.2,
    active_weight: float = 1.0,
) -> NormalizedCampVector:
    return NormalizedCampVector(
        camp_id=camp_id,
        valley_id="kanas",
        crew_id="CREW-A1",
        migration_week=28,
        z_features=(0.1, -0.2, 0.3, -0.1),
        confidence_weight=0.9,
        priority_label=0.8,
        squall_risk_raw=squall,
        fleece_moisture_pct=moisture,
        active_weight=active_weight,
    )


class TestStormWindowFence(unittest.TestCase):
    def setUp(self) -> None:
        self.svc = StormWindowFenceService(StormFencePolicy())

    def test_blizzard_outlier_quarantined_with_zero_attenuation_weight(self) -> None:
        vectors = (
            _norm_vec("C1", moisture=14.0, squall=1.0),
            _norm_vec("C2", moisture=16.0, squall=1.5),
            _norm_vec("C3", moisture=15.0, squall=1.2),
            _norm_vec("C-BLZ", moisture=65.0, squall=18.0),
        )
        report = self.svc.evaluate_window(vectors, epoch_id=0, fence_generation=1)
        self.assertIn("C-BLZ", report.quarantined_camps)
        blz_key = ("kanas", "C-BLZ", "CREW-A1", 28)
        self.assertEqual(report.attenuation_map[blz_key], 0.0)

    def test_moderate_wet_fleece_camp_smoothly_attenuated(self) -> None:
        vectors = (
            _norm_vec("C1", moisture=14.0, squall=1.0),
            _norm_vec("C2", moisture=16.5, squall=1.4),
            _norm_vec("C3", moisture=18.5, squall=1.8),
            _norm_vec("C-WET", moisture=26.5, squall=4.8),
        )
        report = self.svc.evaluate_window(vectors, epoch_id=0, fence_generation=1)
        self.assertIn("C-WET", report.attenuated_camps)
        self.assertNotIn("C-WET", report.quarantined_camps)
        wet_weight = report.attenuation_map[("kanas", "C-WET", "CREW-A1", 28)]
        self.assertGreater(wet_weight, 0.0)
        self.assertLess(wet_weight, 1.0)

    def test_extreme_risk_normalization_safe_against_overflow_and_underflow(self) -> None:
        sig_pos = self.svc.stable_risk_sigmoid(1e6)
        sig_neg = self.svc.stable_risk_sigmoid(-1e6)
        self.assertTrue(math.isfinite(sig_pos))
        self.assertTrue(math.isfinite(sig_neg))
        self.assertAlmostEqual(sig_pos, 1.0, places=12)
        self.assertAlmostEqual(sig_neg, 0.0, places=12)

        dist_huge = self.svc.normalize_extreme_risk_distribution((10_000.0, 10_001.0, 9_999.0))
        dist_neg = self.svc.normalize_extreme_risk_distribution((-10_000.0, -10_002.0, -10_001.0))
        self.assertAlmostEqual(sum(dist_huge), 1.0, places=12)
        self.assertAlmostEqual(sum(dist_neg), 1.0, places=12)
        self.assertTrue(all(math.isfinite(x) and x >= 0.0 for x in dist_huge + dist_neg))

    def test_stale_epoch_and_generation_rejected_by_fence(self) -> None:
        ok = self.svc.enforce_epoch_fence(
            submitted_epoch=3,
            expected_epoch=3,
            submitted_generation=2,
            expected_generation=2,
        )
        self.assertTrue(ok.accepted)

        with self.assertRaises(StaleEpochFenceError):
            self.svc.enforce_epoch_fence(
                submitted_epoch=2,
                expected_epoch=3,
                submitted_generation=2,
                expected_generation=2,
            )

        with self.assertRaises(StaleEpochFenceError):
            self.svc.enforce_epoch_fence(
                submitted_epoch=3,
                expected_epoch=3,
                submitted_generation=1,
                expected_generation=2,
            )

    def test_inactive_and_non_finite_camps_quarantined(self) -> None:
        vectors = (
            _norm_vec("C-INACTIVE", active_weight=0.0),
            _norm_vec("C-NAN", squall=math.nan),
        )
        report = self.svc.evaluate_window(vectors, epoch_id=0, fence_generation=1)
        self.assertEqual(set(report.quarantined_camps), {"C-INACTIVE", "C-NAN"})
        for val in report.attenuation_map.values():
            self.assertEqual(val, 0.0)

    def test_window_evaluation_order_invariant(self) -> None:
        vectors = (
            _norm_vec("C1", moisture=13.0, squall=1.0),
            _norm_vec("C2", moisture=17.0, squall=2.0),
            _norm_vec("C3", moisture=31.0, squall=5.0),
            _norm_vec("C4", moisture=72.0, squall=25.0),
        )
        rep_a = self.svc.evaluate_window(vectors, epoch_id=1, fence_generation=1)
        rep_b = self.svc.evaluate_window(tuple(reversed(vectors)), epoch_id=1, fence_generation=1)
        self.assertEqual(rep_a.attenuation_map, rep_b.attenuation_map)
        self.assertEqual(rep_a.quarantined_camps, rep_b.quarantined_camps)
        self.assertEqual(rep_a.attenuated_camps, rep_b.attenuated_camps)


if __name__ == "__main__":
    unittest.main()
