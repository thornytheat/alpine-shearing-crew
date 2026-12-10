"""Unit tests for fleece_route_norm shifted moments, zero-variance guard, and squall weighting."""

from __future__ import annotations

import math
import unittest

from alpine_shearing_crew.fleece_route_norm import FEATURE_NAMES, FleeceRouteNormalizer
from alpine_shearing_crew.flock_pasture_in import PastureCrewPair


def _camp(
    camp_id: str,
    valley_id: str = "kanas",
    headcount: int = 500,
    moisture: float = 15.0,
    elevation: float = 2500.0,
    transit: float = 3.0,
    squall: float = 1.0,
    active_mask: bool = True,
    is_padding: bool = False,
) -> PastureCrewPair:
    return PastureCrewPair(
        camp_id=camp_id,
        valley_id=valley_id,
        crew_id="CREW-1",
        migration_week=28,
        flock_headcount=headcount,
        fleece_moisture_pct=moisture,
        pass_elevation_m=elevation,
        transit_hours=transit,
        squall_risk_raw=squall,
        priority_label=0.8,
        active_mask=active_mask,
        is_padding=is_padding,
    )


class TestFleeceRouteNorm(unittest.TestCase):
    def setUp(self) -> None:
        self.norm = FleeceRouteNormalizer()

    def test_shift_invariant_moments_avoid_catastrophic_cancellation(self) -> None:
        base_offset = 1e9
        vals = [base_offset + 1.0, base_offset + 2.0, base_offset + 3.0, base_offset + 4.0]
        stats_shifted = self.norm.compute_feature_stats("pass_elevation_m", vals)
        stats_plain = self.norm.compute_feature_stats("pass_elevation_m", [1.0, 2.0, 3.0, 4.0])

        self.assertAlmostEqual(stats_shifted.variance, 1.25, places=12)
        self.assertAlmostEqual(stats_shifted.variance, stats_plain.variance, places=12)
        self.assertAlmostEqual(stats_shifted.mean - base_offset, 2.5, places=9)
        self.assertFalse(stats_shifted.zero_variance)

    def test_zero_variance_column_guard_returns_zero_without_nan(self) -> None:
        camps = (
            _camp("C1", headcount=600, moisture=14.0, elevation=2500.0, transit=4.0),
            _camp("C2", headcount=600, moisture=18.0, elevation=2500.0, transit=4.0),
            _camp("C3", headcount=600, moisture=22.0, elevation=2500.0, transit=4.0),
        )
        res = self.norm.normalize_window(camps)
        self.assertIn("flock_headcount", res.zero_variance_columns)
        self.assertIn("pass_elevation_m", res.zero_variance_columns)
        self.assertIn("transit_hours", res.zero_variance_columns)
        for vec in res.vectors:
            self.assertEqual(vec.z_features[0], 0.0)
            self.assertEqual(vec.z_features[2], 0.0)
            self.assertEqual(vec.z_features[3], 0.0)
            self.assertTrue(all(math.isfinite(z) for z in vec.z_features))

    def test_empty_valley_guard_handles_zero_active_records(self) -> None:
        masked_only = (
            _camp("PAD1", is_padding=True, active_mask=False),
            _camp("SNOW1", active_mask=False),
        )
        profile = self.norm.fit_profile(masked_only, valley_id="empty_v")
        self.assertTrue(profile.empty_valley)
        self.assertEqual(profile.sample_count, 0)
        for col in FEATURE_NAMES:
            self.assertTrue(profile.feature_stats[col].zero_variance)
            self.assertEqual(profile.feature_stats[col].std_dev, 0.0)

        res = self.norm.normalize_window(masked_only)
        self.assertEqual(res.vectors, ())
        self.assertTrue(res.global_profile.empty_valley)

    def test_extreme_squall_risk_confidence_and_log_normalizer_finite(self) -> None:
        conf_huge_pos = self.norm.stable_squall_confidence(50_000.0)
        conf_huge_neg = self.norm.stable_squall_confidence(-50_000.0)
        conf_nan = self.norm.stable_squall_confidence(math.nan)

        self.assertTrue(math.isfinite(conf_huge_pos))
        self.assertTrue(math.isfinite(conf_huge_neg))
        self.assertAlmostEqual(conf_huge_pos, self.norm.confidence_floor, places=10)
        self.assertAlmostEqual(conf_huge_neg, 1.0, places=10)
        self.assertEqual(conf_nan, self.norm.confidence_floor)

        ln_pos = self.norm.compute_log_risk_normalizer([10_000.0, 10_002.0, 9_999.0])
        ln_neg = self.norm.compute_log_risk_normalizer([-10_000.0, -10_002.0])
        self.assertTrue(math.isfinite(ln_pos))
        self.assertTrue(math.isfinite(ln_neg))

    def test_parallel_valley_profile_merge_matches_full_window_profile(self) -> None:
        v1 = (
            _camp("A1", valley_id="v1", headcount=410, moisture=13.5, elevation=2400.0, transit=2.8),
            _camp("A2", valley_id="v1", headcount=680, moisture=19.2, elevation=2650.0, transit=4.4),
        )
        v2 = (
            _camp("B1", valley_id="v2", headcount=520, moisture=16.0, elevation=2810.0, transit=5.1),
            _camp("B2", valley_id="v2", headcount=770, moisture=12.4, elevation=2350.0, transit=3.0),
            _camp("B3", valley_id="v2", headcount=490, moisture=21.5, elevation=2990.0, transit=6.2),
        )
        full_prof = self.norm.fit_profile(v1 + v2)
        p1 = self.norm.fit_profile(v1, valley_id="v1")
        p2 = self.norm.fit_profile(v2, valley_id="v2")
        merged_a = self.norm.merge_profiles((p1, p2))
        merged_b = self.norm.merge_profiles((p2, p1))

        self.assertEqual(merged_a.sample_count, full_prof.sample_count)
        for col in FEATURE_NAMES:
            self.assertTrue(
                math.isclose(
                    merged_a.feature_stats[col].mean,
                    full_prof.feature_stats[col].mean,
                    rel_tol=1e-13,
                    abs_tol=1e-12,
                )
            )
            self.assertTrue(
                math.isclose(
                    merged_a.feature_stats[col].variance,
                    full_prof.feature_stats[col].variance,
                    rel_tol=1e-13,
                    abs_tol=1e-12,
                )
            )
            self.assertTrue(
                math.isclose(
                    merged_b.feature_stats[col].variance,
                    full_prof.feature_stats[col].variance,
                    rel_tol=1e-13,
                    abs_tol=1e-12,
                )
            )

    def test_profile_and_vectors_invariant_to_input_order(self) -> None:
        camps = (
            _camp("C1", headcount=400, moisture=12.0, elevation=2400.0, transit=2.5),
            _camp("C2", headcount=620, moisture=17.5, elevation=2710.0, transit=4.2),
            _camp("C3", headcount=810, moisture=14.8, elevation=2520.0, transit=3.6),
        )
        res_fwd = self.norm.normalize_window(camps)
        res_rev = self.norm.normalize_window(tuple(reversed(camps)))
        map_fwd = {v.camp_id: v.z_features for v in res_fwd.vectors}
        map_rev = {v.camp_id: v.z_features for v in res_rev.vectors}
        for cid in map_fwd:
            for a, b in zip(map_fwd[cid], map_rev[cid]):
                self.assertAlmostEqual(a, b, places=14)


if __name__ == "__main__":
    unittest.main()
