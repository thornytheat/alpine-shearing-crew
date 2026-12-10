"""Unit tests for flock_pasture_in causal slicing, mask isolation, and canonical order."""

from __future__ import annotations

import math
from pathlib import Path
import unittest

from alpine_shearing_crew.flock_pasture_in import (
    PastureCrewPair,
    PastureIngestionService,
    WindowSlicePolicy,
)


def _make_pair(
    camp_id: str,
    valley_id: str = "kanas_north",
    crew_id: str = "CREW-A1",
    week: int = 27,
    headcount: int = 500,
    moisture: float = 15.0,
    elevation: float = 2500.0,
    transit: float = 3.5,
    squall: float = 1.2,
    priority: float = 0.85,
    active_mask: bool = True,
    is_padding: bool = False,
    retract_flag: bool = False,
) -> PastureCrewPair:
    return PastureCrewPair(
        camp_id=camp_id,
        valley_id=valley_id,
        crew_id=crew_id,
        migration_week=week,
        flock_headcount=headcount,
        fleece_moisture_pct=moisture,
        pass_elevation_m=elevation,
        transit_hours=transit,
        squall_risk_raw=squall,
        priority_label=priority,
        active_mask=active_mask,
        is_padding=is_padding,
        retract_flag=retract_flag,
    )


class TestFlockPastureIn(unittest.TestCase):
    def setUp(self) -> None:
        self.svc = PastureIngestionService()

    def test_causal_migration_week_cutoff_excludes_future_records(self) -> None:
        records = (
            _make_pair("C-26", week=26),
            _make_pair("C-28", week=28),
            _make_pair("C-29", week=29),
            _make_pair("C-31", week=31),
        )
        sliced = self.svc.ingest_window(records, WindowSlicePolicy(cutoff_week=28, micro_batch_size=2))
        self.assertEqual([r.camp_id for r in sliced.records], ["C-26", "C-28"])
        self.assertEqual(sliced.stats.dropped_future_week, 2)
        self.assertEqual(sliced.stats.accepted_count, 2)

    def test_padding_and_snowbound_masks_isolated_with_identical_digest(self) -> None:
        clean = (
            _make_pair("C-01", valley_id="altai_a", week=26),
            _make_pair("C-02", valley_id="altai_b", week=27),
        )
        polluted = list(self.svc.inject_padding_records(clean, padding_count=5, cutoff_week=28))
        polluted.append(_make_pair("C-SNOW", active_mask=False, week=27))
        policy = WindowSlicePolicy(cutoff_week=28, micro_batch_size=2)

        res_clean = self.svc.ingest_window(clean, policy)
        res_polluted = self.svc.ingest_window(polluted, policy)

        self.assertEqual(res_clean.records, res_polluted.records)
        self.assertEqual(res_clean.window_digest, res_polluted.window_digest)
        self.assertEqual(res_polluted.stats.dropped_padding, 5)
        self.assertEqual(res_polluted.stats.dropped_snowbound_mask, 1)

    def test_sentinel_and_non_finite_records_rejected(self) -> None:
        records = (
            _make_pair("C-OK", week=27),
            _make_pair("C-ZERO-HEAD", headcount=0, week=27),
            _make_pair("C-NEG-MOIST", moisture=-2.0, week=27),
            _make_pair("C-NAN", elevation=math.nan, week=27),
            _make_pair("C-INF", squall=math.inf, week=27),
            _make_pair("C-RETRACT", retract_flag=True, week=27),
        )
        res = self.svc.ingest_window(records, WindowSlicePolicy(cutoff_week=28))
        self.assertEqual([r.camp_id for r in res.records], ["C-OK"])
        self.assertEqual(res.stats.dropped_sentinel, 4)
        self.assertEqual(res.stats.dropped_retracted, 1)

    def test_canonical_ordering_and_dedupe_invariant_to_arrival_permutation(self) -> None:
        a = _make_pair("C-02", valley_id="burqin", crew_id="CREW-B", week=27)
        b = _make_pair("C-01", valley_id="altai", crew_id="CREW-A", week=26)
        c = _make_pair("C-01", valley_id="altai", crew_id="CREW-A", week=26, headcount=520)
        d = _make_pair("C-03", valley_id="altai", crew_id="CREW-C", week=28)

        policy = WindowSlicePolicy(cutoff_week=28, micro_batch_size=2)
        res1 = self.svc.ingest_window((a, b, c, d), policy)
        res2 = self.svc.ingest_window((d, c, a, b), policy)

        self.assertEqual(res1.records, res2.records)
        self.assertEqual(res1.window_digest, res2.window_digest)
        self.assertEqual(res1.stats.dropped_duplicate, 1)
        self.assertEqual(res1.records[0].valley_id, "altai")
        self.assertEqual(res1.records[-1].valley_id, "burqin")

    def test_micro_batch_slicing_and_valley_partitioning(self) -> None:
        records = tuple(_make_pair(f"C-{i:02d}", valley_id=f"v{i % 2}", week=27) for i in range(5))
        res = self.svc.ingest_window(records, WindowSlicePolicy(cutoff_week=28, micro_batch_size=2))
        self.assertEqual([len(mb) for mb in res.micro_batches], [2, 2, 1])
        self.assertEqual(sorted(res.valley_buckets.keys()), ["v0", "v1"])
        self.assertEqual(len(res.valley_buckets["v0"]) + len(res.valley_buckets["v1"]), 5)
        with self.assertRaises(ValueError):
            self.svc.slice_micro_batches(records, 0)

    def test_load_sample_dataset_json(self) -> None:
        sample = Path(__file__).resolve().parents[1] / "sample_data" / "altai_ridge_camps.json"
        cutoff, records = self.svc.load_records_from_json(sample)
        res = self.svc.ingest_window(records, WindowSlicePolicy(cutoff_week=cutoff, micro_batch_size=3))
        self.assertEqual(cutoff, 28)
        self.assertEqual(res.stats.dropped_future_week, 1)
        self.assertEqual(res.stats.dropped_padding, 1)
        self.assertGreaterEqual(res.stats.accepted_count, 6)


if __name__ == "__main__":
    unittest.main()
