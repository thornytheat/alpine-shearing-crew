"""Pasture candidate ingestion, causal week cutoff, mask isolation, and slicing."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Iterable, Sequence

from .contracts import (
    PastureCrewPair,
    PastureWindowSlice,
    SliceExclusionStats,
    WindowSlicePolicy,
)


class PastureIngestionService:
    """Filters, canonicalizes, and slices alpine pasture-crew dispatch candidates."""

    @staticmethod
    def is_finite_record(pair: PastureCrewPair) -> bool:
        return all(
            math.isfinite(val)
            for val in (
                pair.fleece_moisture_pct, pair.pass_elevation_m,
                pair.transit_hours, pair.squall_risk_raw, pair.priority_label,
            )
        )

    def classify_exclusion(self, pair: PastureCrewPair, policy: WindowSlicePolicy) -> str | None:
        """Return an exclusion reason code, or None when the record is eligible."""
        if pair.is_padding:
            return "padding"
        if not pair.active_mask:
            return "snowbound_mask"
        if pair.migration_week > policy.cutoff_week:
            return "future_week"
        if pair.retract_flag and not policy.allow_retracted:
            return "retracted"
        if not self.is_finite_record(pair):
            return "sentinel"
        if not (pair.camp_id.strip() and pair.valley_id.strip() and pair.crew_id.strip()):
            return "sentinel"
        if pair.flock_headcount < policy.min_headcount:
            return "sentinel"
        if not (0.0 <= pair.fleece_moisture_pct <= policy.max_moisture_pct):
            return "sentinel"
        if pair.pass_elevation_m < 0.0 or pair.transit_hours < 0.0 or not (0.0 <= pair.priority_label <= 1.0):
            return "sentinel"
        return None

    @staticmethod
    def canonical_sort(records: Iterable[PastureCrewPair]) -> tuple[PastureCrewPair, ...]:
        return tuple(
            sorted(
                records,
                key=lambda r: (
                    r.valley_id, r.camp_id, r.crew_id, r.migration_week,
                    r.flock_headcount, round(r.pass_elevation_m, 6),
                ),
            )
        )

    @staticmethod
    def slice_micro_batches(
        records: Sequence[PastureCrewPair], micro_batch_size: int
    ) -> tuple[tuple[PastureCrewPair, ...], ...]:
        if micro_batch_size <= 0:
            raise ValueError("micro_batch_size must be a positive integer")
        return tuple(tuple(records[i : i + micro_batch_size]) for i in range(0, len(records), micro_batch_size))

    @staticmethod
    def partition_by_valley(records: Sequence[PastureCrewPair]) -> dict[str, tuple[PastureCrewPair, ...]]:
        grouped: dict[str, list[PastureCrewPair]] = {}
        for item in records:
            grouped.setdefault(item.valley_id, []).append(item)
        return {valley: tuple(grouped[valley]) for valley in sorted(grouped)}

    @staticmethod
    def compute_window_digest(records: Sequence[PastureCrewPair], cutoff_week: int) -> str:
        hasher = hashlib.sha256()
        hasher.update(f"cutoff={cutoff_week};n={len(records)}|".encode("utf-8"))
        for rec in records:
            line = (
                f"{rec.valley_id}|{rec.camp_id}|{rec.crew_id}|{rec.migration_week}|"
                f"{rec.flock_headcount}|{rec.fleece_moisture_pct:.8f}|{rec.pass_elevation_m:.8f}|"
                f"{rec.transit_hours:.8f}|{rec.squall_risk_raw:.8f}|{rec.priority_label:.8f}\n"
            )
            hasher.update(line.encode("utf-8"))
        return hasher.hexdigest()

    def ingest_window(
        self, raw_records: Iterable[PastureCrewPair], policy: WindowSlicePolicy
    ) -> PastureWindowSlice:
        """Apply causal cutoff, mask isolation, canonical dedupe, and micro-batch slicing."""
        if policy.micro_batch_size <= 0:
            raise ValueError("micro_batch_size must be >= 1")
        counters = {
            "future_week": 0, "padding": 0, "snowbound_mask": 0,
            "sentinel": 0, "retracted": 0, "duplicate": 0,
        }
        eligible: list[PastureCrewPair] = []
        total_received = 0
        for record in raw_records:
            total_received += 1
            reason = self.classify_exclusion(record, policy)
            if reason is not None:
                counters[reason] += 1
            else:
                eligible.append(record)

        deduped: list[PastureCrewPair] = []
        seen_keys: set[tuple[str, str, str, int]] = set()
        for rec in self.canonical_sort(eligible):
            key = rec.canonical_key()
            if key in seen_keys:
                counters["duplicate"] += 1
            else:
                seen_keys.add(key)
                deduped.append(rec)

        canonical_records = tuple(deduped)
        stats = SliceExclusionStats(
            total_received, len(canonical_records), counters["future_week"], counters["padding"],
            counters["snowbound_mask"], counters["sentinel"], counters["retracted"], counters["duplicate"],
        )
        return PastureWindowSlice(
            policy.cutoff_week,
            canonical_records,
            self.slice_micro_batches(canonical_records, policy.micro_batch_size),
            self.partition_by_valley(canonical_records),
            stats,
            self.compute_window_digest(canonical_records, policy.cutoff_week),
        )

    @staticmethod
    def inject_padding_records(
        records: Sequence[PastureCrewPair], padding_count: int, cutoff_week: int
    ) -> tuple[PastureCrewPair, ...]:
        padded = list(records)
        for idx in range(padding_count):
            padded.append(
                PastureCrewPair(
                    f"PAD-CAMP-{idx:03d}", "pad_valley", f"CREW-PAD-{idx:03d}", cutoff_week,
                    99_999, 95.0, 8848.0, 72.0, 5000.0, 1.0, False, True, False,
                )
            )
        return tuple(padded)

    @staticmethod
    def load_records_from_json(path: str | Path) -> tuple[int, tuple[PastureCrewPair, ...]]:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        return int(payload["cutoff_week"]), tuple(
            PastureCrewPair.from_dict(row) for row in payload.get("records", ())
        )
