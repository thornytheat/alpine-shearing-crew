"""End-to-end orchestration pipeline for alpine shearing crew dispatch alignment."""

from __future__ import annotations

import json
import math
from pathlib import Path
import time
import tracemalloc
from typing import Any, Sequence

from alpine_shearing_crew.crew_match_accum.contracts import AccumConfig
from alpine_shearing_crew.crew_match_accum.service import CrewMatchAccumulator
from alpine_shearing_crew.fleece_route_norm.contracts import NormalizedCampVector
from alpine_shearing_crew.fleece_route_norm.service import FleeceRouteNormalizer
from alpine_shearing_crew.flock_pasture_in.contracts import PastureCrewPair, WindowSlicePolicy
from alpine_shearing_crew.flock_pasture_in.service import PastureIngestionService
from alpine_shearing_crew.pasture_ckpt_repo.service import PastureCheckpointRepo
from alpine_shearing_crew.pasture_ckpt_repo.contracts import StormHoldRecord
from alpine_shearing_crew.shearing_replay.service import ShearingReplayVerifier
from alpine_shearing_crew.storm_window_fence.contracts import CampStormVerdict, StormFenceBatchReport
from alpine_shearing_crew.storm_window_fence.service import StormWindowFenceService


def default_sample_path() -> Path:
    return Path(__file__).resolve().parents[2] / "sample_data" / "altai_ridge_camps.json"


class AlpineShearingPipeline:
    """Coordinates ingestion, normalization, storm fencing, accumulation, and ledger commits."""

    def __init__(self, db_path: str | Path = ":memory:", accum_config: AccumConfig | None = None) -> None:
        self.ingestion = PastureIngestionService()
        self.normalizer = FleeceRouteNormalizer()
        self.storm_fence = StormWindowFenceService()
        self.repo = PastureCheckpointRepo(db_path=db_path)
        self.accum_config = accum_config or AccumConfig()
        self.accumulator = CrewMatchAccumulator(self.repo.get_live_head(), self.accum_config)
        self.verifier = ShearingReplayVerifier(
            self.ingestion, self.normalizer, self.storm_fence, self.accum_config
        )

    def close(self) -> None:
        self.repo.close()

    def sync_accumulator(self) -> None:
        head = self.repo.get_live_head()
        self.accumulator.sync_to_checkpoint(head.weights, head.epoch_id, head.fence_generation)

    def stage_dispatch_part(
        self,
        batch_key: str,
        part_index: int,
        total_parts: int,
        raw_records: Sequence[PastureCrewPair],
        cutoff_week: int,
        micro_batch_size: int = 3,
        expected_epoch: int | None = None,
        expected_generation: int | None = None,
    ) -> dict[str, Any]:
        """Persist one ordered part of a resumable batch so a restart can continue where it stopped."""
        head = self.repo.get_live_head()
        sub_epoch = head.epoch_id if expected_epoch is None else int(expected_epoch)
        sub_gen = head.fence_generation if expected_generation is None else int(expected_generation)
        self.storm_fence.enforce_epoch_fence(sub_epoch, head.epoch_id, sub_gen, head.fence_generation)
        window = self.ingestion.ingest_window(
            raw_records, WindowSlicePolicy(cutoff_week=cutoff_week, micro_batch_size=max(1, micro_batch_size))
        )
        payload_json = json.dumps(
            {
                "cutoff_week": int(cutoff_week),
                "micro_batch_size": int(micro_batch_size),
                "records": [r.to_dict() for r in window.records],
            },
            sort_keys=True,
            separators=(",", ":"),
        )
        receipt = self.repo.stage_batch_part(
            batch_key, part_index, total_parts, window.window_digest, payload_json,
            cutoff_week, micro_batch_size, head.epoch_id, head.fence_generation,
        )
        return receipt.to_dict()

    def commit_dispatch_batch(
        self,
        batch_key: str,
        raw_records: Sequence[PastureCrewPair],
        cutoff_week: int,
        micro_batch_size: int = 3,
        expected_epoch: int | None = None,
        expected_generation: int | None = None,
        total_parts: int = 1,
    ) -> dict[str, Any]:
        """Execute full causal ingest -> norm -> storm fence -> micro-batch commit.

        Raw records are merged with any parts previously staged under ``batch_key`` so
        that a batch split across a restart (``stage_dispatch_part`` then a final
        ``commit_dispatch_batch`` with the remaining records, or a final commit with no
        local records at all) reduces to exactly the same weights as one full commit.
        """
        merged_records = self._merge_staged_parts(batch_key, raw_records)
        return self._commit_records(
            batch_key, merged_records, cutoff_week, micro_batch_size,
            expected_epoch, expected_generation, total_parts,
        )

    def _merge_staged_parts(
        self, batch_key: str, raw_records: Sequence[PastureCrewPair]
    ) -> tuple[PastureCrewPair, ...]:
        staged = self.repo.list_batch_parts(batch_key)
        if not staged:
            return tuple(raw_records)
        merged: list[PastureCrewPair] = []
        for part in staged:
            payload = json.loads(part.records_json)
            merged.extend(PastureCrewPair.from_dict(row) for row in payload.get("records", ()))
        merged.extend(raw_records)
        return tuple(merged)

    def _commit_records(
        self,
        batch_key: str,
        raw_records: Sequence[PastureCrewPair],
        cutoff_week: int,
        micro_batch_size: int,
        expected_epoch: int | None,
        expected_generation: int | None,
        total_parts: int,
    ) -> dict[str, Any]:
        head = self.repo.get_live_head()
        sub_epoch = head.epoch_id if expected_epoch is None else int(expected_epoch)
        sub_gen = head.fence_generation if expected_generation is None else int(expected_generation)
        self.storm_fence.enforce_epoch_fence(sub_epoch, head.epoch_id, sub_gen, head.fence_generation)

        if (self.accumulator.state.epoch_id, self.accumulator.state.fence_generation) != (
            head.epoch_id, head.fence_generation
        ):
            self.sync_accumulator()

        window = self.ingestion.ingest_window(
            raw_records, WindowSlicePolicy(cutoff_week=cutoff_week, micro_batch_size=max(1, micro_batch_size))
        )
        norm_res = self.normalizer.normalize_window(window.records)
        baseline = self.storm_fence.fit_moisture_baseline(norm_res.vectors)
        storm = self.storm_fence.evaluate_window(
            norm_res.vectors, head.epoch_id, head.fence_generation, reference_baseline=baseline
        )
        # Camps whose isolation has not been confirmed released are kept out of the crew
        # assignment even if the current telemetry window looks clear.  This prevents the
        # new dispatch round from issuing assignments that contradict a standing alert.
        pending_holds = self.repo.active_camp_holds()
        storm = self._apply_pending_hold_fence(storm, norm_res.vectors, pending_holds)

        vec_by_key = {v.canonical_key(): v for v in norm_res.vectors}
        for idx, batch in enumerate(window.micro_batches):
            shard_vecs = tuple(vec_by_key[rec.canonical_key()] for rec in batch)
            self.accumulator.accumulate_micro_batch(
                shard_vecs, head.epoch_id, head.fence_generation, f"{batch_key}_mb{idx}", storm.attenuation_map
            )

        step = self.accumulator.commit_epoch()
        try:
            receipt = self.repo.commit_epoch_batch(
                batch_key, window.window_digest, head.epoch_id, head.fence_generation,
                step, storm.verdicts, [v.canonical_key() for v in norm_res.vectors], total_parts,
            )
        except Exception:
            # A rejected commit must not leave its gradients pending for the next batch.
            self.sync_accumulator()
            raise
        if receipt.idempotent_replay:
            self.sync_accumulator()

        return {
            "receipt": receipt.to_dict(),
            "step": step.to_dict(),
            "exclusion_stats": window.stats.to_dict(),
            "quarantined_camps": list(storm.quarantined_camps),
            "attenuated_camps": list(storm.attenuated_camps),
            "pending_isolation_camps": [key[1] for key in sorted(pending_holds)],
            "ranked_camps": [r.to_dict() for r in step.reduction_summary.ranked_camps],
        }

    @staticmethod
    def _apply_pending_hold_fence(
        storm: StormFenceBatchReport,
        vectors: Sequence[NormalizedCampVector],
        pending_holds: dict[tuple[str, str], StormHoldRecord],
    ) -> StormFenceBatchReport:
        """Escalate still-held camps to quarantine for this dispatch window."""
        if not pending_holds:
            return storm
        verdict_by_key = {v.canonical_key(): v for v in storm.verdicts}
        changed = False
        for vec in vectors:
            key = vec.canonical_key()
            if (vec.valley_id, vec.camp_id) not in pending_holds:
                continue
            prior = verdict_by_key.get(key)
            if prior is None or prior.status == "quarantined":
                continue
            verdict_by_key[key] = CampStormVerdict(
                prior.camp_id, prior.valley_id, prior.crew_id, prior.migration_week,
                "quarantined", 0.0, prior.normalized_risk, "pending_isolation_release",
            )
            changed = True
        if not changed:
            return storm
        ordered = tuple(verdict_by_key[key] for key in sorted(verdict_by_key))
        att_map = {v.canonical_key(): v.attenuation_weight for v in ordered}
        risk_map = {v.canonical_key(): v.normalized_risk for v in ordered}
        return StormFenceBatchReport(
            storm.epoch_id, storm.fence_generation, ordered, att_map,
            tuple(v.camp_id for v in ordered if v.status == "quarantined"),
            tuple(v.camp_id for v in ordered if v.status == "attenuated"),
            risk_map, storm.baseline_median_moisture, storm.baseline_mad_moisture,
        )

    def list_epochs_summary(self) -> dict[str, Any]:
        head = self.repo.get_live_head()
        holds = [h.to_dict() for h in self.repo.list_storm_holds()]
        return {
            "live_head": head.to_dict(),
            "journal_mode": self.repo.journal_mode,
            "epochs": [e.to_dict() for e in self.repo.list_epochs()],
            "epoch_revisions": [e.to_dict() for e in self.repo.list_epoch_revisions()],
            "storm_holds": holds,
            "active_isolation": [
                h.to_dict() for h in self.repo.active_camp_holds().values()
            ],
        }

    def release_camp_isolation(
        self, camp_id: str, valley_id: str | None = None, reason: str = "operator_confirmed_release"
    ) -> dict[str, Any]:
        receipt = self.repo.release_camp_hold(camp_id, valley_id, reason)
        return receipt.to_dict()

    def rollback_epoch(self, target_epoch: int, reason: str = "api_rollback") -> dict[str, Any]:
        receipt = self.repo.rollback_to_epoch(target_epoch=target_epoch, reason=reason)
        self.sync_accumulator()
        return receipt.to_dict()

    def retract_camp(
        self, batch_key: str, camp_id: str, valley_id: str = "unknown_valley", reason: str = "api_retraction"
    ) -> dict[str, Any]:
        receipt = self.repo.retract_camp_batch(batch_key, camp_id, valley_id, reason)
        self.sync_accumulator()
        return receipt.to_dict()

    def _load_or_synthesize(self, dataset_path: str | Path | None) -> tuple[int, tuple[PastureCrewPair, ...]]:
        path = Path(dataset_path) if dataset_path else default_sample_path()
        if path.is_file():
            return self.ingestion.load_records_from_json(path)
        return 30, self.verifier.synthesize_alpine_records(12, cutoff_week=30)

    def run_demo(self, dataset_path: str | Path | None = None) -> dict[str, Any]:
        cutoff_week, records = self._load_or_synthesize(dataset_path)
        commit_out = self.commit_dispatch_batch("demo-altai-ep0", records, cutoff_week, micro_batch_size=3)
        parity = self.verifier.run_topology_parity(records, cutoff_week=cutoff_week)
        return {
            "service": "alpine_shearing_crew",
            "cutoff_week": cutoff_week,
            "commit": commit_out,
            "parity_summary": {
                "passed": parity.passed,
                "max_score_diff": parity.max_score_diff,
                "max_grad_diff": parity.max_grad_diff,
                "max_weight_diff": parity.max_weight_diff,
                "rank_order_identical": parity.rank_order_identical,
                "topologies_checked": sorted(parity.topologies.keys()),
            },
            "ledger_head": self.repo.get_live_head().to_dict(),
        }

    def run_bench(self, items: int = 240, batches: int = 8) -> dict[str, Any]:
        n_items, n_batches = max(16, int(items)), max(1, int(batches))
        records = self.verifier.synthesize_alpine_records(n_items, cutoff_week=32)
        latencies_ms: list[float] = []

        was_tracing = tracemalloc.is_tracing()
        if not was_tracing:
            tracemalloc.start()
        tracemalloc.reset_peak()
        t_start = time.perf_counter()
        for idx in range(n_batches):
            t0 = time.perf_counter()
            self.commit_dispatch_batch(f"bench-ep-{idx}", records, 32, micro_batch_size=max(1, n_items // 4))
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        elapsed = max(time.perf_counter() - t_start, 1e-9)
        _, peak_bytes = tracemalloc.get_traced_memory()
        if not was_tracing:
            tracemalloc.stop()

        sorted_lat = sorted(latencies_ms)
        p95_idx = min(len(sorted_lat) - 1, max(0, int(math.ceil(0.95 * len(sorted_lat))) - 1))
        total_records = n_items * n_batches
        return {
            "items_per_batch": n_items,
            "batches": n_batches,
            "total_records": total_records,
            "elapsed_ms": round(elapsed * 1000.0, 3),
            "throughput_records_per_sec": round(total_records / elapsed, 2),
            "p95_ms": round(sorted_lat[p95_idx], 3),
            "peak_memory_kb": round(peak_bytes / 1024.0, 2),
            "final_epoch": self.repo.get_live_head().epoch_id,
        }

    def run_fault_replay(self, dataset_path: str | Path | None = None) -> dict[str, Any]:
        cutoff_week, records = self._load_or_synthesize(dataset_path)
        parity = self.verifier.run_topology_parity(records, cutoff_week=cutoff_week)
        faults = self.verifier.run_fault_replay(records, cutoff_week=cutoff_week)
        memory = self.verifier.probe_linear_memory(small_n=60, large_n=240)
        return {
            "parity": parity.to_dict(),
            "fault_replay": faults.to_dict(),
            "memory_probe": memory.to_dict(),
            "overall_passed": bool(parity.passed and faults.all_passed and memory.linear_bound_passed),
        }
