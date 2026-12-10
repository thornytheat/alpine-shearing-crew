"""Multi-topology ranking parity verification, fault replay, and tracemalloc probe."""

from __future__ import annotations

import random
import tracemalloc
from typing import Sequence

from alpine_shearing_crew.crew_match_accum.contracts import (
    AccumConfig,
    DispatchWeights,
    EpochFenceViolationError,
)
from alpine_shearing_crew.crew_match_accum.service import CrewMatchAccumulator
from alpine_shearing_crew.fleece_route_norm.service import FleeceRouteNormalizer
from alpine_shearing_crew.flock_pasture_in.contracts import PastureCrewPair, WindowSlicePolicy
from alpine_shearing_crew.flock_pasture_in.service import PastureIngestionService
from alpine_shearing_crew.pasture_ckpt_repo.service import PastureCheckpointRepo
from alpine_shearing_crew.storm_window_fence.contracts import StaleEpochFenceError
from alpine_shearing_crew.storm_window_fence.service import StormWindowFenceService
from alpine_shearing_crew.valley_shard_sum.contracts import CampScoreTerm
from alpine_shearing_crew.valley_shard_sum.service import ValleyShardReducer

from .contracts import (
    FaultReplayReport,
    MemoryScalingProbe,
    ParityVerificationReport,
    TopologyRunSnapshot,
)


class ShearingReplayVerifier:
    """Verifies batch-size/order/shard/padding equivalence, fault recovery, and memory."""

    def __init__(
        self,
        ingestion: PastureIngestionService | None = None,
        normalizer: FleeceRouteNormalizer | None = None,
        storm_fence: StormWindowFenceService | None = None,
        accum_config: AccumConfig | None = None,
    ) -> None:
        self.ingestion = ingestion or PastureIngestionService()
        self.normalizer = normalizer or FleeceRouteNormalizer()
        self.storm_fence = storm_fence or StormWindowFenceService()
        self.accum_config = accum_config or AccumConfig()

    def _execute_topology(
        self,
        topology_name: str,
        raw_records: Sequence[PastureCrewPair],
        cutoff_week: int,
        micro_batch_size: int,
        shard_by_valley: bool = False,
        initial_state: DispatchWeights | None = None,
    ) -> tuple[TopologyRunSnapshot, tuple[str, ...]]:
        window = self.ingestion.ingest_window(
            raw_records, WindowSlicePolicy(cutoff_week=cutoff_week, micro_batch_size=micro_batch_size)
        )
        state = initial_state or DispatchWeights()
        accum = CrewMatchAccumulator(initial_state=state, config=self.accum_config)

        if shard_by_valley:
            valley_profiles = [
                self.normalizer.fit_profile(recs, valley_id=vid)
                for vid, recs in window.valley_buckets.items()
            ]
            merged = self.normalizer.merge_profiles(valley_profiles)
            all_vecs = tuple(self.normalizer.transform_record(r, merged) for r in window.records)
            baseline = self.storm_fence.fit_moisture_baseline(all_vecs)
            storm = self.storm_fence.evaluate_window(
                all_vecs, state.epoch_id, state.fence_generation, reference_baseline=baseline
            )
            for vid, recs in window.valley_buckets.items():
                shard_vecs = tuple(self.normalizer.transform_record(r, merged) for r in recs)
                accum.accumulate_micro_batch(
                    shard_vecs, state.epoch_id, state.fence_generation, f"valley_{vid}", storm.attenuation_map
                )
        else:
            norm_res = self.normalizer.normalize_window(window.records)
            baseline = self.storm_fence.fit_moisture_baseline(norm_res.vectors)
            storm = self.storm_fence.evaluate_window(
                norm_res.vectors, state.epoch_id, state.fence_generation, reference_baseline=baseline
            )
            vec_by_key = {v.canonical_key(): v for v in norm_res.vectors}
            for idx, batch in enumerate(window.micro_batches):
                batch_vecs = tuple(vec_by_key[rec.canonical_key()] for rec in batch)
                accum.accumulate_micro_batch(
                    batch_vecs, state.epoch_id, state.fence_generation, f"{topology_name}_{idx}", storm.attenuation_map
                )

        step = accum.commit_epoch()
        ranked_ids = tuple(f"{r.camp_id}:{r.crew_id}" for r in step.reduction_summary.ranked_camps)
        snap = TopologyRunSnapshot(
            topology_name, step.reduction_summary.total_active, step.reduction_summary.mean_score,
            step.reduction_summary.mean_gradients, step.updated_weights, ranked_ids,
            step.reduction_summary.reduction_digest,
        )
        return snap, storm.quarantined_camps

    def run_topology_parity(
        self,
        records: Sequence[PastureCrewPair],
        cutoff_week: int,
        tolerance: float = 1e-12,
        seed: int = 2026,
    ) -> ParityVerificationReport:
        """Verify numerical and ranking parity across 6 execution topologies."""
        shuffled = list(records)
        random.Random(seed).shuffle(shuffled)
        padded = list(self.ingestion.inject_padding_records(records, 4, cutoff_week))
        padded.append(
            PastureCrewPair(
                "FUTURE-LEAK-01", "future_valley", "CREW-FUT", cutoff_week + 5,
                900, 12.0, 2200.0, 2.5, 0.5, 0.95, True, False,
            )
        )

        full_snap, quarantined = self._execute_topology("full_batch", records, cutoff_week, max(1, len(records)))
        runs: dict[str, TopologyRunSnapshot] = {
            "full_batch": full_snap,
            "single_item": self._execute_topology("single_item", records, cutoff_week, 1)[0],
            "micro_batch_2": self._execute_topology("micro_batch_2", records, cutoff_week, 2)[0],
            "shuffled_order": self._execute_topology("shuffled_order", shuffled, cutoff_week, 3)[0],
            "multi_valley_sharded": self._execute_topology(
                "multi_valley_sharded", records, cutoff_week, 2, shard_by_valley=True
            )[0],
            "padded_with_future": self._execute_topology("padded_with_future", padded, cutoff_week, 2)[0],
        }

        max_s = max(abs(s.mean_score - full_snap.mean_score) for s in runs.values())
        max_g = max(
            abs(a - b) for s in runs.values() for a, b in zip(s.mean_gradients, full_snap.mean_gradients)
        )
        max_w = max(
            abs(a - b) for s in runs.values() for a, b in zip(s.updated_weights, full_snap.updated_weights)
        )
        rank_same = all(s.ranked_order == full_snap.ranked_order for s in runs.values())
        passed = max_s <= tolerance and max_g <= tolerance and max_w <= tolerance and rank_same
        return ParityVerificationReport(passed, tolerance, max_s, max_g, max_w, rank_same, quarantined, runs)

    def run_fault_replay(
        self,
        records: Sequence[PastureCrewPair],
        cutoff_week: int,
        db_path: str = ":memory:",
    ) -> FaultReplayReport:
        """Replay stale-epoch, idempotency, exact retraction, and rollback isolation."""
        repo = PastureCheckpointRepo(db_path=db_path)
        try:
            window = self.ingestion.ingest_window(records, WindowSlicePolicy(cutoff_week, 3))
            norm = self.normalizer.normalize_window(window.records)

            head0 = repo.get_live_head()
            storm0 = self.storm_fence.evaluate_window(norm.vectors, head0.epoch_id, head0.fence_generation)
            accum = CrewMatchAccumulator(initial_state=head0, config=self.accum_config)
            accum.accumulate_micro_batch(
                norm.vectors, head0.epoch_id, head0.fence_generation, "ep0", storm0.attenuation_map
            )
            step0 = accum.commit_epoch()
            rec0 = repo.commit_epoch_batch(
                "replay-ep0", window.window_digest, head0.epoch_id, head0.fence_generation,
                step0, storm0.verdicts, [v.canonical_key() for v in norm.vectors],
            )
            rep0 = repo.commit_epoch_batch(
                "replay-ep0", window.window_digest, head0.epoch_id, head0.fence_generation, step0, storm0.verdicts
            )
            idemp_ok = rep0.idempotent_replay and rep0.committed_epoch == rec0.committed_epoch and rep0.weights == rec0.weights

            head1 = repo.get_live_head()
            stale_rej = False
            try:
                self.storm_fence.enforce_epoch_fence(0, head1.epoch_id, head1.fence_generation, head1.fence_generation)
            except StaleEpochFenceError:
                stale_rej = True

            reducer = ValleyShardReducer()
            base_t = CampScoreTerm("C-BASE", "v1", "K1", cutoff_week, 0.42, (0.00125, -0.0025, 0.0005, -0.00075), 1.0)
            huge_t = CampScoreTerm("C-HUGE", "v1", "K9", cutoff_week, 1e13, (1e13, -1e13, 5e12, -5e12), 1.0)
            after_ret = reducer.apply_retraction(reducer.reduce_shard("mix", (huge_t, base_t)), (huge_t,))
            base_only = reducer.reduce_shard("base", (base_t,))
            residual = max(
                abs(after_ret.score_pair.value() - base_only.score_pair.value()),
                max(abs(a.value() - b.value()) for a, b in zip(after_ret.grad_pairs, base_only.grad_pairs)),
            )
            retract_ok = residual <= 1e-12

            stale_worker = CrewMatchAccumulator(initial_state=head1, config=self.accum_config)
            storm1 = self.storm_fence.evaluate_window(norm.vectors, head1.epoch_id, head1.fence_generation)
            accum.accumulate_micro_batch(
                norm.vectors, head1.epoch_id, head1.fence_generation, "ep1", storm1.attenuation_map
            )
            repo.commit_epoch_batch(
                "replay-ep1", f"{window.window_digest}:1", head1.epoch_id, head1.fence_generation,
                accum.commit_epoch(), storm1.verdicts,
            )

            rb = repo.rollback_to_epoch(target_epoch=1, reason="late_camp_retraction_replay")
            live_rb = repo.get_live_head()
            rb_isolated = False
            try:
                stale_worker.accumulate_micro_batch(norm.vectors, live_rb.epoch_id, live_rb.fence_generation, "stale")
            except EpochFenceViolationError:
                rb_isolated = True

            stale_worker.sync_to_checkpoint(rb.restored_weights, rb.target_epoch, rb.new_fence_generation)
            stale_worker.accumulate_micro_batch(
                norm.vectors, live_rb.epoch_id, live_rb.fence_generation, "recovered", storm1.attenuation_map
            )
            rec_rec = repo.commit_epoch_batch(
                "replay-ep1-recovered", f"{window.window_digest}:rec",
                live_rb.epoch_id, live_rb.fence_generation, stale_worker.commit_epoch(),
            )
            post_ok = rec_rec.committed_epoch == 2 and rec_rec.fence_generation == rb.new_fence_generation
            all_ok = stale_rej and idemp_ok and retract_ok and rb_isolated and post_ok
            return FaultReplayReport(stale_rej, idemp_ok, retract_ok, residual, rb_isolated, post_ok, all_ok)
        finally:
            repo.close()

    @staticmethod
    def synthesize_alpine_records(count: int, cutoff_week: int = 30) -> tuple[PastureCrewPair, ...]:
        """Generate deterministic alpine pasture-crew records for benchmarking and probes."""
        valleys = ("altai_north", "kanas_ridge", "burqin_pass", "tianshan_east")
        crews = ("CREW-A1", "CREW-A2", "CREW-B1", "CREW-C1", "CREW-D1")
        out: list[PastureCrewPair] = []
        for idx in range(count):
            moisture = 11.5 + ((idx * 13) % 18) * 0.65
            transit = 2.0 + ((idx * 17) % 45) * 0.12
            priority = min(0.98, max(0.12, 0.85 - 0.01 * (moisture - 14.0) - 0.03 * transit))
            out.append(
                PastureCrewPair(
                    f"SYN-{idx:05d}", valleys[idx % 4], crews[(idx * 3) % 5], cutoff_week - (idx % 4),
                    350 + (idx * 37) % 600, moisture, 2300.0 + ((idx * 29) % 750), transit,
                    0.6 + ((idx * 11) % 30) * 0.1, priority, True, False,
                )
            )
        return tuple(out)

    def probe_linear_memory(self, small_n: int = 60, large_n: int = 240) -> MemoryScalingProbe:
        """Measure peak heap allocation across two input scales to assert O(N) scaling."""
        def _measure(n_items: int) -> float:
            recs = self.synthesize_alpine_records(n_items, cutoff_week=30)
            was_tracing = tracemalloc.is_tracing()
            if not was_tracing:
                tracemalloc.start()
            tracemalloc.reset_peak()
            self._execute_topology(f"mem_{n_items}", recs, cutoff_week=30, micro_batch_size=16)
            _, peak_bytes = tracemalloc.get_traced_memory()
            if not was_tracing:
                tracemalloc.stop()
            return float(peak_bytes)

        s_peak, l_peak = _measure(small_n), _measure(large_n)
        ratio = l_peak / max(1.0, s_peak)
        scale = large_n / max(1, small_n)
        return MemoryScalingProbe(
            small_n, large_n, s_peak / 1024.0, l_peak / 1024.0,
            s_peak / max(1, small_n), l_peak / max(1, large_n), ratio, ratio <= scale * 2.2,
        )
