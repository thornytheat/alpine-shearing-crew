"""Micro-batch ranking gradient accumulation with L2 cap, decay, and epoch fencing."""

from __future__ import annotations

import math
from typing import Iterable, Mapping, Sequence

from alpine_shearing_crew.fleece_route_norm.contracts import NormalizedCampVector
from alpine_shearing_crew.valley_shard_sum.contracts import CampScoreTerm, ValleyShardPartial
from alpine_shearing_crew.valley_shard_sum.service import ValleyShardReducer

from .contracts import (
    AccumCommitStep,
    AccumConfig,
    DispatchWeights,
    EpochFenceViolationError,
    MicroBatchGradientReport,
)


class CrewMatchAccumulator:
    """Accumulates crew-dispatch ranking gradients invariantly across micro-batches."""

    def __init__(
        self,
        initial_state: DispatchWeights | None = None,
        config: AccumConfig | None = None,
        reducer: ValleyShardReducer | None = None,
    ) -> None:
        self.state = initial_state or DispatchWeights()
        self.config = config or AccumConfig()
        self.reducer = reducer or ValleyShardReducer()
        self._pending_partials: list[ValleyShardPartial] = []
        self._pending_terms: list[CampScoreTerm] = []

    def effective_learning_rate(self, epoch_id: int | None = None) -> float:
        """Season-wave exponential decay indexed strictly by committed epoch_id."""
        step = self.state.epoch_id if epoch_id is None else max(0, int(epoch_id))
        return max(self.config.min_lr, self.config.base_lr * (self.config.season_decay ** step))

    @staticmethod
    def predict_dispatch_score(
        z_features: tuple[float, float, float, float],
        weights: tuple[float, float, float, float],
    ) -> float:
        """Overflow-safe logistic dispatch affinity score in (0, 1)."""
        logit = math.fsum(w * x for w, x in zip(weights, z_features))
        if logit >= 0.0:
            exp_neg = math.exp(-min(logit, 700.0))
            return 1.0 / (1.0 + exp_neg)
        exp_pos = math.exp(max(logit, -700.0))
        return exp_pos / (1.0 + exp_pos)

    def build_score_term(
        self, vector: NormalizedCampVector, attenuation_factor: float = 1.0, retract_sign: int = 1
    ) -> CampScoreTerm:
        """Compute weighted dispatch score and 4-D gradient contribution for one camp."""
        eff_weight = vector.active_weight * vector.confidence_weight * max(0.0, attenuation_factor)
        if eff_weight <= 0.0 or not math.isfinite(eff_weight):
            return CampScoreTerm(
                vector.camp_id, vector.valley_id, vector.crew_id, vector.migration_week,
                0.0, (0.0, 0.0, 0.0, 0.0), 0.0, False, retract_sign,
            )
        pred = self.predict_dispatch_score(vector.z_features, self.state.weights)
        err = pred - vector.priority_label
        grads = (
            err * vector.z_features[0] * eff_weight,
            err * vector.z_features[1] * eff_weight,
            err * vector.z_features[2] * eff_weight,
            err * vector.z_features[3] * eff_weight,
        )
        return CampScoreTerm(
            vector.camp_id, vector.valley_id, vector.crew_id, vector.migration_week,
            pred, grads, eff_weight, True, retract_sign,
        )

    def assert_fence(self, epoch_id: int, fence_generation: int) -> None:
        """Reject micro-batches tagged with a stale epoch or generation fence."""
        if epoch_id != self.state.epoch_id:
            raise EpochFenceViolationError(
                f"Stale dispatch epoch {epoch_id}; expected {self.state.epoch_id}"
            )
        if fence_generation != self.state.fence_generation:
            raise EpochFenceViolationError(
                f"Stale fence generation {fence_generation}; expected {self.state.fence_generation}"
            )

    def accumulate_micro_batch(
        self,
        vectors: Iterable[NormalizedCampVector],
        epoch_id: int,
        fence_generation: int,
        shard_id: str = "micro_0",
        attenuation_map: Mapping[tuple[str, str, str, int], float] | None = None,
    ) -> MicroBatchGradientReport:
        """Accumulate raw gradients for one micro-batch without premature clipping."""
        self.assert_fence(epoch_id=epoch_id, fence_generation=fence_generation)
        terms: list[CampScoreTerm] = []
        for vec in vectors:
            factor = attenuation_map.get(vec.canonical_key(), 1.0) if attenuation_map is not None else 1.0
            term = self.build_score_term(vec, attenuation_factor=factor, retract_sign=1)
            terms.append(term)
            if term.is_active:
                self._pending_terms.append(term)
        partial = self.reducer.reduce_shard(shard_id=shard_id, terms=terms)
        self._pending_partials.append(partial)
        return MicroBatchGradientReport(shard_id, epoch_id, fence_generation, partial.active_count, partial)

    def retract_pending_camps(
        self,
        vectors: Sequence[NormalizedCampVector],
        epoch_id: int,
        fence_generation: int,
        attenuation_map: Mapping[tuple[str, str, str, int], float] | None = None,
    ) -> ValleyShardPartial:
        """Cancel specific camp contributions from pending buffers before epoch commit."""
        self.assert_fence(epoch_id=epoch_id, fence_generation=fence_generation)
        retracted_terms: list[CampScoreTerm] = []
        retract_keys: set[tuple[str, str, str, int]] = set()
        for vec in vectors:
            factor = attenuation_map.get(vec.canonical_key(), 1.0) if attenuation_map is not None else 1.0
            term = self.build_score_term(vec, attenuation_factor=factor, retract_sign=1)
            if term.is_active:
                retracted_terms.append(term)
                retract_keys.add(term.canonical_key())
        merged = self.reducer.merge_partials(self._pending_partials, merged_id="pre_retract")
        updated = self.reducer.apply_retraction(merged, retracted_terms)
        self._pending_partials = [updated]
        self._pending_terms = [t for t in self._pending_terms if t.canonical_key() not in retract_keys]
        return updated

    @staticmethod
    def clip_gradient_l2(
        gradients: tuple[float, float, float, float], max_norm: float
    ) -> tuple[tuple[float, float, float, float], float, float, bool]:
        """Apply global L2 norm cap once over fully accumulated gradients."""
        raw_norm = math.sqrt(math.fsum(g * g for g in gradients))
        if max_norm <= 0.0 or raw_norm <= max_norm or raw_norm == 0.0:
            return gradients, raw_norm, raw_norm, False
        scale = max_norm / raw_norm
        clipped = (gradients[0] * scale, gradients[1] * scale, gradients[2] * scale, gradients[3] * scale)
        return clipped, raw_norm, math.sqrt(math.fsum(g * g for g in clipped)), True

    def commit_epoch(self) -> AccumCommitStep:
        """Merge all pending micro-batches, clip globally, decay LR, and advance epoch."""
        summary = self.reducer.finalize_reduction(self._pending_partials, self._pending_terms)
        lr = self.effective_learning_rate(self.state.epoch_id)
        if summary.total_active <= 0 or summary.total_weight <= 1e-15:
            reg_grads = (0.0, 0.0, 0.0, 0.0)
        else:
            reg_grads = tuple(
                summary.mean_gradients[i] + self.config.l2_reg * self.state.weights[i] for i in range(4)
            )
        clipped, raw_norm, clipped_norm, was_clipped = self.clip_gradient_l2(
            (reg_grads[0], reg_grads[1], reg_grads[2], reg_grads[3]), self.config.max_grad_norm
        )
        new_weights = (
            self.state.weights[0] - lr * clipped[0],
            self.state.weights[1] - lr * clipped[1],
            self.state.weights[2] - lr * clipped[2],
            self.state.weights[3] - lr * clipped[3],
        )
        old_epoch, next_epoch, gen = self.state.epoch_id, self.state.epoch_id + 1, self.state.fence_generation
        self.state = DispatchWeights(new_weights, next_epoch, gen)
        self._pending_partials.clear()
        self._pending_terms.clear()
        return AccumCommitStep(
            old_epoch, next_epoch, gen, lr, raw_norm, clipped_norm, was_clipped, clipped, new_weights, summary
        )

    def sync_to_checkpoint(
        self, weights: tuple[float, float, float, float], epoch_id: int, fence_generation: int
    ) -> DispatchWeights:
        """Discard stale pending micro-batches and realign with a rolled-back checkpoint."""
        self._pending_partials.clear()
        self._pending_terms.clear()
        self.state = DispatchWeights(
            (float(weights[0]), float(weights[1]), float(weights[2]), float(weights[3])),
            int(epoch_id),
            int(fence_generation),
        )
        return self.state

    @property
    def pending_batch_count(self) -> int:
        return len(self._pending_partials)
