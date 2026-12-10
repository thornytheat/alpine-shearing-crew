"""Compensated (hi, lo) pair arithmetic and canonical valley-camp shard reduction."""

from __future__ import annotations

import hashlib
import math
from typing import Iterable, Sequence

from .contracts import (
    CampScoreTerm,
    CompensatedPair,
    RankedCampResult,
    ValleyReductionSummary,
    ValleyShardPartial,
)


class ValleyShardReducer:
    """Order-invariant, partition-invariant, and retraction-safe score/gradient reducer."""

    @staticmethod
    def two_sum(lhs: float, rhs: float) -> CompensatedPair:
        """Exact error-free transformation returning sum and rounding residual."""
        hi = lhs + rhs
        rhs_virtual = hi - lhs
        lhs_virtual = hi - rhs_virtual
        lo = (lhs - lhs_virtual) + (rhs - rhs_virtual)
        return CompensatedPair(hi=hi, lo=lo)

    @classmethod
    def pair_add_scalar(cls, pair: CompensatedPair, scalar: float) -> CompensatedPair:
        if scalar == 0.0:
            return pair
        step = cls.two_sum(pair.hi, scalar)
        return cls.two_sum(step.hi, pair.lo + step.lo)

    @classmethod
    def pair_merge(cls, first: CompensatedPair, second: CompensatedPair) -> CompensatedPair:
        """Associative double-component addition of two compensated pairs."""
        sum_hi = cls.two_sum(first.hi, second.hi)
        sum_lo = cls.two_sum(first.lo, second.lo)
        stage = cls.two_sum(sum_hi.hi, sum_hi.lo + sum_lo.hi)
        return cls.two_sum(stage.hi, sum_lo.lo + stage.lo)

    @staticmethod
    def pair_negate(pair: CompensatedPair) -> CompensatedPair:
        return CompensatedPair(hi=-pair.hi, lo=-pair.lo)

    @classmethod
    def zero_partial(cls, shard_id: str = "empty") -> ValleyShardPartial:
        z = CompensatedPair(0.0, 0.0)
        return ValleyShardPartial(shard_id, 0, z, z, (z, z, z, z), ())

    @staticmethod
    def canonicalize_terms(terms: Iterable[CampScoreTerm]) -> tuple[CampScoreTerm, ...]:
        valid = [
            t for t in terms
            if t.is_active and t.effective_weight > 0.0 and math.isfinite(t.effective_weight)
            and math.isfinite(t.score_contrib) and all(math.isfinite(g) for g in t.grad_contribs)
        ]
        return tuple(
            sorted(valid, key=lambda t: (t.valley_id, t.camp_id, t.crew_id, t.migration_week, t.retract_sign))
        )

    def reduce_shard(self, shard_id: str, terms: Iterable[CampScoreTerm]) -> ValleyShardPartial:
        """Reduce one micro-batch or valley shard into a compensated partial state."""
        ordered = self.canonicalize_terms(terms)
        if not ordered:
            return self.zero_partial(shard_id=shard_id)

        score_p, weight_p = CompensatedPair(), CompensatedPair()
        grad_ps = [CompensatedPair() for _ in range(4)]
        active_count = 0
        keys: list[tuple[str, str, str, int]] = []
        for term in ordered:
            sign = -1.0 if term.retract_sign < 0 else 1.0
            active_count += -1 if term.retract_sign < 0 else 1
            score_p = self.pair_add_scalar(score_p, sign * term.score_contrib * term.effective_weight)
            weight_p = self.pair_add_scalar(weight_p, sign * term.effective_weight)
            for idx in range(4):
                grad_ps[idx] = self.pair_add_scalar(grad_ps[idx], sign * term.grad_contribs[idx])
            keys.append(term.canonical_key())
        return ValleyShardPartial(
            shard_id, active_count, score_p, weight_p,
            (grad_ps[0], grad_ps[1], grad_ps[2], grad_ps[3]), tuple(keys),
        )

    def merge_partials(
        self, partials: Sequence[ValleyShardPartial], merged_id: str = "merged"
    ) -> ValleyShardPartial:
        """Merge arbitrary shard partials in canonical order via pair addition."""
        non_empty = [p for p in partials if p.active_count != 0 or p.entry_keys]
        if not non_empty:
            return self.zero_partial(shard_id=merged_id)

        ordered = sorted(
            non_empty, key=lambda p: (p.entry_keys[0] if p.entry_keys else ("", "", "", 0), p.shard_id)
        )
        total_count = 0
        score_p, weight_p = CompensatedPair(), CompensatedPair()
        grad_ps = [CompensatedPair() for _ in range(4)]
        all_keys: list[tuple[str, str, str, int]] = []
        for part in ordered:
            total_count += part.active_count
            score_p = self.pair_merge(score_p, part.score_pair)
            weight_p = self.pair_merge(weight_p, part.weight_pair)
            for idx in range(4):
                grad_ps[idx] = self.pair_merge(grad_ps[idx], part.grad_pairs[idx])
            all_keys.extend(part.entry_keys)
        return ValleyShardPartial(
            merged_id, total_count, score_p, weight_p,
            (grad_ps[0], grad_ps[1], grad_ps[2], grad_ps[3]), tuple(sorted(all_keys)),
        )

    def apply_retraction(
        self, base_partial: ValleyShardPartial, retracted_terms: Iterable[CampScoreTerm]
    ) -> ValleyShardPartial:
        """Cancel retracted camp contributions exactly from an existing partial state."""
        ret_part = self.reduce_shard("retract_delta", retracted_terms)
        retracted_set = set(ret_part.entry_keys)
        remaining_keys = tuple(k for k in base_partial.entry_keys if k not in retracted_set)
        score_p = self.pair_merge(base_partial.score_pair, self.pair_negate(ret_part.score_pair))
        weight_p = self.pair_merge(base_partial.weight_pair, self.pair_negate(ret_part.weight_pair))
        grad_ps = tuple(
            self.pair_merge(base_partial.grad_pairs[i], self.pair_negate(ret_part.grad_pairs[i]))
            for i in range(4)
        )
        return ValleyShardPartial(
            f"{base_partial.shard_id}_retracted",
            max(0, base_partial.active_count - ret_part.active_count),
            score_p, weight_p, (grad_ps[0], grad_ps[1], grad_ps[2], grad_ps[3]), remaining_keys,
        )

    def rank_camps(self, terms: Iterable[CampScoreTerm]) -> tuple[RankedCampResult, ...]:
        """Produce deterministic dispatch rankings with canonical tie-breaking."""
        active_pos = [t for t in self.canonicalize_terms(terms) if t.retract_sign > 0]
        ranked_raw = sorted(
            active_pos,
            key=lambda t: (-round(t.score_contrib, 12), t.valley_id, t.camp_id, t.crew_id, t.migration_week),
        )
        return tuple(
            RankedCampResult(i + 1, t.camp_id, t.valley_id, t.crew_id, t.migration_week, t.score_contrib, t.effective_weight)
            for i, t in enumerate(ranked_raw)
        )

    def finalize_reduction(
        self, partials: Sequence[ValleyShardPartial], terms_for_ranking: Iterable[CampScoreTerm]
    ) -> ValleyReductionSummary:
        """Finalize merged score and gradient reduction alongside deterministic ranking."""
        merged = self.merge_partials(partials)
        total_score, total_weight = merged.score_pair.value(), merged.weight_pair.value()
        total_grads = tuple(p.value() for p in merged.grad_pairs)
        if merged.active_count <= 0 or total_weight <= 1e-15:
            mean_score, mean_grads = 0.0, (0.0, 0.0, 0.0, 0.0)
        else:
            mean_score = total_score / total_weight
            mean_grads = tuple(g / total_weight for g in total_grads)

        ranked = self.rank_camps(terms_for_ranking)
        digest_body = (
            f"n={merged.active_count}|ms={mean_score:.12f}|"
            + "|".join(f"{g:.12f}" for g in mean_grads)
            + "|"
            + ",".join(f"{r.camp_id}:{r.crew_id}" for r in ranked)
            + "\n"
            if ranked
            else f"n={merged.active_count}|empty\n"
        )
        digest = hashlib.sha256(digest_body.encode("utf-8")).hexdigest()
        return ValleyReductionSummary(
            merged.active_count, total_score, mean_score, total_weight,
            (total_grads[0], total_grads[1], total_grads[2], total_grads[3]),
            (mean_grads[0], mean_grads[1], mean_grads[2], mean_grads[3]),
            ranked, digest,
        )
