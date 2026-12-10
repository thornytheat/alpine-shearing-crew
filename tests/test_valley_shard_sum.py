"""Unit tests for valley_shard_sum compensated (hi, lo) reduction and retraction."""

from __future__ import annotations

import random
import unittest

from alpine_shearing_crew.valley_shard_sum import (
    CampScoreTerm,
    CompensatedPair,
    ValleyShardReducer,
)


def _term(
    camp_id: str,
    valley_id: str = "kanas",
    crew_id: str = "CREW-1",
    score: float = 0.75,
    grads: tuple[float, float, float, float] = (0.1, -0.2, 0.05, -0.04),
    weight: float = 1.0,
    is_active: bool = True,
) -> CampScoreTerm:
    return CampScoreTerm(
        camp_id=camp_id,
        valley_id=valley_id,
        crew_id=crew_id,
        migration_week=28,
        score_contrib=score,
        grad_contribs=grads,
        effective_weight=weight,
        is_active=is_active,
    )


class TestValleyShardSum(unittest.TestCase):
    def setUp(self) -> None:
        self.reducer = ValleyShardReducer()

    def test_compensated_pair_preserves_tiny_residual_across_huge_cancellation(self) -> None:
        p = CompensatedPair(0.0, 0.0)
        p = self.reducer.pair_add_scalar(p, 1e16)
        p = self.reducer.pair_add_scalar(p, 1.25)
        p = self.reducer.pair_add_scalar(p, -1e16)
        self.assertAlmostEqual(p.value(), 1.25, places=12)

    def test_order_and_shard_partition_invariance(self) -> None:
        terms = tuple(
            _term(
                camp_id=f"C-{i:02d}",
                valley_id=f"v{i % 3}",
                crew_id=f"K{i % 2}",
                score=0.3 + 0.07 * i + 1e-6 * ((i * 7) % 13),
                grads=(0.01 * (i + 1), -0.02 * (i + 1), 0.005 * i, -0.003 * (i + 2)),
                weight=0.5 + 0.1 * (i % 4),
            )
            for i in range(12)
        )
        full = self.reducer.finalize_reduction(
            (self.reducer.reduce_shard("full", terms),),
            terms,
        )

        # Split into single-item shards in shuffled order
        shuffled = list(terms)
        random.Random(99).shuffle(shuffled)
        single_partials = tuple(
            self.reducer.reduce_shard(f"s{i}", (t,)) for i, t in enumerate(shuffled)
        )
        single_res = self.reducer.finalize_reduction(single_partials, shuffled)

        # Split by valley shards
        by_v: dict[str, list[CampScoreTerm]] = {}
        for t in terms:
            by_v.setdefault(t.valley_id, []).append(t)
        valley_partials = tuple(
            self.reducer.reduce_shard(vid, grp) for vid, grp in sorted(by_v.items())
        )
        valley_res = self.reducer.finalize_reduction(valley_partials, terms)

        for other in (single_res, valley_res):
            self.assertAlmostEqual(other.mean_score, full.mean_score, places=13)
            for g1, g2 in zip(other.mean_gradients, full.mean_gradients):
                self.assertAlmostEqual(g1, g2, places=13)
            self.assertEqual(
                [r.camp_id for r in other.ranked_camps],
                [r.camp_id for r in full.ranked_camps],
            )
            self.assertEqual(other.reduction_digest, full.reduction_digest)

    def test_masked_and_zero_weight_terms_have_zero_contribution(self) -> None:
        base = (
            _term("C1", score=0.8, grads=(0.2, -0.1, 0.05, -0.05), weight=1.0),
            _term("C2", score=0.4, grads=(-0.1, 0.3, -0.02, 0.01), weight=0.6),
        )
        padded = base + (
            _term("PAD1", score=9999.0, grads=(1e6, 1e6, 1e6, 1e6), weight=1.0, is_active=False),
            _term("ZERO_W", score=500.0, grads=(1e4, 1e4, 1e4, 1e4), weight=0.0, is_active=True),
        )
        r_base = self.reducer.finalize_reduction((self.reducer.reduce_shard("b", base),), base)
        r_pad = self.reducer.finalize_reduction((self.reducer.reduce_shard("p", padded),), padded)
        self.assertEqual(r_base.total_active, r_pad.total_active)
        self.assertAlmostEqual(r_base.mean_score, r_pad.mean_score, places=15)
        self.assertEqual(r_base.mean_gradients, r_pad.mean_gradients)
        self.assertEqual(r_base.reduction_digest, r_pad.reduction_digest)

    def test_exact_retraction_cancels_high_magnitude_camp(self) -> None:
        normal_a = _term("C-A", score=0.55, grads=(0.015, -0.025, 0.004, -0.008), weight=0.9)
        normal_b = _term("C-B", score=0.82, grads=(-0.011, 0.019, -0.002, 0.006), weight=0.7)
        huge_bad = _term(
            "C-BAD",
            score=1e13,
            grads=(1e13, -1e13, 2e12, -2e12),
            weight=1.0,
        )
        mixed = self.reducer.reduce_shard("mix", (huge_bad, normal_a, normal_b))
        retracted = self.reducer.apply_retraction(mixed, (huge_bad,))
        expected = self.reducer.reduce_shard("exp", (normal_a, normal_b))

        self.assertEqual(retracted.active_count, expected.active_count)
        self.assertAlmostEqual(retracted.score_pair.value(), expected.score_pair.value(), places=12)
        self.assertAlmostEqual(
            retracted.weight_pair.value(), expected.weight_pair.value(), places=12
        )
        for ga, gb in zip(retracted.grad_pairs, expected.grad_pairs):
            self.assertAlmostEqual(ga.value(), gb.value(), places=12)

    def test_deterministic_tie_breaking_in_ranking(self) -> None:
        t1 = _term("CAMP-B", valley_id="v_alpha", score=0.75)
        t2 = _term("CAMP-A", valley_id="v_beta", score=0.75)
        t3 = _term("CAMP-A", valley_id="v_alpha", score=0.75)
        r1 = self.reducer.rank_camps((t1, t2, t3))
        r2 = self.reducer.rank_camps((t2, t3, t1))
        self.assertEqual([(r.valley_id, r.camp_id) for r in r1], [
            ("v_alpha", "CAMP-A"),
            ("v_alpha", "CAMP-B"),
            ("v_beta", "CAMP-A"),
        ])
        self.assertEqual(r1, r2)

    def test_empty_reduction_returns_clean_zeros(self) -> None:
        summary = self.reducer.finalize_reduction((), ())
        self.assertEqual(summary.total_active, 0)
        self.assertEqual(summary.mean_score, 0.0)
        self.assertEqual(summary.mean_gradients, (0.0, 0.0, 0.0, 0.0))
        self.assertEqual(summary.ranked_camps, ())


if __name__ == "__main__":
    unittest.main()
