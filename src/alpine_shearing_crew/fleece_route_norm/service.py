"""Offset-shifted centered standardization and safe squall confidence weighting."""

from __future__ import annotations

from fractions import Fraction
import math
from typing import Iterable, Sequence

from alpine_shearing_crew.flock_pasture_in.contracts import PastureCrewPair

from .contracts import (
    FEATURE_NAMES,
    FeatureAnchorStats,
    NormalizationBatchResult,
    NormalizedCampVector,
    ValleyNormProfile,
)


class FleeceRouteNormalizer:
    """Computes cancellation-safe shifted moments and extreme-risk confidence weights."""

    def __init__(
        self,
        variance_eps: float = 1e-12,
        squall_pivot: float = 4.0,
        squall_steepness: float = 0.6,
        confidence_floor: float = 0.05,
        z_clip: float = 8.0,
    ) -> None:
        self.variance_eps = variance_eps
        self.squall_pivot = squall_pivot
        self.squall_steepness = squall_steepness
        self.confidence_floor = confidence_floor
        self.z_clip = z_clip

    @staticmethod
    def extract_feature_value(record: PastureCrewPair, feature_name: str) -> float:
        mapping = {
            "flock_headcount": float(record.flock_headcount),
            "fleece_moisture_pct": float(record.fleece_moisture_pct),
            "pass_elevation_m": float(record.pass_elevation_m),
            "transit_hours": float(record.transit_hours),
        }
        if feature_name not in mapping:
            raise KeyError(f"Unknown feature column: {feature_name}")
        return mapping[feature_name]

    def compute_feature_stats(self, feature_name: str, values: Sequence[float]) -> FeatureAnchorStats:
        """Compute order-invariant, offset-shifted exact centered moments."""
        finite_vals = sorted(float(v) for v in values if math.isfinite(v))
        count = len(finite_vals)
        if count == 0:
            return FeatureAnchorStats(feature_name, 0.0, 0.0, 0.0, 0.0, 0, True, 0.0, 0.0, 0.0)

        anchor_val = finite_vals[0]
        anchor_frac = Fraction(anchor_val)
        shifted_deltas = [Fraction(v) - anchor_frac for v in finite_vals]
        shifted_mean = sum(shifted_deltas, Fraction(0)) / count
        exact_mean = anchor_frac + shifted_mean
        exact_m2 = sum((d - shifted_mean) ** 2 for d in shifted_deltas)
        var_f = max(0.0, float(exact_m2 / count))
        zero_var = var_f <= self.variance_eps
        return FeatureAnchorStats(
            feature_name=feature_name,
            anchor_shift=anchor_val,
            mean=float(exact_mean),
            variance=0.0 if zero_var else var_f,
            std_dev=0.0 if zero_var else math.sqrt(var_f),
            count=count,
            zero_variance=zero_var,
            min_val=finite_vals[0],
            max_val=finite_vals[-1],
            m2_sum=max(0.0, float(exact_m2)),
        )

    def stable_squall_confidence(self, squall_risk_raw: float) -> float:
        """Overflow/underflow-safe pointwise logistic confidence in [floor, 1.0]."""
        if not math.isfinite(squall_risk_raw):
            return self.confidence_floor
        z_val = self.squall_steepness * (squall_risk_raw - self.squall_pivot)
        if z_val >= 0.0:
            exp_neg = math.exp(-min(z_val, 700.0))
            logistic = exp_neg / (1.0 + exp_neg)
        else:
            exp_pos = math.exp(max(z_val, -700.0))
            logistic = 1.0 / (1.0 + exp_pos)
        return self.confidence_floor + (1.0 - self.confidence_floor) * logistic

    @staticmethod
    def compute_log_risk_normalizer(squall_risks: Sequence[float], temperature: float = 1.0) -> float:
        """Max-shifted log-domain normalizer safe for extreme positive/negative risks."""
        finite = sorted(float(r) for r in squall_risks if math.isfinite(r))
        if not finite:
            return 0.0
        scale = max(abs(temperature), 1e-6)
        logits = [-r / scale for r in finite]
        max_logit = max(logits)
        shifted_sum = math.fsum(math.exp(val - max_logit) for val in logits)
        return max_logit if shifted_sum <= 0.0 else max_logit + math.log(shifted_sum)

    def fit_profile(
        self, records: Iterable[PastureCrewPair], valley_id: str = "__global__"
    ) -> ValleyNormProfile:
        """Fit shifted feature statistics and log-domain squall normalizer."""
        active = [r for r in records if r.active_mask and not r.is_padding and not r.retract_flag]
        if not active:
            empty_stats = {name: self.compute_feature_stats(name, ()) for name in FEATURE_NAMES}
            return ValleyNormProfile(valley_id, 0, True, empty_stats, 0.0, self.confidence_floor)

        stats = {
            col: self.compute_feature_stats(col, [self.extract_feature_value(r, col) for r in active])
            for col in FEATURE_NAMES
        }
        log_norm = self.compute_log_risk_normalizer([r.squall_risk_raw for r in active])
        return ValleyNormProfile(valley_id, len(active), False, stats, log_norm, self.confidence_floor)

    def merge_profiles(
        self, profiles: Sequence[ValleyNormProfile], merged_valley_id: str = "__global__"
    ) -> ValleyNormProfile:
        """Merge partial valley profiles via exact parallel moment combination."""
        non_empty = [p for p in profiles if p.sample_count > 0]
        if not non_empty:
            return self.fit_profile((), valley_id=merged_valley_id)

        ordered = sorted(non_empty, key=lambda p: (p.valley_id, p.sample_count))
        merged_stats: dict[str, FeatureAnchorStats] = {}
        total_n = sum(p.sample_count for p in ordered)

        for col in FEATURE_NAMES:
            acc_n, acc_mean, acc_m2 = 0, Fraction(0), Fraction(0)
            min_v, max_v = math.inf, -math.inf
            for prof in ordered:
                st = prof.feature_stats[col]
                if st.count == 0:
                    continue
                min_v, max_v = min(min_v, st.min_val), max(max_v, st.max_val)
                cur_n, cur_mean, cur_m2 = st.count, Fraction(st.mean), Fraction(st.m2_sum)
                if acc_n == 0:
                    acc_n, acc_mean, acc_m2 = cur_n, cur_mean, cur_m2
                else:
                    delta = cur_mean - acc_mean
                    new_n = acc_n + cur_n
                    acc_mean = (acc_mean * acc_n + cur_mean * cur_n) / new_n
                    acc_m2 = acc_m2 + cur_m2 + (delta * delta) * Fraction(acc_n * cur_n, new_n)
                    acc_n = new_n
            var_f = max(0.0, float(acc_m2 / acc_n)) if acc_n > 0 else 0.0
            zero_var = var_f <= self.variance_eps
            merged_stats[col] = FeatureAnchorStats(
                col, 0.0 if acc_n == 0 else min_v, float(acc_mean), 0.0 if zero_var else var_f,
                0.0 if zero_var else math.sqrt(var_f), acc_n, zero_var,
                0.0 if acc_n == 0 else min_v, 0.0 if acc_n == 0 else max_v, max(0.0, float(acc_m2)),
            )

        log_norms = [p.squall_log_normalizer for p in ordered]
        max_ln = max(log_norms)
        merged_ln = max_ln + math.log(math.fsum(math.exp(v - max_ln) for v in log_norms))
        return ValleyNormProfile(merged_valley_id, total_n, total_n == 0, merged_stats, merged_ln, self.confidence_floor)

    def transform_record(self, record: PastureCrewPair, profile: ValleyNormProfile) -> NormalizedCampVector:
        """Standardize one camp-crew record against a fitted moment profile."""
        z_vals: list[float] = []
        for col in FEATURE_NAMES:
            st = profile.feature_stats[col]
            if profile.empty_valley or st.zero_variance or st.std_dev <= 0.0:
                z_vals.append(0.0)
            else:
                z = (self.extract_feature_value(record, col) - st.mean) / st.std_dev
                z_vals.append(max(-self.z_clip, min(self.z_clip, z)))
        conf = self.stable_squall_confidence(record.squall_risk_raw)
        active_w = 1.0 if (record.active_mask and not record.is_padding) else 0.0
        return NormalizedCampVector(
            record.camp_id, record.valley_id, record.crew_id, record.migration_week,
            (z_vals[0], z_vals[1], z_vals[2], z_vals[3]), conf, record.priority_label,
            record.squall_risk_raw, record.fleece_moisture_pct, active_w,
        )

    def normalize_window(
        self, records: Sequence[PastureCrewPair], reference_profile: ValleyNormProfile | None = None
    ) -> NormalizationBatchResult:
        """Fit valley and global profiles and transform all active records."""
        active = [r for r in records if r.active_mask and not r.is_padding and not r.retract_flag]
        by_valley: dict[str, list[PastureCrewPair]] = {}
        for rec in active:
            by_valley.setdefault(rec.valley_id, []).append(rec)
        valley_profiles = {vid: self.fit_profile(by_valley[vid], valley_id=vid) for vid in sorted(by_valley)}
        global_profile = reference_profile or self.fit_profile(active, valley_id="__global__")
        zero_cols = tuple(c for c in FEATURE_NAMES if global_profile.feature_stats[c].zero_variance)
        vectors = tuple(self.transform_record(r, global_profile) for r in active)
        return NormalizationBatchResult(vectors, global_profile, valley_profiles, zero_cols)
