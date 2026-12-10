"""Blizzard/wet-fleece outlier attenuation, safe extreme risk scaling, and epoch fence."""

from __future__ import annotations

import math
import statistics
from typing import Sequence

from alpine_shearing_crew.fleece_route_norm.contracts import NormalizedCampVector

from .contracts import (
    CampStormVerdict,
    EpochGateDecision,
    StaleEpochFenceError,
    StormFenceBatchReport,
    StormFencePolicy,
)


class StormWindowFenceService:
    """Guards ranking updates against blizzard outlier camps and stale epochs."""

    def __init__(self, policy: StormFencePolicy | None = None) -> None:
        self.policy = policy or StormFencePolicy()

    @staticmethod
    def stable_risk_sigmoid(raw_risk: float, pivot: float = 3.0, scale: float = 0.5) -> float:
        """Map arbitrary finite real risk values into (0, 1) without overflow/underflow."""
        if not math.isfinite(raw_risk):
            return 1.0
        z_val = scale * (raw_risk - pivot)
        if z_val >= 0.0:
            exp_neg = math.exp(-min(z_val, 700.0))
            return 1.0 / (1.0 + exp_neg)
        exp_pos = math.exp(max(z_val, -700.0))
        return exp_pos / (1.0 + exp_pos)

    @staticmethod
    def normalize_extreme_risk_distribution(raw_risks: Sequence[float]) -> tuple[float, ...]:
        """Overflow/underflow-safe max-shifted exponential weights summing to 1.0."""
        if not raw_risks:
            return ()
        clamped = [r if math.isfinite(r) else 0.0 for r in raw_risks]
        max_r = max(clamped)
        exps = [math.exp(max(val - max_r, -700.0)) for val in clamped]
        denom = math.fsum(exps)
        if denom <= 0.0 or not math.isfinite(denom):
            uniform = 1.0 / len(clamped)
            return tuple(uniform for _ in clamped)
        return tuple(val / denom for val in exps)

    @staticmethod
    def fit_moisture_baseline(vectors: Sequence[NormalizedCampVector]) -> tuple[float, float]:
        """Compute order-invariant median and MAD for camp fleece moisture."""
        moistures = sorted(
            v.fleece_moisture_pct for v in vectors
            if v.active_weight > 0.0 and math.isfinite(v.fleece_moisture_pct)
        )
        if not moistures:
            return 0.0, 0.0
        med = float(statistics.median(moistures))
        mad = float(statistics.median(sorted(abs(val - med) for val in moistures)))
        return med, mad

    def evaluate_camp(
        self, vector: NormalizedCampVector, median_moisture: float, mad_moisture: float
    ) -> CampStormVerdict:
        """Classify a single camp as clear, attenuated, or quarantined."""
        norm_risk = self.stable_risk_sigmoid(vector.squall_risk_raw)
        if vector.active_weight <= 0.0:
            return CampStormVerdict(
                vector.camp_id, vector.valley_id, vector.crew_id, vector.migration_week,
                "quarantined", 0.0, norm_risk, "inactive_mask",
            )
        if not math.isfinite(vector.squall_risk_raw) or not math.isfinite(vector.fleece_moisture_pct):
            return CampStormVerdict(
                vector.camp_id, vector.valley_id, vector.crew_id, vector.migration_week,
                "quarantined", 0.0, 1.0, "non_finite_telemetry",
            )

        robust_scale = max(1.4826 * mad_moisture, 1.5)
        robust_z = (vector.fleece_moisture_pct - median_moisture) / robust_scale
        if (
            vector.fleece_moisture_pct >= self.policy.quarantine_moisture_pct
            or vector.squall_risk_raw >= self.policy.quarantine_squall_risk
            or robust_z >= self.policy.outlier_z_threshold * 2.0
        ):
            return CampStormVerdict(
                vector.camp_id, vector.valley_id, vector.crew_id, vector.migration_week,
                "quarantined", 0.0, norm_risk, "blizzard_quarantine",
            )

        m_exc = max(0.0, vector.fleece_moisture_pct - self.policy.attenuate_moisture_pct)
        s_exc = max(0.0, vector.squall_risk_raw - self.policy.attenuate_squall_risk)
        z_exc = max(0.0, robust_z - self.policy.outlier_z_threshold)
        if m_exc > 0.0 or s_exc > 0.0 or z_exc > 0.0:
            penalty = 0.08 * m_exc + 0.25 * s_exc + 0.35 * z_exc
            weight = max(self.policy.min_attenuation, min(0.99, math.exp(-min(penalty, 50.0))))
            return CampStormVerdict(
                vector.camp_id, vector.valley_id, vector.crew_id, vector.migration_week,
                "attenuated", weight, norm_risk, "wet_fleece_attenuation",
            )
        return CampStormVerdict(
            vector.camp_id, vector.valley_id, vector.crew_id, vector.migration_week,
            "clear", 1.0, norm_risk, "clear_window",
        )

    def evaluate_window(
        self,
        vectors: Sequence[NormalizedCampVector],
        epoch_id: int,
        fence_generation: int,
        reference_baseline: tuple[float, float] | None = None,
    ) -> StormFenceBatchReport:
        """Evaluate all camp vectors against storm quarantine and attenuation rules."""
        canonical = sorted(vectors, key=lambda v: v.canonical_key())
        med_m, mad_m = reference_baseline if reference_baseline is not None else self.fit_moisture_baseline(canonical)

        verdicts: list[CampStormVerdict] = []
        att_map: dict[tuple[str, str, str, int], float] = {}
        risk_map: dict[tuple[str, str, str, int], float] = {}
        quarantined: list[str] = []
        attenuated: list[str] = []
        for vec in canonical:
            verdict = self.evaluate_camp(vec, med_m, mad_m)
            verdicts.append(verdict)
            key = verdict.canonical_key()
            att_map[key] = verdict.attenuation_weight
            risk_map[key] = verdict.normalized_risk
            if verdict.status == "quarantined":
                quarantined.append(verdict.camp_id)
            elif verdict.status == "attenuated":
                attenuated.append(verdict.camp_id)
        return StormFenceBatchReport(
            epoch_id, fence_generation, tuple(verdicts), att_map,
            tuple(quarantined), tuple(attenuated), risk_map, med_m, mad_m,
        )

    @staticmethod
    def check_epoch_fence(
        submitted_epoch: int, expected_epoch: int, submitted_generation: int, expected_generation: int
    ) -> EpochGateDecision:
        if submitted_generation != expected_generation:
            return EpochGateDecision(
                False, submitted_epoch, expected_epoch, submitted_generation, expected_generation,
                f"stale_fence_generation:{submitted_generation}!=expected:{expected_generation}",
            )
        if submitted_epoch != expected_epoch:
            return EpochGateDecision(
                False, submitted_epoch, expected_epoch, submitted_generation, expected_generation,
                f"stale_epoch:{submitted_epoch}!=expected:{expected_epoch}",
            )
        return EpochGateDecision(
            True, submitted_epoch, expected_epoch, submitted_generation, expected_generation, "fence_valid"
        )

    @classmethod
    def enforce_epoch_fence(
        cls, submitted_epoch: int, expected_epoch: int, submitted_generation: int, expected_generation: int
    ) -> EpochGateDecision:
        decision = cls.check_epoch_fence(submitted_epoch, expected_epoch, submitted_generation, expected_generation)
        if not decision.accepted:
            raise StaleEpochFenceError(decision.reason)
        return decision
