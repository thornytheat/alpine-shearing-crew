# Engineering Design: Alpine Shearing Crew Dispatch Engine

## 1. System Context

During summer alpine transhumance, shearing crews travel across high-elevation valleys to service flocks before autumn weather closes mountain passes. Dispatch ranking models score `(camp_id, crew_id)` pairs using four numeric signals: flock headcount, fleece moisture percentage, pass elevation, and transit hours, adjusted by squall risk.

Because telemetry arrives from disconnected valley relay stations in arbitrary micro-batch sizes, shard groupings, and padded frames, ranking scores and gradient updates must remain numerically equivalent across execution topologies while safeguarding against future-week leakage, blizzard outlier corruption, duplicate retries, and late camp retractions.

## 2. Module Dependency DAG

Cross-package dependencies flow strictly downward through public `contracts`, `service`, and `__init__` interfaces:

```text
flock_pasture_in
   ├──> fleece_route_norm
   │       ├──> valley_shard_sum ──> crew_match_accum ──┐
   │       └──> storm_window_fence ─────────────────────┼──> pasture_ckpt_repo
   └────────────────────────────────────────────────────┴──> shearing_replay
```

Top-level entry points (`pipeline.py`, `http_api.py`, `cli.py`) compose these subpackages without placing domain logic into shared utility dumps.

## 3. Numerical Invariance Mechanisms

### 3.1 Causal Window & Mask Isolation
`PastureIngestionService` enforces `migration_week <= cutoff_week` before any statistic or score is computed. Records flagged with `is_padding=True`, `active_mask=False`, `retract_flag=True`, non-finite floats, or sentinel negative measurements are excluded prior to canonical sorting by `(valley_id, camp_id, crew_id, migration_week)`.

### 3.2 Shift-Anchored Standardization & Parallel Profile Merging
`FleeceRouteNormalizer` anchors each feature column to its sorted minimum value and accumulates centered deltas and squared deviations using exact power-of-two rational arithmetic. This eliminates catastrophic cancellation when baseline elevations or offsets are large (for example, `1e9 + delta`) and ensures permutation invariance. Partial valley profiles combine via exact parallel moment merging so valley-sharded statistics match full-window statistics. Empty valleys and constant columns yield zero standardized values without division by zero.

### 3.3 Compensated `(hi, lo)` Pair Reduction & Post-Accumulation Clipping
`ValleyShardReducer` represents running score, weight, and 4-D gradient totals as double-component `(hi, lo)` error-free pairs. Merging shards associatively preserves ~106 bits of significand, allowing exact cancellation when retracting high-magnitude entries alongside tiny residuals. `CrewMatchAccumulator` accumulates raw compensated gradients across micro-batches and applies global L2 norm capping and epoch-indexed learning-rate decay once at epoch commit rather than per micro-batch.

### 3.4 Storm Outlier Attenuation & Epoch Fencing
`StormWindowFenceService` uses a max-shifted log-domain distribution and stabilized logistic curve so extreme squall values (`±1e5`) remain finite. Wet-fleece outliers are smoothly attenuated while severe blizzard camps are quarantined (`attenuation_weight = 0.0`). Both the storm gate and accumulator enforce `(epoch_id, fence_generation)` fencing.

### 3.5 SQLite WAL Checkpoint Ledger
`PastureCheckpointRepo` configures WAL journal mode and executes mutations inside explicit `BEGIN IMMEDIATE` transactions. Commits check `(expected_epoch, expected_generation)` optimistically and enforce unique `batch_key` idempotency against `payload_digest`. Rollbacks and late-camp retractions restore prior epoch weights and increment `fence_generation`, isolating any stale downstream accumulator until it explicitly re-syncs to the ledger head.

## 4. Phase-2 Extension Opportunities

1. **Multi-crew transit routing graph**: Couple ranked camp priorities with travel-time matrix constraints between adjacent valleys.
2. **Adaptive storm threshold calibration**: Support per-valley seasonal moisture quantiles loaded from historical checkpoint archives.
3. **Incremental shard checkpoint streaming**: Persist partial shard digests between micro-batches for crash-resumable long epochs.
