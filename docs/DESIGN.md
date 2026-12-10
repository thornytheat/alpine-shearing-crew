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

### 3.6 Append-Only Audit Lineage
`pasture_epochs` is keyed by an auto-incrementing `revision_id`, so a published shift is never overwritten. Rollback/retraction void the superseded lineage (`status='rolled_back'`, `crew_commits.voided=1`, `storm_holds.voided=1`) and append a *new* active revision for the restored epoch. Already-published `(epoch_id, fence_generation)` versions and their storm alerts remain retrievable via `get_revision()` / `list_epoch_revisions()`, and hold rows keep `voided`/`released_at` markers rather than being deleted.

### 3.7 Voided-Batch Replay Guard and Staging
An idempotent replay is only valid while the original commit is still on the live lineage. `commit_epoch_batch` first re-checks `crew_commits.voided`/`retracted` and the revision `status` inside the same `BEGIN IMMEDIATE` transaction, raising `VoidedBatchReplayError` (a `409`) otherwise — so a restart or a concurrent worker cannot resurrect a voided batch as success. Rejected commits also `sync_to_checkpoint`, discarding any pending gradients so the next accepted batch is numerically identical to a clean run. `batch_parts` persists ordered slices of a resumable batch; a commit merges staged parts with the incoming records and deletes the staging rows atomically, so resume across restarts equals one full-batch commit.

### 3.8 Confirmed Storm-Isolation Release
Storm quarantine is a safety state, not just a per-batch score. `active_camp_holds()` returns camps whose latest non-voided hold is still `quarantined` with no `released_at`. The pipeline escalates those camps to quarantine for the current window even if telemetry looks clear (`reason='pending_isolation_release'`), so no crew receives an assignment that contradicts a standing alert, while the rest of the shift dispatches normally. `release_camp_hold()` records an operator confirmation that is sticky across restarts; a rollback that withdraws the quarantining batch also withdraws its isolation via cached-state reconciliation.

## 4. Phase-2 Extension Opportunities

1. **Multi-crew transit routing graph**: Couple ranked camp priorities with travel-time matrix constraints between adjacent valleys.
2. **Adaptive storm threshold calibration**: Support per-valley seasonal moisture quantiles loaded from historical checkpoint archives.
3. **Incremental shard checkpoint streaming**: Persist partial shard digests between micro-batches for crash-resumable long epochs.
