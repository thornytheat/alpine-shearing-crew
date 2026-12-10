# Specification & Data Contracts

## 1. Core Input Record (`PastureCrewPair`)

| Field | Type | Constraints | Description |
| --- | --- | --- | --- |
| `camp_id` | `str` | non-empty | Alpine pasture camp identifier |
| `valley_id` | `str` | non-empty | Transhumance valley shard identifier |
| `crew_id` | `str` | non-empty | Mobile shearing crew identifier |
| `migration_week` | `int` | `<= cutoff_week` | ISO migration week of camp telemetry |
| `flock_headcount` | `int` | `>= 1` | Active sheep headcount |
| `fleece_moisture_pct` | `float` | `[0.0, 100.0]` | Measured fleece surface moisture |
| `pass_elevation_m` | `float` | `>= 0.0` | Mountain pass elevation in meters |
| `transit_hours` | `float` | `>= 0.0` | Estimated crew transit duration |
| `squall_risk_raw` | `float` | finite real | Raw alpine squall severity index |
| `priority_label` | `float` | `[0.0, 1.0]` | Target dispatch priority ground truth |
| `active_mask` | `bool` | default `true` | `false` marks snowbound or closed camp |
| `is_padding` | `bool` | default `false` | `true` marks zero-contribution padding row |
| `retract_flag` | `bool` | default `false` | `true` marks pre-excluded retracted record |

## 2. Numerical & Transactional Invariants

1. **Causal Cutoff**: Records with `migration_week > cutoff_week` never enter normalization, storm baselines, or gradient reduction.
2. **Mask Isolation**: Padding, disabled-mask, retracted, and sentinel rows contribute exact zero (`0.0`) to moments, scores, gradients, and rankings.
3. **Topology Equivalence**: Across `full_batch`, `single_item`, `micro_batch_2`, `shuffled_order`, `multi_valley_sharded`, and `padded_with_future`, mean score, mean gradients, and updated weights match within `1e-12` and rank ordering is identical.
4. **Exact Retraction Cancellation**: Removing a retracted camp from a compensated `(hi, lo)` shard partial matches computing the shard without that camp within `1e-12`, even under high dynamic range.
5. **Transactional Fencing**: Commits with stale `expected_epoch` or `expected_generation` fail with `409 Conflict`. Replaying an existing `batch_key` with the same payload digest returns the original receipt (`idempotent_replay=true`); replaying with a different digest fails with `409 Conflict`.
6. **Voided Batch Rejection**: A batch voided by rollback or retraction is never replayable as an idempotent success. Re-submitting it — including after a process restart, or concurrently from multiple workers — fails with `409 Conflict` (`VoidedBatchReplayError`). A rejected commit leaves no pending gradients behind, so the next accepted batch reduces identically to a clean run.
7. **Versioned Audit Lineage**: Rollback and retraction are append-only. They append a new active revision and mark superseded revisions `rolled_back`; previously published `(epoch_id, fence_generation)` revisions and their storm holds remain queryable forever.
8. **Confirmed Isolation Release**: A camp quarantined by a storm alert stays fenced out of new crew assignments even when a later telemetry window looks clear; only an operator-confirmed release lifts it. The rest of the shift still dispatches. An operator release is sticky across restarts and rollbacks; isolation derived from a batch that is itself rolled back is withdrawn.
9. **Resumable Batch Equivalence**: Staged parts persisted under one `batch_key` may be committed across process restarts in any number of resumes; the merged reduction must equal a single full-batch commit within `1e-12`.
10. **Linear Memory Bound**: Peak traced heap growth across increasing camp counts stays proportional to `O(N)`.
11. **Rollback Budget**: Rolling back 100 epochs completes within 2 s wall clock and 16 MB peak traced heap.

## 3. SQLite Schema (`PastureCheckpointRepo`)

- `ledger_head(id, current_epoch, fence_generation, current_weights_json, updated_at)`
- `pasture_epochs(revision_id PK, epoch_id, fence_generation, batch_key, weights_json, mean_score, total_active, reduction_digest, status, created_at)` — append-only; one row per published revision.
- `crew_commits(batch_key PK, epoch_id, revision_id, fence_generation, payload_digest, weights_json, gradients_json, camp_keys_json, retracted, voided, created_at)`
- `storm_holds(hold_id PK, batch_key, epoch_id, revision_id, fence_generation, camp_id, valley_id, status, attenuation_weight, reason, voided, released_at, created_at)`
- `camp_hold_state(valley_id, camp_id PK, crew_id, migration_week, status, attenuation_weight, reason, batch_key, epoch_id, revision_id, fence_generation, released_at, updated_at)` — cached live isolation state.
- `batch_parts(part_key PK, batch_key, part_index, total_parts, part_digest, records_json, cutoff_week, micro_batch_size, expected_epoch, expected_generation, created_at)` — resumable batch staging.

`status` is one of `active`, `rolled_back`, `genesis`. Hold `status` is one of `quarantined`, `attenuated`, `retracted`, `released`.

## 4. HTTP Endpoints

| Method | Path | Request / Response Contract |
| --- | --- | --- |
| `GET` | `/healthz` | Returns `{"status": "ok", "service": "alpine_shearing_crew", "epoch_id": int, "fence_generation": int}` |
| `GET` | `/routes` | Returns registered route metadata array |
| `GET` | `/api/v1/shearing/epochs` | Returns `live_head`, `journal_mode`, newest `epochs`, full `epoch_revisions`, `storm_holds`, and `active_isolation` |
| `POST` | `/api/v1/shearing/commit` | Body: `{batch_key, cutoff_week, micro_batch_size, total_parts?, expected_epoch?, expected_generation?, records[]}`. Returns `200` with receipt, step, exclusion stats, storm holds, and ranked camps, or `409` on fence/idempotency/voided-batch conflict |
| `POST` | `/api/v1/shearing/stage` | Body: `{batch_key, part_index, total_parts, cutoff_week, micro_batch_size, expected_epoch?, expected_generation?, records[]}`. Persists one resumable part; returns `200` with `parts_recorded` |
| `POST` | `/api/v1/shearing/rollback` | Body: `{target_epoch, reason?}`. Restores checkpoint weights, appends a new active revision, and increments `fence_generation` |
| `POST` | `/api/v1/shearing/retract` | Body: `{batch_key, camp_id, valley_id?, reason?}`. Voids the batch lineage, restores pre-batch epoch, and increments `fence_generation` |
| `POST` | `/api/v1/shearing/holds/release` | Body: `{camp_id, valley_id?, reason?}`. Confirms a camp's isolation release for future dispatch rounds |

## 5. CLI Interface

- `python3 -m alpine_shearing_crew.cli demo [--dataset PATH] [--db PATH]`
- `python3 -m alpine_shearing_crew.cli bench [--items N] [--batches M] [--db PATH]`
- `python3 -m alpine_shearing_crew.cli fault-replay [--dataset PATH]`
- `python3 -m alpine_shearing_crew.cli serve [--host HOST] [--port PORT] [--db PATH]`

## 6. Phase-2 Extension Contracts

- Optional `crew_capacity` map on `POST /api/v1/shearing/commit` for multi-camp crew assignment limits.
- Optional `valley_watermark` field on `PastureWindowSlice` for streaming multi-valley ingest checkpoints.
