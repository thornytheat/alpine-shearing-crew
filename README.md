> 本地环境准备见 [RUNNING.md](RUNNING.md)。当前执行环境不提供 Docker，不要先尝试 `docker compose`。

# Alpine Shearing Crew Dispatch Engine

Python 3.11 standard-library engine for transhumance alpine pasture shearing crew assignment, micro-batch ranking gradient accumulation, storm-window outlier fencing, and order/shard/batch-size equivalence verification.

## Quickstart

Run the full unit test suite and CLI diagnostics directly with Python 3.11 (zero third-party dependencies):

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v
pytest -q
```

Run local CLI probes:

```bash
PYTHONPATH=src python3 -m alpine_shearing_crew.cli demo
PYTHONPATH=src python3 -m alpine_shearing_crew.cli bench --items 240 --batches 8
PYTHONPATH=src python3 -m alpine_shearing_crew.cli fault-replay
PYTHONPATH=src python3 -m alpine_shearing_crew.cli serve --host 127.0.0.1 --port 8080
```

## Architecture & Domain Modules

The codebase is organized as seven physically isolated subpackages under `src/alpine_shearing_crew/` connected in an acyclic dependency graph:

- `flock_pasture_in`: Ingests alpine camp-crew assignment pairs, enforces causal migration-week cutoffs, excludes snowbound/padding/sentinel masks, canonically orders entries by valley/camp/crew/week, and slices micro-batches.
- `fleece_route_norm`: Computes offset-shifted exact centered moments for flock headcount, fleece moisture, pass elevation, and transit hours; guards empty valleys and zero-variance columns; computes overflow-safe squall confidence weights and parallel-mergeable valley profiles.
- `valley_shard_sum`: Implements error-free compensated `(hi, lo)` pair arithmetic and canonical shard merging so single-item, micro-batch, full-batch, shuffled, multi-valley sharded, and padded reductions agree numerically and cancel cleanly upon retraction.
- `crew_match_accum`: Accumulates 4-D crew-dispatch ranking gradients across micro-batches, applies global L2 norm capping once per epoch commit, schedules epoch-indexed season-wave learning-rate decay, and enforces dispatch-epoch/generation fencing.
- `storm_window_fence`: Evaluates robust moisture baselines and stabilized extreme squall-risk scores to attenuate wet-fleece outliers, quarantine blizzard camps, and reject stale epochs.
- `pasture_ckpt_repo`: Persists append-only, version-traceable epoch revisions, idempotent batch commits, resumable staged parts, and storm hold audits in SQLite WAL mode using explicit `BEGIN IMMEDIATE` optimistic concurrency, voided-batch replay rejection, confirmed isolation release, late-camp retraction, and version rollback that advances the fence generation.
- `shearing_replay`: Verifies ranking and weight parity across six execution topologies, replays stale-epoch/idempotency/retraction/rollback faults, and measures linear memory scaling with `tracemalloc`.

## HTTP API

The built-in `ThreadingHTTPServer` exposes JSON endpoints:

- `GET /healthz`: Liveness status, active epoch, and current fence generation.
- `GET /routes`: Machine-readable list of registered routes.
- `GET /api/v1/shearing/epochs`: Live head, epoch revision history, and storm hold records.
- `POST /api/v1/shearing/commit`: Submit a fenced pasture-crew candidate batch with an idempotent `batch_key`.
- `POST /api/v1/shearing/stage`: Persist one part of a resumable batch so a restart can continue it.
- `POST /api/v1/shearing/rollback`: Roll back the checkpoint ledger to an earlier `target_epoch` and increment the fence generation.
- `POST /api/v1/shearing/retract`: Retract a committed batch affected by a late-invalidated camp and advance the fence generation.
- `POST /api/v1/shearing/holds/release`: Confirm a camp's storm isolation release before issuing new assignments.

## Phase-2 Roadmap

Natural extension points planned for future iterations:

1. **Multi-pass crew capacity constraints**: Extend single-camp dispatch scoring with bipartite crew-slot matching across overlapping valley migration windows.
2. **Streaming valley telemetry replay**: Add incremental window watermark checkpoints so partial valley updates can stream across multi-day alpine weather shifts.
3. **Cross-region seasonal transfer priors**: Persist per-range baseline moment snapshots (Altai, Tianshan, Qilian) to warm-start early-season shearing weeks with sparse camp coverage.

## Optional Docker Deployment

Container deployment is optional and exposes the HTTP API on host port `18443` mapped to container port `8080`:

```bash
docker compose up -d --build
curl -s http://127.0.0.1:18443/healthz
docker compose down
```
