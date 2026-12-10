"""SQLite WAL checkpoint ledger with BEGIN IMMEDIATE optimistic concurrency."""

from __future__ import annotations

import json
from pathlib import Path
import sqlite3
import time
from typing import Sequence

from alpine_shearing_crew.crew_match_accum.contracts import (
    DEFAULT_DISPATCH_WEIGHTS,
    AccumCommitStep,
    DispatchWeights,
)
from alpine_shearing_crew.storm_window_fence.contracts import CampStormVerdict

from .contracts import (
    CommitLedgerReceipt,
    ConcurrencyConflictError,
    EpochSnapshot,
    IdempotencyConflictError,
    RetractionReceipt,
    RollbackReceipt,
    StormHoldRecord,
)

_SCHEMA_SQL = (
    "CREATE TABLE IF NOT EXISTS ledger_head ("
    "id INTEGER PRIMARY KEY CHECK (id = 1), current_epoch INTEGER NOT NULL, "
    "fence_generation INTEGER NOT NULL, current_weights_json TEXT NOT NULL, updated_at REAL NOT NULL);",
    "CREATE TABLE IF NOT EXISTS pasture_epochs ("
    "epoch_id INTEGER PRIMARY KEY, fence_generation INTEGER NOT NULL, weights_json TEXT NOT NULL, "
    "mean_score REAL NOT NULL, total_active INTEGER NOT NULL, reduction_digest TEXT NOT NULL, "
    "status TEXT NOT NULL, created_at REAL NOT NULL);",
    "CREATE TABLE IF NOT EXISTS crew_commits ("
    "batch_key TEXT PRIMARY KEY, epoch_id INTEGER NOT NULL, fence_generation INTEGER NOT NULL, "
    "payload_digest TEXT NOT NULL, weights_json TEXT NOT NULL, gradients_json TEXT NOT NULL, "
    "camp_keys_json TEXT NOT NULL, retracted INTEGER NOT NULL DEFAULT 0, created_at REAL NOT NULL);",
    "CREATE TABLE IF NOT EXISTS storm_holds ("
    "hold_id INTEGER PRIMARY KEY AUTOINCREMENT, batch_key TEXT NOT NULL, epoch_id INTEGER NOT NULL, "
    "camp_id TEXT NOT NULL, valley_id TEXT NOT NULL, status TEXT NOT NULL, "
    "attenuation_weight REAL NOT NULL, reason TEXT NOT NULL, created_at REAL NOT NULL);",
)


class PastureCheckpointRepo:
    """Persists dispatch-ranking epochs, idempotent commits, and storm holds in SQLite."""

    def __init__(
        self,
        db_path: str | Path = ":memory:",
        initial_weights: tuple[float, float, float, float] = DEFAULT_DISPATCH_WEIGHTS,
    ) -> None:
        self.db_path = str(db_path)
        self._conn = sqlite3.connect(
            self.db_path, timeout=5.0, isolation_level=None, check_same_thread=False
        )
        self._conn.row_factory = sqlite3.Row
        self.journal_mode = self._configure_pragmas()
        self._init_schema(initial_weights)

    def _configure_pragmas(self) -> str:
        cur = self._conn.cursor()
        mode_row = cur.execute("PRAGMA journal_mode=WAL;").fetchone()
        cur.execute("PRAGMA synchronous=NORMAL;")
        cur.execute("PRAGMA busy_timeout=5000;")
        cur.execute("PRAGMA foreign_keys=ON;")
        return str(mode_row[0]).lower() if mode_row else "memory"

    def _init_schema(self, initial_weights: tuple[float, float, float, float]) -> None:
        now = time.time()
        weights_str = json.dumps(list(initial_weights))
        cur = self._conn.cursor()
        cur.execute("BEGIN IMMEDIATE;")
        try:
            for ddl in _SCHEMA_SQL:
                cur.execute(ddl)
            if not cur.execute("SELECT 1 FROM ledger_head WHERE id = 1;").fetchone():
                cur.execute(
                    "INSERT INTO ledger_head (id, current_epoch, fence_generation, current_weights_json, updated_at) "
                    "VALUES (1, 0, 1, ?, ?);",
                    (weights_str, now),
                )
                cur.execute(
                    "INSERT OR IGNORE INTO pasture_epochs "
                    "(epoch_id, fence_generation, weights_json, mean_score, total_active, reduction_digest, status, created_at) "
                    "VALUES (0, 1, ?, 0.0, 0, 'genesis', 'active', ?);",
                    (weights_str, now),
                )
            cur.execute("COMMIT;")
        except Exception:
            cur.execute("ROLLBACK;")
            raise

    def close(self) -> None:
        self._conn.close()

    @staticmethod
    def _parse_weights(raw_json: str) -> tuple[float, float, float, float]:
        vals = json.loads(raw_json)
        return (float(vals[0]), float(vals[1]), float(vals[2]), float(vals[3]))

    def get_live_head(self) -> DispatchWeights:
        row = self._conn.execute(
            "SELECT current_epoch, fence_generation, current_weights_json FROM ledger_head WHERE id = 1;"
        ).fetchone()
        return DispatchWeights(
            weights=self._parse_weights(row["current_weights_json"]),
            epoch_id=int(row["current_epoch"]),
            fence_generation=int(row["fence_generation"]),
        )

    def list_epochs(self) -> list[EpochSnapshot]:
        rows = self._conn.execute(
            "SELECT epoch_id, fence_generation, weights_json, mean_score, total_active, "
            "reduction_digest, status, created_at FROM pasture_epochs ORDER BY epoch_id ASC;"
        ).fetchall()
        return [
            EpochSnapshot(
                int(r["epoch_id"]), int(r["fence_generation"]), self._parse_weights(r["weights_json"]),
                float(r["mean_score"]), int(r["total_active"]), str(r["reduction_digest"]),
                str(r["status"]), float(r["created_at"]),
            )
            for r in rows
        ]

    def list_storm_holds(self, epoch_id: int | None = None) -> list[StormHoldRecord]:
        sql = (
            "SELECT hold_id, batch_key, epoch_id, camp_id, valley_id, status, attenuation_weight, reason "
            "FROM storm_holds"
        )
        if epoch_id is None:
            rows = self._conn.execute(f"{sql} ORDER BY hold_id ASC;").fetchall()
        else:
            rows = self._conn.execute(f"{sql} WHERE epoch_id = ? ORDER BY hold_id ASC;", (int(epoch_id),)).fetchall()
        return [
            StormHoldRecord(
                int(r["hold_id"]), str(r["batch_key"]), int(r["epoch_id"]), str(r["camp_id"]),
                str(r["valley_id"]), str(r["status"]), float(r["attenuation_weight"]), str(r["reason"]),
            )
            for r in rows
        ]

    def commit_epoch_batch(
        self,
        batch_key: str,
        payload_digest: str,
        expected_epoch: int,
        expected_generation: int,
        step: AccumCommitStep,
        storm_verdicts: Sequence[CampStormVerdict] = (),
        camp_keys: Sequence[tuple[str, str, str, int]] = (),
    ) -> CommitLedgerReceipt:
        """Atomically persist one epoch step with idempotency and optimistic fencing."""
        if not batch_key.strip():
            raise ValueError("batch_key must be non-empty")
        now = time.time()
        cur = self._conn.cursor()
        cur.execute("BEGIN IMMEDIATE;")
        try:
            existing = cur.execute(
                "SELECT epoch_id, fence_generation, payload_digest, weights_json "
                "FROM crew_commits WHERE batch_key = ?;",
                (batch_key,),
            ).fetchone()
            if existing is not None:
                if str(existing["payload_digest"]) != payload_digest:
                    raise IdempotencyConflictError(
                        f"batch_key '{batch_key}' already committed with different payload digest"
                    )
                holds_cnt = cur.execute(
                    "SELECT COUNT(*) FROM storm_holds WHERE batch_key = ?;", (batch_key,)
                ).fetchone()[0]
                cur.execute("COMMIT;")
                return CommitLedgerReceipt(
                    batch_key, int(existing["epoch_id"]), int(existing["fence_generation"]),
                    self._parse_weights(existing["weights_json"]), True, int(holds_cnt),
                )

            head = cur.execute("SELECT current_epoch, fence_generation FROM ledger_head WHERE id = 1;").fetchone()
            live_epoch, live_gen = int(head["current_epoch"]), int(head["fence_generation"])
            if expected_epoch != live_epoch or expected_generation != live_gen:
                raise ConcurrencyConflictError(
                    f"Optimistic concurrency mismatch: expected ({expected_epoch}, {expected_generation}), "
                    f"live=({live_epoch}, {live_gen})"
                )

            weights_json = json.dumps(list(step.updated_weights))
            grads_json = json.dumps(list(step.applied_gradients))
            camps_json = json.dumps([list(k) for k in camp_keys])
            new_epoch = step.next_epoch_id
            cur.execute(
                "INSERT OR REPLACE INTO pasture_epochs "
                "(epoch_id, fence_generation, weights_json, mean_score, total_active, reduction_digest, status, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?, 'active', ?);",
                (
                    new_epoch, live_gen, weights_json, step.reduction_summary.mean_score,
                    step.reduction_summary.total_active, step.reduction_summary.reduction_digest, now,
                ),
            )
            cur.execute(
                "INSERT INTO crew_commits "
                "(batch_key, epoch_id, fence_generation, payload_digest, weights_json, gradients_json, camp_keys_json, retracted, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, 0, ?);",
                (batch_key, new_epoch, live_gen, payload_digest, weights_json, grads_json, camps_json, now),
            )
            holds_recorded = 0
            for verdict in storm_verdicts:
                if verdict.status != "clear":
                    cur.execute(
                        "INSERT INTO storm_holds "
                        "(batch_key, epoch_id, camp_id, valley_id, status, attenuation_weight, reason, created_at) "
                        "VALUES (?, ?, ?, ?, ?, ?, ?, ?);",
                        (
                            batch_key, new_epoch, verdict.camp_id, verdict.valley_id,
                            verdict.status, verdict.attenuation_weight, verdict.reason, now,
                        ),
                    )
                    holds_recorded += 1
            cur.execute(
                "UPDATE ledger_head SET current_epoch = ?, current_weights_json = ?, updated_at = ? WHERE id = 1;",
                (new_epoch, weights_json, now),
            )
            cur.execute("COMMIT;")
            return CommitLedgerReceipt(batch_key, new_epoch, live_gen, step.updated_weights, False, holds_recorded)
        except Exception:
            cur.execute("ROLLBACK;")
            raise

    def rollback_to_epoch(self, target_epoch: int, reason: str = "operator_rollback") -> RollbackReceipt:
        """Roll back ledger to target_epoch and advance fence_generation to isolate stale workers."""
        now = time.time()
        cur = self._conn.cursor()
        cur.execute("BEGIN IMMEDIATE;")
        try:
            head = cur.execute("SELECT current_epoch, fence_generation FROM ledger_head WHERE id = 1;").fetchone()
            prev_epoch, old_gen = int(head["current_epoch"]), int(head["fence_generation"])
            target = cur.execute(
                "SELECT epoch_id, weights_json FROM pasture_epochs WHERE epoch_id = ?;", (int(target_epoch),)
            ).fetchone()
            if target is None or target_epoch > prev_epoch or target_epoch < 0:
                raise ValueError(f"Cannot roll back to epoch {target_epoch} from live epoch {prev_epoch}")

            inv_rows = cur.execute(
                "SELECT epoch_id FROM pasture_epochs WHERE epoch_id > ? AND status = 'active' ORDER BY epoch_id ASC;",
                (int(target_epoch),),
            ).fetchall()
            invalidated = tuple(int(r["epoch_id"]) for r in inv_rows)
            new_gen = old_gen + 1
            restored_json = str(target["weights_json"])
            cur.execute("UPDATE pasture_epochs SET status = 'rolled_back' WHERE epoch_id > ?;", (int(target_epoch),))
            cur.execute(
                "UPDATE pasture_epochs SET status = 'active', fence_generation = ? WHERE epoch_id = ?;",
                (new_gen, int(target_epoch)),
            )
            cur.execute(
                "UPDATE ledger_head SET current_epoch = ?, fence_generation = ?, current_weights_json = ?, updated_at = ? WHERE id = 1;",
                (int(target_epoch), new_gen, restored_json, now),
            )
            cur.execute("COMMIT;")
            return RollbackReceipt(
                int(target_epoch), prev_epoch, new_gen, self._parse_weights(restored_json), invalidated, reason
            )
        except Exception:
            cur.execute("ROLLBACK;")
            raise

    def retract_camp_batch(
        self,
        batch_key: str,
        camp_id: str,
        valley_id: str = "unknown_valley",
        reason: str = "late_camp_retraction",
    ) -> RetractionReceipt:
        """Retract a committed batch containing a late-invalidated camp and advance fence."""
        now = time.time()
        cur = self._conn.cursor()
        cur.execute("BEGIN IMMEDIATE;")
        try:
            commit_row = cur.execute(
                "SELECT epoch_id, retracted FROM crew_commits WHERE batch_key = ?;", (batch_key,)
            ).fetchone()
            if commit_row is None:
                raise KeyError(f"Unknown batch_key for retraction: {batch_key}")
            retracted_epoch, already = int(commit_row["epoch_id"]), bool(commit_row["retracted"])
            head = cur.execute(
                "SELECT current_epoch, fence_generation, current_weights_json FROM ledger_head WHERE id = 1;"
            ).fetchone()
            if already:
                cur.execute("COMMIT;")
                return RetractionReceipt(
                    batch_key, camp_id, retracted_epoch, int(head["current_epoch"]),
                    int(head["fence_generation"]), self._parse_weights(head["current_weights_json"]), True,
                )

            restore_epoch = max(0, retracted_epoch - 1)
            restore_row = cur.execute(
                "SELECT weights_json FROM pasture_epochs WHERE epoch_id = ?;", (restore_epoch,)
            ).fetchone()
            if restore_row is None:
                raise RuntimeError(f"Missing checkpoint epoch {restore_epoch} for retraction")
            new_gen = int(head["fence_generation"]) + 1
            restored_json = str(restore_row["weights_json"])
            cur.execute("UPDATE crew_commits SET retracted = 1 WHERE batch_key = ?;", (batch_key,))
            cur.execute("UPDATE pasture_epochs SET status = 'rolled_back' WHERE epoch_id >= ?;", (retracted_epoch,))
            cur.execute(
                "INSERT INTO storm_holds "
                "(batch_key, epoch_id, camp_id, valley_id, status, attenuation_weight, reason, created_at) "
                "VALUES (?, ?, ?, ?, 'retracted', 0.0, ?, ?);",
                (batch_key, retracted_epoch, camp_id, valley_id, reason, now),
            )
            cur.execute(
                "UPDATE ledger_head SET current_epoch = ?, fence_generation = ?, current_weights_json = ?, updated_at = ? WHERE id = 1;",
                (restore_epoch, new_gen, restored_json, now),
            )
            cur.execute("COMMIT;")
            return RetractionReceipt(
                batch_key, camp_id, retracted_epoch, restore_epoch, new_gen,
                self._parse_weights(restored_json), False,
            )
        except Exception:
            cur.execute("ROLLBACK;")
            raise
