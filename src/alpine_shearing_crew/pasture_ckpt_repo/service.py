"""SQLite WAL checkpoint ledger with BEGIN IMMEDIATE optimistic concurrency.

Audit model
-----------
Epoch checkpoints are append-only *revisions* keyed by an ever-increasing
``revision_id``.  A rollback or retraction never rewrites a previously published
revision: it appends a new active revision and marks the superseded lineage as
``rolled_back``.  Every published shift and every storm alert therefore remains
queryable by its original ``(epoch_id, fence_generation)`` version.

Batches voided by a rollback/retraction are flagged ``voided`` and can never be
replayed as an idempotent success, including after a process restart or under
concurrent re-submission.

Storm isolation is tracked separately from the per-epoch audit trail in
``camp_hold_state``.  A verified clear telemetry window does *not* implicitly
release a quarantine; an operator must confirm the release.  Until then new
dispatch rounds keep the camp out of crew assignments while still admitting the
rest of the shift.
"""

from __future__ import annotations

import json
from pathlib import Path
import sqlite3
import time
from typing import Iterable, Sequence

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
    HoldReleaseReceipt,
    IdempotencyConflictError,
    RetractionReceipt,
    RollbackReceipt,
    StagedBatchPart,
    StagedBatchReceipt,
    StormHoldRecord,
    VoidedBatchReplayError,
)

_SCHEMA_SQL = (
    "CREATE TABLE IF NOT EXISTS ledger_head ("
    "id INTEGER PRIMARY KEY CHECK (id = 1), current_epoch INTEGER NOT NULL, "
    "fence_generation INTEGER NOT NULL, current_weights_json TEXT NOT NULL, updated_at REAL NOT NULL);",
    "CREATE TABLE IF NOT EXISTS pasture_epochs ("
    "revision_id INTEGER PRIMARY KEY AUTOINCREMENT, epoch_id INTEGER NOT NULL, "
    "fence_generation INTEGER NOT NULL, batch_key TEXT NOT NULL DEFAULT '', "
    "weights_json TEXT NOT NULL, mean_score REAL NOT NULL, total_active INTEGER NOT NULL, "
    "reduction_digest TEXT NOT NULL, status TEXT NOT NULL, created_at REAL NOT NULL);",
    "CREATE INDEX IF NOT EXISTS idx_pasture_epochs_epoch ON pasture_epochs (epoch_id, revision_id);",
    "CREATE TABLE IF NOT EXISTS crew_commits ("
    "batch_key TEXT PRIMARY KEY, epoch_id INTEGER NOT NULL, revision_id INTEGER NOT NULL DEFAULT 0, "
    "fence_generation INTEGER NOT NULL, payload_digest TEXT NOT NULL, weights_json TEXT NOT NULL, "
    "gradients_json TEXT NOT NULL, camp_keys_json TEXT NOT NULL, retracted INTEGER NOT NULL DEFAULT 0, "
    "voided INTEGER NOT NULL DEFAULT 0, created_at REAL NOT NULL);",
    "CREATE TABLE IF NOT EXISTS storm_holds ("
    "hold_id INTEGER PRIMARY KEY AUTOINCREMENT, batch_key TEXT NOT NULL, epoch_id INTEGER NOT NULL, "
    "revision_id INTEGER NOT NULL DEFAULT 0, fence_generation INTEGER NOT NULL DEFAULT 0, "
    "camp_id TEXT NOT NULL, valley_id TEXT NOT NULL, status TEXT NOT NULL, "
    "attenuation_weight REAL NOT NULL, reason TEXT NOT NULL, voided INTEGER NOT NULL DEFAULT 0, "
    "released_at REAL, created_at REAL NOT NULL);",
    "CREATE INDEX IF NOT EXISTS idx_storm_holds_epoch ON storm_holds (epoch_id, revision_id);",
    "CREATE TABLE IF NOT EXISTS camp_hold_state ("
    "valley_id TEXT NOT NULL, camp_id TEXT NOT NULL, crew_id TEXT NOT NULL DEFAULT '', "
    "migration_week INTEGER NOT NULL DEFAULT 0, status TEXT NOT NULL, attenuation_weight REAL NOT NULL, "
    "reason TEXT NOT NULL, batch_key TEXT NOT NULL, epoch_id INTEGER NOT NULL, "
    "revision_id INTEGER NOT NULL, fence_generation INTEGER NOT NULL, released_at REAL, "
    "updated_at REAL NOT NULL, PRIMARY KEY (valley_id, camp_id));",
    "CREATE TABLE IF NOT EXISTS batch_parts ("
    "part_key TEXT PRIMARY KEY, batch_key TEXT NOT NULL, part_index INTEGER NOT NULL, "
    "total_parts INTEGER NOT NULL, part_digest TEXT NOT NULL, records_json TEXT NOT NULL, "
    "cutoff_week INTEGER NOT NULL, micro_batch_size INTEGER NOT NULL, "
    "expected_epoch INTEGER NOT NULL, expected_generation INTEGER NOT NULL, created_at REAL NOT NULL);",
    "CREATE INDEX IF NOT EXISTS idx_batch_parts_batch ON batch_parts (batch_key, part_index);",
)

# Quarantine fully isolates a camp from crew assignment; attenuation only reweights it.
_ISOLATION_STATUSES = ("quarantined",)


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
                    "INSERT INTO pasture_epochs "
                    "(epoch_id, fence_generation, batch_key, weights_json, mean_score, total_active, "
                    "reduction_digest, status, created_at) "
                    "VALUES (0, 1, 'genesis', ?, 0.0, 0, 'genesis', 'active', ?);",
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

    # ------------------------------------------------------------------ heads
    def get_live_head(self) -> DispatchWeights:
        row = self._conn.execute(
            "SELECT current_epoch, fence_generation, current_weights_json FROM ledger_head WHERE id = 1;"
        ).fetchone()
        return DispatchWeights(
            weights=self._parse_weights(row["current_weights_json"]),
            epoch_id=int(row["current_epoch"]),
            fence_generation=int(row["fence_generation"]),
        )

    # --------------------------------------------------------------- revisions
    @staticmethod
    def _epoch_from_row(r: sqlite3.Row) -> EpochSnapshot:
        return EpochSnapshot(
            epoch_id=int(r["epoch_id"]),
            fence_generation=int(r["fence_generation"]),
            weights=PastureCheckpointRepo._parse_weights(r["weights_json"]),
            mean_score=float(r["mean_score"]),
            total_active=int(r["total_active"]),
            reduction_digest=str(r["reduction_digest"]),
            status=str(r["status"]),
            created_at=float(r["created_at"]),
            revision_id=int(r["revision_id"]),
            batch_key=str(r["batch_key"]),
        )

    def list_epochs(self) -> list[EpochSnapshot]:
        """Return the newest published revision of every epoch."""
        rows = self._conn.execute(
            "SELECT * FROM pasture_epochs e WHERE e.revision_id = "
            "(SELECT MAX(e2.revision_id) FROM pasture_epochs e2 WHERE e2.epoch_id = e.epoch_id) "
            "ORDER BY e.epoch_id ASC;"
        ).fetchall()
        return [self._epoch_from_row(r) for r in rows]

    def list_epoch_revisions(self, epoch_id: int | None = None) -> list[EpochSnapshot]:
        """Return every published revision for full version traceability."""
        sql = "SELECT * FROM pasture_epochs"
        if epoch_id is None:
            rows = self._conn.execute(f"{sql} ORDER BY revision_id ASC;").fetchall()
        else:
            rows = self._conn.execute(
                f"{sql} WHERE epoch_id = ? ORDER BY revision_id ASC;", (int(epoch_id),)
            ).fetchall()
        return [self._epoch_from_row(r) for r in rows]

    def get_revision(self, epoch_id: int, fence_generation: int) -> EpochSnapshot | None:
        row = self._conn.execute(
            "SELECT * FROM pasture_epochs WHERE epoch_id = ? AND fence_generation = ? "
            "ORDER BY revision_id DESC LIMIT 1;",
            (int(epoch_id), int(fence_generation)),
        ).fetchone()
        return None if row is None else self._epoch_from_row(row)

    # ------------------------------------------------------------------ holds
    @staticmethod
    def _hold_from_row(r: sqlite3.Row) -> StormHoldRecord:
        return StormHoldRecord(
            hold_id=int(r["hold_id"]),
            batch_key=str(r["batch_key"]),
            epoch_id=int(r["epoch_id"]),
            camp_id=str(r["camp_id"]),
            valley_id=str(r["valley_id"]),
            status=str(r["status"]),
            attenuation_weight=float(r["attenuation_weight"]),
            reason=str(r["reason"]),
            revision_id=int(r["revision_id"]),
            fence_generation=int(r["fence_generation"]),
            released_at=None if r["released_at"] is None else float(r["released_at"]),
            voided=bool(r["voided"]),
        )

    def list_storm_holds(
        self,
        epoch_id: int | None = None,
        revision_id: int | None = None,
        include_voided: bool = False,
    ) -> list[StormHoldRecord]:
        clauses: list[str] = []
        params: list[object] = []
        if epoch_id is not None:
            clauses.append("epoch_id = ?")
            params.append(int(epoch_id))
        if revision_id is not None:
            clauses.append("revision_id = ?")
            params.append(int(revision_id))
        if not include_voided:
            clauses.append("voided = 0")
        where = f" WHERE {' AND '.join(clauses)}" if clauses else ""
        rows = self._conn.execute(
            f"SELECT hold_id, batch_key, epoch_id, revision_id, fence_generation, camp_id, valley_id, "
            f"status, attenuation_weight, reason, released_at, voided FROM storm_holds{where} "
            f"ORDER BY hold_id ASC;",
            tuple(params),
        ).fetchall()
        return [self._hold_from_row(r) for r in rows]

    def active_camp_holds(self) -> dict[tuple[str, str], StormHoldRecord]:
        """Return camps still under an unreleased storm quarantine."""
        rows = self._conn.execute(
            "SELECT hold_id, batch_key, epoch_id, revision_id, fence_generation, camp_id, valley_id, "
            "status, attenuation_weight, reason, released_at, voided FROM storm_holds h "
            "WHERE h.voided = 0 AND h.released_at IS NULL AND h.status IN (?, ?) "
            "AND h.hold_id = (SELECT MAX(h2.hold_id) FROM storm_holds h2 "
            "  WHERE h2.valley_id = h.valley_id AND h2.camp_id = h.camp_id AND h2.voided = 0) "
            "ORDER BY h.hold_id ASC;",
            _ISOLATION_STATUSES * 2,
        ).fetchall()
        return {(str(r["valley_id"]), str(r["camp_id"])): self._hold_from_row(r) for r in rows}

    def release_camp_hold(
        self,
        camp_id: str,
        valley_id: str | None = None,
        reason: str = "operator_confirmed_release",
    ) -> HoldReleaseReceipt:
        """Confirm that a camp's storm isolation is lifted for future dispatch rounds."""
        now = time.time()
        cur = self._conn.cursor()
        cur.execute("BEGIN IMMEDIATE;")
        try:
            head = cur.execute(
                "SELECT current_epoch, fence_generation FROM ledger_head WHERE id = 1;"
            ).fetchone()
            clauses = ["camp_id = ?", "voided = 0", "released_at IS NULL", "status = ?"]
            params: list[object] = [camp_id, _ISOLATION_STATUSES[0]]
            if valley_id is not None:
                clauses.append("valley_id = ?")
                params.append(valley_id)
            rows = cur.execute(
                "SELECT hold_id, batch_key, epoch_id, revision_id, camp_id, valley_id, status, "
                f"attenuation_weight FROM storm_holds WHERE {' AND '.join(clauses)} ORDER BY hold_id ASC;",
                tuple(params),
            ).fetchall()
            released: list[dict[str, object]] = []
            for row in rows:
                cur.execute(
                    "UPDATE storm_holds SET released_at = ? WHERE hold_id = ?;", (now, int(row["hold_id"]))
                )
                cur.execute(
                    "UPDATE camp_hold_state SET status = 'released', released_at = ?, updated_at = ? "
                    "WHERE valley_id = ? AND camp_id = ?;",
                    (now, now, str(row["valley_id"]), str(row["camp_id"])),
                )
                released.append({
                    "hold_id": int(row["hold_id"]), "batch_key": str(row["batch_key"]),
                    "epoch_id": int(row["epoch_id"]), "revision_id": int(row["revision_id"]),
                    "camp_id": str(row["camp_id"]), "valley_id": str(row["valley_id"]),
                    "status": str(row["status"]),
                })
            if released:
                for event in released:
                    cur.execute(
                        "INSERT INTO storm_holds "
                        "(batch_key, epoch_id, revision_id, fence_generation, camp_id, valley_id, status, "
                        "attenuation_weight, reason, voided, released_at, created_at) "
                        "VALUES (?, ?, ?, ?, ?, ?, 'released', 0.0, ?, 0, ?, ?);",
                        (
                            event["batch_key"], event["epoch_id"], event["revision_id"],
                            int(head["fence_generation"]), event["camp_id"], event["valley_id"],
                            reason, now, now,
                        ),
                    )
            cur.execute("COMMIT;")
            return HoldReleaseReceipt(camp_id, valley_id, len(released), tuple(released), reason)
        except Exception:
            cur.execute("ROLLBACK;")
            raise

    @staticmethod
    def _recompute_hold_state(cur: sqlite3.Cursor, keys: Iterable[tuple[str, str]], now: float) -> None:
        """Rebuild the cached isolation state for the given camps from valid history."""
        for valley_id, camp_id in keys:
            existing = cur.execute(
                "SELECT released_at FROM camp_hold_state WHERE valley_id = ? AND camp_id = ?;",
                (valley_id, camp_id),
            ).fetchone()
            if existing is not None and existing["released_at"] is not None:
                continue  # an operator-confirmed release stays sticky across rollbacks
            row = cur.execute(
                "SELECT h.hold_id, h.batch_key, h.epoch_id, h.revision_id, h.fence_generation, h.status, "
                "h.attenuation_weight, h.reason FROM storm_holds h "
                "JOIN pasture_epochs e ON e.revision_id = h.revision_id "
                "WHERE h.valley_id = ? AND h.camp_id = ? AND h.voided = 0 AND e.status = 'active' "
                "ORDER BY h.hold_id DESC LIMIT 1;",
                (valley_id, camp_id),
            ).fetchone()
            if row is not None and str(row["status"]) in _ISOLATION_STATUSES:
                cur.execute(
                    "INSERT INTO camp_hold_state "
                    "(valley_id, camp_id, status, attenuation_weight, reason, batch_key, epoch_id, "
                    "revision_id, fence_generation, released_at, updated_at) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, ?) "
                    "ON CONFLICT(valley_id, camp_id) DO UPDATE SET status = excluded.status, "
                    "attenuation_weight = excluded.attenuation_weight, reason = excluded.reason, "
                    "batch_key = excluded.batch_key, epoch_id = excluded.epoch_id, "
                    "revision_id = excluded.revision_id, fence_generation = excluded.fence_generation, "
                    "updated_at = excluded.updated_at;",
                    (
                        valley_id, camp_id, str(row["status"]), float(row["attenuation_weight"]),
                        str(row["reason"]), str(row["batch_key"]), int(row["epoch_id"]),
                        int(row["revision_id"]), int(row["fence_generation"]), now,
                    ),
                )
            else:
                cur.execute(
                    "DELETE FROM camp_hold_state WHERE valley_id = ? AND camp_id = ? "
                    "AND released_at IS NULL;",
                    (valley_id, camp_id),
                )

    # ------------------------------------------------------------ staged parts
    def stage_batch_part(
        self,
        batch_key: str,
        part_index: int,
        total_parts: int,
        part_digest: str,
        records_json: str,
        cutoff_week: int,
        micro_batch_size: int,
        expected_epoch: int,
        expected_generation: int,
    ) -> StagedBatchReceipt:
        """Persist one ordered slice of a resumable batch without advancing the epoch."""
        if not batch_key.strip():
            raise ValueError("batch_key must be non-empty")
        if total_parts <= 0 or not (0 <= part_index < total_parts):
            raise ValueError("part_index must lie within [0, total_parts)")
        now = time.time()
        part_key = f"{batch_key}|{int(part_index):06d}"
        cur = self._conn.cursor()
        cur.execute("BEGIN IMMEDIATE;")
        try:
            committed = cur.execute(
                "SELECT 1 FROM crew_commits WHERE batch_key = ?;", (batch_key,)
            ).fetchone()
            existing = cur.execute(
                "SELECT part_digest, total_parts FROM batch_parts WHERE part_key = ?;", (part_key,)
            ).fetchone()
            if existing is not None:
                if str(existing["part_digest"]) != part_digest or int(existing["total_parts"]) != total_parts:
                    raise IdempotencyConflictError(
                        f"part {part_index} of batch_key '{batch_key}' already staged with a different digest"
                    )
                if not committed:
                    cur.execute(
                        "UPDATE batch_parts SET expected_epoch = ?, expected_generation = ? WHERE part_key = ?;",
                        (int(expected_epoch), int(expected_generation), part_key),
                    )
                recorded = int(cur.execute(
                    "SELECT COUNT(*) FROM batch_parts WHERE batch_key = ?;", (batch_key,)
                ).fetchone()[0])
                cur.execute("COMMIT;")
                return StagedBatchReceipt(
                    batch_key, int(part_index), int(total_parts), recorded,
                    int(expected_epoch), int(expected_generation), True,
                )
            if committed:
                raise IdempotencyConflictError(
                    f"batch_key '{batch_key}' is already committed; cannot stage additional parts"
                )
            other_total = cur.execute(
                "SELECT DISTINCT total_parts FROM batch_parts WHERE batch_key = ?;", (batch_key,)
            ).fetchall()
            if other_total and int(other_total[0]["total_parts"]) != total_parts:
                raise IdempotencyConflictError(
                    f"batch_key '{batch_key}' was staged with total_parts={int(other_total[0]['total_parts'])}"
                )
            cur.execute(
                "INSERT INTO batch_parts "
                "(part_key, batch_key, part_index, total_parts, part_digest, records_json, cutoff_week, "
                "micro_batch_size, expected_epoch, expected_generation, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);",
                (
                    part_key, batch_key, int(part_index), int(total_parts), part_digest, records_json,
                    int(cutoff_week), int(micro_batch_size), int(expected_epoch),
                    int(expected_generation), now,
                ),
            )
            recorded = int(cur.execute(
                "SELECT COUNT(*) FROM batch_parts WHERE batch_key = ?;", (batch_key,)
            ).fetchone()[0])
            cur.execute("COMMIT;")
            return StagedBatchReceipt(
                batch_key, int(part_index), int(total_parts), recorded,
                int(expected_epoch), int(expected_generation), False,
            )
        except Exception:
            cur.execute("ROLLBACK;")
            raise

    def list_batch_parts(self, batch_key: str) -> list[StagedBatchPart]:
        rows = self._conn.execute(
            "SELECT * FROM batch_parts WHERE batch_key = ? ORDER BY part_index ASC;", (batch_key,)
        ).fetchall()
        return [
            StagedBatchPart(
                str(r["batch_key"]), int(r["part_index"]), int(r["total_parts"]),
                str(r["part_digest"]), str(r["records_json"]), int(r["cutoff_week"]),
                int(r["micro_batch_size"]), int(r["expected_epoch"]),
                int(r["expected_generation"]), float(r["created_at"]),
            )
            for r in rows
        ]

    def batch_parts_recorded(self, batch_key: str) -> int:
        row = self._conn.execute(
            "SELECT COUNT(*) AS n FROM batch_parts WHERE batch_key = ?;", (batch_key,)
        ).fetchone()
        return int(row["n"]) if row else 0

    def clear_batch_parts(self, batch_key: str) -> int:
        cur = self._conn.cursor()
        cur.execute("BEGIN IMMEDIATE;")
        try:
            cur.execute("DELETE FROM batch_parts WHERE batch_key = ?;", (batch_key,))
            removed = int(cur.rowcount)
            cur.execute("COMMIT;")
            return removed
        except Exception:
            cur.execute("ROLLBACK;")
            raise

    # ----------------------------------------------------------------- commits
    def commit_epoch_batch(
        self,
        batch_key: str,
        payload_digest: str,
        expected_epoch: int,
        expected_generation: int,
        step: AccumCommitStep,
        storm_verdicts: Sequence[CampStormVerdict] = (),
        camp_keys: Sequence[tuple[str, str, str, int]] = (),
        total_parts: int = 1,
    ) -> CommitLedgerReceipt:
        """Atomically persist one epoch step with idempotency and optimistic fencing."""
        if not batch_key.strip():
            raise ValueError("batch_key must be non-empty")
        now = time.time()
        cur = self._conn.cursor()
        cur.execute("BEGIN IMMEDIATE;")
        try:
            existing = cur.execute(
                "SELECT epoch_id, revision_id, fence_generation, payload_digest, weights_json, voided, "
                "retracted FROM crew_commits WHERE batch_key = ?;",
                (batch_key,),
            ).fetchone()
            if existing is not None:
                if str(existing["payload_digest"]) != payload_digest:
                    raise IdempotencyConflictError(
                        f"batch_key '{batch_key}' already committed with different payload digest"
                    )
                self._assert_commit_not_voided(cur, batch_key, existing)
                holds_cnt = cur.execute(
                    "SELECT COUNT(*) FROM storm_holds WHERE batch_key = ? AND voided = 0;", (batch_key,)
                ).fetchone()[0]
                cur.execute("COMMIT;")
                return CommitLedgerReceipt(
                    batch_key, int(existing["epoch_id"]), int(existing["fence_generation"]),
                    self._parse_weights(existing["weights_json"]), True, int(holds_cnt), int(total_parts),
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
                "INSERT INTO pasture_epochs "
                "(epoch_id, fence_generation, batch_key, weights_json, mean_score, total_active, "
                "reduction_digest, status, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, 'active', ?);",
                (
                    new_epoch, live_gen, batch_key, weights_json, step.reduction_summary.mean_score,
                    step.reduction_summary.total_active, step.reduction_summary.reduction_digest, now,
                ),
            )
            revision_id = int(cur.execute("SELECT last_insert_rowid();").fetchone()[0])
            cur.execute(
                "INSERT INTO crew_commits "
                "(batch_key, epoch_id, revision_id, fence_generation, payload_digest, weights_json, "
                "gradients_json, camp_keys_json, retracted, voided, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, 0, 0, ?);",
                (batch_key, new_epoch, revision_id, live_gen, payload_digest, weights_json, grads_json, camps_json, now),
            )
            holds_recorded = 0
            for verdict in storm_verdicts:
                if verdict.status == "clear":
                    continue
                cur.execute(
                    "INSERT INTO storm_holds "
                    "(batch_key, epoch_id, revision_id, fence_generation, camp_id, valley_id, status, "
                    "attenuation_weight, reason, voided, released_at, created_at) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 0, NULL, ?);",
                    (
                        batch_key, new_epoch, revision_id, live_gen, verdict.camp_id, verdict.valley_id,
                        verdict.status, verdict.attenuation_weight, verdict.reason, now,
                    ),
                )
                holds_recorded += 1
                if verdict.status in _ISOLATION_STATUSES:
                    cur.execute(
                        "INSERT INTO camp_hold_state "
                        "(valley_id, camp_id, crew_id, migration_week, status, attenuation_weight, reason, "
                        "batch_key, epoch_id, revision_id, fence_generation, released_at, updated_at) "
                        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, ?) "
                        "ON CONFLICT(valley_id, camp_id) DO UPDATE SET status = excluded.status, "
                        "attenuation_weight = excluded.attenuation_weight, reason = excluded.reason, "
                        "batch_key = excluded.batch_key, epoch_id = excluded.epoch_id, "
                        "revision_id = excluded.revision_id, fence_generation = excluded.fence_generation, "
                        "crew_id = excluded.crew_id, migration_week = excluded.migration_week, "
                        "released_at = NULL, updated_at = excluded.updated_at;",
                        (
                            verdict.valley_id, verdict.camp_id, verdict.crew_id, verdict.migration_week,
                            verdict.status, verdict.attenuation_weight, verdict.reason, batch_key,
                            new_epoch, revision_id, live_gen, now,
                        ),
                    )
            cur.execute("DELETE FROM batch_parts WHERE batch_key = ?;", (batch_key,))
            cur.execute(
                "UPDATE ledger_head SET current_epoch = ?, current_weights_json = ?, updated_at = ? WHERE id = 1;",
                (new_epoch, weights_json, now),
            )
            cur.execute("COMMIT;")
            return CommitLedgerReceipt(
                batch_key, new_epoch, live_gen, step.updated_weights, False, holds_recorded,
                int(total_parts),
            )
        except Exception:
            cur.execute("ROLLBACK;")
            raise

    def _assert_commit_not_voided(self, cur: sqlite3.Cursor, batch_key: str, commit_row: sqlite3.Row) -> None:
        """Reject replay of a batch no longer on the live checkpoint lineage."""
        if int(commit_row["voided"]) != 0 or int(commit_row["retracted"]) != 0:
            raise VoidedBatchReplayError(
                f"batch_key '{batch_key}' was voided by a rollback/retraction and cannot be replayed"
            )
        revision = cur.execute(
            "SELECT status FROM pasture_epochs WHERE revision_id = ?;", (int(commit_row["revision_id"]),)
        ).fetchone()
        if revision is None or str(revision["status"]) != "active":
            cur.execute("UPDATE crew_commits SET voided = 1 WHERE batch_key = ?;", (batch_key,))
            raise VoidedBatchReplayError(
                f"batch_key '{batch_key}' belongs to a superseded revision and cannot be replayed"
            )

    @staticmethod
    def _void_lineage(
        cur: sqlite3.Cursor, min_epoch: int, now: float
    ) -> tuple[int, ...]:
        """Mark every active epoch at/above ``min_epoch`` as rolled back and void its commits/holds."""
        inv_rows = cur.execute(
            "SELECT DISTINCT epoch_id FROM pasture_epochs WHERE epoch_id >= ? AND status = 'active' "
            "ORDER BY epoch_id ASC;",
            (int(min_epoch),),
        ).fetchall()
        invalidated = tuple(int(r["epoch_id"]) for r in inv_rows)
        if not invalidated:
            return ()
        hold_rows = cur.execute(
            "SELECT DISTINCT h.valley_id, h.camp_id FROM storm_holds h "
            "JOIN pasture_epochs e ON e.revision_id = h.revision_id "
            "WHERE h.voided = 0 AND e.epoch_id >= ?;",
            (int(min_epoch),),
        ).fetchall()
        cur.execute(
            "UPDATE pasture_epochs SET status = 'rolled_back' WHERE epoch_id >= ?;", (int(min_epoch),)
        )
        cur.execute("UPDATE crew_commits SET voided = 1 WHERE epoch_id >= ?;", (int(min_epoch),))
        cur.execute(
            "UPDATE storm_holds SET voided = 1 WHERE revision_id IN "
            "(SELECT revision_id FROM pasture_epochs WHERE epoch_id >= ?);",
            (int(min_epoch),),
        )
        # Staged parts tagged with an epoch/generation that no longer matches the live
        # head can never be safely resumed; drop them so a restart never replays stale work.
        head_row = cur.execute("SELECT fence_generation FROM ledger_head WHERE id = 1;").fetchone()
        live_gen = int(head_row["fence_generation"]) if head_row else 0
        cur.execute(
            "DELETE FROM batch_parts WHERE expected_epoch >= ? OR expected_generation != ?;",
            (int(min_epoch), live_gen),
        )
        # Isolation state must follow the surviving lineage; reconcile only touched camps
        # so a 100-epoch rollback stays O(camps with holds) rather than O(all rows).
        PastureCheckpointRepo._recompute_hold_state(
            cur, ((str(r["valley_id"]), str(r["camp_id"])) for r in hold_rows), now
        )
        return invalidated

    def rollback_to_epoch(self, target_epoch: int, reason: str = "operator_rollback") -> RollbackReceipt:
        """Roll back the ledger to target_epoch and advance fence_generation to isolate stale workers."""
        now = time.time()
        cur = self._conn.cursor()
        cur.execute("BEGIN IMMEDIATE;")
        try:
            head = cur.execute("SELECT current_epoch, fence_generation FROM ledger_head WHERE id = 1;").fetchone()
            prev_epoch, old_gen = int(head["current_epoch"]), int(head["fence_generation"])
            target = cur.execute(
                "SELECT revision_id, weights_json, batch_key FROM pasture_epochs WHERE epoch_id = ? "
                "ORDER BY revision_id DESC LIMIT 1;",
                (int(target_epoch),),
            ).fetchone()
            if target is None or target_epoch > prev_epoch or target_epoch < 0:
                raise ValueError(f"Cannot roll back to epoch {target_epoch} from live epoch {prev_epoch}")

            invalidated = self._void_lineage(cur, int(target_epoch) + 1, now)
            new_gen = old_gen + 1
            restored_json = str(target["weights_json"])
            cur.execute(
                "INSERT INTO pasture_epochs "
                "(epoch_id, fence_generation, batch_key, weights_json, mean_score, total_active, "
                "reduction_digest, status, created_at) "
                "SELECT ?, ?, batch_key, weights_json, mean_score, total_active, reduction_digest, "
                "'active', ? FROM pasture_epochs WHERE revision_id = ?;",
                (int(target_epoch), new_gen, now, int(target["revision_id"])),
            )
            cur.execute(
                "UPDATE ledger_head SET current_epoch = ?, fence_generation = ?, current_weights_json = ?, "
                "updated_at = ? WHERE id = 1;",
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
                "SELECT epoch_id, revision_id, retracted FROM crew_commits WHERE batch_key = ?;", (batch_key,)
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
                "SELECT revision_id, weights_json FROM pasture_epochs WHERE epoch_id = ? "
                "ORDER BY revision_id DESC LIMIT 1;",
                (restore_epoch,),
            ).fetchone()
            if restore_row is None:
                raise RuntimeError(f"Missing checkpoint epoch {restore_epoch} for retraction")
            # Void the retracted lineage first, then append the restored active revision and its audit event.
            self._void_lineage(cur, retracted_epoch, now)
            new_gen = int(head["fence_generation"]) + 1
            restored_json = str(restore_row["weights_json"])
            cur.execute("UPDATE crew_commits SET retracted = 1, voided = 1 WHERE batch_key = ?;", (batch_key,))
            cur.execute(
                "INSERT INTO pasture_epochs "
                "(epoch_id, fence_generation, batch_key, weights_json, mean_score, total_active, "
                "reduction_digest, status, created_at) "
                "SELECT ?, ?, batch_key, weights_json, mean_score, total_active, reduction_digest, "
                "'active', ? FROM pasture_epochs WHERE revision_id = ?;",
                (restore_epoch, new_gen, now, int(restore_row["revision_id"])),
            )
            restored_revision = int(cur.execute("SELECT last_insert_rowid();").fetchone()[0])
            cur.execute(
                "INSERT INTO storm_holds "
                "(batch_key, epoch_id, revision_id, fence_generation, camp_id, valley_id, status, "
                "attenuation_weight, reason, voided, released_at, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?, 'retracted', 0.0, ?, 0, NULL, ?);",
                (batch_key, retracted_epoch, restored_revision, new_gen, camp_id, valley_id, reason, now),
            )
            # A retraction invalidates any isolation derived from the retracted batch.
            self._recompute_hold_state(cur, ((valley_id, camp_id),), now)
            cur.execute(
                "UPDATE ledger_head SET current_epoch = ?, fence_generation = ?, current_weights_json = ?, "
                "updated_at = ? WHERE id = 1;",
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
