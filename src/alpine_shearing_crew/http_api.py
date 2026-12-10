"""Stdlib ThreadingHTTPServer REST API for alpine shearing crew dispatch ledger."""

from __future__ import annotations

from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import threading
from typing import Any
from urllib.parse import urlparse

from alpine_shearing_crew.crew_match_accum.contracts import EpochFenceViolationError
from alpine_shearing_crew.flock_pasture_in.contracts import PastureCrewPair
from alpine_shearing_crew.pasture_ckpt_repo.contracts import (
    ConcurrencyConflictError,
    IdempotencyConflictError,
    VoidedBatchReplayError,
)
from alpine_shearing_crew.pipeline import AlpineShearingPipeline
from alpine_shearing_crew.storm_window_fence.contracts import StaleEpochFenceError

API_ROUTES: tuple[dict[str, str], ...] = (
    {"method": "GET", "path": "/healthz", "summary": "Liveness and live epoch probe"},
    {"method": "GET", "path": "/routes", "summary": "List available HTTP routes"},
    {"method": "GET", "path": "/api/v1/shearing/epochs", "summary": "Inspect live head, versions, holds"},
    {"method": "POST", "path": "/api/v1/shearing/commit", "summary": "Commit a fenced candidate batch"},
    {"method": "POST", "path": "/api/v1/shearing/stage", "summary": "Stage one part of a resumable batch"},
    {"method": "POST", "path": "/api/v1/shearing/rollback", "summary": "Roll back ledger and advance fence"},
    {"method": "POST", "path": "/api/v1/shearing/retract", "summary": "Retract late-invalidated camp commit"},
    {"method": "POST", "path": "/api/v1/shearing/holds/release", "summary": "Confirm a camp isolation release"},
)


class ShearingHTTPRouter:
    """Thread-safe JSON dispatcher decoupling route logic from socket I/O."""

    def __init__(self, pipeline: AlpineShearingPipeline) -> None:
        self.pipeline = pipeline
        self._lock = threading.Lock()

    def dispatch(self, method: str, raw_path: str, body: bytes = b"") -> tuple[int, dict[str, Any]]:
        path = urlparse(raw_path).path.rstrip("/") or "/"
        verb = method.upper()
        if verb == "GET" and path == "/healthz":
            with self._lock:
                head = self.pipeline.repo.get_live_head()
            return HTTPStatus.OK, {
                "status": "ok", "service": "alpine_shearing_crew",
                "epoch_id": head.epoch_id, "fence_generation": head.fence_generation,
            }
        if verb == "GET" and path == "/routes":
            return HTTPStatus.OK, {"routes": list(API_ROUTES)}
        if verb == "GET" and path == "/api/v1/shearing/epochs":
            with self._lock:
                return HTTPStatus.OK, self.pipeline.list_epochs_summary()
        if verb == "POST" and path in {
            "/api/v1/shearing/commit", "/api/v1/shearing/stage", "/api/v1/shearing/rollback",
            "/api/v1/shearing/retract", "/api/v1/shearing/holds/release",
        }:
            try:
                payload = json.loads(body.decode("utf-8") or "{}")
                if not isinstance(payload, dict):
                    return HTTPStatus.BAD_REQUEST, {"error": "JSON body must be an object"}
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                return HTTPStatus.BAD_REQUEST, {"error": f"Invalid JSON payload: {exc}"}
            with self._lock:
                return self._handle_post(path, payload)
        return HTTPStatus.NOT_FOUND, {"error": f"No route for {verb} {path}"}

    def _handle_post(self, path: str, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        try:
            if path == "/api/v1/shearing/commit":
                batch_key = str(payload.get("batch_key", "")).strip()
                raw_rows = payload.get("records")
                if not batch_key or not isinstance(raw_rows, list) or not raw_rows:
                    return HTTPStatus.BAD_REQUEST, {"error": "batch_key and non-empty records are required"}
                records = tuple(PastureCrewPair.from_dict(row) for row in raw_rows)
                exp_ep, exp_gen = payload.get("expected_epoch"), payload.get("expected_generation")
                result = self.pipeline.commit_dispatch_batch(
                    batch_key, records, int(payload.get("cutoff_week", 30)),
                    int(payload.get("micro_batch_size", 3)),
                    None if exp_ep is None else int(exp_ep),
                    None if exp_gen is None else int(exp_gen),
                    max(1, int(payload.get("total_parts", 1))),
                )
                return HTTPStatus.OK, result
            if path == "/api/v1/shearing/stage":
                batch_key = str(payload.get("batch_key", "")).strip()
                raw_rows = payload.get("records")
                if not batch_key or not isinstance(raw_rows, list) or not raw_rows:
                    return HTTPStatus.BAD_REQUEST, {"error": "batch_key and non-empty records are required"}
                if "part_index" not in payload or "total_parts" not in payload:
                    return HTTPStatus.BAD_REQUEST, {"error": "part_index and total_parts are required"}
                records = tuple(PastureCrewPair.from_dict(row) for row in raw_rows)
                exp_ep, exp_gen = payload.get("expected_epoch"), payload.get("expected_generation")
                return HTTPStatus.OK, self.pipeline.stage_dispatch_part(
                    batch_key, int(payload["part_index"]), int(payload["total_parts"]), records,
                    int(payload.get("cutoff_week", 30)), int(payload.get("micro_batch_size", 3)),
                    None if exp_ep is None else int(exp_ep),
                    None if exp_gen is None else int(exp_gen),
                )
            if path == "/api/v1/shearing/rollback":
                if "target_epoch" not in payload:
                    return HTTPStatus.BAD_REQUEST, {"error": "target_epoch is required"}
                return HTTPStatus.OK, self.pipeline.rollback_epoch(
                    int(payload["target_epoch"]), str(payload.get("reason", "http_rollback"))
                )
            if path == "/api/v1/shearing/retract":
                batch_key, camp_id = str(payload.get("batch_key", "")).strip(), str(payload.get("camp_id", "")).strip()
                if not batch_key or not camp_id:
                    return HTTPStatus.BAD_REQUEST, {"error": "batch_key and camp_id are required"}
                return HTTPStatus.OK, self.pipeline.retract_camp(
                    batch_key, camp_id,
                    str(payload.get("valley_id", "unknown_valley")),
                    str(payload.get("reason", "http_retraction")),
                )
            if path == "/api/v1/shearing/holds/release":
                camp_id = str(payload.get("camp_id", "")).strip()
                if not camp_id:
                    return HTTPStatus.BAD_REQUEST, {"error": "camp_id is required"}
                valley = payload.get("valley_id")
                return HTTPStatus.OK, self.pipeline.release_camp_isolation(
                    camp_id, None if valley is None else str(valley),
                    str(payload.get("reason", "operator_confirmed_release")),
                )
        except VoidedBatchReplayError as exc:
            return HTTPStatus.CONFLICT, {"error": str(exc), "voided_batch": True}
        except (StaleEpochFenceError, EpochFenceViolationError, ConcurrencyConflictError, IdempotencyConflictError) as exc:
            return HTTPStatus.CONFLICT, {"error": str(exc)}
        except KeyError as exc:
            return HTTPStatus.NOT_FOUND, {"error": str(exc)}
        except (ValueError, TypeError) as exc:
            return HTTPStatus.BAD_REQUEST, {"error": str(exc)}
        return HTTPStatus.NOT_FOUND, {"error": f"Unhandled path {path}"}


def create_http_server(host: str, port: int, pipeline: AlpineShearingPipeline) -> ThreadingHTTPServer:
    """Instantiate a ThreadingHTTPServer bound to the given host and port."""
    router = ShearingHTTPRouter(pipeline)

    class ShearingRequestHandler(BaseHTTPRequestHandler):
        def _send_json(self, status_code: int, payload: dict[str, Any]) -> None:
            encoded = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(int(status_code))
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

        def do_GET(self) -> None:
            status, payload = router.dispatch("GET", self.path)
            self._send_json(status, payload)

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            raw_body = self.rfile.read(length) if length > 0 else b""
            status, payload = router.dispatch("POST", self.path, raw_body)
            self._send_json(status, payload)

        def log_message(self, format: str, *args: Any) -> None:
            return

    return ThreadingHTTPServer((host, port), ShearingRequestHandler)
