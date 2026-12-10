"""Command-line entry point for alpine shearing crew dispatch alignment."""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Sequence

from alpine_shearing_crew.http_api import create_http_server
from alpine_shearing_crew.pipeline import AlpineShearingPipeline


def build_parser() -> argparse.ArgumentParser:
    """Construct CLI parser with demo, bench, fault-replay, and serve subcommands."""
    parser = argparse.ArgumentParser(
        prog="alpine_shearing_crew",
        description="Alpine pasture shearing crew dispatch gradient alignment and parity CLI",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_demo = sub.add_parser("demo", help="Run end-to-end diagnostic demo and print JSON")
    p_demo.add_argument("--dataset", default=None, help="Optional pasture dataset JSON path")
    p_demo.add_argument("--db", default=":memory:", help="SQLite ledger path")

    p_bench = sub.add_parser("bench", help="Benchmark throughput, p95 latency, and memory")
    p_bench.add_argument("--items", type=int, default=240, help="Records per batch")
    p_bench.add_argument("--batches", type=int, default=8, help="Number of epochs to commit")
    p_bench.add_argument("--db", default=":memory:", help="SQLite ledger path")

    p_fault = sub.add_parser(
        "fault-replay",
        help="Verify single/micro/full/shuffled/sharded/padded parity and fault recovery",
    )
    p_fault.add_argument("--dataset", default=None, help="Optional pasture dataset JSON path")

    p_serve = sub.add_parser("serve", help="Start stdlib ThreadingHTTPServer REST API")
    p_serve.add_argument("--host", default="127.0.0.1", help="Bind host")
    p_serve.add_argument("--port", type=int, default=8080, help="Bind port")
    p_serve.add_argument(
        "--db",
        default=os.environ.get("ALPINE_SHEARING_DB", ":memory:"),
        help="SQLite WAL database path",
    )
    return parser


def run_cli(argv: Sequence[str] | None = None) -> tuple[int, dict | None]:
    """Execute CLI command and return (exit_code, payload_dict)."""
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.command == "demo":
        pipe = AlpineShearingPipeline(db_path=args.db)
        try:
            payload = pipe.run_demo(dataset_path=args.dataset)
        finally:
            pipe.close()
        return 0, payload

    if args.command == "bench":
        pipe = AlpineShearingPipeline(db_path=args.db)
        try:
            payload = pipe.run_bench(items=args.items, batches=args.batches)
        finally:
            pipe.close()
        return 0, payload

    if args.command == "fault-replay":
        pipe = AlpineShearingPipeline(db_path=":memory:")
        try:
            payload = pipe.run_fault_replay(dataset_path=args.dataset)
        finally:
            pipe.close()
        exit_code = 0 if payload.get("overall_passed") else 1
        return exit_code, payload

    if args.command == "serve":
        pipe = AlpineShearingPipeline(db_path=args.db)
        server = create_http_server(args.host, args.port, pipe)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.server_close()
            pipe.close()
        return 0, None

    return 2, {"error": f"Unknown command: {args.command}"}


def main(argv: Sequence[str] | None = None) -> int:
    code, payload = run_cli(argv)
    if payload is not None:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    return code


if __name__ == "__main__":
    sys.exit(main())
