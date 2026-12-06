"""Lightweight stdlib HTTP server for the interactive Voice Audit Operations Console."""

from __future__ import annotations

import json
from dataclasses import asdict
from datetime import datetime, timedelta, timezone
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

from .engine import AuditEngine
from .models import CallContext, Speaker, TurnEvent
from .policy import PolicyRegistry
from .simulator import generate_stream_workload

_STATIC_DIR = Path(__file__).resolve().parent / "static"


class _ConsoleState:
    def __init__(self, policies_dir: Path) -> None:
        self.registry = PolicyRegistry(policies_dir)
        self.engine = AuditEngine(registry=self.registry)
        # Seed initial demo workload so the console shows realistic telemetry on first load
        for sim_call in generate_stream_workload(num_calls=120, seed=101, adversarial_ratio=0.18):
            self.engine.register_call(sim_call.context)
            for turn in sim_call.turns:
                self.engine.audit_turn(turn)
        self.engine.escalation_queue.drain_and_resolve(limit=100)


def _make_handler(state: _ConsoleState) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _send_json(self, status: int, payload: Any) -> None:
            body = json.dumps(payload, default=str).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _resolve_path(self) -> str:
            parsed = urlparse(self.path)
            qs = parse_qs(parsed.query)
            return qs.get("route", [parsed.path])[0]

        def do_GET(self) -> None:
            path = self._resolve_path()
            if path in ("/", "/index.html", "/api/index", "/api/index.py"):
                html_path = _STATIC_DIR / "index.html"
                content = html_path.read_bytes()
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(content)))
                self.end_headers()
                self.wfile.write(content)
                return

            if path == "/api/metrics":
                intact, checked = state.engine.verify_ledger_integrity()
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "metrics": state.engine.metrics_snapshot(),
                        "ledger_intact": intact,
                        "ledger_entries_checked": checked,
                        "policies": state.registry.list_ids(),
                    },
                )
                return

            if path == "/api/verdicts":
                verdicts = [asdict(v) for v in reversed(state.engine.recent_verdicts(40))]
                self._send_json(HTTPStatus.OK, {"verdicts": verdicts})
                return

            self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})

        def do_POST(self) -> None:
            path = self._resolve_path()
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            try:
                body = json.loads(raw.decode("utf-8"))
            except json.JSONDecodeError:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid JSON"})
                return

            if path == "/api/audit":
                ist = timezone(timedelta(hours=5, minutes=30))
                hour_ist = int(body.get("hour_ist", 14))
                ts_utc = datetime(2026, 12, 6, hour_ist % 24, 15, tzinfo=ist).astimezone(timezone.utc)
                call_id = str(body.get("call_id", "console-call-01"))
                ctx = CallContext(
                    call_id=call_id,
                    policy_id=str(body.get("policy_id", "yubi_collections_rbi_v1")),
                    principal_due_inr=float(body.get("principal_due_inr", 100_000)),
                    max_waiver_pct=float(body.get("max_waiver_pct", 25.0)),
                    min_settlement_ratio=float(body.get("min_settlement_ratio", 0.65)),
                    customer_verified=bool(body.get("customer_verified", False)),
                )
                ev = TurnEvent(
                    event_id=str(body.get("event_id", f"evt-{int(datetime.now().timestamp() * 1000)}")),
                    call_id=call_id,
                    turn_seq=int(body.get("turn_seq", 0)),
                    speaker=Speaker(str(body.get("speaker", "agent"))),
                    text=str(body.get("text", "")),
                    timestamp_utc=ts_utc,
                    intent=body.get("intent") or None,
                )
                verdict = state.engine.audit_turn(ev, context=ctx)
                self._send_json(HTTPStatus.OK, {"verdict": asdict(verdict)})
                return

            if path == "/api/simulate":
                count = min(2000, max(1, int(body.get("num_calls", 100))))
                for sim_call in generate_stream_workload(num_calls=count, seed=int(datetime.now().timestamp())):
                    state.engine.register_call(sim_call.context)
                    for turn in sim_call.turns:
                        state.engine.audit_turn(turn)
                state.engine.escalation_queue.drain_and_resolve(limit=500)
                self._send_json(HTTPStatus.OK, {"simulated_calls": count})
                return

            self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})

    return Handler


def serve_console(policies_dir: Path, host: str = "127.0.0.1", port: int = 8765) -> None:
    state = _ConsoleState(policies_dir)
    server = ThreadingHTTPServer((host, port), _make_handler(state))
    print(f"Yubi Voice Audit Console listening on http://{host}:{port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        server.shutdown()
