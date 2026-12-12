"""Streaming event logger for API calls explicitly forwarded by the runner.

The current matrix runner forwards judge calls. Native optimizer adapters
consume their ``CallResult`` internally, and DSPy batch compilers do not use
this gateway, so optimizer-call response telemetry is not yet present here.
Each manifest records that limitation explicitly; judge aggregates can be
rebuilt from this file without implying optimizer-call coverage.

Schema (per §R13 + §R5.5.F):

  • Identity: run_id, iter_idx, role ("judge" | "optimizer"), convo_id
    (judge only), policy_version
  • Request: model_id, request_messages_sha
  • Route: endpoint_kind, route_used, failover_tier_index/round, and nullable
    provider_returned (with legacy `provider` alias)
  • Response: response_id, model_returned, system_fingerprint, raw_content,
    finish_reason, parse_ok, parse_error
  • Tokens: prompt_tokens, completion_tokens, cached_tokens,
    reasoning_tokens, cost_usd
  • Timing: latency_ms, retry_count
  • Misc: ts (UTC ISO 8601)

The logger writes synchronously and flushes per-line so a crashed run
still produces a complete record up to the failure point. Thread-safe
via a `threading.Lock`.
"""
from __future__ import annotations

import hashlib
import json
import threading
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def messages_sha(messages: list[dict]) -> str:
    """Stable hash of a chat-messages list, for cache-key + dedup forensics."""
    canonical = json.dumps(
        messages,
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
    )
    return "sha256:" + hashlib.sha256(canonical.encode("utf-8")).hexdigest()


@dataclass
class EventRecord:
    """One row in events.jsonl. Construct via `EventRecord.from_call_result(...)`
    or by populating fields directly for non-API events (e.g., test-eval).
    """

    # Identity
    run_uuid: str
    experiment_id: str
    iter_idx: int                      # 0 = baseline / seed; 1..N = optimization iters; -1 = final test eval
    role: str                          # "judge" | "optimizer"
    phase: str                         # e.g. "optimizer_input_minibatch" | "minibatch" | "regression" | "test"
    policy_version: str                # e.g. "v003" or "seed_a"
    convo_id: str | None = None        # judge calls only; None for optimizer calls
    ts: str = field(default_factory=_utc_now_iso)

    # Request
    model_id: str = ""
    request_messages_sha: str | None = None

    # Actual route / returned provider (never infer returned provider from request)
    endpoint_kind: str | None = None
    route_used: str | None = None
    failover_tier_index: int | None = None
    failover_round: int | None = None
    provider_returned: str | None = None
    provider: str | None = None       # backward-compatible alias of provider_returned

    # Response
    response_id: str | None = None
    model_returned: str | None = None
    system_fingerprint: str | None = None
    raw_content: str = ""
    finish_reason: str | None = None
    parse_ok: bool | None = None
    parse_error: str | None = None

    # Tokens & cost
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    cached_tokens: int | None = None
    reasoning_tokens: int | None = None
    cost_usd: float | None = None

    # Timing
    latency_ms: float | None = None
    retry_count: int = 0

    # For judge events: the predicted + gold labels (optional but useful)
    pred_category: str | None = None
    gold_category: str | None = None

    def to_dict(self) -> dict:
        return asdict(self)


class EventLogger:
    """Append-mode JSONL writer. Thread-safe; flushes per-line.

    Use as a context manager:
        with EventLogger(run_dir) as logger:
            logger.log(record)
    """

    def __init__(self, run_dir: Path):
        self.path = run_dir / "events.jsonl"
        self._fh = open(self.path, "a", encoding="utf-8", buffering=1)  # line-buffered
        self._lock = threading.Lock()
        self._n_events = 0

    def log(self, record: EventRecord) -> None:
        line = json.dumps(record.to_dict(), ensure_ascii=False, default=str)
        with self._lock:
            self._fh.write(line + "\n")
            # buffering=1 already line-buffers; flush is belt-and-suspenders for crashes
            self._fh.flush()
            self._n_events += 1

    def log_raw(self, payload: dict[str, Any]) -> None:
        """Escape hatch for events that don't fit `EventRecord` (e.g., harness
        meta-events). Prefer `log(EventRecord)` for normal API calls."""
        line = json.dumps(payload, ensure_ascii=False, default=str)
        with self._lock:
            self._fh.write(line + "\n")
            self._fh.flush()
            self._n_events += 1

    @property
    def n_events(self) -> int:
        return self._n_events

    def close(self) -> None:
        if not self._fh.closed:
            self._fh.flush()
            self._fh.close()

    def __enter__(self) -> EventLogger:
        return self

    def __exit__(self, *exc) -> None:
        self.close()
