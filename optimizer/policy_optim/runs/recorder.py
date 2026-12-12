"""High-level RunRecorder — bundles EventLogger + IterationLogger + RunSidecar.

The iteration runner uses this single object instead of juggling three.
It's a context manager that flushes/closes all three on exit, so even an
exception leaves a complete (up to the failure point) artifact set on disk.

Usage:
    identity = RunIdentity.new(...)
    run_dir = create_run_dir(identity, data_base)
    with RunRecorder(run_dir, identity) as rec:
        rec.sidecar.update(started_utc=..., git_sha=...)
        for iter_idx in range(max_iters):
            ...
            rec.events.log(event_record)
            rec.iterations.log(iter_record)
            rec.iterations.flush()
            rec.sidecar.flush()
        rec.sidecar.update(ended_utc=..., final_test_f1_macro=...)
"""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

from .event_logger import EventLogger
from .identity import RunIdentity
from .iteration_logger import IterationLogger
from .sidecar import RunSidecar


class RunRecorder:
    """Bundle of the three per-run loggers."""

    def __init__(self, run_dir: Path, identity: RunIdentity):
        self.run_dir = run_dir
        self.identity = identity
        self.events = EventLogger(run_dir)
        self.iterations = IterationLogger(run_dir)
        self.sidecar = RunSidecar(run_dir)
        # Seed the manifest with identity so it's always present
        self.sidecar.update(**identity.to_dict())

    def flush_all(self) -> None:
        """Best-effort flush of all three. Safe to call multiple times."""
        self.iterations.flush()
        self.sidecar.flush()
        # EventLogger flushes per-line, no additional flush needed

    def close(self) -> None:
        """Final flush + close. Idempotent."""
        try:
            self.flush_all()
        finally:
            self.events.close()

    def __enter__(self) -> RunRecorder:
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        if exc_type is not None:
            # Retain only the exception class: enough to distinguish failure
            # modes without persisting exception messages that may contain
            # request content, provider payloads, or credentials.
            self.sidecar.update(
                run_status="failed",
                ended_utc=datetime.now(timezone.utc).strftime(
                    "%Y-%m-%dT%H:%M:%S.%fZ"
                ),
                exception_type=exc_type.__name__,
            )
        self.close()
