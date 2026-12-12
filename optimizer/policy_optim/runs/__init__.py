"""Per-cell run scaffolding: identity, directories, and the three loggers.

Public API:
  • RunIdentity, RunIdentity.new(...)
  • create_run_dir(identity, data_base) → Path  (path-collision guard inside)
  • EventLogger, EventRecord, messages_sha
  • IterationLogger, IterationRecord
  • RunSidecar
  • RunRecorder (bundles all three)
"""
from .event_logger import EventLogger, EventRecord, messages_sha
from .identity import RunIdentity
from .iteration_logger import IterationLogger, IterationRecord
from .recorder import RunRecorder
from .run_dir import create_run_dir
from .sidecar import RunSidecar

__all__ = [
    "EventLogger",
    "EventRecord",
    "IterationLogger",
    "IterationRecord",
    "RunIdentity",
    "RunRecorder",
    "RunSidecar",
    "create_run_dir",
    "messages_sha",
]
