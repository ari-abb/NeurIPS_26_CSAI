"""Run-directory creation with collision guard.

This is the FIRST line of defense against cross-cell artifact contamination
(memory leakage being the most consequential — see §R7 and the C3 task).

`create_run_dir` uses `mkdir(exist_ok=False)` so that if the run_dir path
already exists (because the UUID collided, or because someone passed a
deterministic UUID for resume but the previous run is still there), we
fail loudly via `FileExistsError` instead of silently corrupting the
previous run's logs.
"""
from __future__ import annotations

from pathlib import Path

from .identity import RunIdentity


def create_run_dir(identity: RunIdentity, data_base: Path) -> Path:
    """Create the per-cell run directory and its `policies/` subdir.

    Raises:
        FileExistsError: if the target directory already exists. This is
            the path-uniqueness guard — see module docstring.

    Returns:
        The created run directory path.
    """
    run_dir = identity.run_dir(data_base)
    # Ensure the experiment's runs/ parent exists; mkdir handles the rest
    run_dir.parent.mkdir(parents=True, exist_ok=True)
    # The actual run dir MUST be fresh. exist_ok=False enforces this.
    run_dir.mkdir(exist_ok=False)
    (run_dir / "policies").mkdir()
    return run_dir
