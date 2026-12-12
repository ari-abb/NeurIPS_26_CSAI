"""Per-run manifest sidecar → manifest.yaml.

A one-shot summary written at run end (and updated incrementally during
the run for resume-after-crash support). The schema is locked so the
final_scores.csv aggregator (E2) can read every cell with the same code.

Fields (per §R5.5.F + §R13):

  Identity:
    experiment_id, judge_id, optimizer_id, optimizer_llm, seed_label,
    random_seed (historical repeat-axis identity), repeat_id,
    effective_seed_control, run_uuid, git_sha, started_utc, ended_utc

  Config snapshot:
    config_yaml + config_sha256 (secret-free allow-listed run config)
    splits_hash + regression_artifact_hash + selected minibatch hashes
    env_hash (uv.lock SHA-256)
    git_sha, git_dirty, git_diff_sha256, git_status_sha256,
    source_tree_sha256 (current executable Python source)
    Live-run gate: executable source/baseline prompts/lock files must be clean
    at a known git_sha; hashes detect drift but are not a reconstructable patch.

  Convergence / execution semantics:
    global_iteration_ceiling_requested (CLI ceiling shared by the matrix)
    max_iterations_planned (method-aware plan: baseline 0, batch <=1)
    optimization_iterations_scheduled (after baseline/batch adaptation)
    optimization_iterations_effective (successfully completed optimizer steps)
    optimizer_propose_calls_effective, emitted_policy_candidates_effective
    optimizer_propose_calls_count_status (runner-observed outer calls)
    optimizer_llm_rollouts_effective / optimizer_api_calls_effective
      (null when adapter/provider telemetry is absent)
    optimizer_call_telemetry_status (explicit known coverage limitation)
    best_iteration   (argmax regression_f1 across history)
    iters_to_stagnation (first iter where rolling-8 best stopped improving)
    best_policy_ref     (path to the emitted policy YAML)
    best_regression_f1

  Final test eval (filled in by the test-eval step at end of run):
    final_test_f1_macro_4class, final_test_f1_binary, final_test_accuracy
    final_test_f1_per_class (dict)
    final_test_confusion_4x4_json (serialized 4×4 list-of-lists)
    obvious/evasive slice F1, accuracy, and counts

  Rollup:
    observed judge-call tokens/cost, total_wall_clock_sec, parse_failure_rate;
    no complete optimizer-call total is claimed until adapters forward telemetry
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

from ruamel.yaml import YAML

_yaml = YAML(typ="rt")
_yaml.default_flow_style = False
_yaml.indent(mapping=2, sequence=4, offset=2)


class RunSidecar:
    """Mutable manifest accumulator. Call `update(**fields)` whenever new
    info lands; call `flush()` to write to disk. `flush()` is idempotent and
    safe to call repeatedly (e.g., at every iter end).
    """

    def __init__(self, run_dir: Path):
        self.path = run_dir / "manifest.yaml"
        self._data: dict[str, Any] = {}

    def update(self, **fields: Any) -> None:
        """Merge fields into the manifest. Pass nested dicts to overwrite
        sub-sections wholesale; use `update_section` for additive merging."""
        self._data.update(fields)

    def update_section(self, section: str, **fields: Any) -> None:
        """Additive merge into a named sub-section. Useful for accumulating
        metrics across iter ends without clobbering earlier writes."""
        if section not in self._data or not isinstance(self._data[section], dict):
            self._data[section] = {}
        self._data[section].update(fields)

    def get(self, key: str, default: Any = None) -> Any:
        return self._data.get(key, default)

    def flush(self) -> None:
        """Atomic-ish write: write to .tmp, then rename. Prevents a crash
        mid-write from leaving a half-written manifest.yaml."""
        tmp_path = self.path.with_suffix(".yaml.tmp")
        with open(tmp_path, "w", encoding="utf-8") as f:
            _yaml.dump(self._data, f)
        tmp_path.replace(self.path)

    def as_dict(self) -> dict[str, Any]:
        """Return a snapshot of the current state. Useful for tests."""
        return dict(self._data)
