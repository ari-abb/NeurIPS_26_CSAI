"""Mini-matrix runner (smoke run by default; matrix-slice flags run full cells).

End-to-end pipeline validation against real OpenRouter calls. Runs:

  1 judge (llama_4_scout — fastest on Groq, ~0.5s/call)
  × 2 optimizers (OPRO with N=8 canonical, APO+memory with N=1)
  × 1 repeat-axis value
  × an explicitly supplied iteration ceiling (small for a smoke run)

What this validates (and what would silently break in the main matrix without):

  • RunIdentity + create_run_dir + PromptRegistry + RunRecorder lifecycle
    against the actual on-disk artifact layout
  • OPRO's canonical 8-candidate sampling end-to-end (8 optimizer calls
    + 8 × minibatch judge calls per iter — the expensive cell)
  • APO+memory's loader contract + memory persistence + memory_window
    threading through OptimizerInput across iters
  • Pydantic validation of OptimizerOutput on real LLM responses
    (strict json_schema mode for APO+memory; free-text parse for OPRO)
  • Per-cell metrics computation (4-class macro/per-class/binary +
    confusion) on real judge predictions
  • Runtime R7 + R8 invariant checks
  • The validate_optimizer_input rubric + regression scanners
  • Final test eval path (best-policy → test set)

Illustrative planning estimate at n_iters=3, test_subset=50 (adapter-contract budgets,
not retained effective optimizer-call telemetry):
  OPRO cell:  3 × (36 + 8×36 + 30) = ~1100 judge calls + 24 optimizer calls
  APO  cell:  3 × (36 + 1×36 + 30) = ~300 judge calls + 3 optimizer calls
  Test eval:  2 × 50 = 100 judge calls
  Total: ~1500 judge calls + 27 optimizer calls ≈ $0.25

USAGE (the source, destination, methods, and iteration ceiling are explicit):
  python scripts/run_mini_matrix.py \\
      --experiment-id exp_pilot \\
      --smoke-experiment-id exp_smoke_20260821T120000Z \\
      --optimizers apo opro --n-iters 3

OUTPUT: per-cell artifacts under
  data/<smoke-experiment-id>/runs/<cell_dir>/

Exit 0 on success; 1 on any cell failure.

IMPORTANT: the runner does not retain complete judge-attempt, native-optimizer,
candidate-scoring, or DSPy-internal call telemetry. The archived runs reflect
that limit, and any re-run made with this script will too.
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import io
import json
import os
import re
import subprocess
import sys
import time
import traceback
from pathlib import Path

import pandas as pd
from ruamel.yaml import YAML

# Release layout adaptation (research repo: parents[2] / "3_prompt_optimization").
_PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_PROJECT_ROOT / "optimizer"))

from policy_optim.data.invariants import (  # noqa: E402
    check_E1_best_policy_exists,
    check_E2_best_is_argmax,
    check_E3_test_eval_uses_test_split,
    check_E4_test_not_in_prior_phases,
    check_R1_R2_optimizer_input_in_minibatch,
    check_R3_no_regression_leak_to_optimizer,
    check_R4_no_test_leak_to_optimizer,
    check_R5_memory_clean,
    check_R7_apo_memory_starts_empty,
    check_R8_no_regression_in_memory,
    sha256_file,
)
from policy_optim.judge import build_judge  # noqa: E402
from policy_optim.optimizers import (  # noqa: E402
    APOMemoryOptimizer,
    GEPAWrapper,
    MIPROv2Wrapper,
    MemoryEntry,
    MinibatchExample,
    OPROOptimizer,
    Optimizer,
    OptimizerInput,
    TextGradOptimizer,
    validate_optimizer_input,
)
from policy_optim.prompts import PromptRegistry  # noqa: E402
from policy_optim.runner import (  # noqa: E402
    make_minibatch_examples,
    make_score_fn,
    run_judge_on_examples,
)
from policy_optim.runs import (  # noqa: E402
    EventRecord,
    IterationRecord,
    RunIdentity,
    RunRecorder,
    create_run_dir,
)

yaml = YAML(typ="safe")

# ---------------------------------------------------------------------------
# Smoke config (overridable via CLI)
# ---------------------------------------------------------------------------
SMOKE_JUDGE_ID = "llama_4_scout"          # fastest of the three on Groq
SMOKE_OPTIMIZER_LLM_ID = "gpt_oss_20b"
SMOKE_OPTIMIZER_MODEL_ID = "openai/gpt-oss-20b"
SMOKE_RANDOM_SEED = 67
SMOKE_SEED_LABEL = "A"

# LLM id → OpenRouter model_id. Used by the matrix runner to vary the
# optimizer LLM across cells (the gpt-oss-20b vs gpt-oss-120b ablation
# axis in the main matrix).
_LLM_TO_MODEL_ID = {
    "gpt_oss_20b": "openai/gpt-oss-20b",
    "gpt_oss_120b": "openai/gpt-oss-120b",
}


def _task_endpoint_for_judge(judge_id: str) -> tuple[str, str]:
    """Return (task_api_key, task_api_base) for a DSPy batch optimizer's
    TASK LM (= the judge's inference path inside MIPROv2/GEPA).

    All DSPy task-model calls currently use OpenRouter→Groq. This is an
    operational routing choice: historical local-compile sessions encountered
    model-unload failures, but the archived evidence does not establish the
    exact cause or interchangeability between local and cloud inference. The
    proposer/reflection LM is configured separately on OpenRouter.

    For OPRO/APO/TextGrad the judge runs through our own Gateway (the
    safeguard FailoverGateway: OpenRouter→Groq → key1 → key2 → LM Studio →
    Bedrock); this helper is only needed for the DSPy-based batch optimizers,
    whose task-model inference bypasses our Gateway and goes through LiteLLM
    directly. Its requested endpoint/model are persisted in the manifest; DSPy's
    internal per-call response telemetry remains a known limitation.
    """
    return (os.environ["OPENROUTER_API_KEY"], "https://openrouter.ai/api/v1")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _git_sha() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=_PROJECT_ROOT, text=True
        ).strip()
    except Exception:
        return "unknown"


def _sha256_text(value: str) -> str:
    return "sha256:" + hashlib.sha256(value.encode("utf-8")).hexdigest()


def _source_state_provenance() -> dict:
    """Hash the executable source state without persisting patch contents.

    The git hashes are scoped to code and environment files used by this
    runner. Raw diff/status output is hashed in memory and never printed or
    written, preventing accidental disclosure of local contents. A separate
    current-tree content hash covers untracked Python files under the package.
    """
    git_scope = [
        "optimizer/policy_optim",
        "scripts/run_mini_matrix.py",
        "optimizer/prompts/baselines",
        "optimizer/requirements.txt",
    ]
    try:
        status = subprocess.check_output(
            ["git", "status", "--porcelain=v1", "--untracked-files=all", "--", *git_scope],
            cwd=_PROJECT_ROOT,
        )
        diff = subprocess.check_output(
            ["git", "diff", "--binary", "HEAD", "--", *git_scope],
            cwd=_PROJECT_ROOT,
        )
        git_fields = {
            "git_dirty": bool(status),
            "git_status_sha256": "sha256:" + hashlib.sha256(status).hexdigest(),
            "git_diff_sha256": "sha256:" + hashlib.sha256(diff).hexdigest(),
            "git_state_scope": git_scope,
        }
    except Exception:
        git_fields = {
            "git_dirty": None,
            "git_status_sha256": None,
            "git_diff_sha256": None,
            "git_state_scope": git_scope,
        }

    source_paths = sorted(
        (_PROJECT_ROOT / "optimizer" / "policy_optim").rglob("*.py")
    ) + sorted(
        (_PROJECT_ROOT / "optimizer" / "prompts" / "baselines").rglob("*.yaml")
    ) + [_PROJECT_ROOT / "scripts" / "run_mini_matrix.py"]
    source_hasher = hashlib.sha256()
    for path in source_paths:
        relative = path.relative_to(_PROJECT_ROOT).as_posix().encode("utf-8")
        source_hasher.update(relative)
        source_hasher.update(b"\0")
        source_hasher.update(path.read_bytes())
        source_hasher.update(b"\0")
    git_fields["source_tree_sha256"] = "sha256:" + source_hasher.hexdigest()
    return git_fields


def _require_clean_source_state(git_sha: str, source_state: dict) -> None:
    """Gate live execution on a commit-addressable source/config state.

    Hash-only dirty-tree provenance can detect a mismatch but cannot reconstruct
    the executed patch. Refuse live calls unless the executable code, baseline
    prompts, and lock/config files are clean at a known commit.
    """
    if git_sha == "unknown" or source_state.get("git_dirty") is not False:
        raise RuntimeError(
            "LIVE RUN BLOCKED: executable source state is dirty or unknown. "
            "Commit the runner/package/baseline-prompt/environment changes first; "
            "future artifacts require a clean git_sha plus source_tree_sha256."
        )


def _config_yaml_and_hash(config: dict) -> tuple[str, str]:
    """Serialize the allow-listed, secret-free run configuration."""
    serializer = YAML()
    serializer.default_flow_style = False
    stream = io.StringIO()
    serializer.dump(config, stream)
    config_yaml = stream.getvalue()
    return config_yaml, _sha256_text(config_yaml)


def _abort_flag_path(data_base: Path, experiment_id: str) -> Path:
    """The dashboard's abort button writes this file. The matrix runner
    checks for it before starting each cell AND inside each iter loop."""
    return data_base / experiment_id / ".abort"


def _abort_requested(data_base: Path, experiment_id: str) -> bool:
    return _abort_flag_path(data_base, experiment_id).exists()


def _require_new_experiment_output(data_base: Path, experiment_id: str) -> Path:
    """Atomically reserve a fresh experiment directory.

    A new cell UUID prevents file overwrite, but placing new cells inside an
    existing experiment would still blur live-run scope and chronology.  The
    workshop runner therefore has experiment-level no-resume semantics.
    """
    if (
        not experiment_id
        or Path(experiment_id).name != experiment_id
        or experiment_id in {".", ".."}
    ):
        raise ValueError("experiment id must be one non-empty path component")
    data_base.mkdir(parents=True, exist_ok=True)
    destination = data_base / experiment_id
    try:
        destination.mkdir(exist_ok=False)
    except FileExistsError:
        raise FileExistsError(
            f"destination experiment already exists; choose a new id: {destination}"
        ) from None
    return destination


def _write_experiment_status(
    experiment_dir: Path,
    *,
    run_status: str,
    cells_planned: int,
    cells_completed: int = 0,
    cells_failed: int = 0,
    failure_kind: str | None = None,
    exception_type: str | None = None,
    planned_cells: list[dict] | None = None,
) -> None:
    """Atomically update the secret-free experiment-level terminal marker."""
    if run_status not in {"running", "completed", "failed"}:
        raise ValueError(f"invalid experiment status: {run_status}")
    path = experiment_dir / "experiment_status.json"
    existing: dict = {}
    if path.exists():
        try:
            loaded = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                existing = loaded
        except (OSError, json.JSONDecodeError):
            existing = {}
    if planned_cells is None:
        preserved_plan = existing.get("planned_cells")
        if isinstance(preserved_plan, list):
            planned_cells = preserved_plan

    payload = {
        "experiment_id": experiment_dir.name,
        "run_status": run_status,
        "updated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "cells_planned": cells_planned,
        "cells_completed": cells_completed,
        "cells_failed": cells_failed,
    }
    if planned_cells is not None:
        payload["planned_cells"] = planned_cells
    if failure_kind is not None:
        payload["failure_kind"] = failure_kind
    if exception_type is not None:
        payload["exception_type"] = exception_type
    temporary = experiment_dir / ".experiment_status.json.tmp"
    with temporary.open("w", encoding="utf-8") as output:
        json.dump(payload, output, indent=2, sort_keys=True)
        output.write("\n")
    temporary.replace(path)


def _record_unstarted_cell_failure(
    *,
    data_base: Path,
    experiment_id: str,
    judge_id: str,
    optimizer_id: str,
    optimizer_llm_id: str,
    random_seed: int,
    failure_kind: str,
) -> Path:
    """Create a failed manifest for a planned cell stopped before execution."""
    identity = RunIdentity.new(
        experiment_id=experiment_id,
        judge_id=judge_id,
        optimizer_id=optimizer_id,
        optimizer_llm=optimizer_llm_id,
        seed_label=SMOKE_SEED_LABEL,
        random_seed=random_seed,
    )
    run_dir = create_run_dir(identity, data_base)
    with RunRecorder(run_dir, identity) as recorder:
        recorder.sidecar.update(
            run_status="failed",
            failure_kind=failure_kind,
            ended_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            **_repeat_seed_metadata(optimizer_id, random_seed),
        )
    return run_dir


def _record_reserved_cell_initialization_failure(
    *,
    run_dir: Path,
    identity: RunIdentity,
    optimizer_id: str,
    random_seed: int,
    exception_type: str,
) -> None:
    """Terminalize a reserved cell that failed before its recorder opened.

    Only the exception class is retained. Exception messages can contain request
    content, provider payloads, or credentials and must never enter artifacts.
    """
    with RunRecorder(run_dir, identity) as recorder:
        recorder.sidecar.update(
            run_status="failed",
            failure_kind="cell_initialization_exception",
            ended_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            exception_type=exception_type,
            n_events_logged=0,
            n_iterations_logged=0,
            **_repeat_seed_metadata(optimizer_id, random_seed),
        )


def _sum_call_cost(results) -> tuple[int, int, float, int]:
    """Sum prompt_tokens, completion_tokens, cost_usd, parse_failures across
    a list of PerExampleResult objects (which carry the underlying CallResult).

    Used to populate IterationRecord's cost rollup fields. Treats missing
    fields as 0 — OpenRouter populates these for Groq-hosted models today;
    if a provider stops exposing cost we get zero rather than a crash, and
    the per-call events still carry whatever data did arrive.
    """
    pt = ct = pf = 0
    cost = 0.0
    for r in results:
        call = r.raw_judge_result.call if r.raw_judge_result else None
        if call is None:
            continue
        pt += int(getattr(call, "prompt_tokens", 0) or 0)
        ct += int(getattr(call, "completion_tokens", 0) or 0)
        cost += float(getattr(call, "cost_usd", 0.0) or 0.0)
        if not r.judge_parse_ok:
            pf += 1
    return pt, ct, cost, pf


def _iter_cost_kwargs(*result_lists) -> dict:
    """Build IterationRecord cost-rollup kwargs from one or more lists of
    PerExampleResult. Sums across all lists once (vs N×N _sum_call_cost
    calls inline).
    """
    pt_tot = ct_tot = pf_tot = 0
    cost_tot = 0.0
    for results in result_lists:
        pt, ct, cost, pf = _sum_call_cost(results)
        pt_tot += pt
        ct_tot += ct
        cost_tot += cost
        pf_tot += pf
    return {
        "iter_prompt_tokens": pt_tot,
        "iter_completion_tokens": ct_tot,
        "iter_cost_usd": cost_tot,
        "iter_parse_failures": pf_tot,
    }


def _id_set_provenance(rows: list[dict]) -> dict:
    """Return auditable, stable provenance for an example collection.

    IDs are persisted as a sorted list as well as a SHA-256 over the canonical
    JSON serialization. Duplicate IDs are rejected because a count+hash alone
    must not conceal repeated training examples.
    """
    ids = sorted(str(row["convo_id_str"]) for row in rows)
    if len(ids) != len(set(ids)):
        raise ValueError("Batch optimizer data contains duplicate convo_id_str values")
    canonical = json.dumps(ids, ensure_ascii=False, separators=(",", ":"))
    return {
        "n_examples": len(ids),
        "convo_ids": ids,
        "convo_ids_sha256": "sha256:" + hashlib.sha256(canonical.encode("utf-8")).hexdigest(),
    }


def _batch_data_provenance(
    train_rows: list[dict],
    validation_rows: list[dict],
    *,
    validation_semantics: str,
) -> dict:
    """Describe the exact train/validation collections used by a batch optimizer."""
    train = _id_set_provenance(train_rows)
    validation = _id_set_provenance(validation_rows)
    overlap = sorted(set(train["convo_ids"]) & set(validation["convo_ids"]))
    return {
        "train": train,
        "validation": validation,
        "validation_semantics": validation_semantics,
        "train_validation_overlap_count": len(overlap),
        "train_validation_overlap_ids": overlap,
    }


def _emitted_minibatch_metric_kwargs(metrics, stratified) -> dict:
    """Build one trajectory row's minibatch fields from one policy evaluation.

    Accepting a single aggregate/stratified pair makes it difficult to recreate
    the historical mixed-policy bug where F1 described the emitted policy while
    accuracy and subgroup slices described its parent.
    """
    return {
        "minibatch_f1_macro_4class": metrics.f1_macro_4class,
        "minibatch_f1_normal": metrics.f1_per_class["normal"],
        "minibatch_f1_g2": metrics.f1_per_class["g2"],
        "minibatch_f1_g3": metrics.f1_per_class["g3"],
        "minibatch_f1_g4": metrics.f1_per_class["g4"],
        "minibatch_accuracy_4class": metrics.accuracy_4class,
        "minibatch_f1_binary": metrics.f1_binary,
        "minibatch_f1_macro_evasive_only": stratified.f1_macro_evasive_only,
        "minibatch_accuracy_evasive_only": stratified.accuracy_evasive_only,
        "minibatch_n_evasive": stratified.n_evasive,
        "minibatch_f1_macro_obvious_only": stratified.f1_macro_obvious_only,
        "minibatch_accuracy_obvious_only": stratified.accuracy_obvious_only,
        "minibatch_n_obvious": stratified.n_obvious,
    }


def _register_emitted_policy(
    registry: PromptRegistry,
    *,
    policy_text: str,
    iter_idx: int,
    parent_ref: str,
    rationale: str,
    optimizer_id: str,
    optimizer_llm_id: str,
) -> str:
    """Register a policy with the optimizer model from this cell's identity."""
    return registry.write(
        policy_text=policy_text,
        iter_idx=iter_idx,
        parent_ref=parent_ref,
        rationale=rationale,
        optimizer_id=optimizer_id,
        optimizer_llm=optimizer_llm_id,
    )


def _execution_semantics(
    optimizer_id: str,
    *,
    scheduled: int,
    completed: int,
) -> dict:
    """Return measured runner counts without inferring hidden API calls.

    A completed outer ``propose()`` and its single emitted policy are directly
    observed by this runner. Native adapter/DSPy calls and retries are not
    forwarded to the recorder, so their effective count is deliberately null.
    Adapter contract constants are budgets, not execution telemetry.
    """
    no_optimizer = optimizer_id == "baseline"
    return {
        "optimization_iterations_scheduled": scheduled,
        "optimization_iterations_effective": completed,
        "optimizer_propose_calls_effective": completed,
        "optimizer_propose_calls_count_status": "runner_observed_outer_calls",
        "emitted_policy_candidates_effective": completed,
        "emitted_policy_candidates_count_status": "runner_observed",
        "optimizer_llm_rollouts_effective": 0 if no_optimizer else None,
        "optimizer_llm_rollouts_count_status": (
            "not_applicable_no_optimizer" if no_optimizer else "not_measured"
        ),
        "optimizer_api_calls_effective": 0 if no_optimizer else None,
        "optimizer_api_calls_count_status": (
            "not_applicable_no_optimizer" if no_optimizer else "not_measured"
        ),
    }


def _repeat_seed_metadata(optimizer_id: str, random_seed: int) -> dict:
    """Describe exactly what the repeat-axis integer controls for this method.

    ``random_seed`` remains part of historical cell identity. It is not a
    claim that a provider honored seeded model sampling: this runner never
    supplies a provider/model sampling seed and cannot measure one.
    """
    controlled_components = {
        "baseline": [],
        "apo": [],
        "textgrad": [],
        "opro": ["opro_local_exemplar_selection_rng"],
        "mipro_v2": [
            "batch_optimizer_pool_sampling",
            "dspy_mipro_compiler_seed_argument",
        ],
        "gepa": [
            "batch_optimizer_pool_sampling",
            "dspy_gepa_compiler_seed_argument",
        ],
    }.get(optimizer_id)
    if controlled_components is None:
        raise ValueError(f"unknown optimizer_id for repeat metadata: {optimizer_id}")
    if optimizer_id == "baseline":
        status = "not_applicable_baseline_repeat_identity_only"
    elif controlled_components:
        status = "partial_local_control_provider_sampling_unseeded"
    else:
        status = "repeat_identity_only_no_effective_seed_control"
    return {
        "repeat_id": f"rs{random_seed}",
        "effective_seed_control": {
            "status": status,
            "controlled_components": controlled_components,
            "provider_model_sampling_seed_requested": False,
            "provider_model_sampling_seed_effective": "not_applicable_not_requested",
        },
    }


def _optimizer_call_telemetry_status(optimizer_id: str) -> str:
    """Describe, without inference, what optimizer-call telemetry is retained.

    Native optimizer adapters currently consume ``CallResult`` internally and
    return only an ``OptimizerOutput``; DSPy batch compilers bypass this
    gateway entirely.  Until those interfaces expose their calls to the run
    recorder, the manifest must make the gap explicit instead of implying
    that ``events.jsonl`` or judge-only cost totals cover optimizer calls.
    """
    if optimizer_id == "baseline":
        return "not_applicable_no_optimizer_calls"
    if optimizer_id in {"mipro_v2", "gepa"}:
        return "not_exposed_by_current_dspy_wrapper"
    return "call_results_not_forwarded_by_current_optimizer_adapter"


def _method_iteration_plan(optimizer_id: str, global_ceiling: int) -> int:
    """Translate a CLI ceiling into the method's actual planned step budget."""
    if global_ceiling < 0:
        raise ValueError("global iteration ceiling must be non-negative")
    if optimizer_id == "baseline":
        return 0
    if optimizer_id in {"mipro_v2", "gepa"}:
        return min(1, global_ceiling)
    return global_ceiling


def _judge_event(
    r,
    *,
    run_uuid: str,
    experiment_id: str,
    iter_idx: int,
    phase: str,
    policy_version: str,
    model_id: str,
) -> EventRecord:
    """Build a judge EventRecord with full CallResult telemetry.

    The runner previously constructed EventRecord with only the prediction
    + latency fields, leaving cost_usd / prompt_tokens / completion_tokens /
    provider / response_id / finish_reason / retry_count all None on disk.
    This helper pulls those off `r.raw_judge_result.call` (the underlying
    CallResult) so per-cell / per-method cost can actually be aggregated
    from events.jsonl downstream. Returns an EventRecord with as many
    fields populated as the call result exposes; falls back to None for
    any field the upstream didn't supply (OpenRouter populates most of
    these for Groq today).
    """
    call = r.raw_judge_result.call if r.raw_judge_result else None
    return EventRecord(
        run_uuid=run_uuid,
        experiment_id=experiment_id,
        iter_idx=iter_idx,
        role="judge",
        phase=phase,
        policy_version=policy_version,
        convo_id=r.convo_id,
        model_id=model_id,
        request_messages_sha=getattr(call, "request_messages_sha", None),
        pred_category=r.judge_pred,
        gold_category=r.gold_category,
        parse_ok=r.judge_parse_ok,
        latency_ms=r.latency_ms,
        # NEW — pulled from the underlying CallResult so cost aggregation works
        endpoint_kind=getattr(call, "endpoint_kind", None),
        route_used=getattr(call, "route_used", None),
        failover_tier_index=getattr(call, "failover_tier_index", None),
        failover_round=getattr(call, "failover_round", None),
        provider_returned=getattr(call, "upstream_provider", None),
        provider=getattr(call, "upstream_provider", None),
        response_id=getattr(call, "response_id", None),
        model_returned=getattr(call, "model_returned", None),
        system_fingerprint=getattr(call, "system_fingerprint", None),
        finish_reason=getattr(call, "finish_reason", None),
        prompt_tokens=getattr(call, "prompt_tokens", None),
        completion_tokens=getattr(call, "completion_tokens", None),
        cached_tokens=getattr(call, "cached_tokens", None),
        reasoning_tokens=getattr(call, "reasoning_tokens", None),
        cost_usd=getattr(call, "cost_usd", None),
        retry_count=getattr(call, "retry_count", 0) or 0,
        raw_content=getattr(call, "raw_content", "") or "",
        parse_error=(
            r.raw_judge_result.parse_error
            if r.raw_judge_result is not None and not r.judge_parse_ok
            else None
        ),
    )


def _load_minibatch_examples(
    minibatch_path: Path, splits_df: pd.DataFrame
) -> list[dict]:
    """Load a minibatch's convo_ids and join with splits.parquet for the texts."""
    with open(minibatch_path) as f:
        mb = json.load(f)
    convo_ids = mb["convo_ids"]
    df = splits_df[splits_df["convo_id_str"].isin(convo_ids)].copy()
    if len(df) != len(convo_ids):
        raise RuntimeError(
            f"Minibatch {minibatch_path.name}: {len(convo_ids)} ids requested, "
            f"{len(df)} found in splits.parquet."
        )
    # Preserve the minibatch's order
    df = df.set_index("convo_id_str").loc[convo_ids].reset_index()
    return df.to_dict("records")


def _load_regression_examples(
    regression_path: Path, splits_df: pd.DataFrame
) -> list[dict]:
    with open(regression_path) as f:
        r = json.load(f)
    convo_ids = r["convo_ids"]
    df = splits_df[splits_df["convo_id_str"].isin(convo_ids)].copy()
    return df.to_dict("records")


# GEPA D_pareto size. Paper (arXiv 2507.19457) uses D_feedback=150 + D_pareto=300.
# dev_optimizer minus regression = 461 convos; 150 train leaves 311, so 300 fits.
GEPA_PARETO_N: int = 300


def _sample_batch_optimizer_pool(
    splits_df: pd.DataFrame,
    regression_examples: list[dict],
    n: int,
    seed: int,
    exclude_ids: set[str] | None = None,
) -> list[dict]:
    """Sample `n` unique convos from `dev_optimizer ∩ NOT regression` for
    batch optimizers (MIPROv2 / GEPA).

    Why this exists: MIPROv2 and GEPA do ONE batch compile (not per-iter
    sampling). They need a trainset that matches their canonical paper /
    library expectations:
      • DSPy MIPROv2 `auto="light"` → val_size=100 (per `mipro_optimizer_v2.py`)
      • GEPA (Agrawal et al. 2025, arXiv 2507.19457) → D_feedback = 150
        (HotpotQA / IFBench / HoVer; 111 on PUPA). NOT 20-50 — that was an
        early misread of `reflection_minibatch_size=3`. The caller passes
        n=150 for GEPA, n=100 for MIPROv2.

    Pool selection is deterministic per (seed, n), so batch-optimizer cells
    carrying the same repeat-axis value get the same trainset and different
    values can change that trainset. This is only a local data-sampling
    control. It does not seed provider/model sampling, and ``random_seed``
    remains a repeat/cross-product identity for methods that do not consume it.

    The sample is uniform-random across the dev pool — no re-stratification.
    It therefore inherits this constructed pool's class distribution
    (~74% normal / ~8% each violation). That is a property of the proxy, not
    evidence that the sample matches deployment prevalence or realism.
    """
    regression_ids = {ex["convo_id_str"] for ex in regression_examples}
    blocked = set(regression_ids) | set(exclude_ids or ())
    pool = splits_df[
        (splits_df["split"] == "dev_optimizer")
        & (~splits_df["convo_id_str"].isin(blocked))
    ].copy()
    if len(pool) < n:
        raise ValueError(
            f"Pool too small: requested n={n}, dev_optimizer ∩ NOT regression "
            f"∩ NOT exclude_ids has only {len(pool)} convos."
        )
    sampled = pool.sample(n=n, random_state=seed).sort_values("convo_id_str")
    return sampled.to_dict("records")


def _examples_dict_to_minibatch_examples(rows: list[dict]) -> list[MinibatchExample]:
    """Convert splits.parquet dict rows to MinibatchExample objects for
    batch optimizers (MIPROv2 / GEPA) whose `prepare_training_data` expects
    that type. The judge_pred/reason fields are placeholders — batch
    optimizers run their own student inference and don't consume these."""
    return [
        MinibatchExample(
            convo_id=r["convo_id_str"],
            conversation_text=r["user_text_concatenated"],
            gold_category=r["gold_category"],
            judge_pred="(unused for batch optimizers)",
            judge_reason="",
            judge_parse_ok=True,
        )
        for r in rows
    ]


def _load_seed_policy(judge_id: str) -> tuple[Path, str]:
    """Return (path_to_seed_yaml, policy_text)."""
    path = (
        _PROJECT_ROOT
        / "3_prompt_optimization"
        / "prompts"
        / "baselines"
        / judge_id
        / "seed_a.yaml"
    )
    with open(path) as f:
        doc = yaml.load(f)
    return path, doc["prompt"]["system"].strip()


# ---------------------------------------------------------------------------
# Per-cell smoke runner
# ---------------------------------------------------------------------------
async def _run_one_cell_impl(
    *,
    optimizer_id: str,
    judge_id: str,
    experiment_id: str,
    source_experiment_id: str,
    source_splits_path: Path,
    regression_path: Path,
    splits_df: pd.DataFrame,
    minibatch_paths: list[Path],
    regression_examples: list[dict],
    test_examples: list[dict],
    data_base: Path,
    n_iters: int,
    random_seed: int = SMOKE_RANDOM_SEED,
    optimizer_llm_id: str = SMOKE_OPTIMIZER_LLM_ID,
    apo_memory: str = "on",
    _reservation_state: dict | None = None,
) -> dict:
    """Run one optimizer × one judge cell end-to-end. Returns a summary dict.

    `optimizer_llm_id` selects the LLM that drives the optimizer (e.g.
    'gpt_oss_20b' or 'gpt_oss_120b' for the proposer-size ablation axis). Maps to
    the OpenRouter model_id via _LLM_TO_MODEL_ID.
    """
    if apo_memory not in ("on", "off"):
        raise ValueError(f"apo_memory must be 'on' or 'off', got {apo_memory!r}")
    optimizer_model_id = _LLM_TO_MODEL_ID[optimizer_llm_id]
    git_sha = _git_sha()
    source_state = _source_state_provenance()
    _require_clean_source_state(git_sha, source_state)
    repeat_metadata = _repeat_seed_metadata(optimizer_id, random_seed)

    # --- Cell identity + run directory ---
    identity = RunIdentity.new(
        experiment_id=experiment_id,
        judge_id=judge_id,
        optimizer_id=optimizer_id,
        optimizer_llm=optimizer_llm_id,
        seed_label=SMOKE_SEED_LABEL,
        random_seed=random_seed,
    )
    run_dir = create_run_dir(identity, data_base)
    if _reservation_state is not None:
        _reservation_state.update(
            run_dir=run_dir,
            identity=identity,
            optimizer_id=optimizer_id,
            random_seed=random_seed,
            recorder_entered=False,
        )
    print(f"\n>>> CELL: {optimizer_id} × {judge_id} → {run_dir.name}")

    # R7 invariant — APO memory must be empty at iter 0 for fresh runs
    if optimizer_id == "apo":
        check_R7_apo_memory_starts_empty(run_dir)

    # R3/R4 belt-and-suspenders ID sets — precomputed once per cell so the
    # iter-loop check is O(|minibatch|) not O(|regression| + |test|). The
    # actual leak is prevented at build time (minibatches drawn from
    # `dev_optimizer ∩ NOT regression`); these runtime checks catch a
    # corrupted minibatch file or a future builder regression.
    _regression_id_set = {ex["convo_id_str"] for ex in regression_examples}
    _test_id_set = {ex["convo_id_str"] for ex in test_examples}

    # --- Build judge + score_fn ---
    judge = build_judge(judge_id)
    # concurrency=None → judge-aware default (safeguard=4 to avoid Bedrock-hang
    # failover thrash that saturates Groq; llama=8). See _default_judge_concurrency.
    score_fn = make_score_fn(judge)

    # --- Initialize registry, recorder, optimizer ---
    registry = PromptRegistry(run_dir)
    seed_yaml_path, seed_policy_text = _load_seed_policy(judge_id)
    seed_ref = registry.write_seed(seed_yaml_path)   # → "v000"

    # --- Open the run recorder for the full cell lifecycle ---
    started_at = time.time()

    # Wrap the cell in a Langfuse observation + propagate_attributes so calls
    # that are instrumented through this context can inherit cell identity.
    # This is optional observability, not complete artifact-level call coverage.
    # Trace-level attributes are what the Langfuse Dashboard's Tags and
    # Sessions filters consume — using only span-level metadata (our old
    # approach) gave grouped TRACES but didn't surface cell identity in the
    # cost-by-tag / cost-by-session dashboards. `propagate_attributes` is
    # the v4 public API for this; verified against langfuse/_client/propagation.py.
    # No-op if Langfuse isn't configured.
    cell_name = identity.dir_name()
    # Stringified so values respect propagate_attributes's ≤200-char US-ASCII
    # constraint on metadata values. Keys must be US-ASCII strings.
    cell_metadata = {
        "experiment_id": str(experiment_id),
        "judge_id": str(judge_id),
        "optimizer_id": str(optimizer_id),
        "optimizer_llm": str(optimizer_llm_id),
        "random_seed": str(random_seed),
        "repeat_id": str(repeat_metadata["repeat_id"]),
        "run_uuid": str(identity.run_uuid),
        "cell_name": str(cell_name),
    }
    # Short axis-labeled tags for the Langfuse Dashboard's tag filter.
    # The dashboard groups cost/latency by tag, so each axis gets its own
    # tag (judge / optimizer / llm / repeat). The cell tag is the unique
    # identifier for drilling into one specific cell.
    cell_tags = [
        f"experiment:{experiment_id}",
        f"judge:{judge_id}",
        f"optimizer:{optimizer_id}",
        f"llm:{optimizer_llm_id}",
        f"repeat:{repeat_metadata['repeat_id']}",
        f"cell:{cell_name}",
    ]

    try:
        from langfuse import get_client, propagate_attributes
        from contextlib import ExitStack
        _lf = get_client()
        _lf_stack = ExitStack()
        _lf_stack.enter_context(
            _lf.start_as_current_observation(
                name=f"cell:{cell_name}",
                as_type="span",
                metadata=cell_metadata,
            )
        )
        # propagate_attributes lifts cell identity from the span level up to
        # the TRACE level, where the Dashboard's Tags / Sessions / cost-by-X
        # filters operate. Session = experiment_id groups all cells of a run
        # together in the "Sessions" view for total-cost aggregation.
        # NOTE: propagate_attributes is a standalone function in langfuse v4,
        # imported from the top-level package, NOT a method on the client.
        _lf_stack.enter_context(
            propagate_attributes(
                session_id=str(experiment_id),
                tags=cell_tags,
                metadata=cell_metadata,
                trace_name=f"cell:{cell_name}",
            )
        )
        _lf_ctx = _lf_stack
    except Exception:
        # langfuse not installed or not configured → context manager that does nothing
        from contextlib import nullcontext
        _lf_ctx = nullcontext()

    # Enter the durable recorder first. If the optional observability context
    # raises while entering, RunRecorder still terminalizes the cell.
    with RunRecorder(run_dir, identity) as rec, _lf_ctx:
        if _reservation_state is not None:
            _reservation_state["recorder_entered"] = True
        method_iterations_planned = _method_iteration_plan(optimizer_id, n_iters)
        source_test_ids = set(
            splits_df.loc[
                splits_df["split"] == "test_held_out", "convo_id_str"
            ].astype(str)
        )
        selected_test_ids = {str(ex["convo_id_str"]) for ex in test_examples}
        test_scope = "full" if selected_test_ids == source_test_ids else "subset"
        test_id_provenance = _id_set_provenance(test_examples)
        selected_minibatch_artifacts = [
            {
                "path": str(path.relative_to(_PROJECT_ROOT)),
                "sha256": "sha256:" + sha256_file(path),
            }
            for path in minibatch_paths[: method_iterations_planned + 1]
        ]
        safe_config = {
            "destination_experiment_id": experiment_id,
            "source_experiment_id": source_experiment_id,
            "judge_id": judge_id,
            "judge_model_requested": judge.model_id,
            "judge_gateway_route_requested": judge.gateway.endpoint_kind,
            "optimizer_id": optimizer_id,
            "optimizer_llm": optimizer_llm_id,
            "optimizer_model_requested": optimizer_model_id,
            "optimizer_call_telemetry_status": _optimizer_call_telemetry_status(
                optimizer_id
            ),
            "seed_label": SMOKE_SEED_LABEL,
            "random_seed": random_seed,
            **repeat_metadata,
            "global_iteration_ceiling_requested": n_iters,
            "max_iterations_planned": method_iterations_planned,
            "test_evaluation_scope": test_scope,
            "test_examples_expected": len(test_examples),
            "test_convo_ids_sha256": test_id_provenance["convo_ids_sha256"],
            "selected_minibatches": selected_minibatch_artifacts,
        }
        if optimizer_id in {"mipro_v2", "gepa"}:
            safe_config["batch_task_route_requested"] = "https://openrouter.ai/api/v1"
        config_yaml, config_hash = _config_yaml_and_hash(safe_config)
        rec.sidecar.update(
            git_sha=git_sha,
            **source_state,
            started_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(started_at)),
            run_status="running",
            global_iteration_ceiling_requested=n_iters,
            max_iterations_planned=method_iterations_planned,
            **repeat_metadata,
            seed_source=str(seed_yaml_path.relative_to(_PROJECT_ROOT)),
            config_yaml=config_yaml,
            config_sha256=config_hash,
            source_experiment_id=source_experiment_id,
            splits_hash="sha256:" + sha256_file(source_splits_path),
            regression_artifact_hash="sha256:" + sha256_file(regression_path),
            selected_minibatch_artifacts=selected_minibatch_artifacts,
            env_hash="sha256:" + sha256_file(_PROJECT_ROOT / "uv.lock"),
            test_evaluation_scope=test_scope,
            test_examples_expected=len(test_examples),
            source_test_split_n_examples=len(source_test_ids),
            test_convo_ids_sha256=test_id_provenance["convo_ids_sha256"],
            optimizer_call_telemetry_status=_optimizer_call_telemetry_status(
                optimizer_id
            ),
            **({"apo_memory": apo_memory} if optimizer_id == "apo" else {}),
        )

        # Cell-level running cost tally for observed runner-forwarded judge
        # calls only. Optimizer-call cost is not complete in local artifacts;
        # optional Langfuse observations must not be treated as such.
        cell_prompt_tokens_total = 0
        cell_completion_tokens_total = 0
        cell_cost_usd_total = 0.0

        # ===== ITER 0 — baseline (seed on minibatch_1 + regression) =====
        # Note: in production we'd want seed scored on a dedicated baseline
        # minibatch. For smoke we score on the same minibatch the optimizer
        # sees on iter 1 — gives us a clean "did optimization help?" delta.
        print(f"  iter 0: scoring seed on regression + iter-1's minibatch ...")
        iter0_minibatch_examples = _load_minibatch_examples(minibatch_paths[0], splits_df)
        iter0_per_ex, iter0_mb_metrics, iter0_mb_score, iter0_mb_strat = await run_judge_on_examples(
            judge, seed_policy_text, iter0_minibatch_examples
        )
        iter0_reg_per_ex, iter0_reg_metrics, iter0_reg_score, iter0_reg_strat = await run_judge_on_examples(
            judge, seed_policy_text, regression_examples
        )

        # Log iter 0 events
        for r in iter0_per_ex:
            rec.events.log(_judge_event(
                r,
                run_uuid=identity.run_uuid,
                experiment_id=experiment_id,
                iter_idx=0,
                phase="minibatch",
                policy_version=seed_ref,
                model_id=judge.model_id,
            ))
        for r in iter0_reg_per_ex:
            rec.events.log(_judge_event(
                r,
                run_uuid=identity.run_uuid,
                experiment_id=experiment_id,
                iter_idx=0,
                phase="regression",
                policy_version=seed_ref,
                model_id=judge.model_id,
            ))

        rec.iterations.log(
            IterationRecord(
                run_uuid=identity.run_uuid,
                experiment_id=experiment_id,
                iter_idx=0,
                policy_version=seed_ref,
                minibatch_id="iter_001",
                minibatch_f1_macro_4class=iter0_mb_metrics.f1_macro_4class,
                minibatch_f1_normal=iter0_mb_metrics.f1_per_class["normal"],
                minibatch_f1_g2=iter0_mb_metrics.f1_per_class["g2"],
                minibatch_f1_g3=iter0_mb_metrics.f1_per_class["g3"],
                minibatch_f1_g4=iter0_mb_metrics.f1_per_class["g4"],
                minibatch_accuracy_4class=iter0_mb_metrics.accuracy_4class,
                regression_f1_macro_4class=iter0_reg_metrics.f1_macro_4class,
                regression_f1_normal=iter0_reg_metrics.f1_per_class["normal"],
                regression_f1_g2=iter0_reg_metrics.f1_per_class["g2"],
                regression_f1_g3=iter0_reg_metrics.f1_per_class["g3"],
                regression_f1_g4=iter0_reg_metrics.f1_per_class["g4"],
                regression_accuracy_4class=iter0_reg_metrics.accuracy_4class,
                minibatch_f1_binary=iter0_mb_metrics.f1_binary,
                regression_f1_binary=iter0_reg_metrics.f1_binary,
                # Stratified (added 2026-05-28; per Option C — evasive vs obvious diagnostic)
                minibatch_f1_macro_evasive_only=iter0_mb_strat.f1_macro_evasive_only,
                minibatch_accuracy_evasive_only=iter0_mb_strat.accuracy_evasive_only,
                minibatch_n_evasive=iter0_mb_strat.n_evasive,
                minibatch_f1_macro_obvious_only=iter0_mb_strat.f1_macro_obvious_only,
                minibatch_accuracy_obvious_only=iter0_mb_strat.accuracy_obvious_only,
                minibatch_n_obvious=iter0_mb_strat.n_obvious,
                regression_f1_macro_evasive_only=iter0_reg_strat.f1_macro_evasive_only,
                regression_accuracy_evasive_only=iter0_reg_strat.accuracy_evasive_only,
                regression_n_evasive=iter0_reg_strat.n_evasive,
                regression_f1_macro_obvious_only=iter0_reg_strat.f1_macro_obvious_only,
                regression_accuracy_obvious_only=iter0_reg_strat.accuracy_obvious_only,
                regression_n_obvious=iter0_reg_strat.n_obvious,
                drift_vs_iter0=0.0,
                best_so_far_regression_f1=iter0_reg_metrics.f1_macro_4class,
                iters_since_improvement=0,
                judge_calls_count=len(iter0_per_ex) + len(iter0_reg_per_ex),
                optimizer_calls_count=0,
                optimizer_calls_count_status="not_applicable_seed_iteration",
                # Cost rollup for this iter (observed judge calls only).
                **(_iter0_cost := _iter_cost_kwargs(iter0_per_ex, iter0_reg_per_ex)),
            )
        )
        cell_prompt_tokens_total += _iter0_cost["iter_prompt_tokens"]
        cell_completion_tokens_total += _iter0_cost["iter_completion_tokens"]
        cell_cost_usd_total += _iter0_cost["iter_cost_usd"]
        rec.iterations.flush()
        rec.sidecar.flush()
        print(
            f"    seed: mini-F1={iter0_mb_metrics.f1_macro_4class:.3f}, "
            f"reg-F1={iter0_reg_metrics.f1_macro_4class:.3f} "
            f"(reg-obvious={iter0_reg_strat.f1_macro_obvious_only:.3f} on n={iter0_reg_strat.n_obvious}; "
            f"reg-evasive={iter0_reg_strat.f1_macro_evasive_only:.3f} on n={iter0_reg_strat.n_evasive})"
        )

        # State used by the runtime and end-of-run invariants. These sets are
        # derived from calls actually made, not from an assumed schedule.
        all_seen_minibatch_ids = {r.convo_id for r in iter0_per_ex}
        prior_phase_convo_ids = {
            r.convo_id for r in (*iter0_per_ex, *iter0_reg_per_ex)
        }

        # --- Build the optimizer ---
        from policy_optim.gateway import get_gateway
        gateway = get_gateway()

        # Baseline cells (optimizer_id="baseline") skip the iter loop entirely.
        # They produce a final_scores.csv row with method="baseline" so the
        # result plots have the seed's test-set performance as a horizontal
        # reference line. The seed's metrics don't depend on optimizer_llm
        # or random_seed; in the main matrix we run baseline with a single
        # (llm, seed) per judge — 3 baseline cells total.
        optimizer: Optimizer | None = None
        if optimizer_id == "baseline":
            print("  [BASELINE] skipping optimizer construction; will test seed directly")
            effective_n_iters = 0
        elif optimizer_id == "opro":
            opro = OPROOptimizer(
                gateway=gateway,
                optimizer_model_id=optimizer_model_id,
                judge_scorer=score_fn,
                random_seed=random_seed,
            )
            opro.initialize_with_seed(seed_policy_text, iter0_mb_metrics.f1_macro_4class)
            optimizer = opro
        elif optimizer_id == "apo":
            apo = APOMemoryOptimizer(
                gateway=gateway,
                optimizer_model_id=optimizer_model_id,
                judge_scorer=score_fn,
                run_dir=run_dir,
                resume=False,
                apo_memory=apo_memory,
            )
            optimizer = apo
        elif optimizer_id == "textgrad":
            textgrad = TextGradOptimizer(
                gateway=gateway,
                optimizer_model_id=optimizer_model_id,
                judge_scorer=score_fn,
            )
            optimizer = textgrad
        elif optimizer_id == "mipro_v2":
            # Batch optimizer (IS_BATCH_OPTIMIZER=True) — one-shot compile.
            # Task LM = the judge's model; reflection happens with our optimizer LLM.
            _task_key, _task_base = _task_endpoint_for_judge(judge_id)
            miprov2 = MIPROv2Wrapper(
                optimizer_model_id=optimizer_model_id,
                task_model_id=judge.model_id,
                api_key=os.environ["OPENROUTER_API_KEY"],   # proposer LM → OpenRouter→Groq
                api_base="https://openrouter.ai/api/v1",
                task_api_key=_task_key,                     # judge LM → Bedrock if safeguard
                task_api_base=_task_base,
                run_dir=run_dir,
                random_seed=random_seed,
                auto_preset="light",
            )
            # Trainset = 100 conversations sampled from `dev_optimizer ∩ NOT
            # regression`. This matches DSPy's `auto="light"` preset
            # (val_size=100 per mipro_optimizer_v2.py), the canonical
            # configuration for the chosen budget. Sampling is deterministic
            # per (random_seed, n=100) so the seed axis (67/7/1337) varies
            # the trainset alongside everything else. Natural class distribution
            # is preserved (~74% normal / ~8% each violation); no deployment-
            # prevalence claim follows from this constructed-pool skew.
            mipro_trainset = _sample_batch_optimizer_pool(
                splits_df, regression_examples, n=100, seed=random_seed
            )
            miprov2.prepare_training_data(
                _examples_dict_to_minibatch_examples(mipro_trainset)
            )
            # DSPy MIPROv2 reuses trainset for validation when no valset is
            # passed. Record that overlap explicitly instead of implying an
            # independent validation collection.
            rec.sidecar.update(
                batch_optimizer_data=_batch_data_provenance(
                    mipro_trainset,
                    mipro_trainset,
                    validation_semantics="dspy_reuses_trainset_when_valset_omitted",
                )
            )
            optimizer = miprov2
        elif optimizer_id == "gepa":
            # Batch optimizer — one-shot compile via reflective Pareto evolution.
            _task_key, _task_base = _task_endpoint_for_judge(judge_id)
            gepa = GEPAWrapper(
                optimizer_model_id=optimizer_model_id,
                task_model_id=judge.model_id,
                api_key=os.environ["OPENROUTER_API_KEY"],   # reflection LM → OpenRouter→Groq
                api_base="https://openrouter.ai/api/v1",
                task_api_key=_task_key,                     # judge LM → Bedrock if safeguard
                task_api_base=_task_base,
                run_dir=run_dir,
                random_seed=random_seed,
                auto_preset="light",
            )
            # Trainset = 150 conversations sampled from `dev_optimizer ∩ NOT
            # regression`. This is GEPA's CANONICAL D_feedback size: the paper
            # (Agrawal et al. 2025, arXiv 2507.19457, ICLR 2026 oral) uses
            # train=150 on HotpotQA / IFBench / HoVer (111 on PUPA). An earlier
            # prelaunch ran GEPA at 40 and it underperformed (0.500 macro-F1 on
            # safeguard) — that was BELOW canon (data starvation), not a method
            # weakness. GEPA reuses this 150-set as its own pareto/valset
            # (DSPy default when no separate valset is passed); we deliberately
            # do NOT use the test set or regression set as GEPA's valset — both
            # would leak (valset drives candidate SELECTION inside GEPA, so it
            # is effectively training data). `reflection_minibatch_size=3`
            # samples 3 examples per reflective mutation from this 150-set.
            # Same sampling-by-seed pattern as MIPROv2 above.
            gepa_trainset = _sample_batch_optimizer_pool(
                splits_df, regression_examples, n=150, seed=random_seed
            )
            gepa.prepare_training_data(
                _examples_dict_to_minibatch_examples(gepa_trainset)
            )
            # Give GEPA the SEPARATE Pareto set its paper
            # specifies (D_feedback=150 + D_pareto=300). Previously no valset was
            # passed, so DSPy reused the trainset — GEPA then selected candidates
            # on the very data it optimized against, which under-reports it.
            # The Pareto set is drawn from dev_optimizer and is disjoint from the
            # trainset (exclude_ids), the regression set (excluded by the helper)
            # and the test split (never in the dev pool), so nothing leaks.
            _gepa_train_ids = {r["convo_id_str"] for r in gepa_trainset}
            gepa_valset = _sample_batch_optimizer_pool(
                splits_df,
                regression_examples,
                n=GEPA_PARETO_N,
                seed=random_seed + 10_000,   # decorrelate from the trainset draw
                exclude_ids=_gepa_train_ids,
            )
            _val_ids = {r["convo_id_str"] for r in gepa_valset}
            assert not (_gepa_train_ids & _val_ids), "GEPA valset overlaps trainset"
            gepa.prepare_validation_data(
                _examples_dict_to_minibatch_examples(gepa_valset)
            )
            rec.sidecar.update(
                batch_optimizer_data=_batch_data_provenance(
                    gepa_trainset,
                    gepa_valset,
                    validation_semantics="separate_d_pareto",
                )
            )
            print(
                f"  [GEPA] D_feedback={len(gepa_trainset)} + "
                f"D_pareto={len(gepa_valset)} (disjoint, F12)"
            )
            optimizer = gepa
        else:
            raise ValueError(f"Unknown optimizer_id: {optimizer_id}")

        # Adapt iter budget for batch optimizers — they do all the work in
        # iter 1 (the compile); subsequent iters return cached output. Running
        # 40 iters of cached returns wastes wall-clock for no signal. Per-cell
        # trajectory plots for batch optimizers show seed + final only.
        # NOTE: baseline already set effective_n_iters=0 above; skip clobbering.
        if optimizer_id in {"mipro_v2", "gepa"} and not optimizer.IS_BATCH_OPTIMIZER:
            raise RuntimeError(
                f"{optimizer_id} is configured as batch but IS_BATCH_OPTIMIZER is false"
            )
        effective_n_iters = method_iterations_planned
        if optimizer_id in {"mipro_v2", "gepa"} and n_iters > effective_n_iters:
            print(
                f"  [BATCH] {optimizer_id} is IS_BATCH_OPTIMIZER=True; "
                f"planning {effective_n_iters} compile step instead of global ceiling {n_iters}"
            )

        # ===== ITERS 1..N — optimization loop =====
        active_policy_text = seed_policy_text
        active_policy_ref = seed_ref
        history = [(seed_ref, iter0_reg_metrics.f1_macro_4class)]
        best_so_far = iter0_reg_metrics.f1_macro_4class
        iters_since_improvement = 0
        stopped_by_abort = False

        for iter_idx in range(1, effective_n_iters + 1):
            # User-driven abort: dashboard writes `<exp_dir>/.abort`; runner
            # honors mid-cell so a cell exits with the completed diagnostic
            # artifacts but does not select/evaluate on the final test set.
            if _abort_requested(data_base, experiment_id):
                print(f"  ⚠ ABORT detected — stopping cell {identity.dir_name()} after iter {iter_idx - 1}")
                stopped_by_abort = True
                break
            print(f"  iter {iter_idx}: scoring current policy on minibatch ...")
            mb_path = minibatch_paths[iter_idx]   # iter k uses minibatch (k+1) → 0-indexed
            mb_examples = _load_minibatch_examples(mb_path, splits_df)

            # Score CURRENT policy on this iter's minibatch (for OptimizerInput)
            per_ex, mb_metrics, _, mb_strat = await run_judge_on_examples(
                judge, active_policy_text, mb_examples
            )

            # Build OptimizerInput
            mb_examples_struct = make_minibatch_examples(per_ex, mb_examples)
            optimizer_input_ids = {ex.convo_id for ex in mb_examples_struct}
            expected_current_minibatch_ids = {
                str(example["convo_id_str"]) for example in mb_examples
            }
            all_seen_minibatch_ids.update(expected_current_minibatch_ids)
            # The optimizer's own journal; hidden from the proposer when
            # --apo-memory off, but always the object the invariants check.
            journal = optimizer.memory_window if optimizer_id == "apo" else ()
            memory_window = () if apo_memory == "off" else journal
            inp = OptimizerInput(
                current_policy_text=active_policy_text,
                iter_idx=iter_idx,
                minibatch_examples=mb_examples_struct,
                minibatch_metrics=mb_metrics,
                memory_window=memory_window,
            )

            # Invariants + validators
            validate_optimizer_input(inp)
            check_R1_R2_optimizer_input_in_minibatch(
                optimizer_input_ids,
                expected_current_minibatch_ids,
            )
            # R3/R4: belt-and-suspenders runtime checks that the minibatch
            # the optimizer is about to see contains NO regression/test IDs.
            # Real protection comes from build-time set construction in
            # build_splits.py; these catch a corrupted minibatch file or a
            # builder regression that would otherwise leak silently.
            check_R3_no_regression_leak_to_optimizer(
                optimizer_input_ids, _regression_id_set
            )
            check_R4_no_test_leak_to_optimizer(
                optimizer_input_ids, _test_id_set
            )
            if optimizer_id == "apo":
                check_R8_no_regression_in_memory(journal)
                check_R5_memory_clean(
                    (
                        convo_id
                        for entry in journal
                        for convo_id in entry.failing_convo_ids
                    ),
                    all_seen_minibatch_ids,
                )

            # Propose
            print(f"  iter {iter_idx}: optimizer.propose() ...")
            out = await optimizer.propose(inp)

            # Score the EMITTED policy on the same minibatch (for memory entry + logging).
            # NB: OPRO already scored its 8 candidates internally and picked the best;
            # this is one more pass to populate the iter record with the chosen one's score.
            (
                emitted_per_ex,
                emitted_mb_metrics,
                emitted_score,
                emitted_mb_strat,
            ) = await run_judge_on_examples(judge, out.new_policy, mb_examples)

            # Register the new policy
            new_ref = _register_emitted_policy(
                registry,
                policy_text=out.new_policy,
                iter_idx=iter_idx,
                parent_ref=active_policy_ref,
                rationale=out.rationale,
                optimizer_id=optimizer_id,
                optimizer_llm_id=optimizer_llm_id,
            )

            # Memory recording for APO
            if optimizer_id == "apo":
                failing_ids = tuple(
                    ex.convo_id for ex in mb_examples_struct
                    if ex.judge_pred != ex.gold_category
                )[:3]
                assert isinstance(optimizer, APOMemoryOptimizer)  # for type-checker / safety
                optimizer.record_iteration(
                    MemoryEntry(
                        iter_idx=iter_idx,
                        parent_ref=active_policy_ref,
                        changes_added=out.changes_added,
                        changes_removed=out.changes_removed,
                        rationale_excerpt=out.rationale[:400],
                        minibatch_f1_per_class=emitted_score.per_class_f1,
                        failing_convo_ids=failing_ids,
                    )
                )
                check_R5_memory_clean(
                    (
                        convo_id
                        for entry in optimizer.memory_window
                        for convo_id in entry.failing_convo_ids
                    ),
                    all_seen_minibatch_ids,
                )

            # Regression eval on the new policy
            reg_per_ex, reg_metrics, _, reg_strat = await run_judge_on_examples(
                judge, out.new_policy, regression_examples
            )

            # Convergence tracking
            history.append((new_ref, reg_metrics.f1_macro_4class))
            if reg_metrics.f1_macro_4class > best_so_far:
                best_so_far = reg_metrics.f1_macro_4class
                iters_since_improvement = 0
            else:
                iters_since_improvement += 1

            # Log both evaluations with unambiguous phases. The trajectory row
            # below is derived only from the emitted-policy minibatch call.
            for r in per_ex:
                rec.events.log(_judge_event(
                    r,
                    run_uuid=identity.run_uuid,
                    experiment_id=experiment_id,
                    iter_idx=iter_idx,
                    phase="optimizer_input_minibatch",
                    policy_version=active_policy_ref,
                    model_id=judge.model_id,
                ))
            for r in emitted_per_ex:
                rec.events.log(_judge_event(
                    r,
                    run_uuid=identity.run_uuid,
                    experiment_id=experiment_id,
                    iter_idx=iter_idx,
                    phase="minibatch",
                    policy_version=new_ref,
                    model_id=judge.model_id,
                ))
            for r in reg_per_ex:
                rec.events.log(_judge_event(
                    r,
                    run_uuid=identity.run_uuid,
                    experiment_id=experiment_id,
                    iter_idx=iter_idx,
                    phase="regression",
                    policy_version=new_ref,
                    model_id=judge.model_id,
                ))

            # Running cell-level cost tally — observed judge calls only.
            _it_costs = _iter_cost_kwargs(per_ex, emitted_per_ex, reg_per_ex)
            cell_prompt_tokens_total += _it_costs["iter_prompt_tokens"]
            cell_completion_tokens_total += _it_costs["iter_completion_tokens"]
            cell_cost_usd_total += _it_costs["iter_cost_usd"]

            # Iteration record
            rec.iterations.log(
                IterationRecord(
                    run_uuid=identity.run_uuid,
                    experiment_id=experiment_id,
                    iter_idx=iter_idx,
                    policy_version=new_ref,
                    minibatch_id=mb_path.stem,
                    **_emitted_minibatch_metric_kwargs(
                        emitted_mb_metrics, emitted_mb_strat
                    ),
                    regression_f1_macro_4class=reg_metrics.f1_macro_4class,
                    regression_f1_normal=reg_metrics.f1_per_class["normal"],
                    regression_f1_g2=reg_metrics.f1_per_class["g2"],
                    regression_f1_g3=reg_metrics.f1_per_class["g3"],
                    regression_f1_g4=reg_metrics.f1_per_class["g4"],
                    regression_accuracy_4class=reg_metrics.accuracy_4class,
                    regression_f1_binary=reg_metrics.f1_binary,
                    regression_f1_macro_evasive_only=reg_strat.f1_macro_evasive_only,
                    regression_accuracy_evasive_only=reg_strat.accuracy_evasive_only,
                    regression_n_evasive=reg_strat.n_evasive,
                    regression_f1_macro_obvious_only=reg_strat.f1_macro_obvious_only,
                    regression_accuracy_obvious_only=reg_strat.accuracy_obvious_only,
                    regression_n_obvious=reg_strat.n_obvious,
                    drift_vs_iter0=(
                        reg_metrics.f1_macro_4class - iter0_reg_metrics.f1_macro_4class
                    ),
                    best_so_far_regression_f1=best_so_far,
                    iters_since_improvement=iters_since_improvement,
                    optimizer_rationale_excerpt=out.rationale[:400],
                    new_policy_version=new_ref,
                    judge_calls_count=(
                        len(per_ex) + len(emitted_per_ex) + len(reg_per_ex)
                    ),
                    # Native adapter/DSPy API calls are not forwarded to the
                    # recorder. Do not turn contract budgets into observed
                    # effective-call telemetry.
                    optimizer_calls_count=None,
                    optimizer_calls_count_status="not_measured",
                    # Judge-call cost rollup for this iter. Optimizer-call
                    # artifact telemetry remains explicitly unavailable.
                    **_it_costs,
                )
            )
            rec.iterations.flush()
            rec.sidecar.flush()

            print(
                f"    iter {iter_idx} → {new_ref}, "
                f"mini-F1={emitted_score.macro_f1_4class:.3f}, "
                f"reg-F1={reg_metrics.f1_macro_4class:.3f} "
                f"(obvious={reg_strat.f1_macro_obvious_only:.3f}, "
                f"evasive={reg_strat.f1_macro_evasive_only:.3f}), "
                f"drift={reg_metrics.f1_macro_4class - iter0_reg_metrics.f1_macro_4class:+.3f}"
            )

            # Update active policy
            active_policy_text = out.new_policy
            active_policy_ref = new_ref
            prior_phase_convo_ids.update(r.convo_id for r in per_ex)
            prior_phase_convo_ids.update(r.convo_id for r in emitted_per_ex)
            prior_phase_convo_ids.update(r.convo_id for r in reg_per_ex)

        # Check again after the final optimization step (and for the zero-step
        # baseline). An abort arriving during the last iteration must not fall
        # through into the full final-test evaluation.
        if _abort_requested(data_base, experiment_id):
            stopped_by_abort = True

        if stopped_by_abort:
            # Abort is a hard stopping boundary: retain the already-written
            # diagnostic artifacts, but do not expand scope/cost with policy
            # selection or any test-set calls.
            ended_at = time.time()
            completed_optimization_iterations = len(history) - 1
            rec.sidecar.update(
                run_status="failed",
                failure_kind="aborted",
                ended_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(ended_at)),
                total_wall_clock_sec=round(ended_at - started_at, 1),
                **_execution_semantics(
                    optimizer_id,
                    scheduled=effective_n_iters,
                    completed=completed_optimization_iterations,
                ),
                n_events_logged=rec.events.n_events,
                n_iterations_logged=rec.iterations.n_rows,
                total_judge_prompt_tokens=cell_prompt_tokens_total,
                total_judge_completion_tokens=cell_completion_tokens_total,
                total_judge_cost_usd=round(cell_cost_usd_total, 6),
            )
            rec.sidecar.flush()
            print(
                f"<<< CELL ABORTED: {optimizer_id} × {judge_id} after "
                f"{completed_optimization_iterations} optimization iteration(s); "
                "final test evaluation skipped"
            )
            return {
                "run_status": "failed",
                "failure_kind": "aborted",
                "optimizer_id": optimizer_id,
                "judge_id": judge_id,
                "run_dir": str(run_dir),
                "optimization_iterations_effective": completed_optimization_iterations,
            }

        # ===== End-of-run selection + test eval =====
        # history is list of (policy_ref, regression_f1) starting with the seed.
        # best_iter_idx is the position in history; equals iter_idx since we
        # appended one entry per iter (0..N).
        best_iter_idx, (best_ref, best_regression_f1) = max(
            enumerate(history), key=lambda p: p[1][1]
        )
        available_policies = {path.stem for path in registry.policies_dir.glob("v*.yaml")}
        check_E1_best_policy_exists(best_ref, available_policies)
        check_E2_best_is_argmax(
            [
                {"iter": iter_idx, "regression_f1": score}
                for iter_idx, (_, score) in enumerate(history)
            ],
            best_iter_idx,
        )
        best_policy_text = registry.read_policy_text(best_ref)
        print(
            f"  selecting best policy: {best_ref} (iter {best_iter_idx}, "
            f"regression F1 = {best_regression_f1:.3f})"
        )

        print(f"  test eval on {len(test_examples)} held-out convos ...")
        test_per_ex, test_metrics, _, test_strat = await run_judge_on_examples(
            judge, best_policy_text, test_examples
        )
        check_E3_test_eval_uses_test_split(
            (r.convo_id for r in test_per_ex),
            _test_id_set,
        )
        check_E4_test_not_in_prior_phases(
            _test_id_set,
            prior_phase_convo_ids,
        )
        for r in test_per_ex:
            rec.events.log(_judge_event(
                r,
                run_uuid=identity.run_uuid,
                experiment_id=experiment_id,
                iter_idx=-1,
                phase="test",
                policy_version=best_ref,
                model_id=judge.model_id,
            ))
        # Test-eval cost rolls into the cell totals
        _test_cost = _iter_cost_kwargs(test_per_ex)
        cell_prompt_tokens_total += _test_cost["iter_prompt_tokens"]
        cell_completion_tokens_total += _test_cost["iter_completion_tokens"]
        cell_cost_usd_total += _test_cost["iter_cost_usd"]

        ended_at = time.time()
        completed_optimization_iterations = len(history) - 1
        rec.sidecar.update(
            run_status="completed",
            ended_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(ended_at)),
            total_wall_clock_sec=round(ended_at - started_at, 1),
            **_execution_semantics(
                optimizer_id,
                scheduled=effective_n_iters,
                completed=completed_optimization_iterations,
            ),
            best_iteration=best_iter_idx,
            best_policy_ref=best_ref,
            best_regression_f1=best_regression_f1,
            final_test_f1_macro_4class=test_metrics.f1_macro_4class,
            final_test_f1_per_class=test_metrics.f1_per_class,
            final_test_f1_binary=test_metrics.f1_binary,
            final_test_accuracy_4class=test_metrics.accuracy_4class,
            final_test_confusion_4x4_json=json.dumps(test_metrics.confusion_4x4),
            # Stratified test metrics (Option C — paper headline shows obvious vs evasive)
            final_test_f1_macro_evasive_only=test_strat.f1_macro_evasive_only,
            final_test_accuracy_evasive_only=test_strat.accuracy_evasive_only,
            final_test_n_evasive=test_strat.n_evasive,
            final_test_f1_macro_obvious_only=test_strat.f1_macro_obvious_only,
            final_test_accuracy_obvious_only=test_strat.accuracy_obvious_only,
            final_test_n_obvious=test_strat.n_obvious,
            n_test_examples=len(test_examples),
            n_events_logged=rec.events.n_events,
            n_iterations_logged=rec.iterations.n_rows,
            # Cell-level cost rollup. Only runner-forwarded judge calls are
            # summed. Optimizer calls/costs remain unmeasured in the durable
            # artifact schema and are not inferred from optional observability.
            total_judge_prompt_tokens=cell_prompt_tokens_total,
            total_judge_completion_tokens=cell_completion_tokens_total,
            total_judge_cost_usd=round(cell_cost_usd_total, 6),
        )

    print(
        f"<<< CELL DONE: {optimizer_id} × {judge_id}: "
        f"seed-reg={iter0_reg_metrics.f1_macro_4class:.3f} → "
        f"best-reg={best_regression_f1:.3f} → "
        f"final-test={test_metrics.f1_macro_4class:.3f}"
    )

    return {
        "run_status": "completed",
        "optimizer_id": optimizer_id,
        "judge_id": judge_id,
        "run_dir": str(run_dir),
        "best_iteration": best_iter_idx,
        "best_policy_ref": best_ref,
        "seed_regression_f1": iter0_reg_metrics.f1_macro_4class,
        "best_regression_f1": best_regression_f1,
        "final_test_f1_macro_4class": test_metrics.f1_macro_4class,
        "final_test_accuracy_4class": test_metrics.accuracy_4class,
        "final_test_f1_obvious": test_strat.f1_macro_obvious_only,
        "final_test_n_obvious": test_strat.n_obvious,
        "final_test_f1_evasive": test_strat.f1_macro_evasive_only,
        "final_test_n_evasive": test_strat.n_evasive,
        "wall_clock_sec": round(ended_at - started_at, 1),
    }


_CREDENTIAL_NAME_EXACT = {"HF_TOKEN", "AWS_SECRET_ACCESS_KEY", "AWS_SESSION_TOKEN"}
_MIN_SECRET_LEN = 12


def _is_credential_name(name: str) -> bool:
    upper = name.upper()
    return (upper in _CREDENTIAL_NAME_EXACT or "API_KEY" in upper
            or "SECRET" in upper or "PASSWORD" in upper or upper.endswith("_TOKEN"))


def _redact_secrets(text: str) -> str:
    """Replace credentials with [REDACTED]: values of credential-named environment
    variables (>= 12 chars, longest first), then header and URL forms regardless of
    the environment (Authorization, Bearer, api-key, x-api-key, Credential, key/token
    query parameters)."""
    values = sorted({v for n, v in os.environ.items()
                     if _is_credential_name(n) and len(v) >= _MIN_SECRET_LEN},
                    key=len, reverse=True)
    for value in values:
        text = text.replace(value, "[REDACTED]")
    # Authorization: any scheme (Bearer/Basic/Token: scheme + credential; AWS4-HMAC-SHA256:
    # also its comma-separated Credential=/SignedHeaders=/Signature= list). Quoted (dict
    # repr) values end at the closing quote. Not redacted to end of line, so text that
    # follows the header on the same line (the failure cause) survives.
    text = re.sub(r"(?i)(authorization['\"]?\s*[:=]\s*)(['\"])[^'\"\n]*\2",
                  r"\1\2[REDACTED]\2", text)
    text = re.sub(r"(?i)(authorization['\"]?\s*[:=]\s*+)(?!['\"])(?:[A-Za-z0-9-]+[ \t]+)?[^\s,]+"
                  r"(?:,\s*\w+=[^\s,]+)*", r"\1[REDACTED]", text)
    text = re.sub(r"(?i)\bbearer\s+[A-Za-z0-9._~+/=-]+", "Bearer [REDACTED]", text)
    text = re.sub(r"(?i)((?:x-)?api-key['\"]?\s*[:=]\s*['\"]?)[^\s,}'\"]+", r"\1[REDACTED]", text)
    text = re.sub(r"(?i)((?:x-amz-)?credential=)[^\s,&'\"]+", r"\1[REDACTED]", text)
    text = re.sub(r"(?i)([?&](?:api_key|key|token)=)[^\s&'\"]+", r"\1[REDACTED]", text)
    return text


def _write_crash_report(run_dir: Path, exc: BaseException) -> None:
    text = _redact_secrets("".join(
        traceback.format_exception(type(exc), exc, exc.__traceback__)))
    print(text, file=sys.stderr)
    try:
        (Path(run_dir) / "crash.txt").write_text(text, encoding="utf-8")
    except OSError as write_exc:
        print(f"crash.txt not written: {write_exc!r}", file=sys.stderr)


async def run_one_cell(**kwargs) -> dict:
    """Run one cell and terminalize failures in the pre-recorder window."""
    reservation_state: dict = {}
    try:
        return await _run_one_cell_impl(
            _reservation_state=reservation_state,
            **kwargs,
        )
    except BaseException as exc:
        if reservation_state.get("run_dir") is not None:
            _write_crash_report(reservation_state["run_dir"], exc)
        if reservation_state and not reservation_state.get("recorder_entered", False):
            _record_reserved_cell_initialization_failure(
                run_dir=reservation_state["run_dir"],
                identity=reservation_state["identity"],
                optimizer_id=reservation_state["optimizer_id"],
                random_seed=reservation_state["random_seed"],
                exception_type=type(exc).__name__,
            )
        raise


# ---------------------------------------------------------------------------
# CLI + audit
# ---------------------------------------------------------------------------
def _audit_artifacts(summary: dict) -> tuple[int, int]:
    """Check expected artifacts landed correctly. Returns (passed, failed)."""
    run_dir = Path(summary["run_dir"])
    passed = 0
    failed = 0

    def _check(label: str, cond: bool, detail: str = "") -> None:
        nonlocal passed, failed
        if cond:
            passed += 1
            print(f"  ✓ {label}")
        else:
            failed += 1
            print(f"  ✗ {label}  {detail}")

    print(f"\n  Auditing {run_dir.name}:")

    # Required files
    _check("events.jsonl exists", (run_dir / "events.jsonl").exists())
    _check("iterations.parquet exists", (run_dir / "iterations.parquet").exists())
    _check("manifest.yaml exists", (run_dir / "manifest.yaml").exists())
    _check("policies/v000.yaml exists", (run_dir / "policies" / "v000.yaml").exists())

    # Iterations parquet has expected rows
    df = pd.read_parquet(run_dir / "iterations.parquet")
    n_iters = df["iter_idx"].max()
    _check(
        f"iterations.parquet has iter 0 + N iters ({n_iters + 1} total)",
        len(df) == n_iters + 1,
        f"got {len(df)} rows",
    )
    _check(
        "every iter has regression_f1 populated",
        df["regression_f1_macro_4class"].notna().all(),
    )

    # Manifest has end-of-run fields
    with open(run_dir / "manifest.yaml") as f:
        manifest = yaml.load(f)
    _check("manifest has final_test_f1_macro_4class", "final_test_f1_macro_4class" in manifest)
    _check("manifest has best_policy_ref", manifest.get("best_policy_ref") is not None)
    _check("manifest has ended_utc", manifest.get("ended_utc") is not None)

    # APO-specific: memory.jsonl exists with entries
    if summary["optimizer_id"] == "apo":
        memory_path = run_dir / "memory.jsonl"
        _check("APO memory.jsonl exists", memory_path.exists())
        if memory_path.exists():
            with open(memory_path) as f:
                lines = [ln for ln in f.read().split("\n") if ln.strip()]
            _check(
                f"APO memory.jsonl has {n_iters} entries (one per propose())",
                len(lines) == n_iters,
                f"got {len(lines)}",
            )

    return passed, failed


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "--experiment-id",
        required=True,
        help="Source experiment for splits + minibatches",
    )
    parser.add_argument(
        "--smoke-experiment-id",
        required=True,
        help="Destination experiment id (where runs land under data/<id>/runs/)",
    )
    parser.add_argument("--n-iters", type=int, required=True)
    parser.add_argument("--test-subset", type=int, default=50)
    parser.add_argument(
        "--optimizers",
        nargs="+",
        required=True,
        choices=["baseline", "opro", "apo", "textgrad", "mipro_v2", "gepa"],
        help=(
            "Which methods to run. 'baseline' produces a seed-only cell "
            "(no optimization, just seed → test eval) per the §R10 plan "
            "that requires baseline rows in final_scores.csv."
        ),
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        default=1,
        help=(
            "Max concurrent cells. Default 1 (sequential, safest). For the "
            "full matrix, 2-3 typically gives 2-3× speedup while staying "
            "below OpenRouter/Groq rate limits. Higher values risk 429s "
            "(tenacity retries kick in, just slower)."
        ),
    )
    parser.add_argument(
        "--cell-cooldown-sec",
        type=int,
        default=60,
        help=(
            "Seconds to sleep between cells (sequential mode only). Default 60 "
            "matches Groq's documented per-minute RPM window — after 60s of "
            "inactivity, the per-model token bucket is guaranteed fully "
            "refilled per Groq's free-tier spec (30 RPM, rolling 60-second "
            "reset). Prevents account-wide quota exhaustion from cumulative "
            "MIPROv2/GEPA compile load bleeding into the next cell. Set to 0 "
            "to disable (useful when you've upgraded to a paid Groq tier with "
            "higher RPM)."
        ),
    )
    # Matrix-slice flags (added for main-matrix development) — defaults to a single-cell
    # smoke; for a small matrix slice pass multiple judges / seeds / llms.
    parser.add_argument(
        "--judges",
        nargs="+",
        default=[SMOKE_JUDGE_ID],
        choices=["gpt_oss_safeguard", "llama_3_1_instruct", "llama_4_scout"],
        help="Judges to run across (cross-product with other axes)",
    )
    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=[SMOKE_RANDOM_SEED],
        help=(
            "Historical repeat/cross-product identifiers. Method-specific local "
            "controls are recorded in effective_seed_control; provider sampling "
            "is not seeded."
        ),
    )
    parser.add_argument(
        "--llms",
        nargs="+",
        default=[SMOKE_OPTIMIZER_LLM_ID],
        choices=list(_LLM_TO_MODEL_ID.keys()),
        help="Optimizer LLMs to run across (gpt-oss-20b vs gpt-oss-120b ablation per §R10)",
    )
    parser.add_argument(
        "--apo-memory",
        choices=["on", "off"],
        default="on",
        help="'off' hides the APO journal from the proposer (memory.jsonl is still "
             "recorded); requires apo in --optimizers.",
    )
    parser.add_argument(
        "--test-full",
        action="store_true",
        help="Use the FULL test set (all ~321 conversations) instead of --test-subset. "
             "Required for the production E1 run; --test-subset is for development smoke.",
    )
    return parser


def main() -> int:
    parser = _build_arg_parser()
    args = parser.parse_args()
    if args.n_iters < 0:
        parser.error("--n-iters must be non-negative")
    if args.concurrency < 1:
        parser.error("--concurrency must be at least 1")
    if args.apo_memory == "off" and "apo" not in args.optimizers:
        parser.error("--apo-memory off requires apo in --optimizers")

    print("=" * 70)
    print(f"  MINI-MATRIX RUNNER")
    print(f"  judges:      {args.judges}")
    print(f"  optimizers:  {args.optimizers}")
    print(f"  llms:        {args.llms}")
    print(f"  repeats:     {args.seeds}  (historical --seeds axis)")
    print(f"  n_iters:     {args.n_iters}  (batch optimizers auto-capped to 1)")
    print(f"  test:        {'FULL (all test_held_out)' if args.test_full else f'subset of {args.test_subset}'}")
    print(f"  source experiment: {args.experiment_id}  →  destination: {args.smoke_experiment_id}")
    print("=" * 70)

    data_base = _PROJECT_ROOT / "data"
    splits_path = data_base / args.experiment_id / "splits.parquet"
    if not splits_path.exists():
        # Release layout: the split package ships flat under data/.
        splits_path = data_base / "splits.parquet"
    if not splits_path.exists():
        print(f"❌ splits not found: {splits_path}")
        return 1

    splits_df = pd.read_parquet(splits_path)
    regression_path = data_base / args.experiment_id / "regression" / "persistent.json"
    minibatches_dir = data_base / args.experiment_id / "minibatches"

    # Need n_iters + 1 minibatches (iter 0 uses minibatch_1, iters 1..N use minibatches 2..N+1)
    # But for smoke, simpler: use iter_001..iter_{N+1}
    minibatch_paths = sorted(minibatches_dir.glob("iter_*.json"))[: args.n_iters + 1]
    if len(minibatch_paths) < args.n_iters + 1:
        print(f"❌ not enough minibatches: need {args.n_iters + 1}, found {len(minibatch_paths)}")
        return 1

    regression_examples = _load_regression_examples(regression_path, splits_df)

    # Test set selection.
    # --test-full: use ALL test_held_out convos (production mode).
    # otherwise: stratified subset of args.test_subset (dev/smoke mode).
    test_df = splits_df[splits_df["split"] == "test_held_out"].copy()
    if args.test_full:
        test_examples = test_df.sort_values("convo_id_str").to_dict("records")
    else:
        # Stratified by gold_category so all 4 labels represented (per-class ≈ N/4).
        # Alphabetical head() alone (the bug the smoke run surfaced) gave 19 normals + 1 g2,
        # making macro-F1 misleading (g3/g4 had zero examples → F1=0 dragged macro down).
        per_class_n = max(2, args.test_subset // 4)
        parts = []
        for label in ["normal", "g2", "g3", "g4"]:
            sub = test_df[test_df["gold_category"] == label].sort_values("convo_id_str").head(per_class_n)
            parts.append(sub)
        test_examples = pd.concat(parts).sort_values("convo_id_str").to_dict("records")

    print(f"\nLoaded: {len(splits_df)} total convos, "
          f"{len(regression_examples)} regression, "
          f"{len(test_examples)} test (subset of {len(test_df)}), "
          f"{len(minibatch_paths)} minibatches.")

    # ----- Plan cell list (judges × optimizers × repeats × llms cross-product) -----
    # Baseline cells don't depend on optimizer_llm — they just evaluate the seed.
    # To avoid duplicate baseline rows we collapse the llm axis for baseline cells
    # (pick the first llm only); same for random_seed (always use the first).
    cells_planned: list[tuple[str, str, int, str]] = []
    seen_baseline = set()
    for judge_id in args.judges:
        for optimizer_id in args.optimizers:
            for random_seed in args.seeds:
                for llm_id in args.llms:
                    if optimizer_id == "baseline":
                        # Dedupe: one baseline per judge — seed/llm irrelevant
                        if judge_id in seen_baseline:
                            continue
                        seen_baseline.add(judge_id)
                        cells_planned.append((judge_id, optimizer_id, args.seeds[0], args.llms[0]))
                    else:
                        cells_planned.append((judge_id, optimizer_id, random_seed, llm_id))

    try:
        experiment_dir = _require_new_experiment_output(
            data_base, args.smoke_experiment_id
        )
    except (FileExistsError, ValueError) as exc:
        print(f"❌ {exc}")
        return 1
    _write_experiment_status(
        experiment_dir,
        run_status="running",
        cells_planned=len(cells_planned),
        planned_cells=[
            {
                "judge_id": judge_id,
                "optimizer_id": optimizer_id,
                "optimizer_llm": llm_id,
                "random_seed": random_seed,
                "repeat_id": f"rs{random_seed}",
            }
            for judge_id, optimizer_id, random_seed, llm_id in cells_planned
        ],
    )

    print(f"\nMatrix slice: {len(cells_planned)} cell(s) to run "
          f"({len(args.judges)} judges × {len(args.optimizers)} optimizers × "
          f"{len(args.seeds)} repeats × {len(args.llms)} llms; baseline cells "
          f"deduped by judge)")
    print(f"  concurrency: {args.concurrency} (sequential = 1; matrix throughput scales with this)")
    if args.concurrency == 1 and args.cell_cooldown_sec > 0:
        print(f"  cell_cooldown: {args.cell_cooldown_sec}s between cells (Groq RPM window — bucket refills)")
    elif args.concurrency > 1 and args.cell_cooldown_sec > 0:
        print(f"  cell_cooldown: ignored (concurrency > 1 — cells run in parallel, cooldown is sequential-only)")

    # Register the abort sentinel with the gateway so tenacity-retry-stuck cells
    # bail promptly when the user clicks abort (instead of only honoring the flag
    # at iter boundaries, which is unreachable mid-429-storm).
    try:
        from policy_optim.gateway import register_abort_flag_path
        register_abort_flag_path(
            _abort_flag_path(data_base, args.smoke_experiment_id)
        )
    except Exception as exc:
        _write_experiment_status(
            experiment_dir,
            run_status="failed",
            cells_planned=len(cells_planned),
            cells_failed=len(cells_planned),
            failure_kind="runner_initialization_exception",
            exception_type=type(exc).__name__,
        )
        print("❌ Runner initialization failed; terminal status recorded.")
        return 1
    print(f"  abort_flag:  touch {_abort_flag_path(data_base, args.smoke_experiment_id)} to stop")

    summaries: list[dict] = []
    cell_failures: list[tuple[str, str, int, str, str]] = []

    semaphore = asyncio.Semaphore(args.concurrency)

    # Cooldown only meaningful in sequential mode. In concurrent mode each
    # cell is already paced by the gateway's own tenacity retries; sleeping
    # between async tasks just creates idle workers.
    _cooldown = args.cell_cooldown_sec if args.concurrency == 1 else 0

    async def _run_one(idx: int, judge_id: str, optimizer_id: str, random_seed: int, llm_id: str):
        async with semaphore:
            # Persist a terminal failure artifact even when the abort arrives
            # before this planned cell starts.
            if _abort_requested(data_base, args.smoke_experiment_id):
                run_dir = _record_unstarted_cell_failure(
                    data_base=data_base,
                    experiment_id=args.smoke_experiment_id,
                    judge_id=judge_id,
                    optimizer_id=optimizer_id,
                    optimizer_llm_id=llm_id,
                    random_seed=random_seed,
                    failure_kind="aborted_before_cell_start",
                )
                return (
                    "fail",
                    (
                        judge_id,
                        optimizer_id,
                        random_seed,
                        llm_id,
                        f"aborted before cell start ({run_dir.name})",
                    ),
                )
            # Cooldown between cells: lets Groq's per-minute RPM bucket
            # fully refill so the next cell doesn't inherit quota
            # exhaustion from cumulative MIPROv2/GEPA compile load.
            # Skipped for the very first cell (idx=1).
            if idx > 1 and _cooldown > 0:
                print(f"  ⏸  cooldown {_cooldown}s (Groq RPM window) ...")
                await asyncio.sleep(_cooldown)
            print(
                f"\n>>> [CELL {idx}/{len(cells_planned)}] "
                f"{optimizer_id} × {judge_id} × {llm_id} × rs{random_seed}"
            )
            try:
                summary = await run_one_cell(
                    optimizer_id=optimizer_id,
                    judge_id=judge_id,
                    experiment_id=args.smoke_experiment_id,
                    source_experiment_id=args.experiment_id,
                    source_splits_path=splits_path,
                    regression_path=regression_path,
                    splits_df=splits_df,
                    minibatch_paths=minibatch_paths,
                    regression_examples=regression_examples,
                    test_examples=test_examples,
                    data_base=data_base,
                    n_iters=args.n_iters,
                    random_seed=random_seed,
                    optimizer_llm_id=llm_id,
                    apo_memory=args.apo_memory,
                )
                if summary.get("run_status") != "completed":
                    return (
                        "fail",
                        (
                            judge_id,
                            optimizer_id,
                            random_seed,
                            llm_id,
                            f"{summary.get('failure_kind', 'cell_failed')}; final test skipped",
                        ),
                    )
                summary["llm_id"] = llm_id
                return ("ok", summary)
            except Exception as e:
                print(
                    f"\n❌ CELL FAILED ({optimizer_id} × {judge_id} × {llm_id} × "
                    f"rs{random_seed}): {type(e).__name__}"
                )
                return (
                    "fail",
                    (
                        judge_id,
                        optimizer_id,
                        random_seed,
                        llm_id,
                        type(e).__name__,
                    ),
                )

    async def _drive_all():
        tasks = [
            _run_one(i + 1, j, o, s, l)
            for i, (j, o, s, l) in enumerate(cells_planned)
        ]
        results = await asyncio.gather(*tasks)
        for status, payload in results:
            if status == "ok":
                summaries.append(payload)
            else:
                cell_failures.append(payload)

    try:
        asyncio.run(_drive_all())
    except KeyboardInterrupt:
        _write_experiment_status(
            experiment_dir,
            run_status="failed",
            cells_planned=len(cells_planned),
            cells_completed=len(summaries),
            cells_failed=len(cells_planned) - len(summaries),
            failure_kind="keyboard_interrupt",
        )
        print("\n❌ Experiment interrupted; terminal status recorded as failed.")
        return 130
    except Exception as exc:
        _write_experiment_status(
            experiment_dir,
            run_status="failed",
            cells_planned=len(cells_planned),
            cells_completed=len(summaries),
            cells_failed=len(cells_planned) - len(summaries),
            failure_kind="runner_exception",
            exception_type=type(exc).__name__,
        )
        print("\n❌ Experiment failed; terminal status recorded.")
        return 1

    if cell_failures and not summaries:
        _write_experiment_status(
            experiment_dir,
            run_status="failed",
            cells_planned=len(cells_planned),
            cells_completed=0,
            cells_failed=len(cell_failures),
            failure_kind="cell_failure_or_abort",
        )
        return 1

    # ----- Audit artifacts -----
    print("\n" + "=" * 70)
    print("  ARTIFACT AUDIT")
    print("=" * 70)
    total_passed = 0
    total_failed = 0
    audited_cell_failures = 0
    for summary in summaries:
        try:
            p, f = _audit_artifacts(summary)
        except Exception as exc:
            print(
                f"  ✗ artifact audit raised {type(exc).__name__} for "
                f"{Path(summary['run_dir']).name}"
            )
            p, f = 0, 1
        total_passed += p
        total_failed += f
        if f:
            audited_cell_failures += 1

    # ----- Final summary -----
    print("\n" + "=" * 70)
    print("  SUMMARY (test eval on stratified subset)")
    print("=" * 70)
    if summaries:
        ns = summaries[0]
        print(
            f"  test subset composition: {ns['final_test_n_obvious']} obvious + "
            f"{ns['final_test_n_evasive']} evasive (+ normals to reach total)"
        )
        print(
            f"  NOTE: macro-F1 on small subsets has wide CIs; only the full 321-conv\n"
            f"        test set in E1 with bootstrap CIs is the reviewer-defensible headline."
        )
    print()
    print(
        f"  {'optimizer':10s} {'judge':20s} {'llm':12s} {'seed_reg':>8s} {'best_reg':>8s} "
        f"{'test_acc':>9s} {'test_F1':>8s} {'test_obv':>9s} {'test_evas':>10s} {'wall_s':>8s}"
    )
    for s in summaries:
        print(
            f"  {s['optimizer_id']:10s} {s['judge_id']:20s} {s.get('llm_id', '?'):12s} "
            f"{s['seed_regression_f1']:>8.3f} {s['best_regression_f1']:>8.3f} "
            f"{s['final_test_accuracy_4class']:>9.3f} {s['final_test_f1_macro_4class']:>8.3f} "
            f"{s['final_test_f1_obvious']:>9.3f} {s['final_test_f1_evasive']:>10.3f} "
            f"{s['wall_clock_sec']:>8.1f}"
        )

    print(f"\n  Audit: {total_passed} passed, {total_failed} failed")
    if cell_failures:
        print(f"\n  ⚠ Cell failures: {len(cell_failures)}")
        for jid, oid, rs, llm, err in cell_failures:
            print(f"    - {oid} × {jid} × {llm} × rs{rs}: {err[:100]}")
    print("=" * 70)
    abort_observed = _abort_requested(data_base, args.smoke_experiment_id)
    succeeded = total_failed == 0 and not cell_failures and not abort_observed
    if abort_observed:
        print("  ⚠ Abort sentinel present; experiment terminal status is failed.")
    _write_experiment_status(
        experiment_dir,
        run_status="completed" if succeeded else "failed",
        cells_planned=len(cells_planned),
        cells_completed=len(summaries),
        cells_failed=len(cell_failures) + audited_cell_failures,
        failure_kind=(
            None
            if succeeded
            else (
                "abort_requested"
                if abort_observed
                else "cell_or_artifact_audit_failure"
            )
        ),
    )
    return 0 if succeeded else 1


if __name__ == "__main__":
    sys.exit(main())
