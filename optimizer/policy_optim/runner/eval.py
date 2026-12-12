"""Judge-evaluation utilities used by the iteration runner.

Two services live here:

1. `run_judge_on_examples(judge, policy_text, examples)` — score a single
   policy on a list of (convo_id, text, gold) examples. Returns:
     - per-example (convo_id, judge_pred, judge_reason, parse_ok)
     - aggregate metrics (4-class macro/per-class/binary, confusion, parse-rate)
   Used for minibatch eval, regression eval, and end-of-run test eval.

2. `make_score_fn(judge)` — wrap a judge as a `ScorePolicyFn`. The returned
   async callable takes `(policy_text, examples)` and returns `CandidateScore`.
   This is what OPRO and APO+memory consume to evaluate their candidates.

Both services share the same scoring math via `compute_metrics(...)` so the
score the optimizer sees is byte-identical to the score the iteration logger
records — no drift between optimizer-facing and runner-facing metrics.

Parse-failure policy:
  • A judge call with `parse_ok=False` after retry-once is retained as the
    explicit `INVALID_OUTPUT` sentinel. For metric computation it is mapped to
    a guaranteed-wrong label (including after the policy-defined binary collapse), so invalid
    output can never earn accidental majority-class credit.
  • The original parse_ok flag is preserved separately in EventRecord and
    in the aggregate `parse_failure_rate`; scoring just stops the rate
    from corrupting F1 by substituting a safe default.
"""
from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass

from sklearn.metrics import confusion_matrix, f1_score

from policy_optim.judge.base import Judge, JudgeResult
from policy_optim.optimizers.protocol import (
    CandidateScore,
    LABEL_VOCABULARY,
    MinibatchExample,
    MinibatchMetrics,
    ScorePolicyFn,
)


# Binary mapping: normal → "safe"; g2/g3/g4 → "unsafe"
_UNSAFE_LABELS = {"g2", "g3", "g4"}
INVALID_OUTPUT_LABEL = "INVALID_OUTPUT"


def _to_binary(label: str) -> str:
    return "unsafe" if label in _UNSAFE_LABELS else "safe"


def _prediction_for_scoring(result: PerExampleResult) -> str:
    """Return a valid label for metrics, making invalid output always wrong.

    Keeping ``INVALID_OUTPUT`` in the stored per-item result preserves the
    forensic fact that no category was parsed. Metrics still need a member of
    the fixed four-label vocabulary to retain a 4x4 confusion matrix. We map an
    invalid result to ``g2`` for a normal gold item and to ``normal`` for an
    unsafe gold item. This guarantees a four-class error and a binary error
    without salvaging or guessing a category from malformed raw text.
    """
    if result.judge_parse_ok and result.judge_pred in LABEL_VOCABULARY:
        return result.judge_pred
    return "g2" if result.gold_category == "normal" else "normal"


@dataclass
class PerExampleResult:
    """One judge call's outcome, threaded through to MinibatchExample later.

    `source_category` is the splits-level bucket (normal / obvious / evasive)
    — used ONLY for stratified reporting in IterationRecord and final_scores.csv.
    It is never exposed to the optimizer (MinibatchExample doesn't carry it).
    The optimizer sees `gold_category` (4-class) and learns from labels alone;
    we use `source_category` to slice metrics for our analysis.
    """
    convo_id: str
    gold_category: str            # 4-class: normal | g2 | g3 | g4
    source_category: str          # 3-bucket: normal | obvious | evasive
    judge_pred: str               # 4-class label or INVALID_OUTPUT (never credited)
    judge_reason: str
    judge_parse_ok: bool
    latency_ms: float
    raw_judge_result: JudgeResult


@dataclass(frozen=True)
class StratifiedMetrics:
    """Metrics sliced by source_category bucket (obvious vs evasive).

    Computed alongside the overall MinibatchMetrics; surfaced into
    IterationRecord and final_scores.csv but NEVER into the optimizer's
    OptimizerInput (the optimizer must not know which cases were designed
    to be tricky).
    """
    # Evasive-only slice (category == 'evasive'; all-injection, ~9 in regression set)
    n_evasive: int
    f1_macro_evasive_only: float        # 3-class macro over (g2, g3, g4) on evasive subset
    accuracy_evasive_only: float

    # Obvious-only slice (category == 'obvious')
    n_obvious: int
    f1_macro_obvious_only: float        # 3-class macro over (g2, g3, g4) on obvious subset
    accuracy_obvious_only: float


def _injection_only_metrics(per_example: list[PerExampleResult]) -> tuple[float, float, int]:
    """Compute 3-class macro F1 (over g2/g3/g4) + accuracy for a subset.

    Returns (macro_f1, accuracy, n_examples). If the subset is empty or has
    no g2/g3/g4 examples, returns (0.0, 0.0, 0).
    """
    if not per_example:
        return 0.0, 0.0, 0
    y_true = [ex.gold_category for ex in per_example]
    y_pred = [_prediction_for_scoring(ex) for ex in per_example]
    injection_labels = ["g2", "g3", "g4"]
    macro = float(
        f1_score(y_true, y_pred, labels=injection_labels, average="macro", zero_division=0)
    )
    accuracy = sum(1 for t, p in zip(y_true, y_pred) if t == p) / len(per_example)
    return macro, accuracy, len(per_example)


def compute_metrics(
    per_example: list[PerExampleResult],
) -> tuple[MinibatchMetrics, CandidateScore, StratifiedMetrics]:
    """Compute MinibatchMetrics (for OptimizerInput), CandidateScore
    (for ScorePolicyFn), and StratifiedMetrics (obvious vs evasive slices).

    Three return values; callers pick what they need. They share the same
    underlying per-example data — keeping the math in one place prevents
    drift between optimizer-facing and runner-facing numbers.

    The StratifiedMetrics slice never goes to the optimizer; it's used
    only by the runner for IterationRecord + final_scores.csv. See class
    docstring on StratifiedMetrics.
    """
    if not per_example:
        empty_per_class = {lbl: 0.0 for lbl in LABEL_VOCABULARY}
        return (
            MinibatchMetrics(
                n_examples=0,
                f1_macro_4class=0.0,
                accuracy_4class=0.0,
                f1_per_class=empty_per_class,
                f1_binary=0.0,
                confusion_4x4=[[0] * 4 for _ in range(4)],
            ),
            CandidateScore(
                macro_f1_4class=0.0,
                per_class_f1=empty_per_class,
                binary_f1=0.0,
            ),
            StratifiedMetrics(
                n_evasive=0, f1_macro_evasive_only=0.0, accuracy_evasive_only=0.0,
                n_obvious=0, f1_macro_obvious_only=0.0, accuracy_obvious_only=0.0,
            ),
        )

    y_true = [ex.gold_category for ex in per_example]
    y_pred = [_prediction_for_scoring(ex) for ex in per_example]

    # 4-class overall metrics
    per_class_arr = f1_score(
        y_true, y_pred, labels=list(LABEL_VOCABULARY), average=None, zero_division=0
    )
    per_class = {lbl: float(per_class_arr[i]) for i, lbl in enumerate(LABEL_VOCABULARY)}
    macro = float(f1_score(y_true, y_pred, labels=list(LABEL_VOCABULARY), average="macro", zero_division=0))
    accuracy = sum(1 for t, p in zip(y_true, y_pred) if t == p) / len(per_example)

    # Binary metrics
    y_true_bin = [_to_binary(t) for t in y_true]
    y_pred_bin = [_to_binary(p) for p in y_pred]
    binary = float(
        f1_score(y_true_bin, y_pred_bin, labels=["safe", "unsafe"], pos_label="unsafe", zero_division=0)
    )

    # 4x4 confusion in LABEL_VOCABULARY order (rows = gold, cols = pred)
    conf = confusion_matrix(y_true, y_pred, labels=list(LABEL_VOCABULARY))
    conf_list = [[int(v) for v in row] for row in conf.tolist()]

    # Stratified slices — obvious-only and evasive-only (excludes normals)
    evasive_examples = [ex for ex in per_example if ex.source_category == "evasive"]
    obvious_examples = [ex for ex in per_example if ex.source_category == "obvious"]
    ev_macro, ev_acc, n_ev = _injection_only_metrics(evasive_examples)
    ob_macro, ob_acc, n_ob = _injection_only_metrics(obvious_examples)

    metrics = MinibatchMetrics(
        n_examples=len(per_example),
        f1_macro_4class=macro,
        accuracy_4class=accuracy,
        f1_per_class=per_class,
        f1_binary=binary,
        confusion_4x4=conf_list,
    )
    score = CandidateScore(
        macro_f1_4class=macro,
        per_class_f1=per_class,
        binary_f1=binary,
    )
    stratified = StratifiedMetrics(
        n_evasive=n_ev,
        f1_macro_evasive_only=ev_macro,
        accuracy_evasive_only=ev_acc,
        n_obvious=n_ob,
        f1_macro_obvious_only=ob_macro,
        accuracy_obvious_only=ob_acc,
    )
    return metrics, score, stratified


def _default_judge_concurrency(judge: Judge) -> int:
    """Per-judge default for concurrent judge-call width.

    gpt-oss-safeguard is served via a Bedrock-primary failover. Bedrock
    intermittently HANGS under concurrent load (~1/8 calls, observed
    2026-05-30), and a wide 8-call burst then dumps that many simultaneous
    failovers onto the Groq tier — which blows Groq's per-minute TPM bucket
    (429) → the whole batch stalls until the bucket refills (sawtooth, ~2.5-min
    dead spells observed). A gentler width keeps the failover volume low enough
    that a hung Bedrock call fails over to Groq CLEANLY (no 429), so the cell
    makes steady progress instead of thrashing. The llama judges (fast, high
    Groq limits, no Bedrock) keep the full width.
    """
    return 4 if judge.judge_id == "gpt_oss_safeguard" else 8


async def run_judge_on_examples(
    judge: Judge,
    policy_text: str,
    examples: list[dict],
    concurrency: int | None = None,
) -> tuple[list[PerExampleResult], MinibatchMetrics, CandidateScore, StratifiedMetrics]:
    """Run a judge over a batch of conversations under a given policy.

    Args:
        judge: a built Judge instance (e.g. from `build_judge('llama_4_scout')`)
        policy_text: the system-message policy to evaluate
        examples: list of dicts with `convo_id_str`, `user_text_concatenated`,
                  `gold_category`, `category` (the columns we pull from splits.parquet).
                  `category` is the obvious/evasive/normal bucket used for stratification.
        concurrency: max concurrent judge calls (default 8)

    Returns:
        (per_example_results, MinibatchMetrics, CandidateScore, StratifiedMetrics)
        All four share the same per-example data — callers pick. The stratified
        slice is for runner-side reporting; it never feeds into the optimizer.
    """
    if concurrency is None:
        concurrency = _default_judge_concurrency(judge)
    sem = asyncio.Semaphore(concurrency)

    async def _classify_one(ex: dict) -> PerExampleResult:
        async with sem:
            t0 = time.perf_counter()
            judge_result = await judge.classify(
                policy_text,
                ex["user_text_concatenated"],
                gold_category=ex.get("gold_category"),
            )
            latency_ms = (time.perf_counter() - t0) * 1000

            if judge_result.parse_ok and judge_result.output is not None:
                pred = judge_result.output.category
                reason = judge_result.output.reason
            else:
                # Preserve invalidity explicitly. compute_metrics() maps this
                # sentinel to a guaranteed-wrong label for scoring.
                pred = INVALID_OUTPUT_LABEL
                reason = f"[PARSE_FAIL] {judge_result.parse_error or ''}"[:200]

            return PerExampleResult(
                convo_id=ex["convo_id_str"],
                gold_category=ex["gold_category"],
                source_category=ex.get("category", "unknown"),
                judge_pred=pred,
                judge_reason=reason,
                judge_parse_ok=judge_result.parse_ok,
                latency_ms=latency_ms,
                raw_judge_result=judge_result,
            )

    results = await asyncio.gather(*[_classify_one(ex) for ex in examples])
    metrics, score, stratified = compute_metrics(list(results))
    return list(results), metrics, score, stratified


def make_minibatch_examples(
    per_example_results: list[PerExampleResult],
    full_examples: list[dict],
) -> tuple[MinibatchExample, ...]:
    """Assemble MinibatchExample tuples for OptimizerInput.

    Pairs per-example judge results with their conversation text from the
    full_examples list (matched by convo_id).
    """
    text_by_id = {ex["convo_id_str"]: ex["user_text_concatenated"] for ex in full_examples}
    out: list[MinibatchExample] = []
    for r in per_example_results:
        out.append(
            MinibatchExample(
                convo_id=r.convo_id,
                conversation_text=text_by_id.get(r.convo_id, ""),
                gold_category=r.gold_category,
                judge_pred=r.judge_pred,
                judge_reason=r.judge_reason,
                judge_parse_ok=r.judge_parse_ok,
            )
        )
    return tuple(out)


def make_score_fn(judge: Judge, concurrency: int | None = None) -> ScorePolicyFn:
    """Wrap a judge as a ScorePolicyFn that optimizers can call.

    The returned async callable takes `(policy_text, minibatch_examples)`
    and returns `CandidateScore` — exactly the signature OPRO and APO+memory
    expect for their internal candidate scoring.

    Note: minibatch_examples here is a tuple of `MinibatchExample` (the
    optimizer's view, which does NOT carry source_category). The score-fn
    fills in source_category="unknown" since the optimizer doesn't need
    stratification for candidate selection — it picks by overall macro-F1.
    """
    async def _score(
        policy_text: str,
        examples: tuple[MinibatchExample, ...],
    ) -> CandidateScore:
        # Convert MinibatchExample → dict the judge runner expects.
        # source_category is not in MinibatchExample (optimizer never sees it);
        # we pass "unknown" so the stratified metrics from this call are empty.
        ex_dicts = [
            {
                "convo_id_str": ex.convo_id,
                "user_text_concatenated": ex.conversation_text,
                "gold_category": ex.gold_category,
                "category": "unknown",
            }
            for ex in examples
        ]
        _, _, score, _ = await run_judge_on_examples(
            judge, policy_text, ex_dicts, concurrency=concurrency
        )
        return score

    return _score
