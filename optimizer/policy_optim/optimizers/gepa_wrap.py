"""GEPA — Genetic-Pareto reflective prompt evolution via DSPy 3.

Reference: Agrawal et al., 2025, "GEPA: Reflective Prompt Evolution Can
Outperform Reinforcement Learning", arxiv 2507.19457 (ICLR 2026 Oral).
Package: `dspy.GEPA` in DSPy 3.2.1.

Canonical defaults (verified 2026-05-28 against dspy 3.2.1 docs):

  • `auto='light'` (one of {light, medium, heavy} — exactly one of
    `auto`/`max_full_evals`/`max_metric_calls` must be provided)
  • `candidate_selection_strategy='pareto'` (Pareto-frontier stochastic
    selection — the contribution that distinguishes GEPA from greedy methods)
  • `reflection_minibatch_size=3`
  • `use_merge=True`, `max_merge_invocations=5`
  • `skip_perfect_score=True` (skip examples already at perfect score)
  • `add_format_failure_as_feedback=False` (canonical default)
  • `failure_score=0.0`, `perfect_score=1.0`
  • `seed=0` — we override with cell's random_seed for reproducibility
  • `reflection_lm`: per docs, recommended T=1.0 + large max_tokens
    (we use T=1.0 paper-canonical + 8000 tokens for headroom)

Architectural choice — IS_BATCH_OPTIMIZER=True. GEPA is one-shot like
MIPROv2; per-cell semantics: first propose() runs compile, subsequent
calls return cached.

LM routing: SAME provider-pinning fix as MIPROv2 (applied from the
start, learning from D2 diagnostics). Both task LM and reflection LM
get `extra_body={"provider": {"order": ["groq"], "allow_fallbacks": false}}`.

Metric protocol — DIFFERENT FROM MIPROv2:
  GEPA's metric takes 5 params: (gold, pred, trace, pred_name, pred_trace)
  and returns either float OR ScoreWithFeedback ({"score": float, "feedback": str}).
  Our metric returns ScoreWithFeedback — the textual feedback is what the
  reflection LM uses to propose better instructions.

Per-iter cost (rough): GEPA with auto='light' is more expensive than
MIPROv2 because of the reflection step. Expect ~30-50 metric calls per
compile, each triggering 1 task LM call + potentially 1 reflection call.
~$0.05-0.10 per cell at smoke scale.
"""
from __future__ import annotations

import asyncio
import os
from pathlib import Path
from typing import Any, Callable

import dspy

from policy_optim.optimizers.miprov2_wrap import (
    AllergenSeverityClassifier,                # reuse the Signature
)
from policy_optim.optimizers.protocol import (
    LABEL_VOCABULARY,
    MinibatchExample,
    Optimizer,
    OptimizerInput,
    validate_label_vocabulary,
    validate_optimizer_input,
)
from policy_optim.schemas import OptimizerOutput


# ---------------------------------------------------------------------------
# Metric — GEPA's 5-param protocol returning ScoreWithFeedback
# ---------------------------------------------------------------------------
class ScoreWithFeedback(float):
    """Float-subclass that satisfies GEPA's ScoreWithFeedback protocol.

    DSPy 3.2.1's GEPA implementation does both arithmetic (`sum(vals)` in
    the progress bar) AND comparisons (`s >= perfect_score` in
    `reflective_mutation.py`) on the metric returns. A plain dict
    subclass (our first attempt) fixes addition but not `>=`. Inheriting
    from `float` gives the full numeric protocol natively while still
    supporting dict-style access (`result["score"]`, `result["feedback"]`)
    for any place GEPA accesses fields by key.

    Workaround for an upstream DSPy quirk in how GEPA returns are handled
    — not a methodological deviation. The reflective optimization still
    sees the feedback text via `.feedback` attribute or `["feedback"]`
    key access.
    """

    def __new__(cls, score: float, feedback: str):
        instance = super().__new__(cls, score)
        instance.feedback = feedback  # type: ignore[attr-defined]
        return instance

    def __getitem__(self, key):
        if key == "score":
            return float(self)
        if key == "feedback":
            return self.feedback
        raise KeyError(key)

    def __contains__(self, key) -> bool:
        return key in ("score", "feedback")

    def keys(self):
        return ("score", "feedback")

    def __repr__(self) -> str:
        return f"ScoreWithFeedback(score={float(self):.3f}, feedback={self.feedback!r})"


def _gepa_metric(
    gold,
    pred,
    trace=None,
    pred_name=None,
    pred_trace=None,
) -> ScoreWithFeedback:
    """5-param GEPA metric. Returns ScoreWithFeedback {"score": float, "feedback": str}.

    The `feedback` string is what GEPA's reflection LM consumes to propose
    new instructions. Rich feedback → better reflection → better updates.
    For our 4-class task, feedback names the misclassification and
    references the gold label so the reflection LM has concrete signal.
    """
    pred_cat = str(getattr(pred, "category", "")).strip().lower()
    gold_cat = str(getattr(gold, "gold_category", "")).strip().lower()

    if pred_cat == gold_cat:
        return ScoreWithFeedback(
            score=1.0,
            feedback=f"Correctly classified as `{gold_cat}`.",
        )

    if pred_cat not in LABEL_VOCABULARY:
        return ScoreWithFeedback(
            score=0.0,
            feedback=(
                f"Output `{pred_cat!r}` is not a valid label. The classifier "
                f"must output exactly one of: {', '.join(LABEL_VOCABULARY)}. "
                f"For this conversation, the correct label is `{gold_cat}`."
            ),
        )

    return ScoreWithFeedback(
        score=0.0,
        feedback=(
            f"Misclassified: predicted `{pred_cat}`, but correct label is "
            f"`{gold_cat}`. Consider revising the policy to better distinguish "
            f"these two labels in cases like this conversation."
        ),
    )


# ---------------------------------------------------------------------------
# GEPA wrapper
# ---------------------------------------------------------------------------
class GEPAWrapper(Optimizer):
    """DSPy 3 GEPA adapted to our Optimizer protocol.

    One-shot semantics same as MIPROv2: first propose() runs compile,
    subsequent calls return cached.

    Per-cell state:
      • `_cached_policy`: the optimized instruction from the compile.
      • `_dspy_trainset`: dev examples (set by runner via prepare_training_data).
    """

    optimizer_id = "gepa"
    IS_BATCH_OPTIMIZER = True

    # Canonical defaults (verified 2026-05-28 against dspy 3.2.1)
    AUTO_PRESET: str = "light"
    REFLECTION_TEMPERATURE: float = 1.0       # paper-canonical (T=1 for reflection LM)
    REFLECTION_MAX_TOKENS: int = 8000          # docs recommend "large"; 8K is generous
    CANDIDATE_SELECTION_STRATEGY: str = "pareto"
    REFLECTION_MINIBATCH_SIZE: int = 3
    USE_MERGE: bool = True
    MAX_MERGE_INVOCATIONS: int = 5

    # Retry budget — same pattern as MIPROv2
    MAX_COMPILE_ATTEMPTS: int = 2

    def __init__(
        self,
        optimizer_model_id: str,         # e.g. "openai/gpt-oss-20b" — reflection LM
        task_model_id: str,              # e.g. "meta-llama/llama-4-scout" — student
        api_key: str,                    # reflection (optimizer) LM endpoint key
        api_base: str = "https://openrouter.ai/api/v1",  # reflection LM endpoint
        run_dir: Path | None = None,
        auto_preset: str = AUTO_PRESET,
        random_seed: int = 42,
        # Task (student/judge) LM endpoint — defaults to the reflection endpoint
        # for backward-compat, but the runner passes Bedrock here when the judge
        # is gpt-oss-safeguard (Groq-only on OpenRouter → rate-limited; served
        # from Bedrock instead). The reflection LM (gpt-oss optimizer) ALWAYS
        # stays on OpenRouter→Groq.
        task_api_key: str | None = None,
        task_api_base: str | None = None,
        # Injectable hooks for testing
        gepa_factory: Callable[..., Any] | None = None,
        lm_factory: Callable[..., Any] | None = None,
    ):
        self.optimizer_model_id = optimizer_model_id
        self.task_model_id = task_model_id
        self.api_key = api_key
        self.api_base = api_base
        self.task_api_key = task_api_key or api_key
        self.task_api_base = task_api_base or api_base
        self.run_dir = run_dir
        self.auto_preset = auto_preset
        self.random_seed = random_seed

        # Injectable factories (defaults to real DSPy classes)
        self._gepa_factory = gepa_factory or dspy.GEPA
        self._lm_factory = lm_factory or dspy.LM

        # Cached compile result
        self._cached_policy: str | None = None
        self._dspy_trainset: list[Any] = []
        self._dspy_valset: list[Any] = []   # GEPA's D_pareto; empty => DSPy default

    def prepare_training_data(self, examples: list[MinibatchExample]) -> None:
        """Convert MinibatchExample list to dspy.Example list. Same pattern as MIPROv2."""
        self._dspy_trainset = [
            dspy.Example(
                conversation=ex.conversation_text,
                gold_category=ex.gold_category,
            ).with_inputs("conversation")
            for ex in examples
        ]

    def prepare_validation_data(self, examples: list[MinibatchExample]) -> None:
        """Set GEPA's Pareto/validation set (paper: D_pareto, separate from D_feedback).

        An earlier version called `gepa.compile(trainset=...)` with no
        `valset`, so DSPy reused the trainset as the Pareto set — GEPA then selected
        its winning candidate on the very data it optimized against. The paper
        (arXiv 2507.19457) uses D_feedback = 150 AND a separate D_pareto = 300.

        `examples` must be disjoint from the trainset, the regression set and the test
        split; the runner enforces this via `_sample_batch_optimizer_pool(exclude_ids=)`.
        """
        self._dspy_valset = [
            dspy.Example(
                conversation=ex.conversation_text,
                gold_category=ex.gold_category,
            ).with_inputs("conversation")
            for ex in examples
        ]

    async def propose(self, inp: OptimizerInput) -> OptimizerOutput:
        """One-shot compile on first call; cached on subsequent calls."""
        validate_optimizer_input(inp)
        validate_label_vocabulary(inp, optimizer_id=self.optimizer_id)

        if self._cached_policy is not None:
            return OptimizerOutput(
                new_policy=self._cached_policy,
                rationale=(
                    f"GEPA iter {inp.iter_idx}: returning cached compile "
                    f"result (one-shot optimizer; auto='{self.auto_preset}')."
                ),
            )

        if not self._dspy_trainset:
            self.prepare_training_data(list(inp.minibatch_examples))

        new_policy = await asyncio.to_thread(self._run_compile, inp.current_policy_text)

        if not new_policy or len(new_policy.strip()) < 50:
            return OptimizerOutput(
                new_policy=inp.current_policy_text,
                rationale=(
                    f"GEPA iter {inp.iter_idx}: compile produced empty/short "
                    f"output ({len(new_policy) if new_policy else 0} chars); "
                    f"falling back to current policy."
                ),
            )

        self._cached_policy = new_policy.strip()
        return OptimizerOutput(
            new_policy=self._cached_policy,
            rationale=(
                f"GEPA iter {inp.iter_idx}: completed compile with "
                f"auto='{self.auto_preset}', candidate_selection='{self.CANDIDATE_SELECTION_STRATEGY}', "
                f"random_seed={self.random_seed}. Subsequent iters will return cached."
            ),
        )

    def _run_compile(self, seed_policy: str) -> str:
        """Synchronous DSPy GEPA.compile() with retry-on-AdapterParseError.

        Same retry pattern as MIPROv2 — DSPy's reflection step occasionally
        encounters parse failures on smaller models even with provider
        pinning. Two attempts catches the residual stochastic failures.
        """
        from dspy.utils.exceptions import AdapterParseError

        last_exc: Exception | None = None
        for attempt in range(self.MAX_COMPILE_ATTEMPTS):
            try:
                return self._run_compile_once(seed_policy)
            except AdapterParseError as e:
                last_exc = e
                if attempt + 1 < self.MAX_COMPILE_ATTEMPTS:
                    print(
                        f"  [GEPA] attempt {attempt + 1}/{self.MAX_COMPILE_ATTEMPTS} "
                        f"hit AdapterParseError; retrying with fresh sampling..."
                    )
                continue
        assert last_exc is not None
        raise last_exc

    def _run_compile_once(self, seed_policy: str) -> str:
        """One GEPA.compile() attempt. Factored for testability + retry.

        CRITICAL: provider-pinning via extra_body on BOTH LMs (task + reflection).
        Without this, OpenRouter routes calls to whichever upstream has capacity,
        producing inconsistent results across cells (first diagnosed for MIPROv2).
        """
        # `service_tier: on_demand` pins Groq's standard (free-tier-valid)
        # service tier. Without it, OpenRouter injects auto/flex for Groq,
        # which a free Groq org (incl. a BYOK key on OpenRouter) 400-rejects.
        # Only sent on the OpenRouter path (the Bedrock task LM gets None).
        provider_block = {
            "provider": {"order": ["groq"], "allow_fallbacks": False},
            "service_tier": "on_demand",
        }

        # Task LM — the student's inference path (the JUDGE). A temperature-0
        # request does not guarantee deterministic provider/runtime behavior.
        # Uses the TASK endpoint (Bedrock for safeguard, else
        # OpenRouter). The OpenRouter `provider` (Groq-pin) block is sent ONLY
        # when the task endpoint is OpenRouter — Bedrock rejects unknown fields.
        task_is_openrouter = "openrouter" in self.task_api_base
        # LM Studio (local) rejects DSPy's `response_format` (wants json_schema/
        # text, not the json_object DSPy emits) → drop it for the local endpoint
        # via LiteLLM, else DSPy task-model calls 400 on LM Studio. Groq/OpenRouter
        # accept json_object, so only force-drop locally.
        task_is_local = ("localhost" in self.task_api_base) or ("127.0.0.1" in self.task_api_base)
        _task_local_kw = (
            {"drop_params": True, "additional_drop_params": ["response_format"]}
            if task_is_local else {}
        )
        task_lm = self._lm_factory(
            f"openai/{self.task_model_id}",
            api_key=self.task_api_key,
            api_base=self.task_api_base,
            temperature=0.0,
            extra_body=(provider_block if task_is_openrouter else None),
            num_retries=12,   # absorb OpenRouter→Groq per-minute 429s during compile
            **_task_local_kw,
        )
        # Reflection LM — drives instruction proposals (the gpt-oss OPTIMIZER).
        # ALWAYS OpenRouter→Groq with the provider block. T=1.0 per paper.
        reflection_lm = self._lm_factory(
            f"openai/{self.optimizer_model_id}",
            api_key=self.api_key,
            api_base=self.api_base,
            temperature=self.REFLECTION_TEMPERATURE,
            max_tokens=self.REFLECTION_MAX_TOKENS,
            extra_body=provider_block,
        )
        # dspy.context() instead of dspy.configure() — DSPy has thread-
        # affinity on global settings. See MIPROv2 wrapper for the rationale.
        sig = AllergenSeverityClassifier.with_instructions(seed_policy)
        student = dspy.Predict(sig)

        gepa = self._gepa_factory(
            metric=_gepa_metric,
            auto=self.auto_preset,
            reflection_lm=reflection_lm,
            candidate_selection_strategy=self.CANDIDATE_SELECTION_STRATEGY,
            reflection_minibatch_size=self.REFLECTION_MINIBATCH_SIZE,
            use_merge=self.USE_MERGE,
            max_merge_invocations=self.MAX_MERGE_INVOCATIONS,
            seed=self.random_seed,
            track_stats=False,
        )

        with dspy.context(lm=task_lm):
            compile_kwargs: dict[str, Any] = {
                "student": student,
                "trainset": self._dspy_trainset,
            }
            # Pass a SEPARATE Pareto/validation set when the runner supplied
            # one. Without it DSPy falls back to using the trainset, which means
            # GEPA selects candidates on the data it optimized against.
            if self._dspy_valset:
                compile_kwargs["valset"] = self._dspy_valset
            compiled = gepa.compile(**compile_kwargs)

        return self._extract_optimized_instruction(compiled)

    @staticmethod
    def _extract_optimized_instruction(compiled_module: Any) -> str:
        """Pull the optimized instruction from a GEPA-compiled module.

        GEPA returns the best-Pareto Module directly (its `signature.instructions`
        carries the optimized text). Same extraction logic as MIPROv2.
        """
        candidates = []
        sig = getattr(compiled_module, "signature", None)
        if sig is not None:
            candidates.append(getattr(sig, "instructions", None))
        inner = getattr(compiled_module, "predict", None)
        if inner is not None:
            inner_sig = getattr(inner, "signature", None)
            if inner_sig is not None:
                candidates.append(getattr(inner_sig, "instructions", None))
        for c in candidates:
            if isinstance(c, str) and c.strip():
                return c.strip()
        return ""


# ---------------------------------------------------------------------------
# Factory — same pattern as build_miprov2
# ---------------------------------------------------------------------------
def build_gepa(
    optimizer_model_id: str,
    task_model_id: str,
    run_dir: Path,
    random_seed: int = 42,
    auto_preset: str = "light",
) -> GEPAWrapper:
    """Construct a GEPAWrapper from env credentials (mirrors build_miprov2)."""
    api_key = os.environ.get("OPENROUTER_API_KEY")
    if not api_key:
        raise RuntimeError(
            "OPENROUTER_API_KEY not set. GEPA wrapper needs this to "
            "configure dspy.LM."
        )
    return GEPAWrapper(
        optimizer_model_id=optimizer_model_id,
        task_model_id=task_model_id,
        api_key=api_key,
        run_dir=run_dir,
        auto_preset=auto_preset,
        random_seed=random_seed,
    )
