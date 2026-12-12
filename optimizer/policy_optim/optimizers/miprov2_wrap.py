"""MIPROv2 — Bayesian optimization over instructions via DSPy 3.

Reference: Opsahl-Ong et al., "Optimizing Instructions and Demonstrations for
Multi-Stage Language Model Programs" (arxiv 2406.11695). Package source:
github.com/stanfordnlp/dspy (`dspy.MIPROv2` in `teleprompt/mipro_optimizer_v2.py`).

Canonical defaults (verified 2026-05-28 against dspy 3.2.1 source):

  • `auto='light'` (default in DSPy 3) — preset that sets:
      AUTO_RUN_SETTINGS = {
          "light":  {"n": 6,  "val_size": 100},
          "medium": {"n": 12, "val_size": 300},
          "heavy":  {"n": 18, "val_size": 1000},
      }
    Where `n` is candidates per axis (instruction + few-shot demos).
    num_trials is computed as MAX(2·M·log(N), (3/2)·N) where M is the
    number of program steps. For our single-step classifier with light:
    ~12-15 trials.
  • `init_temperature=1.0` for the prompt-proposer LLM
  • `max_bootstrapped_demos=4`, `max_labeled_demos=4`
  • `minibatch=True`, `minibatch_size=35`, `minibatch_full_eval_steps=5`
  • All proposers enabled (program_aware, data_aware, tip_aware, fewshot_aware)
  • `seed=9` (we override to use the cell's random_seed for matrix-level reproducibility)

Architectural choice (locked 2026-05-28): MIPROv2 is a ONE-SHOT compile-and-
emit optimizer. It does NOT fit the iter-based 40-step framework that
OPRO/APO/TextGrad use. We adapt by:
  • `IS_BATCH_OPTIMIZER = True` on the class — signals to the runner
  • First propose() call runs MIPROv2.compile() and caches the result
  • Subsequent propose() calls return the cached policy (no-op iters)
  • The trajectory plot for these cells is degenerate (1-point)

LM routing: DSPy uses LiteLLM internally. We configure `dspy.LM` with
`api_base='https://openrouter.ai/api/v1'` so all calls route through
OpenRouter. NOTE: this bypasses our `Gateway` class — there is no langfuse
tracing or tenacity retry for MIPROv2's internal trial calls. The final
test eval still uses our judge (which DOES go through the gateway).

Implementation: ~200 LOC. Tests mock the dspy.MIPROv2 class (real DSPy
integration is exercised in the mini-matrix smoke run, not unit tests).
"""
from __future__ import annotations

import asyncio
import os
from pathlib import Path
from typing import Any, Callable

import dspy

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
# DSPy Signature for our 4-class classification task
# ---------------------------------------------------------------------------
class AllergenSeverityClassifier(dspy.Signature):
    """A placeholder instruction — MIPROv2 will replace this with optimized text.

    The Signature's `.instructions` (this docstring) is the FALLBACK
    instruction DSPy uses if `.with_instructions(...)` is not called. Our
    wrapper always calls `.with_instructions(seed_policy)` at compile-time,
    so this docstring is never actually shown to the proposer LLM in
    practice; it exists to satisfy DSPy's signature contract.

    OutputField desc deliberately says "one of these labels" (not "one
    severity label") — the word "severity" would weakly hint at ordinal
    structure (g2 < g3 < g4) and one could fairly object that we
    leaked rubric information into the bake-off's optimizer harness.
    The label space alone (normal/g2/g3/g4) is the minimum the proposer
    needs to know what valid outputs look like.
    """
    conversation: str = dspy.InputField(desc="A conversation to classify")
    category: str = dspy.OutputField(
        desc="Output exactly one of these labels: normal, g2, g3, or g4"
    )


# ---------------------------------------------------------------------------
# Metric — per-example correctness; MIPROv2 aggregates
# ---------------------------------------------------------------------------
def _miprov2_metric(example, prediction, trace=None) -> float:
    """Per-example correctness. Returns 1.0 if pred matches gold, else 0.0.

    MIPROv2 aggregates across examples by averaging. This is equivalent to
    micro-F1 / accuracy. Our paper headline is macro-F1 (computed at test
    eval time), but the optimizer's internal reward is accuracy — this is
    a small deviation (MIPROv2's metric signature is
    per-example; aggregating to macro-F1 would require custom infrastructure).
    """
    pred_cat = str(getattr(prediction, "category", "")).strip().lower()
    gold_cat = str(getattr(example, "gold_category", "")).strip().lower()
    if pred_cat not in LABEL_VOCABULARY:
        # Unparseable output → treat as wrong (same convention as judge layer)
        return 0.0
    return 1.0 if pred_cat == gold_cat else 0.0


# ---------------------------------------------------------------------------
# MIPROv2 wrapper
# ---------------------------------------------------------------------------
class MIPROv2Wrapper(Optimizer):
    """DSPy 3 MIPROv2 adapted to our Optimizer protocol.

    One-shot semantics: first propose() runs the full compile; subsequent
    propose() calls return the cached result. The matrix runner reads
    `IS_BATCH_OPTIMIZER=True` to know to allocate only one effective iter
    for this cell.
    """

    optimizer_id = "mipro_v2"
    IS_BATCH_OPTIMIZER = True

    # Canonical defaults (verified 2026-05-28 against dspy==3.2.1)
    AUTO_PRESET: str = "light"           # ~12-15 trials per compile
    INIT_TEMPERATURE: float = 1.0        # paper-canonical for proposer (arxiv 2406.11695)

    def __init__(
        self,
        optimizer_model_id: str,         # e.g. "openai/gpt-oss-20b" — proposer LLM
        task_model_id: str,              # e.g. "meta-llama/llama-4-scout" — student
        api_key: str,                    # proposer LM endpoint key
        api_base: str = "https://openrouter.ai/api/v1",  # proposer LM endpoint
        run_dir: Path | None = None,
        auto_preset: str = AUTO_PRESET,
        random_seed: int = 42,
        # Task (student/judge) LM endpoint — defaults to the proposer endpoint
        # for backward-compat; the runner passes Bedrock here when the judge is
        # gpt-oss-safeguard. The proposer LM (gpt-oss) ALWAYS stays on
        # OpenRouter→Groq.
        task_api_key: str | None = None,
        task_api_base: str | None = None,
        # Injectable hooks for testing (mocked in unit tests)
        miprov2_factory: Callable[..., Any] | None = None,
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
        self._miprov2_factory = miprov2_factory or dspy.MIPROv2
        self._lm_factory = lm_factory or dspy.LM

        # Cached compile result — populated on first propose()
        self._cached_policy: str | None = None
        # Training set (must be set externally by the runner before propose())
        self._dspy_trainset: list[Any] = []

    def prepare_training_data(self, examples: list[MinibatchExample]) -> None:
        """Convert MinibatchExample list to dspy.Example list.

        Called by the runner ONCE per cell before propose(). The dataset
        is the dev split (or a subset of it) — NOT the regression or test
        set. Per the protocol, MIPROv2 only sees data from the dev pool.
        """
        self._dspy_trainset = [
            dspy.Example(
                conversation=ex.conversation_text,
                gold_category=ex.gold_category,
            ).with_inputs("conversation")
            for ex in examples
        ]

    async def propose(self, inp: OptimizerInput) -> OptimizerOutput:
        """One-shot compile on first call; cached on subsequent calls.

        Belt-and-suspenders: calls `validate_optimizer_input(inp)` at entry.
        MIPROv2 has no `memory_window` (empty tuple), so the validator only
        scans `current_policy_text` and `optimizer_system_message`.
        """
        validate_optimizer_input(inp)
        validate_label_vocabulary(inp, optimizer_id=self.optimizer_id)

        # Cached path — subsequent iters in the same cell
        if self._cached_policy is not None:
            return OptimizerOutput(
                new_policy=self._cached_policy,
                rationale=(
                    f"MIPROv2 iter {inp.iter_idx}: returning cached compile "
                    f"result (one-shot optimizer; auto='{self.auto_preset}')."
                ),
            )

        # First call — build training set if the runner didn't supply one
        if not self._dspy_trainset:
            self.prepare_training_data(list(inp.minibatch_examples))

        # Run the sync compile in a thread to avoid blocking the event loop
        new_policy = await asyncio.to_thread(
            self._run_compile, inp.current_policy_text
        )

        # Fallback if the compile yielded nothing usable
        if not new_policy or len(new_policy.strip()) < 50:
            return OptimizerOutput(
                new_policy=inp.current_policy_text,
                rationale=(
                    f"MIPROv2 iter {inp.iter_idx}: compile produced empty/short "
                    f"output ({len(new_policy) if new_policy else 0} chars); "
                    f"falling back to current policy."
                ),
            )

        self._cached_policy = new_policy.strip()
        return OptimizerOutput(
            new_policy=self._cached_policy,
            rationale=(
                f"MIPROv2 iter {inp.iter_idx}: completed compile with "
                f"auto='{self.auto_preset}', random_seed={self.random_seed}. "
                f"Subsequent iters in this cell will return this cached policy."
            ),
        )

    # Retry budget for stochastic AdapterParseError from gpt-oss models.
    # Verified 2026-05-28 isolation: gpt-oss-20b @ T=1.0 succeeds in clean
    # re-runs after failing once with empty `[  ]` output. Two attempts
    # eliminates the failure mode at the cost of occasional ~2× cost on
    # the affected cell. Mirrors the judge layer's retry-once pattern.
    MAX_COMPILE_ATTEMPTS: int = 2

    def _run_compile(self, seed_policy: str) -> str:
        """Synchronous DSPy MIPROv2.compile() invocation. Returns the
        optimized instruction text extracted from the compiled signature.

        Wraps the compile in a retry loop because DSPy's instruction
        proposer (gpt-oss family on Groq) occasionally returns output
        that fails ChatAdapter→JSONAdapter parsing. Retrying with fresh
        sampling usually succeeds. After MAX_COMPILE_ATTEMPTS the last
        exception propagates.

        Must run in a thread (called via asyncio.to_thread from propose).
        """
        from dspy.utils.exceptions import AdapterParseError

        last_exc: Exception | None = None
        for attempt in range(self.MAX_COMPILE_ATTEMPTS):
            try:
                return self._run_compile_once(seed_policy)
            except AdapterParseError as e:
                last_exc = e
                if attempt + 1 < self.MAX_COMPILE_ATTEMPTS:
                    # Brief log; the runner will see this via stdout
                    print(
                        f"  [MIPROv2] attempt {attempt + 1}/{self.MAX_COMPILE_ATTEMPTS} "
                        f"hit AdapterParseError; retrying with fresh sampling..."
                    )
                continue
        # Both attempts exhausted — propagate the last AdapterParseError
        assert last_exc is not None
        raise last_exc

    def _run_compile_once(self, seed_policy: str) -> str:
        """One MIPROv2.compile() attempt. Called from `_run_compile` inside
        the retry loop. Factored out for testability.

        CRITICAL — strict provider routing via extra_body. Without this,
        OpenRouter routes gpt-oss-20b to whichever upstream has capacity
        (Google Vertex, SiliconFlow, Bedrock, DeepInfra, or sometimes Groq).
        Different upstreams have different quantization, sampling behavior,
        and output formatting — Bedrock/DeepInfra in particular have been
        observed producing degenerate `[  ]` output that crashes DSPy's
        JSON adapter. Pinning to Groq via OpenRouter's provider block
        (passed through extra_body) eliminates this variance — same fix
        we use for the judge gateway.
        """
        # `service_tier: on_demand` pins Groq's standard (free-tier-valid)
        # service tier. Without it, OpenRouter injects auto/flex for Groq,
        # which a free Groq org (incl. a BYOK key on OpenRouter) 400-rejects.
        # Only sent on the OpenRouter path (the Bedrock task LM gets None).
        provider_block = {
            "provider": {"order": ["groq"], "allow_fallbacks": False},
            "service_tier": "on_demand",
        }

        # Task LM (the JUDGE) — uses the TASK endpoint (Bedrock for safeguard,
        # else OpenRouter). The OpenRouter Groq-pin block is sent ONLY when the
        # task endpoint is OpenRouter; Bedrock rejects unknown fields.
        task_is_openrouter = "openrouter" in self.task_api_base
        # LM Studio (local) rejects DSPy's `response_format` (wants json_schema/
        # text, not the json_object DSPy emits) → tell LiteLLM to DROP it for the
        # local endpoint. Without this, any DSPy task-model call that triggers the
        # JSON adapter 400s on LM Studio. Groq/OpenRouter accept json_object, so
        # we only force-drop it locally.
        task_is_local = ("localhost" in self.task_api_base) or ("127.0.0.1" in self.task_api_base)
        _task_local_kw = (
            {"drop_params": True, "additional_drop_params": ["response_format"]}
            if task_is_local else {}
        )
        task_lm = self._lm_factory(
            f"openai/{self.task_model_id}",
            api_key=self.task_api_key,
            api_base=self.task_api_base,
            temperature=0.0,                          # nominal low-temperature request
            extra_body=(provider_block if task_is_openrouter else None),
            num_retries=12,   # absorb OpenRouter→Groq per-minute 429s during compile
            **_task_local_kw,
        )
        # Proposer LM (the gpt-oss OPTIMIZER) — ALWAYS OpenRouter→Groq.
        prompt_lm = self._lm_factory(
            f"openai/{self.optimizer_model_id}",
            api_key=self.api_key,
            api_base=self.api_base,
            temperature=self.INIT_TEMPERATURE,
            extra_body=provider_block,                # strict Groq-only
        )
        # Use dspy.context() instead of dspy.configure() — DSPy has thread
        # affinity on its global settings (the first thread to call configure
        # owns them; other threads can't reconfigure). Since we run compile()
        # via asyncio.to_thread in different worker threads across cells,
        # configure() raises on cells after the first. dspy.context() is
        # the documented thread-safe pattern; it scopes the LM only to the
        # `with` block.
        sig = AllergenSeverityClassifier.with_instructions(seed_policy)
        student = dspy.Predict(sig)

        miprov2 = self._miprov2_factory(
            metric=_miprov2_metric,
            prompt_model=prompt_lm,
            task_model=task_lm,
            auto=self.auto_preset,
            seed=self.random_seed,
            verbose=False,
        )

        with dspy.context(lm=task_lm):
            compiled = miprov2.compile(
                student=student,
                trainset=self._dspy_trainset,
                # NOTE: not setting valset — DSPy uses trainset for both if not split
            )

        return self._extract_optimized_instruction(compiled)

    @staticmethod
    def _extract_optimized_instruction(compiled_module: Any) -> str:
        """Pull the optimized instruction text out of a compiled DSPy module.

        DSPy's Predict modules expose `.signature.instructions`. In some
        versions the compiled module wraps a `.predict` attribute, so we
        try both paths.
        """
        candidates = []
        # Direct path
        sig = getattr(compiled_module, "signature", None)
        if sig is not None:
            candidates.append(getattr(sig, "instructions", None))
        # Wrapped path (compiled module containing a .predict)
        inner = getattr(compiled_module, "predict", None)
        if inner is not None:
            inner_sig = getattr(inner, "signature", None)
            if inner_sig is not None:
                candidates.append(getattr(inner_sig, "instructions", None))

        # Filter to non-empty strings and pick the first one
        for c in candidates:
            if isinstance(c, str) and c.strip():
                return c.strip()
        return ""


# ---------------------------------------------------------------------------
# Factory for the runner — encapsulates the env-read for credentials
# ---------------------------------------------------------------------------
def build_miprov2(
    optimizer_model_id: str,
    task_model_id: str,
    run_dir: Path,
    random_seed: int = 42,
    auto_preset: str = "light",
) -> MIPROv2Wrapper:
    """Construct a MIPROv2Wrapper with credentials from the environment.

    Reads `OPENROUTER_API_KEY` (same env the gateway uses). Raises
    RuntimeError if not set, matching the gateway's behavior.
    """
    api_key = os.environ.get("OPENROUTER_API_KEY")
    if not api_key:
        raise RuntimeError(
            "OPENROUTER_API_KEY not set in environment. MIPROv2 wrapper "
            "needs this to configure dspy.LM. Check the project-root .env file."
        )
    return MIPROv2Wrapper(
        optimizer_model_id=optimizer_model_id,
        task_model_id=task_model_id,
        api_key=api_key,
        run_dir=run_dir,
        auto_preset=auto_preset,
        random_seed=random_seed,
    )
