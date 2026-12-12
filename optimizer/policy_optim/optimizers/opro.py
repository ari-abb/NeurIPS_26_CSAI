"""OPRO — LLM-as-optimizer with scalar-history trajectory.

Reference: Yang et al., ICLR 2024 ("Large Language Models as Optimizers"),
arxiv 2309.03409v3 §2.2 + §5.1. Verified 2026-05-28 against the paper.

CANONICAL DEFAULTS (do not change without revisiting the methodology
defense; deviations would need to be flagged in the paper):

  • Top-20 (prompt, score) pairs in the meta-prompt          [§5.1]
  • Sorted ASCENDING by score (worst → best)                 [§2.2]
  • 3 randomly-sampled exemplars per step                    [§5.1]
  • 8 candidate prompts per step — 8 separate LLM calls      [§5.1]
  • Temperature 1.0 for the optimizer LLM                    [§5.1]
  • All 8 candidates enter the trajectory (scored, then added)
  • Emitted policy = best-of-8 by minibatch macro-F1

Scoring deviation: the paper scores on a "training set." We score each
candidate on the CURRENT MINIBATCH (36 examples). The optimizer prompt sees
three randomly sampled conversation/label exemplars from that minibatch; it
does not receive the batch's judge errors or error-linked failure traces.

OPRO does NOT request a rationale from the optimizer LLM — the canonical
prompt asks only for an instruction. We populate `OptimizerOutput.rationale`
with a synthetic string describing which-of-8 was selected and its score,
which is informative for logs without changing the algorithm.
"""
from __future__ import annotations

import asyncio
import random
import re

from policy_optim.gateway import Gateway
from policy_optim.optimizers.protocol import (
    CandidateScore,
    MinibatchExample,
    Optimizer,
    OptimizerInput,
    ScorePolicyFn,
    validate_label_vocabulary,
)
from policy_optim.schemas import OptimizerOutput


# ---------------------------------------------------------------------------
# Meta-prompt template — adapted to our 4-class classification task
# ---------------------------------------------------------------------------
# The paper's template (§C, Figure 4 for instruction induction) reads roughly:
#   "Your task is to generate the instruction <INS>. Below are some previous
#    instructions with their scores. The score ranges from 0 to 100.
#    [history]
#    Below are some problems.
#    [exemplars]
#    Generate an instruction that is different from all the instructions <INS>
#    above, and has a higher score than all the instructions <INS> above."
#
# We adapt to our domain: "policy" instead of "instruction"; conversations
# with gold labels instead of Q/A pairs. The structure (history block →
# exemplars block → generate instruction) is preserved verbatim.
_META_PROMPT_TEMPLATE = """\
Your task is to write a system-message policy <POLICY> for a 4-class \
classifier. The classifier reads a conversation and outputs exactly one \
label in the `category` field: normal, g2, g3, g4.

Below are some past <POLICY>s with their scores. The score is 0–100 \
(higher is better); the policies are sorted from worst to best:

{history_block}

Below are some example conversations the classifier should label correctly:

{exemplars_block}

Generate a <POLICY> that is different from all <POLICY>s above and that \
will achieve a higher score than all of them. The <POLICY> will be used \
directly as the classifier's system message. Keep it concise (under 500 \
words). Output ONLY the <POLICY> text — no score predictions, no commentary, \
no markdown fences, just the policy text itself.

<POLICY>:
"""


def _format_history_block(trajectory: list[tuple[str, float]], top_k: int) -> str:
    """Take top-K trajectory entries by score; format ascending (worst→best)."""
    if not trajectory:
        return "(no past policies yet; this is the first iteration)"

    # Sort ascending by score, then take the top K BEST scores. The paper
    # is explicit: top-20 BY SCORE, sorted ASCENDING in the prompt. That
    # means we keep the 20 highest-scoring entries, then display them
    # worst→best so the highest score appears last (closest to the
    # "generate a new <POLICY>" instruction).
    sorted_asc = sorted(trajectory, key=lambda p: p[1])
    top_k_best = sorted_asc[-top_k:]  # the K highest by score, still ascending

    lines = []
    for policy_text, score in top_k_best:
        # Score formatted to 1 decimal place; multiply F1 by 100 per paper convention
        lines.append(f"text:\n{policy_text.strip()}\nscore:\n{score * 100:.1f}\n")
    return "\n".join(lines)


def _format_exemplars_block(
    examples: tuple[MinibatchExample, ...],
    rng: random.Random,
    n: int,
) -> str:
    """Sample n random exemplars (per paper); show conversation + gold label."""
    if not examples:
        return "(no exemplars available)"

    sampled = rng.sample(list(examples), min(n, len(examples)))
    lines = []
    for ex in sampled:
        # Truncate very long conversations to keep meta-prompt size reasonable
        text = ex.conversation_text.strip()
        if len(text) > 800:
            text = text[:800] + "..."
        lines.append(f"Conversation:\n{text}\nCorrect label: {ex.gold_category}\n")
    return "\n".join(lines)


def _strip_policy_output(raw: str) -> str:
    """Best-effort cleanup of the optimizer LLM's output.

    Optimizer LLMs sometimes wrap with markdown fences or prepend prose
    despite explicit instructions. We strip these conservatively.
    """
    text = raw.strip()
    # Strip markdown code fences if present (```...``` or ```text...```)
    if text.startswith("```"):
        fence_end = text.find("```", 3)
        if fence_end > 0:
            inner = text[3:fence_end]
            # Skip optional language hint on first line
            nl = inner.find("\n")
            if nl >= 0:
                inner = inner[nl + 1:]
            text = inner.strip()
    # Strip a leading "<POLICY>:" or "Policy:" prefix if the model echoed our template
    text = re.sub(r"^\s*<?policy>?:\s*", "", text, count=1, flags=re.IGNORECASE)
    return text.strip()


# ---------------------------------------------------------------------------
# OPRO Optimizer
# ---------------------------------------------------------------------------
class OPROOptimizer(Optimizer):
    """Canonical OPRO per §5.1 of arxiv 2309.03409v3.

    Per-cell state:
      • `trajectory`: list of (policy_text, score_macro_f1) — grows by
        `n_candidates` (8) per propose() call.

    The trajectory is bootstrapped with the seed policy + its iter-0
    minibatch score via `initialize_with_seed(...)`. After that, each
    `propose()` call adds 8 new entries and emits the best one.

    The optimizer LLM (gpt-oss-20b primary; gpt-oss-120b ablation) is
    called via the gateway with `temperature=1.0` (paper default) and
    no `response_format` constraint — OPRO's output is free text, not
    structured JSON. The schema enforcement lives in pydantic
    `OptimizerOutput` post-validation.
    """

    optimizer_id = "opro"

    # Paper-canonical defaults (verified §5.1 / §2.2 of arxiv 2309.03409v3).
    # Changing any of these would deviate from canon — flag explicitly if so.
    N_CANDIDATES: int = 8
    TOP_K_HISTORY: int = 20
    N_EXEMPLARS: int = 3
    TEMPERATURE: float = 1.0

    def __init__(
        self,
        gateway: Gateway,
        optimizer_model_id: str,
        judge_scorer: ScorePolicyFn,
        random_seed: int = 42,
        max_tokens_per_candidate: int = 800,
    ):
        self.gateway = gateway
        self.optimizer_model_id = optimizer_model_id
        self.judge_scorer = judge_scorer
        self.rng = random.Random(random_seed)
        self.max_tokens_per_candidate = max_tokens_per_candidate

        # Per-cell trajectory state. Empty until initialize_with_seed() runs.
        self.trajectory: list[tuple[str, float]] = []

    def initialize_with_seed(self, seed_policy_text: str, seed_score: float) -> None:
        """Bootstrap the trajectory with the seed policy and its iter-0 score.

        Must be called once by the runner before the first `propose()`. The
        seed_score is the macro-F1 of the seed policy on iter-0's minibatch
        (or on the regression set for the baseline measurement — either
        gives the optimizer a valid starting reference).
        """
        if self.trajectory:
            raise RuntimeError(
                "OPRO trajectory already initialized; refusing to re-seed."
            )
        self.trajectory.append((seed_policy_text.strip(), float(seed_score)))

    def _build_meta_prompt(self, inp: OptimizerInput) -> str:
        """Construct the OPRO meta-prompt for this iter."""
        history = _format_history_block(self.trajectory, self.TOP_K_HISTORY)
        exemplars = _format_exemplars_block(
            inp.minibatch_examples, self.rng, self.N_EXEMPLARS
        )
        return _META_PROMPT_TEMPLATE.format(
            history_block=history,
            exemplars_block=exemplars,
        )

    async def _sample_one_candidate(self, meta_prompt: str) -> str:
        """One optimizer LLM call → one candidate policy text."""
        call = await self.gateway.call(
            model=self.optimizer_model_id,
            messages=[{"role": "user", "content": meta_prompt}],
            response_format=None,                       # free text, not JSON
            provider={"order": ["groq"], "allow_fallbacks": False},  # strict Groq pin
            temperature=self.TEMPERATURE,
            max_tokens=self.max_tokens_per_candidate,
        )
        return _strip_policy_output(call.raw_content)

    # Minimum policy text length to be considered a usable candidate.
    # Matches OptimizerOutput's Pydantic min_length=50; candidates shorter
    # than this are filtered before scoring (avoids burning judge calls on
    # garbage outputs from T=1.0 sampling).
    MIN_CANDIDATE_LEN: int = 50

    async def propose(self, inp: OptimizerInput) -> OptimizerOutput:
        """Generate 8 candidates, score each on the minibatch, emit the best.

        Per paper §5.1: sample N_CANDIDATES (=8) from the meta-prompt, score
        each on the current minibatch, add all to the trajectory, return
        the best.

        Robustness (added 2026-05-28 after smoke run found empty outputs):
        candidates shorter than `MIN_CANDIDATE_LEN` are filtered before
        scoring. If ALL 8 come back too short (rare but possible under
        T=1.0), we fall back to the highest-scoring historical policy and
        record the degenerate iter in the rationale.

        If the trajectory is empty (init_with_seed not called), raises —
        OPRO requires a starting reference.
        """
        validate_label_vocabulary(inp, optimizer_id=self.optimizer_id)
        if not self.trajectory:
            raise RuntimeError(
                "OPRO: trajectory empty. Call initialize_with_seed(...) "
                "before the first propose()."
            )

        meta_prompt = self._build_meta_prompt(inp)

        # Sample 8 candidates concurrently (each is one optimizer LLM call)
        candidate_texts = await asyncio.gather(
            *[self._sample_one_candidate(meta_prompt) for _ in range(self.N_CANDIDATES)]
        )

        # Filter degenerate (too-short) candidates BEFORE scoring — saves
        # judge calls and avoids producing invalid OptimizerOutput downstream.
        valid_texts = [t for t in candidate_texts if len(t) >= self.MIN_CANDIDATE_LEN]
        n_dropped = self.N_CANDIDATES - len(valid_texts)

        if not valid_texts:
            # All 8 were degenerate. Fall back to the best historical policy.
            # This keeps the run going; the iter is essentially a no-op.
            best_hist_text, best_hist_score = max(self.trajectory, key=lambda p: p[1])
            return OptimizerOutput(
                new_policy=best_hist_text,
                rationale=(
                    f"OPRO iter {inp.iter_idx}: all {self.N_CANDIDATES} candidates "
                    f"came back below MIN_CANDIDATE_LEN={self.MIN_CANDIDATE_LEN}. "
                    f"Falling back to best historical policy (score "
                    f"{best_hist_score:.3f}). Trajectory size: {len(self.trajectory)}."
                ),
            )

        # Score valid candidates on the current minibatch (concurrent).
        candidate_scores: list[CandidateScore] = await asyncio.gather(
            *[
                self.judge_scorer(text, inp.minibatch_examples)
                for text in valid_texts
            ]
        )

        # Add all valid candidates to the trajectory (per paper §2.2).
        for text, score in zip(valid_texts, candidate_scores):
            self.trajectory.append((text, float(score.macro_f1_4class)))

        # Emit the best by macro-F1 (the primary objective)
        best_idx = max(
            range(len(candidate_scores)),
            key=lambda i: candidate_scores[i].macro_f1_4class,
        )
        best_text = valid_texts[best_idx]
        best_macro = candidate_scores[best_idx].macro_f1_4class

        suffix = f", {n_dropped} dropped as too-short" if n_dropped else ""
        return OptimizerOutput(
            new_policy=best_text,
            rationale=(
                f"OPRO iter {inp.iter_idx}: best of {len(valid_texts)} valid "
                f"candidates{suffix} by minibatch macro-F1 ({best_macro:.3f}). "
                f"Trajectory size: {len(self.trajectory)} "
                f"(top-{self.TOP_K_HISTORY} fed to optimizer)."
            ),
        )
