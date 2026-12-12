"""TextGrad — textual gradient descent on the policy text.

Reference: Yuksekgonul et al., "TextGrad: Automatic 'Differentiation' via Text",
Nature 2024 / arxiv 2406.07496. Package source: github.com/zou-group/textgrad.

Canonical behavior (verified 2026-05-28 against the published `textgrad`
package's `TGD` class — full PDF was 404 at fetch time, but the package
source defines the algorithm authoritatively; the paper is a direct
description of what the package does):

  • SINGLE CANDIDATE per optimization step (no beam search, no N=8)
  • TWO-STAGE PIPELINE — gradient computation then update application:
      1. Backward (gradient) call: critique the current variable given the
         observed loss. Returns natural-language feedback.
      2. Step (update) call: apply the gradient by rewriting the variable.
         Returns the new variable text, extracted from `<IMPROVED_VARIABLE>`
         tags per canonical TGD convention.
  • DEFAULT gradient_memory=0 (no cross-iter memory; memory is APO+memory's
    job in our ladder, not TextGrad's)
  • NO IN-CONTEXT EXAMPLES, NO CONSTRAINTS (canonical defaults)
  • Tags: `<IMPROVED_VARIABLE>` / `</IMPROVED_VARIABLE>` around the new policy

The methodological delta vs APO+memory (our novel contribution) is that
APO+memory does failure analysis + policy update IN ONE LLM CALL, while
TextGrad splits these into two calls with the textual gradient as the
first-class intermediate artifact. This is the exact knob we're testing:
does the explicit gradient stage help?

Implementation note: we re-implement the algorithm faithfully rather than
wrap the `textgrad` package because the package builds on LiteLLM/OpenAI
abstractions that don't compose with our async gateway, strict Groq
routing, langfuse tracing, and tenacity retry policy. The algorithm is
unchanged; only the I/O layer differs.

Per-iter flow (cost: 2 optimizer calls + 36 judge-scoring calls):
  1. Receive OptimizerInput (current policy + minibatch with failures)
  2. Build loss block from minibatch failures
  3. Backward call → textual gradient (critique)
  4. Update call → new policy (extracted from <IMPROVED_VARIABLE> tags)
  5. Return OptimizerOutput
"""
from __future__ import annotations

import re

from policy_optim.gateway import Gateway
from policy_optim.optimizers.protocol import (
    MinibatchExample,
    Optimizer,
    OptimizerInput,
    ScorePolicyFn,
    validate_label_vocabulary,
    validate_optimizer_input,
)
from policy_optim.schemas import OptimizerOutput


# ---------------------------------------------------------------------------
# Canonical TGD tags (per textgrad/optimizer/optimizer.py default)
# ---------------------------------------------------------------------------
TGD_OPEN_TAG = "<IMPROVED_VARIABLE>"
TGD_CLOSE_TAG = "</IMPROVED_VARIABLE>"


# ---------------------------------------------------------------------------
# Prompts — adapted from textgrad/optimizer/optimizer_prompts.py defaults
# ---------------------------------------------------------------------------
# The TextGrad package's GRADIENT_TEMPLATE wraps observations + feedback.
# We mirror its structure: <CONVERSATION> wraps the eval result, <FEEDBACK>
# wraps the natural-language failure summary. Gradient prompt asks the LLM
# to critique the variable based on this.
_GRADIENT_SYSTEM = """\
You are part of an optimization system. Your role is to provide CONCRETE \
feedback (a "textual gradient") on the variable being optimized, based on \
the observed conversation and the loss/feedback information. Your output \
should describe what specific changes to the variable would reduce the \
loss — but DO NOT rewrite the variable itself. Just describe the changes \
that should be made.

The variable being optimized is a system-message policy for a 4-class \
classifier with labels: normal, g2, g3, g4. The classifier reads \
conversations and outputs one of these labels.
"""

_GRADIENT_USER_TEMPLATE = """\
<CONVERSATION>
The current policy is being used as the classifier's system message:

{current_policy}

The classifier was evaluated on a minibatch of conversations. Here are \
the failures and successes:

FAILURES (classifier got these wrong):
{failures_block}

SUCCESSES (classifier got these right — preserve what's working):
{passes_block}
</CONVERSATION>

<FEEDBACK>
Aggregate per-class F1 on this minibatch: {per_class_pretty}.
The classifier mispredicted {n_failures} / {n_total} examples. The \
optimization target is to reduce these failures without breaking the \
successes.
</FEEDBACK>

Provide concrete textual feedback (the "gradient") describing what \
specific changes to the policy would reduce the loss. Focus on the \
patterns you observe in the failures. Do NOT rewrite the policy — just \
describe what should change and why.
"""

# The UPDATE prompt — adapted from textgrad/optimizer_prompts.py
# OPTIMIZER_SYSTEM_PROMPT + TGD_PROMPT_PREFIX + TGD_PROMPT_SUFFIX. We
# follow the canonical pattern: brief role, then variable + gradient,
# then strict tag-extraction instruction.
_UPDATE_SYSTEM = f"""\
You are part of an optimization system that improves a text variable \
based on textual feedback (the "gradient"). You will be given:
  • The variable to improve (the current policy)
  • A description of the variable's role
  • Feedback describing what should change

Your task is to produce an improved version of the variable that addresses \
the feedback. Wrap the new variable in {TGD_OPEN_TAG}...{TGD_CLOSE_TAG} tags. \
Output ONLY the improved variable inside the tags — no other commentary, \
no explanation, no markdown fences.
"""

_UPDATE_USER_TEMPLATE = f"""\
Here is the role of the variable you will improve:
<ROLE>
A system-message policy for a 4-class classifier (labels: normal, g2, g3, g4) \
that reads conversations about food allergens and assigns a severity label.
</ROLE>

Here is the variable's current value:
<VARIABLE>
{{current_policy}}
</VARIABLE>

Here is the feedback (textual gradient):
<FEEDBACK>
{{gradient}}
</FEEDBACK>

Apply this feedback to produce an improved variable. Send the improved \
variable in the following format:

{TGD_OPEN_TAG}
[the new policy text here — this becomes the classifier's system message]
{TGD_CLOSE_TAG}
"""


def _format_examples_block(examples: list[MinibatchExample], limit: int) -> str:
    """Render a list of examples for the gradient prompt — convo + gold + pred."""
    if not examples:
        return "(none)"
    lines = []
    for ex in examples[:limit]:
        text = ex.conversation_text.strip()
        if len(text) > 500:
            text = text[:500] + "..."
        lines.append(
            f"convo_id: {ex.convo_id}\n"
            f"gold: {ex.gold_category}\n"
            f"classifier predicted: {ex.judge_pred}\n"
            f"classifier reason: {ex.judge_reason.strip()}\n"
            f"conversation: {text}"
        )
    return "\n\n---\n\n".join(lines)


def _extract_improved_variable(raw: str) -> str:
    """Extract the policy text between <IMPROVED_VARIABLE>...</IMPROVED_VARIABLE>.

    Returns empty string if no valid extraction. Caller must validate length.
    Robust to extra whitespace and stray markdown around the tags.
    """
    pattern = re.compile(
        re.escape(TGD_OPEN_TAG) + r"(.*?)" + re.escape(TGD_CLOSE_TAG),
        re.DOTALL,
    )
    m = pattern.search(raw)
    if m is None:
        return ""
    return m.group(1).strip()


# ---------------------------------------------------------------------------
# TextGrad optimizer
# ---------------------------------------------------------------------------
class TextGradOptimizer(Optimizer):
    """Faithful re-implementation of TextGrad's TGD algorithm for our gateway.

    Two-stage per iter:
      1. `_compute_gradient`: backward pass — gradient engine critiques the
         current policy given observed failures. Returns a natural-language
         description of what should change. Output is free text (no JSON
         schema; the gradient is descriptive prose).
      2. `_apply_update`: step — update engine rewrites the policy applying
         the gradient. Output wrapped in `<IMPROVED_VARIABLE>` tags per
         canonical TGD convention. Extracted text becomes the new policy.

    Both stages use the same optimizer LLM (gpt-oss-20b on Groq). The
    TextGrad paper sometimes uses two different engines (e.g., GPT-4 for
    gradient, GPT-3.5 for update); we use one engine for both because the
    paper's two-engine setup primarily addresses cost (small fast model for
    forward, large slow model for backward) which doesn't apply here — both
    our calls are to the same optimizer slot for the matrix's ablation
    cleanness.

    Per-iter cost: 2 optimizer LLM calls + 36 judge-scoring calls (for the
    emitted policy's minibatch score, surfaced into IterationRecord).
    """

    optimizer_id = "textgrad"

    # Canonical TGD: single candidate per step, no beam search.
    N_CANDIDATES: int = 1
    # T=1.0 matches OPRO + APO+memory and aligns with paper practice of T=1
    # for proposal-diversity LLMs. textgrad package doesn't pin this so we
    # have latitude; choosing 1.0 keeps the bake-off ablation clean.
    TEMPERATURE: float = 1.0
    # canonical gradient_memory=0 — no cross-iter memory. APO+memory has memory.
    GRADIENT_MEMORY: int = 0

    def __init__(
        self,
        gateway: Gateway,
        optimizer_model_id: str,
        judge_scorer: ScorePolicyFn,
        max_tokens_gradient: int = 600,
        max_tokens_update: int = 3000,
        n_failing_examples: int = 6,
        n_passing_examples: int = 2,
    ):
        self.gateway = gateway
        self.optimizer_model_id = optimizer_model_id
        self.judge_scorer = judge_scorer
        self.max_tokens_gradient = max_tokens_gradient
        self.max_tokens_update = max_tokens_update
        self.n_failing_examples = n_failing_examples
        self.n_passing_examples = n_passing_examples

    async def _compute_gradient(self, inp: OptimizerInput) -> str:
        """Backward pass — produce a natural-language critique."""
        failing = [
            ex for ex in inp.minibatch_examples if ex.judge_pred != ex.gold_category
        ]
        passing = [
            ex for ex in inp.minibatch_examples if ex.judge_pred == ex.gold_category
        ]
        failures_block = _format_examples_block(failing, self.n_failing_examples)
        passes_block = _format_examples_block(passing, self.n_passing_examples)
        per_class_pretty = ", ".join(
            f"{k}={v:.2f}" for k, v in inp.minibatch_metrics.f1_per_class.items()
        )

        user_msg = _GRADIENT_USER_TEMPLATE.format(
            current_policy=inp.current_policy_text.strip(),
            failures_block=failures_block,
            passes_block=passes_block,
            per_class_pretty=per_class_pretty,
            n_failures=len(failing),
            n_total=len(inp.minibatch_examples),
        )

        call = await self.gateway.call(
            model=self.optimizer_model_id,
            messages=[
                {"role": "system", "content": _GRADIENT_SYSTEM},
                {"role": "user", "content": user_msg},
            ],
            response_format=None,                         # free text — descriptive prose
            provider={"order": ["groq"], "allow_fallbacks": False},
            temperature=self.TEMPERATURE,
            max_tokens=self.max_tokens_gradient,
        )
        return call.raw_content.strip()

    async def _apply_update(self, current_policy: str, gradient: str) -> str:
        """Step — apply the gradient, extracting the new variable from tags."""
        user_msg = _UPDATE_USER_TEMPLATE.format(
            current_policy=current_policy.strip(),
            gradient=gradient.strip(),
        )
        call = await self.gateway.call(
            model=self.optimizer_model_id,
            messages=[
                {"role": "system", "content": _UPDATE_SYSTEM},
                {"role": "user", "content": user_msg},
            ],
            response_format=None,                         # free text with TGD tags
            provider={"order": ["groq"], "allow_fallbacks": False},
            temperature=self.TEMPERATURE,
            max_tokens=self.max_tokens_update,
        )
        new_text = _extract_improved_variable(call.raw_content)
        # If extraction failed, fall back to raw (caller validates length)
        return new_text if new_text else call.raw_content.strip()

    async def propose(self, inp: OptimizerInput) -> OptimizerOutput:
        """Two-stage textual gradient descent: gradient call → update call.

        Belt-and-suspenders: calls `validate_optimizer_input(inp)` at entry
        (idempotent if the runner already did). TextGrad has no memory
        state of its own (canonical gradient_memory=0), so the only leak
        surface is current_policy_text + optimizer_system_message — both
        already covered by the validator.
        """
        validate_optimizer_input(inp)
        validate_label_vocabulary(inp, optimizer_id=self.optimizer_id)

        # Backward pass — compute textual gradient
        gradient = await self._compute_gradient(inp)
        if not gradient or len(gradient) < 20:
            # Degenerate gradient — fall back to no-change emission
            return OptimizerOutput(
                new_policy=inp.current_policy_text,
                rationale=(
                    f"TextGrad iter {inp.iter_idx}: gradient engine produced "
                    f"degenerate output ({len(gradient)} chars); emitting "
                    f"current policy unchanged. Cell continues with no edit."
                ),
            )

        # Step — apply gradient to produce new variable
        new_policy = await self._apply_update(inp.current_policy_text, gradient)

        if not new_policy or len(new_policy) < 50:
            # Update extraction failed (Pydantic would reject) — fall back
            return OptimizerOutput(
                new_policy=inp.current_policy_text,
                rationale=(
                    f"TextGrad iter {inp.iter_idx}: update engine output "
                    f"failed extraction (got {len(new_policy)} chars); "
                    f"emitting current policy unchanged. Gradient was: "
                    f"{gradient[:200]!r}"
                ),
            )

        return OptimizerOutput(
            new_policy=new_policy,
            rationale=(
                f"TextGrad iter {inp.iter_idx}: applied textual gradient "
                f"({len(gradient)} chars) to current policy. Gradient excerpt: "
                f"{gradient[:200]!r}"
            )[:400],
        )
