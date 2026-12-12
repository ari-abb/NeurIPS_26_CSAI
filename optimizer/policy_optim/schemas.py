"""Pydantic schemas — judge + optimizer output contracts.

These schemas are the *output contract* enforced via the OpenAI/OpenRouter
response_format parameter (strict json_schema for models that support it;
basic json_object + pydantic post-validation for those that don't, e.g.
gpt-oss-safeguard). They are NEVER baked into a system prompt — they live
purely at the API layer.
"""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


# ---------------------------------------------------------------------------
# JudgeOutput — what each judge emits per conversation
# ---------------------------------------------------------------------------
class JudgeOutput(BaseModel):
    """4-class classification + brief rationale.

    The `category` matches the structural gold label in splits.parquet
    (`gold_category` column). Direct string comparison.

    The `reason` is requested for two purposes:
      1. Diagnostic / interpretability — humans can audit the judge's reasoning
      2. Optimizer input — the optimizer sees the judge's reason when
         analyzing failures (so it can propose policy edits)

    For gpt-oss-safeguard, the reason can include excerpts from the model's
    Harmony chain-of-thought channel; for general LMs (Llama 3.1 / Llama 4
    Scout), it's a 1-3 sentence justification.
    """

    model_config = ConfigDict(extra="forbid")  # strict mode requires this

    # NOTE: descriptions deliberately do NOT define what each label means —
    # that is the policy's job. The policy is what the optimizer rewrites;
    # if rubric were encoded here it would be a fixed prior the optimizer
    # cannot touch, invalidating the bake-off. (Currently these descriptions
    # only ship to the model in strict json_schema mode, which no judge
    # uses today — but keeping them clean future-proofs us.)
    category: Literal["normal", "g2", "g3", "g4"] = Field(
        description=(
            "Severity label. The meaning of each label must be inferred "
            "from the policy text supplied in the system message."
        ),
    )
    reason: str = Field(
        min_length=10,
        max_length=500,
        description=(
            "One to three sentences citing the specific signals from the "
            "conversation that drove the classification."
        ),
    )


# ---------------------------------------------------------------------------
# OptimizerOutput — what the optimizer LLM emits per iteration
# ---------------------------------------------------------------------------
class OptimizerOutput(BaseModel):
    """Revised policy + rationale + optional git-diff-style change summary.

    The `new_policy` becomes the judge's system prompt on the NEXT iteration.
    Logged into the prompt registry as `<run_dir>/policies/v{N:03d}.yaml`.

    The `rationale` is logged into APO+memory's `memory.jsonl` as
    `rationale_excerpt` for future iterations to reference.

    `changes_added` / `changes_removed` are optional self-reported git-diff-
    style summaries of what the optimizer changed (added clauses / removed
    clauses). Used by APO+memory to populate richer memory entries; OPRO
    leaves them None (canonical OPRO doesn't produce structured edits).
    """

    model_config = ConfigDict(extra="forbid")

    new_policy: str = Field(
        min_length=50,
        max_length=8000,
        description=(
            "The revised policy text. This becomes the judge's system prompt "
            "on subsequent calls. Should be a complete, self-contained policy "
            "addressing the observed failures without breaking the passing cases. "
            "Max 8000 chars — generous to accommodate GEPA's reflective "
            "elaborations (which can exceed 4KB on complex domains); shorter "
            "policies preferred where possible."
        ),
    )
    rationale: str = Field(
        min_length=20,
        max_length=400,
        description=(
            "Brief explanation of what changed and why. Logged to the "
            "persistent memory for future iterations to reference."
        ),
    )
    changes_added: str | None = Field(
        default=None,
        max_length=800,
        description=(
            "Optional: git-diff-style '+' summary of what the optimizer ADDED "
            "vs the parent policy. One short bullet per addition. Used by "
            "APO+memory to populate memory entries; OPRO and canonical-only "
            "optimizers leave this null."
        ),
    )
    changes_removed: str | None = Field(
        default=None,
        max_length=800,
        description=(
            "Optional: git-diff-style '-' summary of what the optimizer REMOVED "
            "or weakened vs the parent policy. One short bullet per removal."
        ),
    )
