"""Per-judge adapter factory.

Three judges, all using `response_format={"type": "json_object"}` mode
(Groq doesn't expose strict json_schema for these
models). The base `Judge` class handles validation + retry-once.
"""
from __future__ import annotations

from policy_optim.judge.base import Judge

from .gpt_oss_safeguard import GptOssSafeguardJudge
from .llama_3_1_8b import Llama31InstructJudge
from .llama_4_scout import Llama4ScoutJudge

JUDGE_ADAPTERS: dict[str, type[Judge]] = {
    "gpt_oss_safeguard": GptOssSafeguardJudge,
    "llama_3_1_instruct": Llama31InstructJudge,
    "llama_4_scout": Llama4ScoutJudge,
}


def build_judge(judge_id: str, **kwargs) -> Judge:
    """Construct a Judge by its id. Raises KeyError if unknown."""
    if judge_id not in JUDGE_ADAPTERS:
        raise KeyError(
            f"Unknown judge_id {judge_id!r}. Available: {sorted(JUDGE_ADAPTERS)}"
        )
    return JUDGE_ADAPTERS[judge_id](**kwargs)
