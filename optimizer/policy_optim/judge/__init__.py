"""Judge layer — three per-judge adapters that share a common interface.

Each adapter takes (policy_text, conversation_text) and returns a JudgeResult
containing a validated JudgeOutput + telemetry from the Gateway call.

Public API:
    from policy_optim.judge import build_judge, JudgeResult, JUDGE_ADAPTERS

    judge = build_judge("gpt_oss_safeguard")
    result = await judge.classify(policy_text, conversation_text)
    # result.output: JudgeOutput {category, reason}
    # result.call: CallResult with all telemetry
"""
from .base import Judge, JudgeResult
from .adapters import build_judge, JUDGE_ADAPTERS

__all__ = ["Judge", "JudgeResult", "build_judge", "JUDGE_ADAPTERS"]
