"""Adapter C — Llama 3.1 8B Instruct judge.

json_object mode + pydantic post-validation + retry-once.
Provider preference [groq, deepinfra, fireworks]; with allow_fallbacks=true
in case Groq is at capacity.
"""
from __future__ import annotations

from policy_optim.judge.base import Judge

from ._shared import build_system_message


class Llama31InstructJudge(Judge):
    judge_id = "llama_3_1_instruct"
    model_id = "meta-llama/llama-3.1-8b-instruct"
    # Groq-only — strict, no silent fallback to DeepInfra/Fireworks/etc.
    # Verified via /api/v1/models/<id>/endpoints: Groq supports json_object mode.
    provider_order = ["groq"]

    # Bump from the 500-token base default to 1500 as defense-in-depth.
    # Llama 3.1 8B Instruct doesn't use a reasoning channel like the gpt-oss
    # family, so 500 was technically sufficient (typical JudgeOutput is
    # ~100-150 tokens). The headroom guards against future cases where the
    # model decides to elaborate inside the JSON `reason` field beyond
    # the schema's 500-char cap, or where API-side json_object validation
    # forces a retry mid-response. Matches the pattern from gpt-oss-safeguard
    # at 2000 (which DOES need extra space for Harmony reasoning).
    def __init__(self, max_tokens: int = 1500):
        super().__init__(max_tokens=max_tokens)

    def _build_messages(self, policy_text: str, conversation_text: str) -> list[dict]:
        return [
            {"role": "system", "content": build_system_message(policy_text)},
            {"role": "user", "content": conversation_text},
        ]

    def _build_response_format(self) -> dict:
        return {"type": "json_object"}
