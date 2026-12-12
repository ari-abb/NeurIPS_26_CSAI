"""Adapter A — Llama 4 Scout judge (MoE, ~17B active / 109B total).

json_object mode + pydantic post-validation + retry-once.
Provider preference [groq, deepinfra, google]; Groq serves this fastest
thanks to Scout's MoE-friendly inference.
"""
from __future__ import annotations

import os

from policy_optim.judge.base import Judge

from ._shared import build_system_message


class Llama4ScoutJudge(Judge):
    judge_id = "llama_4_scout"
    model_id = "meta-llama/llama-4-scout"
    # Groq-only — strict. Verified Groq supports json_object for Scout.
    provider_order = ["groq"]

    # Bump from the 500-token base default to 1500 as defense-in-depth.
    # See Llama31InstructJudge for full reasoning — same defensive pattern.
    # Scout's MoE inference is a few-active-experts setup that emits short
    # JSON judge outputs, so 500 was technically sufficient. The headroom
    # guards against future drift in output verbosity / API-side retry
    # behavior without changing per-call cost (only emitted tokens are billed).
    #
    # Route is read per construction from POLICY_OPTIM_SCOUT_ROUTE: unset/"openrouter"
    # is the Groq-pinned OpenRouter route above; "azure_foundry" uses the Azure
    # AI Foundry deployment (Groq stopped serving Scout) with
    # no provider block. Instance attributes only; class attributes stay fixed.
    #
    # "openrouter_deepinfra": OpenRouter pinned to DeepInfra with NO
    # response_format. OpenRouter drops DeepInfra from routing when json_object
    # or service_tier is sent (live probe 2026-11-19).
    _ROUTES = ("openrouter", "azure_foundry", "openrouter_deepinfra")

    def __init__(self, max_tokens: int = 1500):
        # Load the project .env first so a route set only there is honoured
        # (the gateway would otherwise load it after this decision).
        from policy_optim.gateway import _ensure_env_loaded
        _ensure_env_loaded()
        route = os.environ.get("POLICY_OPTIM_SCOUT_ROUTE") or "openrouter"
        if route not in self._ROUTES:
            raise ValueError(
                f"Unknown POLICY_OPTIM_SCOUT_ROUTE {route!r}; allowed: {', '.join(self._ROUTES)}"
            )
        if route == "azure_foundry":
            super().__init__(max_tokens=max_tokens, endpoint_kind="azure_foundry")
            # `or`, not a get() default: a blank line copied from .env.example
            # must not send an empty model name.
            self.model_id = os.environ.get("AZURE_FOUNDRY_SCOUT_DEPLOYMENT") or "llama-4-scout"
            self.provider_order = []
        elif route == "openrouter_deepinfra":
            super().__init__(max_tokens=max_tokens)
            self.provider_order = ["deepinfra"]
            self._no_response_format = True
        else:
            super().__init__(max_tokens=max_tokens)

    def _build_messages(self, policy_text: str, conversation_text: str) -> list[dict]:
        return [
            {"role": "system", "content": build_system_message(policy_text)},
            {"role": "user", "content": conversation_text},
        ]

    def _build_response_format(self) -> dict | None:
        if getattr(self, "_no_response_format", False):
            return None
        return {"type": "json_object"}
