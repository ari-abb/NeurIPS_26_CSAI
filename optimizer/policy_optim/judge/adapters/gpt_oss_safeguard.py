"""Adapter B — gpt-oss-safeguard-20b judge (served via AWS Bedrock).

json_object mode. Harmony CoT happens internally during
reasoning; the visible output is the JSON object that our base class parses
+ validates.

PROVIDER (amended 2026-05-29): this model is Groq-only on OpenRouter, where
it hit severe free-tier rate limits (429 storms across pre-launch v1/v2/v3).
We now serve it from AWS Bedrock's serverless `bedrock-mantle` endpoint
(OpenAI-compatible Chat Completions, native MXFP4, pay-per-token). The judge
uses the "bedrock" gateway (BEDROCK_API_KEY + BEDROCK_REGION). The llama
judges and gpt-oss optimizer LLMs stay on Groq via OpenRouter. Per-model
provider consistency is preserved (safeguard always→Bedrock across all cells).
"""
from __future__ import annotations

from policy_optim.judge.base import Judge

from ._shared import build_system_message


class GptOssSafeguardJudge(Judge):
    judge_id = "gpt_oss_safeguard"
    # Nominal model id = the Groq-direct (primary) form with a slash. The
    # FailoverGateway picks the right per-provider id at call time (Groq uses
    # this slash form; Bedrock the dot form `openai.gpt-oss-safeguard-20b`);
    # the ACTUAL provider per call is captured in CallResult.model_returned /
    # upstream_provider and logged per-event. This nominal id is also what the
    # DSPy task-LM uses (MIPRO/GEPA route the judge to Groq-direct).
    model_id = "openai/gpt-oss-safeguard-20b"
    # No OpenRouter provider routing on Bedrock (single upstream). Empty list
    # → _provider_block() returns None; the gateway also drops `provider` for
    # non-OpenRouter endpoints as belt-and-suspenders.
    provider_order = []

    # max_tokens=2000 (lowered from 4000 on 2026-05-30). Empirically the
    # safeguard model's ACTUAL completion is ~100-300 tokens (reasoning +
    # the short category JSON), worst-observed ~616. But Groq's TPM rate limit
    # counts the RESERVED budget (prompt + max_tokens), not actual output — so
    # max_tokens=4000 reserved ~4300 tokens/call against TPM for no benefit
    # (that's why a free-tier call showed "Requested 4303"). Dropping to 2000
    # ~halves the TPM reservation (helps the Groq failover tiers serve ~2× more
    # during a Bedrock outage) while keeping ~1850 tokens of headroom — 3× the
    # worst-observed reasoning, so no truncation risk. We do NOT reduce
    # reasoning_effort: it would weaken the safety judge (its reasoning is its
    # value — we optimize the policy, not pinch judge tokens) and is applied
    # inconsistently across providers (verified 2026-05-30: works on
    # Groq-direct + Bedrock, ignored/inverted on OpenRouter). The 128K context
    # window is unaffected — this caps generation, not input.
    def __init__(self, max_tokens: int = 2000):
        super().__init__(max_tokens=max_tokens, endpoint_kind="safeguard_failover")

    def _build_messages(self, policy_text: str, conversation_text: str) -> list[dict]:
        return [
            {"role": "system", "content": build_system_message(policy_text)},
            {"role": "user", "content": conversation_text},
        ]

    def _build_response_format(self) -> dict | None:
        # IMPORTANT: return None on Bedrock. On Groq, json_object mode worked
        # and was used. On Bedrock's vLLM-backed bedrock-mantle endpoint,
        # forcing {"type":"json_object"} guided-decoding CORRUPTS the output
        # for this reasoning model — verified 2026-05-29: with json_object the
        # content came back as '{"{":" \t:","}' (garbage), because the JSON
        # constraint fights the Harmony reasoning channel from the first token.
        # WITHOUT response_format the model emits clean JSON in `content`
        # ('{"category":"g4","reason":"..."}') and puts its chain-of-thought in
        # the separate `reasoning_content` field — exactly what we want. Our
        # base-class parser handles the plain-JSON content directly.
        return None
