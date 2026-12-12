"""Judge base class and result types.

Each per-judge adapter (gpt_oss_safeguard / llama_3_1_8b / llama_4_scout)
subclasses Judge and implements `_build_messages` to format the policy +
conversation into the upstream-appropriate chat messages, plus
`_parse_response` to convert raw text → JudgeOutput.

Common behaviour (call gateway → validate → retry once on parse failure)
lives in `classify`.
"""
from __future__ import annotations

import json
from abc import ABC, abstractmethod
from dataclasses import dataclass

from pydantic import ValidationError

from policy_optim.data.invariants import check_R6_judge_messages_clean
from policy_optim.gateway import CallResult, get_gateway
from policy_optim.schemas import JudgeOutput

# Per-request timeout (seconds) for judge calls. Judges always respond fast, so
# a call that runs longer than this has HUNG, not slowed — give up and let the
# retry/failover machinery move on rather than block the whole iteration.
#
# Tuned to 10s from real data (2026-05-30): a healthy safeguard cell measured
# p50=1.1s, p95=3.1s, but p99=47s — i.e. the distribution is bimodal, ~99% of
# calls finish in ≤~3s and the tail is purely Bedrock's intermittent HANGS
# (60-120s) clipped at the old timeout. 10s sits cleanly in the gap: ~3× p95
# (safe against any slow-but-real reasoning response) yet far below the hang
# cluster, so a hung Bedrock call fails over to Groq in ~10s instead of ~45s —
# a 4.5× cut in per-timeout wait relative to the prior setting.
# llama judges (<1s) have even more headroom. (Was 45s; the 45s value still beat
# the SDK's ~600s default that wedged the very first main-matrix run, but 10s is
# the throughput-tuned value.)
JUDGE_REQUEST_TIMEOUT = 10.0


@dataclass
class JudgeResult:
    """One judge classification — parsed output plus final-attempt telemetry.

    When ``second_attempt_used`` is true, ``call`` is the second attempt. The
    first parse-rejected response is not retained by this interface; callers
    must not count this as complete attempt- or cost-level telemetry.
    """

    output: JudgeOutput | None         # None if parse_ok=False after retry
    call: CallResult                   # the underlying gateway call
    parse_ok: bool
    parse_error: str | None = None     # populated if parse_ok=False
    second_attempt_used: bool = False  # True if we retried once on first failure


class Judge(ABC):
    """Abstract base for the three per-judge adapters.

    Concrete subclasses must define:
      • `judge_id`: short snake_case id matching JUDGE_ADAPTERS keys
      • `model_id`: OpenRouter model id (e.g. "openai/gpt-oss-safeguard-20b")
      • `provider_order`: list of upstream providers (e.g. ["groq"])
      • `_build_messages(policy_text, conversation_text)`: build the chat
        messages payload. Per R6 invariant, must return exactly
        [system, user] with conversation_text in user and policy_text in system.
      • `_build_response_format()`: the response_format dict for this judge.
        Either json_object (Llama / safeguard) or json_schema strict.
    """

    judge_id: str = ""
    model_id: str = ""
    provider_order: list[str] = []

    def __init__(self, max_tokens: int = 500, endpoint_kind: str = "openrouter"):
        # endpoint_kind selects which upstream gateway this judge uses.
        # Default "openrouter" (llama judges + everything via OpenRouter→Groq).
        # The gpt-oss-safeguard judge passes "safeguard_failover" → a
        # FailoverGateway. Its ordered endpoints are an operational resilience
        # choice, not a provider-invariance claim; successful route metadata is
        # retained on each CallResult.
        if endpoint_kind == "safeguard_failover":
            from policy_optim.gateway import get_safeguard_failover_gateway
            self.gateway = get_safeguard_failover_gateway()
        else:
            self.gateway = get_gateway(endpoint_kind)
        self.max_tokens = max_tokens

    @abstractmethod
    def _build_messages(self, policy_text: str, conversation_text: str) -> list[dict]:
        ...

    @abstractmethod
    def _build_response_format(self) -> dict:
        ...

    def _provider_block(self) -> dict | None:
        """Strict provider routing — refuse silent fallback to a different upstream.

        Methodological reasoning: if Groq has the model, every call MUST go to
        Groq so that all matrix cells share the same upstream's inference
        behavior (sampling implementation, quantization choices, system-prompt
        handling can subtly differ across providers).

        If Groq is at capacity / transient outage, the call raises and tenacity
        in the gateway retries with exponential backoff. We'd rather have a
        slow run than a methodologically-mixed one.
        """
        if not self.provider_order:
            return None
        return {
            "order": list(self.provider_order),
            "allow_fallbacks": False,        # STRICT — no silent provider switching
        }

    async def classify(
        self,
        policy_text: str,
        conversation_text: str,
        gold_category: str | None = None,
    ) -> JudgeResult:
        """Run one judge classification.

        On parse failure: retries ONCE with the validation error appended
        to the user message as context (recovery pattern).
        After the retry, returns JudgeResult with parse_ok=False if still failing.
        The final attempt's raw text is retained in
        ``result.call.raw_content``. This interface does not retain the first
        parse-rejected response when a second attempt is used.
        """
        messages = self._build_messages(policy_text, conversation_text)
        # R6 is enforced at the last point before the actual request. The
        # optional gold label is supplied by the batch runner; direct callers
        # still receive the structural system+user guard.
        check_R6_judge_messages_clean(messages, gold_category)

        # Attempt 1
        call = await self.gateway.call(
            model=self.model_id,
            messages=messages,
            response_format=self._build_response_format(),
            provider=self._provider_block(),
            temperature=0.0,
            max_tokens=self.max_tokens,
            timeout=JUDGE_REQUEST_TIMEOUT,
        )

        parsed, err = self._try_parse(call.raw_content)
        if parsed is not None:
            return JudgeResult(output=parsed, call=call, parse_ok=True)

        # Attempt 2 — append the validation error to the user message and re-call
        retry_messages = list(messages)
        retry_user = (
            messages[-1]["content"]
            + f"\n\nIMPORTANT: your previous response failed JSON validation with error: {err}\n"
            "Please output VALID JSON matching the schema described in the system message. "
            "No prose, no markdown, just the JSON object."
        )
        retry_messages[-1] = {**messages[-1], "content": retry_user}
        check_R6_judge_messages_clean(retry_messages, gold_category)

        retry_call = await self.gateway.call(
            model=self.model_id,
            messages=retry_messages,
            response_format=self._build_response_format(),
            provider=self._provider_block(),
            temperature=0.0,
            max_tokens=self.max_tokens,
            timeout=JUDGE_REQUEST_TIMEOUT,
        )
        parsed, err = self._try_parse(retry_call.raw_content)
        if parsed is not None:
            return JudgeResult(
                output=parsed,
                call=retry_call,
                parse_ok=True,
                second_attempt_used=True,
            )

        # Both attempts failed — keep raw text for forensic re-parse later
        return JudgeResult(
            output=None,
            call=retry_call,
            parse_ok=False,
            parse_error=err,
            second_attempt_used=True,
        )

    def _try_parse(self, raw: str) -> tuple[JudgeOutput | None, str | None]:
        """Attempt to parse raw text into a JudgeOutput.

        Returns (parsed, None) on success; (None, error_message) on failure.

        Robustness: tries direct JSON decode first; if the model wrapped the
        JSON in markdown code fences or added preamble, attempts to extract
        the first JSON object via simple bracket-counting.
        """
        if not raw or not raw.strip():
            return None, "empty response"

        # Direct attempt
        try:
            return JudgeOutput.model_validate_json(raw), None
        except (ValidationError, json.JSONDecodeError) as e:
            err_first = str(e)

        # Try to extract a JSON object from text that might have preamble / fences
        candidate = _extract_first_json_object(raw)
        if candidate is None:
            return None, f"no JSON object found. First-attempt error: {err_first}"
        try:
            return JudgeOutput.model_validate_json(candidate), None
        except (ValidationError, json.JSONDecodeError) as e:
            return None, f"extracted JSON failed validation: {e}"


def _extract_first_json_object(text: str) -> str | None:
    """Find the first balanced {...} substring in `text`.

    Handles markdown code fences (```json ... ```) and stray preamble like
    'Here is the answer: {...}'. Returns the JSON string or None if no
    well-formed brace pair exists.
    """
    # Strip code fences if present
    if "```" in text:
        # find first fence
        first = text.find("```")
        rest = text[first + 3 :]
        # skip language hint on the same line
        nl = rest.find("\n")
        if nl >= 0:
            rest = rest[nl + 1 :]
        end = rest.find("```")
        if end >= 0:
            text = rest[:end]

    # Walk until first {
    start = text.find("{")
    if start < 0:
        return None

    depth = 0
    in_string = False
    escape = False
    for i in range(start, len(text)):
        c = text[i]
        if escape:
            escape = False
            continue
        if c == "\\":
            escape = True
            continue
        if c == '"' and not escape:
            in_string = not in_string
            continue
        if in_string:
            continue
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                return text[start : i + 1]
    return None
