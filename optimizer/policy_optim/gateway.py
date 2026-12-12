"""Async gateway — single point of API access to OpenRouter.

Wraps langfuse.openai.AsyncOpenAI pointed at OpenRouter. Provides:
  • Lazy-initialized singleton client (avoids reconnecting on every call)
  • Tenacity-based retry on 429 / transient errors
  • Structured CallResult for the successful response and route. It does not
    expose every SDK/transport attempt; callers must not infer complete retry
    or cost coverage from a single result.
  • Concurrent execution helper (run_concurrent) using asyncio.Semaphore

All five model families (gpt-oss-safeguard, gpt-oss-20b/120b, Llama 3.1 8B,
Llama 4 Scout) go through this gateway. The model-specific prompt
construction lives in the judge / optimizer adapters; the gateway is
model-agnostic.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx
from dotenv import load_dotenv
from openai import (
    APIConnectionError,
    APITimeoutError,
    InternalServerError,
    RateLimitError,
)
from tenacity import (
    retry,
    stop_after_attempt,
    wait_exponential,
    before_sleep_log,
)
import logging

_log = logging.getLogger(__name__)

# Exceptions that mean "transient — worth retrying" as opposed to client-side
# bugs (400 BadRequestError, 401 AuthenticationError) which we want to surface
# loudly. We deliberately do NOT retry on the broad APIStatusError parent class.
_RETRYABLE_EXCEPTIONS = (
    RateLimitError,        # 429
    APIConnectionError,    # network blip
    APITimeoutError,       # request timeout
    InternalServerError,   # 500 / 502 / 503 / 504
    TimeoutError,          # asyncio-level
    ConnectionError,       # stdlib-level
)

# Explicit per-request timeout (seconds). CRITICAL for resilience: the OpenAI
# SDK's default request timeout is ~600s, so a provider that ACCEPTS a request
# but never responds (a hang, not an error) blocks the calling coroutine for
# ~10 minutes before raising APITimeoutError. With concurrency, a burst of such
# hangs stalls the whole iteration (observed 2026-05-30: a transient blip
# wedged the first cell's iter-0 at 0% CPU, 0 events, for minutes — the
# failover handles 429/500 *errors* but a *hang* never errored). We set a
# generous client-level default that catches optimizer/any hang at 5 min while
# staying safe for legitimately slow generations (GEPA reflection at 8000
# max_tokens can take ~2-3 min). Judges override this to a much shorter value
# (JUDGE_REQUEST_TIMEOUT in judge/base.py) since they always respond in ~1.5s —
# so a hung judge tier times out fast and the FailoverGateway moves on.
DEFAULT_REQUEST_TIMEOUT = 300.0


def _make_resilient_http_client(timeout: float) -> "httpx.AsyncClient":
    """Build the httpx client used by every gateway's AsyncOpenAI.

    WHY a custom client: in a long-running process (the matrix runs for hours),
    httpx's keep-alive connection pool accumulates connections that the server
    / a NAT / a brief network blip has silently half-closed. The next request
    reusing such a dead connection raises `APIConnectionError: Connection error`
    — even while the network is perfectly healthy (verified 2026-05-30: a fresh
    process did 30/30 calls clean while the 5-hour-old run was throwing these and
    being throttled ~4.5× by the retry/backoff they triggered). Two settings fix
    it transparently, so these errors stop reaching our tenacity layer at all:

      • transport `retries=3` — httpx retries connection-level failures by
        opening a FRESH connection (exactly the stale-pool recovery we need).
      • `keepalive_expiry=30s` — idle keep-alive connections are dropped after
        30s instead of lingering until they go stale, so they can't be reused
        dead. (Default is 5s in httpx but the openai SDK's default client raises
        it; we pin a conservative 30s.)

    A short `connect` timeout (10s) keeps connection establishment snappy while
    the overall `timeout` (read/write) follows the caller's request budget.
    """
    return httpx.AsyncClient(
        timeout=httpx.Timeout(timeout, connect=10.0),
        transport=httpx.AsyncHTTPTransport(retries=3),
        limits=httpx.Limits(
            max_connections=100,
            max_keepalive_connections=20,
            keepalive_expiry=30.0,
        ),
    )


# ---------------------------------------------------------------------------
# Abort-flag plumbing — dashboard writes a sentinel file, retry loop honors it.
#
# The matrix runner registers the experiment's `.abort` path before launch
# via `register_abort_flag_path()`. The tenacity retry predicate
# `_retry_unless_aborted` consults that registry: if the file exists, retries
# stop immediately (the exception propagates), letting the cell exit cleanly
# rather than spinning on 429s for hours after the user clicked abort.
#
# Without this, sustained-429 cells would only honor abort at iter boundaries
# (the runner's `_abort_requested` check at the top of the iter loop) — which
# is unreachable if we never escape the retry loop on the current iter's
# judge call.
# ---------------------------------------------------------------------------
_abort_flag_paths: list[Path] = []


def register_abort_flag_path(path: Path) -> None:
    """Add a sentinel path that tenacity retries will check on each attempt.
    If the file exists at retry time, the next attempt is suppressed and the
    underlying exception propagates."""
    if path not in _abort_flag_paths:
        _abort_flag_paths.append(path)


def clear_abort_flag_paths() -> None:
    """Test-only: forget registered paths (so different tests don't bleed)."""
    _abort_flag_paths.clear()


def _abort_requested() -> bool:
    return any(p.exists() for p in _abort_flag_paths)


def _retry_unless_aborted(retry_state) -> bool:
    """Tenacity retry predicate: retry on transient errors UNLESS the user
    has touched a registered abort flag. Mirrors `retry_if_exception_type`
    but with the abort short-circuit baked in."""
    exc = retry_state.outcome.exception()
    if not isinstance(exc, _RETRYABLE_EXCEPTIONS):
        return False
    if _abort_requested():
        _log.warning("Abort flag detected; suppressing further retries.")
        return False
    return True


# Lazy: load .env from project root once on first gateway use
_ENV_LOADED = False


def request_messages_sha(messages: list[dict]) -> str:
    """Full SHA-256 of the exact request messages under canonical JSON."""
    canonical = json.dumps(
        messages,
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
    )
    return "sha256:" + hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _ensure_env_loaded() -> None:
    global _ENV_LOADED
    if _ENV_LOADED:
        return
    if os.environ.get("POLICY_OPTIM_NO_DOTENV") == "1":
        return
    # File at <project_root>/3_prompt_optimization/policy_optim/gateway.py
    # parents[0]=policy_optim, parents[1]=3_prompt_optimization, parents[2]=project_root
    project_root = Path(__file__).resolve().parents[2]
    load_dotenv(project_root / ".env")
    # Normalize LANGFUSE host env var
    if not os.environ.get("LANGFUSE_HOST") and os.environ.get("LANGFUSE_BASE_URL"):
        os.environ["LANGFUSE_HOST"] = os.environ["LANGFUSE_BASE_URL"]
    _ENV_LOADED = True


def _has_langfuse() -> bool:
    return bool(
        os.environ.get("LANGFUSE_SECRET_KEY") and os.environ.get("LANGFUSE_PUBLIC_KEY")
    )


# ---------------------------------------------------------------------------
# CallResult — what every gateway call returns
# ---------------------------------------------------------------------------
@dataclass
class CallResult:
    """Telemetry + content for the response returned to the caller.

    This object represents the successful/final response only. SDK/HTTP retries
    and earlier failed or parse-rejected responses are not necessarily present,
    so ``retry_count`` is coverage-limited and this is not a complete billing
    trace.
    """

    # Identity
    response_id: str | None
    model_returned: str | None         # the model id the server echoed back
    upstream_provider: str | None      # OpenRouter extension (Groq / Together / etc.)
    endpoint_kind: str                 # actual client endpoint used, always populated
    route_used: str                    # direct endpoint or successful failover tier
    failover_tier_index: int | None    # zero-based tier; None for direct gateways
    failover_round: int | None         # zero-based sweep; None for direct gateways
    request_messages_sha: str          # full hash of the request used for this response
    system_fingerprint: str | None

    # Content
    raw_content: str                   # the text the model produced
    finish_reason: str | None

    # Tokens & cost (from response.usage; OpenRouter populates `cost`)
    prompt_tokens: int | None
    completion_tokens: int | None
    total_tokens: int | None
    cached_tokens: int | None
    reasoning_tokens: int | None
    cost_usd: float | None

    # Timing
    queue_time_sec: float | None
    prompt_time_sec: float | None
    completion_time_sec: float | None
    total_time_sec: float | None
    wall_clock_latency_ms: float

    # Retry state (legacy/coverage-limited; not every SDK/transport attempt)
    retry_count: int

    # Raw response for forensic re-parsing — kept as the SDK object so callers
    # can pull whatever else they need without us pre-extracting everything
    raw_response: Any = field(repr=False)


# ---------------------------------------------------------------------------
# Gateway — async OpenRouter client wrapper
# ---------------------------------------------------------------------------
class Gateway:
    """Singleton-ish wrapper around the langfuse-traced OpenAI client.

    Construct once per process; call `gateway.call(...)` from any async context.
    """

    def __init__(self, endpoint_kind: str = "openrouter"):
        """Build a gateway bound to one upstream endpoint.

        endpoint_kind:
          • "openrouter" (default) — the unified gateway for llama judges +
            gpt-oss optimizer LLMs. Uses OPENROUTER_API_KEY and supports the
            `provider` routing block (Groq-pinning) + OpenRouter headers.
          • "bedrock" — direct AWS Bedrock `bedrock-mantle` OpenAI-compatible
            endpoint, used ONLY for the gpt-oss-safeguard-20b judge (Groq-only
            on OpenRouter → severe free-tier rate limits).
            Uses BEDROCK_API_KEY (a long-term Bedrock bearer key)
            + BEDROCK_REGION (default us-east-1). The OpenRouter `provider`
            block is NOT sent here (Bedrock rejects it).

        Both paths use plain openai.AsyncOpenAI, so the langfuse global
        monkey-patch traces them identically regardless of base_url.
        """
        _ensure_env_loaded()
        self.endpoint_kind = endpoint_kind
        from openai import AsyncOpenAI  # type: ignore
        self._langfuse_traced = _has_langfuse()

        if endpoint_kind == "openrouter":
            if not os.environ.get("OPENROUTER_API_KEY"):
                raise RuntimeError(
                    "OPENROUTER_API_KEY not set. Check the project-root .env file."
                )
            self._client = AsyncOpenAI(
                base_url="https://openrouter.ai/api/v1",
                api_key=os.environ["OPENROUTER_API_KEY"],
                timeout=DEFAULT_REQUEST_TIMEOUT,
                http_client=_make_resilient_http_client(DEFAULT_REQUEST_TIMEOUT),
                default_headers={
                    "HTTP-Referer": "https://localhost/policy-optim",
                    "X-Title": "Adaptive Policy Optimization",
                },
            )
        elif endpoint_kind == "bedrock":
            api_key = os.environ.get("BEDROCK_API_KEY")
            if not api_key:
                raise RuntimeError(
                    "BEDROCK_API_KEY not set. Generate a long-term Bedrock API "
                    "key at console.aws.amazon.com/bedrock → API keys, and add "
                    "it to the project-root .env as BEDROCK_API_KEY."
                )
            region = os.environ.get("BEDROCK_REGION", "us-east-1")
            base_url = os.environ.get(
                "BEDROCK_BASE_URL", f"https://bedrock-mantle.{region}.api.aws/v1"
            )
            self._client = AsyncOpenAI(
                base_url=base_url, api_key=api_key, timeout=DEFAULT_REQUEST_TIMEOUT,
                http_client=_make_resilient_http_client(DEFAULT_REQUEST_TIMEOUT),
            )
        elif endpoint_kind == "groq_direct":
            # Direct Groq API (NOT via OpenRouter) using a dev-tier key. ~687
            # req/min observed (vs free-tier 30) and very low latency (LPU).
            # Available as a direct safeguard endpoint in the configured
            # failover chain. No `provider` block (single upstream) and no
            # OpenRouter `service_tier` injection, so the flex/auto 400 can't
            # occur here.
            api_key = os.environ.get("GROQ_API_KEY")
            if not api_key:
                raise RuntimeError(
                    "GROQ_API_KEY not set. Add your Groq (dev-tier) API key to "
                    "the project-root .env as GROQ_API_KEY."
                )
            base_url = os.environ.get("GROQ_BASE_URL", "https://api.groq.com/openai/v1")
            self._client = AsyncOpenAI(
                base_url=base_url, api_key=api_key, timeout=DEFAULT_REQUEST_TIMEOUT,
                http_client=_make_resilient_http_client(DEFAULT_REQUEST_TIMEOUT),
            )
        elif endpoint_kind == "groq_direct2":
            # Second Groq-direct account (GROQ_API_KEY2) — a SEPARATE Groq org,
            # therefore a SEPARATE 8000-TPM bucket (verified 2026-05-31: while
            # the run had drained key1 to 744 tokens remaining, key2 showed 7918
            # — independent buckets). Used as an extra overflow tier behind
            # groq_direct(key1), ~doubling the direct-Groq capacity before calls
            # fall through to the slow local LM Studio backstop. Same free-tier
            # 8000-TPM limit per call, but a second bucket = ~2× the sustained
            # direct throughput.
            api_key = os.environ.get("GROQ_API_KEY2")
            if not api_key:
                raise RuntimeError(
                    "GROQ_API_KEY2 not set. Add your second Groq account's API "
                    "key to the project-root .env as GROQ_API_KEY2."
                )
            base_url = os.environ.get("GROQ_BASE_URL", "https://api.groq.com/openai/v1")
            self._client = AsyncOpenAI(
                base_url=base_url, api_key=api_key, timeout=DEFAULT_REQUEST_TIMEOUT,
                http_client=_make_resilient_http_client(DEFAULT_REQUEST_TIMEOUT),
            )
        elif endpoint_kind == "azure_foundry":
            # Azure AI Foundry OpenAI-compatible v1 endpoint (e.g.
            # https://<account>.openai.azure.com/openai/v1), used for
            # Llama-4-Scout after Groq stopped serving it.
            # No OpenRouter `provider` block and no OpenRouter headers.
            base_url = os.environ.get("AZURE_FOUNDRY_BASE_URL")
            if not base_url:
                raise RuntimeError(
                    "AZURE_FOUNDRY_BASE_URL not set. Add the Foundry v1 endpoint "
                    "to the project-root .env as AZURE_FOUNDRY_BASE_URL."
                )
            api_key = os.environ.get("AZURE_FOUNDRY_API_KEY")
            if not api_key:
                raise RuntimeError(
                    "AZURE_FOUNDRY_API_KEY not set. Add the Foundry API key to "
                    "the project-root .env as AZURE_FOUNDRY_API_KEY."
                )
            self._client = AsyncOpenAI(
                base_url=base_url, api_key=api_key, timeout=DEFAULT_REQUEST_TIMEOUT,
                http_client=_make_resilient_http_client(DEFAULT_REQUEST_TIMEOUT),
            )
        elif endpoint_kind == "lm_studio":
            # LOCAL last-resort failover for the gpt-oss-safeguard judge — LM
            # Studio's OpenAI-compatible server running the MLX-MXFP4 build
            # (lmstudio-community/gpt-oss-safeguard-20b-MLX-MXFP4) on the user's
            # Mac. It is nominally the same model/quantization family as the
            # cloud tiers, but engine equivalence is NOT established and exact-
            # policy re-scores show non-zero drift. Endpoint/tier and returned
            # model/provider metadata are therefore logged per call. Slow
            # (~5-15s/call, effectively concurrency-1), so it's TIER 4 — only
            # reached when Bedrock + both Groq paths fail on a single call. No
            # network dependency. No real
            # API key needed (LM Studio ignores it).
            base_url = os.environ.get("LM_STUDIO_BASE_URL", "http://localhost:1234/v1")
            api_key = os.environ.get("LM_STUDIO_API_KEY", "lm-studio")
            self._client = AsyncOpenAI(
                base_url=base_url, api_key=api_key, timeout=DEFAULT_REQUEST_TIMEOUT,
                http_client=_make_resilient_http_client(DEFAULT_REQUEST_TIMEOUT),
            )
        elif endpoint_kind == "hf_endpoint":
            # Hugging Face Inference Endpoint (vLLM) serving gpt-oss-safeguard-20b
            # Protected endpoint: the HF token is sent as the
            # bearer key. The endpoint is paused when idle. No `provider` block.
            base_url = os.environ.get("HF_SAFEGUARD_ENDPOINT_URL")
            if not base_url:
                raise RuntimeError(
                    "HF_SAFEGUARD_ENDPOINT_URL not set. Add the endpoint's /v1 "
                    "URL to the project-root .env as HF_SAFEGUARD_ENDPOINT_URL."
                )
            api_key = os.environ.get("HF_TOKEN") or os.environ.get("HF_Token")
            if not api_key:
                raise RuntimeError(
                    "HF_TOKEN not set (HF_Token also checked). Add a Hugging Face "
                    "token with access to the endpoint to the project-root .env."
                )
            self._client = AsyncOpenAI(
                base_url=base_url, api_key=api_key, timeout=DEFAULT_REQUEST_TIMEOUT,
                http_client=_make_resilient_http_client(DEFAULT_REQUEST_TIMEOUT),
            )
        else:
            raise ValueError(f"Unknown endpoint_kind: {endpoint_kind!r}")

    @property
    def langfuse_traced(self) -> bool:
        return self._langfuse_traced

    @property
    def is_openrouter(self) -> bool:
        return self.endpoint_kind == "openrouter"

    async def call(
        self,
        model: str,
        messages: list[dict],
        response_format: dict | None = None,
        provider: dict | None = None,
        temperature: float = 0.0,
        max_tokens: int = 1000,
        reasoning_effort: str | None = None,
        extra_body_additions: dict | None = None,
        retry_count: int = 0,
        langfuse_metadata: dict | None = None,
        single_attempt: bool = False,
        timeout: float | None = None,
    ) -> CallResult:
        """One API call. Returns a CallResult with all telemetry populated.

        single_attempt=True bypasses the built-in tenacity retry (one shot,
        raising immediately on error). Used by FailoverGateway, which runs its
        OWN short per-provider retry loop so it can fail over to the next
        provider quickly instead of burning the full 24-attempt budget on a
        single down upstream.

        Args:
            model: OpenRouter model id (e.g. "openai/gpt-oss-safeguard-20b").
            messages: standard chat format. Must be [system, user] for judges
                      (enforced by R6 invariant when called via the judge layer).
            response_format: passed through to the API. For strict mode use
                {"type": "json_schema", "json_schema": {...}}; for basic JSON
                use {"type": "json_object"}.
            provider: OpenRouter provider routing block. e.g.
                {"order": ["groq", "fireworks"], "allow_fallbacks": True}
            temperature: nominal sampling temperature (judges request 0; this
                does not establish artifact-level determinism across providers/runtimes).
            max_tokens: hard cap on completion tokens.
            reasoning_effort: "low" / "medium" / "high" for gpt-oss models.
            extra_body_additions: additional fields to merge into extra_body
                (the `provider` block is added automatically if `provider` is set).
            retry_count: legacy caller-supplied retry marker. The current retry
                decorator does not expose all SDK/transport attempts, so this
                field must not be treated as an actual complete attempt count.
            langfuse_metadata: optional dict that the langfuse.openai integration
                attaches to the trace. Used by the matrix runner to tag every
                cell's calls with experiment_id / judge / optimizer / llm /
                random_seed so traces are filterable in the Langfuse UI per
                backlog item #4. No-op if Langfuse isn't configured.
        """
        # Build extra_body. The `provider` routing block is OpenRouter-specific
        # (it tells OpenRouter which upstream to pin to). Non-OpenRouter
        # endpoints (Bedrock) reject unknown fields, so drop it there — for a
        # direct Bedrock endpoint there's only one upstream anyway.
        extra_body = {}
        if provider is not None and self.is_openrouter:
            extra_body["provider"] = provider
            # Only when the pin includes Groq (a non-Groq pin, e.g. DeepInfra,
            # gets dropped from OpenRouter routing if service_tier is sent;
            # live probe 2026-11-19).
            # Hard-pin Groq's standard "on_demand" service tier. Without this,
            # OpenRouter injects `service_tier: auto|flex` when routing to Groq
            # — which a free-tier Groq org (incl. a BYOK key added to
            # OpenRouter) REJECTS with a 400 (`service_tier X is not available
            # for this org`). A 400 is non-retryable in our policy, so even one
            # intermittent BYOK-routed call would kill a cell. `on_demand` is
            # the universal default tier, valid on every Groq plan, so this is
            # safe whether OpenRouter uses its own Groq access or a BYOK key.
            # (Bedrock path: is_openrouter=False, so this is skipped — Bedrock
            # has its own tier semantics.)
            if "groq" in provider.get("order", []):
                extra_body["service_tier"] = "on_demand"
        if reasoning_effort is not None:
            extra_body["reasoning"] = {"effort": reasoning_effort}
        if extra_body_additions:
            extra_body.update(extra_body_additions)

        kwargs = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if response_format is not None:
            kwargs["response_format"] = response_format
        if extra_body:
            kwargs["extra_body"] = extra_body
        # Per-request timeout override (seconds). When None, the client-level
        # DEFAULT_REQUEST_TIMEOUT applies. Judges pass a short value so a hung
        # provider times out fast → APITimeoutError (retryable) → failover.
        if timeout is not None:
            kwargs["timeout"] = timeout
        # Langfuse v4 integration: the langfuse.openai monkey-patch's
        # OpenAiArgsExtractor consumes a plain `metadata` kwarg (verified
        # against langfuse 4.6.1 source — the extractor handles
        # `metadata`/`name`/`trace_id`/`parent_observation_id`; there is no
        # `tags` kwarg in the v4 openai integration). We only set this when
        # Langfuse is configured, since the plain OpenAI client would reject
        # the `metadata` kwarg otherwise.
        if langfuse_metadata is not None and self._langfuse_traced:
            kwargs["metadata"] = langfuse_metadata

        # Hash the exact payload before yielding control to the client.  This
        # binds response telemetry to the submitted request and prevents a
        # caller mutating its list in flight from changing the identifier.
        request_sha = request_messages_sha(messages)
        t_start = time.perf_counter()
        if single_attempt:
            response = await self._client.chat.completions.create(**kwargs)
        else:
            response = await self._call_with_retry(kwargs)
        wall_clock_ms = (time.perf_counter() - t_start) * 1000

        return self._build_result(
            response,
            wall_clock_ms,
            retry_count,
            request_messages_hash=request_sha,
        )

    @retry(
        retry=_retry_unless_aborted,
        # Budget bumped to 24 attempts (2026-05-30) after Bedrock 500 *bursts*
        # killed 2 safeguard cells in the first main-matrix attempt: a single
        # judge call hit sustained `internal_server_error`s that outlasted the
        # prior 12-attempt (~6 min) budget, so the whole cell (with all its
        # completed iters) was lost. Two failure modes this must ride out:
        #   • Groq 429 rate-limit bucket reset (~60s) — needs patient waits.
        #   • Bedrock transient 500 bursts (gpt-oss-safeguard) — can last
        #     several minutes; the early quick retries (2,4,8,16,32s) catch
        #     fast-clearing ones, the 60s-capped tail rides out longer bursts.
        # 24 attempts × up to 60s exponential ≈ ~20 min worst-case budget per
        # call — generous enough to survive a multi-minute Bedrock blip without
        # losing a whole 39-iter cell. The abort flag short-circuit
        # (_retry_unless_aborted) still lets the user bail instantly any time,
        # so a long budget never means an unstoppable hang.
        wait=wait_exponential(multiplier=1, min=2, max=60),
        stop=stop_after_attempt(24),
        before_sleep=before_sleep_log(_log, logging.WARNING),
        reraise=True,
    )
    async def _call_with_retry(self, kwargs: dict) -> Any:
        """Internal retry wrapper. Retries on transient upstream errors
        (429 rate-limit, 5xx server errors, network/timeout) with exponential
        backoff. With strict provider routing (allow_fallbacks=False) we MUST
        retry rather than silently switching to a different upstream — this is
        what prevents an unrecorded route change within this gateway request;
        it does not establish comparability with separately configured endpoints.

        Client-side errors (400 BadRequestError, 401 AuthenticationError,
        404 NotFoundError) are NOT retried — they indicate a bug in our
        request and should surface immediately. Same for the abort short-circuit:
        if the registered abort flag exists, the next retry is suppressed and
        the underlying exception propagates so the cell exits promptly.
        """
        return await self._client.chat.completions.create(**kwargs)

    def _build_result(
        self,
        response: Any,
        wall_clock_ms: float,
        retry_count: int,
        request_messages_hash: str,
    ) -> CallResult:
        """Extract every recorded response field from the response object."""
        usage = getattr(response, "usage", None)

        # OpenRouter exposes `cost` on usage (USD float)
        cost_usd = getattr(usage, "cost", None) if usage else None

        # Groq exposes queue_time / prompt_time / completion_time / total_time
        queue_time = getattr(usage, "queue_time", None) if usage else None
        prompt_time = getattr(usage, "prompt_time", None) if usage else None
        completion_time = getattr(usage, "completion_time", None) if usage else None
        total_time = getattr(usage, "total_time", None) if usage else None

        # Reasoning / cached tokens (where exposed)
        reasoning_tokens = None
        cached_tokens = None
        if usage:
            comp_details = getattr(usage, "completion_tokens_details", None)
            if comp_details:
                reasoning_tokens = getattr(comp_details, "reasoning_tokens", None)
            prompt_details = getattr(usage, "prompt_tokens_details", None)
            if prompt_details:
                cached_tokens = getattr(prompt_details, "cached_tokens", None)

        # Content + finish_reason from first choice
        choice = response.choices[0] if response.choices else None
        raw_content = choice.message.content if choice and choice.message else ""
        finish_reason = choice.finish_reason if choice else None

        return CallResult(
            response_id=getattr(response, "id", None),
            model_returned=getattr(response, "model", None),
            upstream_provider=getattr(response, "provider", None),
            endpoint_kind=self.endpoint_kind,
            route_used=self.endpoint_kind,
            failover_tier_index=None,
            failover_round=None,
            request_messages_sha=request_messages_hash,
            system_fingerprint=getattr(response, "system_fingerprint", None),
            raw_content=raw_content or "",
            finish_reason=finish_reason,
            prompt_tokens=getattr(usage, "prompt_tokens", None) if usage else None,
            completion_tokens=getattr(usage, "completion_tokens", None) if usage else None,
            total_tokens=getattr(usage, "total_tokens", None) if usage else None,
            cached_tokens=cached_tokens,
            reasoning_tokens=reasoning_tokens,
            cost_usd=cost_usd,
            queue_time_sec=queue_time,
            prompt_time_sec=prompt_time,
            completion_time_sec=completion_time,
            total_time_sec=total_time,
            wall_clock_latency_ms=wall_clock_ms,
            retry_count=retry_count,
            raw_response=response,
        )


# ---------------------------------------------------------------------------
# Concurrent execution helper
# ---------------------------------------------------------------------------
async def run_concurrent(
    tasks: list,
    n_workers: int = 8,
) -> list:
    """Run a list of async callables (no args) with bounded concurrency.

    As soon as one worker frees up, the next task starts.
    Order preserved — output[i] corresponds to tasks[i].

    Args:
        tasks: list of zero-arg async callables. Each one is awaited.
        n_workers: max concurrent tasks. Default 8.

    Returns:
        list of results in same order as input tasks.
    """
    sem = asyncio.Semaphore(n_workers)

    async def _with_semaphore(idx: int, task) -> tuple[int, Any]:
        async with sem:
            return idx, await task()

    coros = [_with_semaphore(i, t) for i, t in enumerate(tasks)]
    completed = await asyncio.gather(*coros)
    return [r for _, r in sorted(completed, key=lambda p: p[0])]


# Per-endpoint singletons — most code uses the default OpenRouter gateway;
# the gpt-oss-safeguard judge uses the "bedrock" one. Cached by endpoint_kind
# so each is constructed once per process.
_singletons: dict[str, Gateway] = {}


def get_gateway(endpoint_kind: str = "openrouter") -> Gateway:
    """Lazy-initialized per-endpoint singleton. First call for a given
    endpoint_kind constructs; subsequent calls reuse.

    endpoint_kind="openrouter" (default): llama judges + gpt-oss optimizers.
    endpoint_kind="groq_direct": direct Groq-compatible endpoint.
    endpoint_kind="bedrock": direct Bedrock-compatible endpoint.
    endpoint_kind="azure_foundry": Azure AI Foundry OpenAI-compatible endpoint.
    endpoint_kind="hf_endpoint": Hugging Face Inference Endpoint (safeguard).
    """
    gw = _singletons.get(endpoint_kind)
    if gw is None:
        gw = Gateway(endpoint_kind=endpoint_kind)
        _singletons[endpoint_kind] = gw
    return gw


# ---------------------------------------------------------------------------
# FailoverGateway — multi-provider resilience for the safeguard judge
# ---------------------------------------------------------------------------
class FailoverGateway:
    """Per-call ordered failover across independent providers.

    Built for the gpt-oss-safeguard judge. Failover is an operational resilience
    mechanism, not an invariance claim: provider/runtime changes can move exact-
    policy scores even at nominal temperature 0. Every successful call records
    the actual endpoint kind, failover tier/round, and nullable provider/model
    fields returned by that endpoint.

    Policy:
      • Every call tries the configured provider list in order.
      • Each provider gets a SHORT retry budget (PER_PROVIDER_ATTEMPTS) — long
        enough to ride out a brief blip, short enough to fail over fast.
      • First success wins. Because every call starts at the primary, recovery
        is automatic: when the first tier recovers, the next call uses it
        (no sticky lock-in, no manual reset).
      • If ALL providers fail on one call → raise (the cell errors; re-run it).
      • The abort flag short-circuits between attempts, same as Gateway.

    Each provider entry carries its OWN model id (Groq uses the slash form
    `openai/gpt-oss-safeguard-20b`; Bedrock the dot form `openai.…`) and its
    own response_format (both None for safeguard — Groq rejects json_object
    without the literal word "json" in the prompt, Bedrock corrupts under it).
    """

    PER_PROVIDER_ATTEMPTS = 3          # ~2+4+8s patience per tier, then fail over
    _MAX_BACKOFF = 10
    MAX_ROUNDS = 3                     # cycle the WHOLE chain this many times before
                                       # giving up — by the time we've swept all
                                       # tiers (~1 min), a transient burst on an
                                       # earlier tier (e.g. Bedrock 500s) has likely
                                       # cleared, so we loop back to it rather than
                                       # failing the cell. ~3×3×3 = 27 attempts /
                                       # ~3 min worst case; abort flag interrupts.

    def __init__(self, providers: list[tuple]):
        # providers: ordered list of (gateway, model_id, response_format, provider_block?)
        # provider_block is the OpenRouter routing dict (Groq-pin); None/omitted
        # for direct endpoints (Bedrock, Groq-direct).
        if not providers:
            raise ValueError("FailoverGateway needs at least one provider")
        # Normalize to 5-tuples:
        #   (gateway, model_id, response_format, provider_block, timeout_override)
        # timeout_override lets a slow tier (the local LM Studio backstop) use a
        # longer per-request timeout than the short judge timeout the cloud tiers
        # want for fast hang-failover; None → use the caller's timeout.
        self.providers = [
            (tuple(p) + (None, None, None, None, None))[:5] for p in providers
        ]
        self._langfuse_traced = self.providers[0][0].langfuse_traced

    @property
    def langfuse_traced(self) -> bool:
        return self._langfuse_traced

    @property
    def endpoint_kind(self) -> str:
        return "failover"

    async def call(
        self,
        model: str | None = None,           # ignored — each provider has its own
        messages: list[dict] = None,        # type: ignore[assignment]
        response_format: dict | None = None,  # ignored — per-provider override used
        provider: dict | None = None,       # ignored — single upstream per provider
        temperature: float = 0.0,
        max_tokens: int = 1000,
        reasoning_effort: str | None = None,
        extra_body_additions: dict | None = None,
        retry_count: int = 0,
        langfuse_metadata: dict | None = None,
        timeout: float | None = None,
    ) -> CallResult:
        last_exc: Exception | None = None
        for round_idx in range(self.MAX_ROUNDS):
            for tier_idx, (gw, model_id, rf, prov_block, tier_timeout) in enumerate(
                self.providers
            ):
                _tier_timeout = tier_timeout if tier_timeout is not None else timeout
                for attempt in range(self.PER_PROVIDER_ATTEMPTS):
                    if _abort_requested():
                        raise RuntimeError("Aborted via flag during failover call")
                    try:
                        result = await gw.call(
                            model=model_id,
                            messages=messages,
                            response_format=rf,
                            provider=prov_block,          # OpenRouter Groq-pin (None for direct)
                            temperature=temperature,
                            max_tokens=max_tokens,
                            reasoning_effort=reasoning_effort,
                            extra_body_additions=extra_body_additions,
                            langfuse_metadata=langfuse_metadata,
                            single_attempt=True,
                            timeout=_tier_timeout,
                        )
                        result.route_used = f"failover:{tier_idx}:{gw.endpoint_kind}"
                        result.failover_tier_index = tier_idx
                        result.failover_round = round_idx
                        return result
                    except APITimeoutError as e:
                        # A tier that HUNG (accepted the request, never
                        # responded) won't recover on an immediate in-place
                        # retry — that just burns another full `timeout`
                        # window on the same dead connection. Fail over to the
                        # next tier NOW (this is the bug that wedged the run on
                        # 2026-05-30: no timeout meant a hang blocked ~10 min;
                        # now it's bounded AND we don't waste retries on it).
                        last_exc = e
                        _log.warning(
                            "FailoverGateway: round %d/%d — provider %s timed out "
                            "(>%ss); failing over immediately.",
                            round_idx + 1, self.MAX_ROUNDS, gw.endpoint_kind, timeout,
                        )
                        break  # skip remaining attempts on this tier
                    except _RETRYABLE_EXCEPTIONS as e:
                        last_exc = e
                        if attempt + 1 < self.PER_PROVIDER_ATTEMPTS:
                            await asyncio.sleep(min(2 ** attempt, self._MAX_BACKOFF))
                    except Exception:
                        # Non-retryable (e.g. 400) — surface immediately, don't fail over
                        raise
                _log.warning(
                    "FailoverGateway: round %d/%d — provider %s exhausted; failing over.",
                    round_idx + 1, self.MAX_ROUNDS, gw.endpoint_kind,
                )
            # End of a full sweep — if more rounds remain, loop back to the
            # PRIMARY (it may have recovered while we worked the other tiers).
            if round_idx + 1 < self.MAX_ROUNDS:
                _log.warning(
                    "FailoverGateway: all tiers failed in round %d/%d; "
                    "looping back to primary.", round_idx + 1, self.MAX_ROUNDS,
                )
        # All providers failed across all rounds
        raise last_exc if last_exc else RuntimeError("FailoverGateway: all providers failed")


# Cache the safeguard failover gateway (one per process).
_safeguard_failover: FailoverGateway | None = None
_safeguard_failover_route: str | None = None


def _hf_safeguard_timeout() -> float:
    """Per-request timeout (s) for the hf_endpoint safeguard tier.

    The judge default (JUDGE_REQUEST_TIMEOUT) is tuned for Groq; on one L40S
    under 24 concurrent requests the reasoning model took mean 5.6 s, p90 8.3 s,
    p99 30 s, so that default aborted a follow-up run.
    Env HF_SAFEGUARD_TIMEOUT overrides; blank means the default of 120 s.
    """
    import math
    raw = (os.environ.get("HF_SAFEGUARD_TIMEOUT") or "").strip()
    if not raw:
        return 120.0
    try:
        value = float(raw)
    except ValueError:
        raise ValueError(f"HF_SAFEGUARD_TIMEOUT must be a number of seconds, got {raw!r}") from None
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"HF_SAFEGUARD_TIMEOUT must be a positive finite number, got {raw!r}")
    return value


def get_safeguard_failover_gateway() -> FailoverGateway:
    """Build the ordered operational failover for the safeguard judge.

    The current order is OpenRouter routed to Groq, direct Groq, an optional
    second direct-Groq credential, optional local LM Studio, then Bedrock.
    This ordering is an availability choice; the historical cause of provider
    differences is unresolved and the endpoints are not treated as
    interchangeable. Every successful call therefore records its actual
    endpoint, tier, round, returned model, and nullable returned provider.

    Each tier has its own model identifier and response-format setting. The
    OpenRouter tier alone receives the Groq routing block; direct endpoints do
    not receive an inferred provider identity.
    """
    global _safeguard_failover, _safeguard_failover_route
    _ensure_env_loaded()
    # POLICY_OPTIM_SAFEGUARD_ROUTE: unset/"failover" = the chain below; "hf_endpoint" =
    # the Hugging Face endpoint only, with NO other tier tried, also after
    # errors. Anything else is rejected.
    route = os.environ.get("POLICY_OPTIM_SAFEGUARD_ROUTE") or "failover"
    if route not in ("failover", "hf_endpoint"):
        raise ValueError(
            f"Unknown POLICY_OPTIM_SAFEGUARD_ROUTE {route!r}; allowed: failover, hf_endpoint"
        )
    if _safeguard_failover is not None and _safeguard_failover_route != route:
        _safeguard_failover = None
    _safeguard_failover_route = route
    if _safeguard_failover is None and route == "hf_endpoint":
        _hf_model = os.environ.get("HF_SAFEGUARD_MODEL") or "openai/gpt-oss-safeguard-20b"
        _safeguard_failover = FailoverGateway(
            [(get_gateway("hf_endpoint"), _hf_model, None, None, _hf_safeguard_timeout())]
        )
    if _safeguard_failover is None:
        _groq_pin = {"order": ["groq"], "allow_fallbacks": False}
        # Operational order only. Provider/runtime equivalence is not assumed;
        # the successful route is recorded on every CallResult.
        _chain = [
            (get_gateway("openrouter"),  "openai/gpt-oss-safeguard-20b", None, _groq_pin),
            (get_gateway("groq_direct"), "openai/gpt-oss-safeguard-20b", None, None),
        ]
        # Second Groq account (GROQ_API_KEY2) — separate org → separate 8000-TPM
        # bucket, so it's a genuine extra overflow tier (not the same bucket as
        # key1). Added right after key1 so Groq's rate-cap overflow drains both
        # free buckets before reaching the slow local backstop. Skipped if unset.
        if os.environ.get("GROQ_API_KEY2"):
            _chain.append(
                (get_gateway("groq_direct2"), "openai/gpt-oss-safeguard-20b", None, None)
            )
        # Optional local LM Studio (MLX-MXFP4) backstop. Enabled by
        # LM_STUDIO_FALLBACK=1 + LM_STUDIO_MODEL in .env, with LM Studio's server
        # running the model. Its longer per-tier timeout accommodates local
        # inference. The actual endpoint remains explicit in result telemetry.
        if os.environ.get("LM_STUDIO_FALLBACK"):
            _lm_model = os.environ.get("LM_STUDIO_MODEL", "openai/gpt-oss-safeguard-20b")
            _chain.append(
                (get_gateway("lm_studio"), _lm_model, None, None, 180.0)
            )
        # Bedrock is the final configured operational fallback.
        _chain.append(
            (get_gateway("bedrock"), "openai.gpt-oss-safeguard-20b", None, None)
        )
        _safeguard_failover = FailoverGateway(_chain)
    return _safeguard_failover
