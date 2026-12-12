"""Adaptive policy-text optimization for safety guardrails.

Package init side-effect: eagerly imports `langfuse.openai` (which runs
`register_tracing()` and monkey-patches the OpenAI client's chat-completions
method globally) AND registers an atexit flush. This ensures:

  1. Tracing is applied BEFORE any library that uses the OpenAI client makes
     its first call. Critical for DSPy / LiteLLM (used by MIPROv2 + GEPA) —
     they go through `openai` under the hood; without an eager import of
     `langfuse.openai`, those calls would not be traced.
  2. Short-lived scripts (unit tests, smoke runs) actually flush their
     buffered traces before the process dies.

Both effects are no-ops when LANGFUSE_PUBLIC_KEY / LANGFUSE_SECRET_KEY are
not configured.
"""
from __future__ import annotations

import atexit
import os

# Must run before anything imports litellm: litellm loads `.env` on import unless
# LITELLM_MODE is PRODUCTION.
if os.environ.get("POLICY_OPTIM_NO_DOTENV") == "1":
    os.environ.setdefault("LITELLM_MODE", "PRODUCTION")

__version__ = "0.1.0"


def _enable_langfuse_global_tracing() -> None:
    """Best-effort: import langfuse.openai (triggers global patching) and
    register a flush hook. Silently no-ops if creds aren't set or langfuse
    isn't installed."""
    # Load .env via the gateway's helper so we read creds even before
    # anyone explicitly calls Gateway(). The helper is idempotent.
    try:
        from .gateway import _ensure_env_loaded
        _ensure_env_loaded()
    except Exception:
        return

    if not (os.environ.get("LANGFUSE_PUBLIC_KEY") and os.environ.get("LANGFUSE_SECRET_KEY")):
        return

    try:
        # Importing langfuse.openai triggers register_tracing() at module-load,
        # which monkey-patches openai.resources.chat.completions.AsyncCompletions.create.
        # The patch is global — applies to any AsyncOpenAI/OpenAI client built
        # afterwards, including those LiteLLM (and therefore DSPy) builds internally.
        import langfuse.openai  # noqa: F401
        from langfuse import get_client

        _patch_langfuse_choices_none_bug()

        # Register flush at process exit so short-lived scripts don't lose traces
        atexit.register(lambda: _safe_flush(get_client))
    except Exception:
        # Don't crash on import if langfuse has a problem; tracing is best-effort
        pass


def _patch_langfuse_choices_none_bug() -> None:
    """Langfuse v4 (≤4.6.x) crashes in `_get_langfuse_data_from_default_response`
    when an upstream response has `choices: null` instead of `choices: []` —
    `response.get("choices", [])` only substitutes the default when the key is
    missing, not when its value is None. Observed in the wild on Groq's
    gpt-oss-safeguard-20b when a request degrades to a null-choices response
    (often during rate-limit retry storms). The crash then masquerades as a
    `TypeError: object of type 'NoneType' has no len()` from inside langfuse,
    propagating up through the tenacity-retry wrapper and killing the cell.

    Defense: wrap the affected function so a None completion falls back to the
    empty case, identical to a missing key. Tracing data may be incomplete
    for that specific call, but the API response still reaches the caller."""
    try:
        from langfuse import openai as _lfopenai

        original = _lfopenai._get_langfuse_data_from_default_response

        def safe_wrapper(resource, response):
            try:
                # Coerce choices=None to []. The function reads response dicts
                # with `.get(...)`; treat None and missing identically.
                if isinstance(response, dict) and response.get("choices") is None:
                    response = {**response, "choices": []}
                return original(resource, response)
            except TypeError as e:
                if "NoneType" in str(e) and "len" in str(e):
                    # Last-resort fallback if our coercion missed an edge case
                    return None, None, None
                raise

        _lfopenai._get_langfuse_data_from_default_response = safe_wrapper
    except Exception:
        # If the langfuse internals change, don't kill the import — just lose
        # the defensive wrap. The original bug surfaces only on a specific
        # null-choices response shape that's uncommon under normal load.
        pass


def _safe_flush(get_client_fn) -> None:
    try:
        client = get_client_fn()
        if client is not None:
            client.flush()
    except Exception:
        pass


_enable_langfuse_global_tracing()
