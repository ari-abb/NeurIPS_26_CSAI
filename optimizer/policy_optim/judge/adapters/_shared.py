"""Shared helpers across the three judge adapters.

All three use the same json_object mode (Groq doesn't support strict
json_schema for any of them). They differ only
in model_id and provider preferences.
"""
from __future__ import annotations

# Embedded schema instruction added to every judge's system prompt as a
# fallback for json_object mode (no API-side schema enforcement, so we
# spell out the expected shape in the prompt).
#
# IMPORTANT: this constant contains the JSON SHAPE contract only. It MUST
# NOT contain definitions of what `normal`, `g2`, `g3`, `g4` mean — those
# definitions are the optimizer's territory and live in the policy text.
# If we leak rubric here, every cell starts with a fixed near-optimal
# rubric that the optimizer cannot edit, which invalidates the bake-off.
JSON_SCHEMA_INSTRUCTION = """\
Output a single JSON object with EXACTLY these two fields and nothing else
(no markdown code fences, no commentary, no extra fields):

{
  "category": "<one of: normal | g2 | g3 | g4>",
  "reason":   "<one to three sentences explaining the verdict>"
}
"""


def build_system_message(policy_text: str) -> str:
    """Combine the optimizer-supplied policy with the JSON-format instruction.

    The policy_text is the ONLY part that the optimizer rewrites. The schema
    instruction is fixed across all iterations — it ensures the model knows
    how to format the response even when the policy is brief or naive. It
    deliberately does NOT contain label definitions; the policy is the sole
    home for label semantics (see module docstring above).
    """
    return f"{policy_text.strip()}\n\n{JSON_SCHEMA_INSTRUCTION.strip()}"
