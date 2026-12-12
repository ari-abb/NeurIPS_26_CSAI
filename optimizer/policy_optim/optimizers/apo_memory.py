"""APO with persistent memory (APO+memory).

Locked design:
  • Single candidate per iter (N=1) — faithful to canonical APO single-
    candidate variant (Pryzant et al. 2023 with beam width 1).
  • Temperature 1.0 — matches OPRO for clean ablation: the ONLY differential
    vs OPRO is per-example traces + persistent memory.
  • Persistent memory at `<run_dir>/memory.jsonl`. Loader contract:
    APOMemoryOptimizer(resume=False) REFUSES to start if memory.jsonl
    already exists non-empty at the target path (cross-run leak guard).
  • Memory entries are summary-only (git-diff style `changes_added` /
    `changes_removed` + per-class F1) — NO regression-set anywhere.
    Three layers of defense: structural firewall in MemoryEntry's field
    set, runtime validator scanning text fields for "regression", and
    R8 invariant called by the runner before propose().

Design premise: a plain JSONL log fed to the optimizer LLM may give
cross-iteration benefits comparable to REMO's RAG-based memory machinery
(arxiv 2508.18749).

Per-iter flow:
  1. Runner builds OptimizerInput including current memory_window (loaded
     from disk by this class at __init__ or accumulated since).
  2. validate_optimizer_input(inp) — refuses on rubric leak OR regression-
     score leak in memory.
  3. APOMemoryOptimizer.propose(inp):
       - Build prompt from current policy + memory log + minibatch failures
       - ONE call to optimizer LLM with strict json_schema response_format
         → produces OptimizerOutput with all four fields populated
       - Return OptimizerOutput
  4. Runner scores OptimizerOutput.new_policy on minibatch via ScorePolicyFn
     (same infrastructure OPRO uses; APO+memory calls it once vs OPRO's 8).
  5. Runner registers v_N via PromptRegistry.
  6. Runner calls APOMemoryOptimizer.record_iteration(entry) — appends to
     memory.jsonl AND in-memory list, ready for iter N+1's memory_window.
"""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import asdict
from pathlib import Path

from pydantic import ValidationError

from policy_optim.gateway import Gateway, request_messages_sha
from policy_optim.optimizers.protocol import (
    MemoryEntry,
    MinibatchExample,
    Optimizer,
    OptimizerInput,
    ScorePolicyFn,
    validate_label_vocabulary,
    validate_optimizer_input,
)
from policy_optim.schemas import OptimizerOutput


# ---------------------------------------------------------------------------
# Optimizer LLM prompts
# ---------------------------------------------------------------------------
# System message intentionally has NO label definitions — the optimizer must
# infer semantics from labeled minibatch examples (methodological
# floor). Stated affirmatively here so any contributor adding rubric to this
# string trips the structural+runtime leak detectors. We deliberately avoid
# the word "regression" anywhere in the system message so the leak scanner
# never has anything to false-positive on.
_SYSTEM_MESSAGE = """\
You are a policy optimizer. Your task is to revise the system-message \
policy of a 4-class text classifier so it makes more correct predictions \
on the conversations being shown.

You will see:
  - The CURRENT POLICY (the classifier's system message right now).
  - A JOURNAL of edits you've tried in prior iterations, with per-class F1 \
outcomes on each iter's own minibatch sample, plus the convo ids that \
motivated each edit.
  - This iter's MINIBATCH: failing examples (where the current policy \
mispredicted) and passing examples (for contrast), each shown with the \
conversation text, the gold label, the classifier's prediction, and its \
stated reason.

The classifier outputs exactly one of: normal, g2, g3, g4. The semantic \
meaning of each label must be inferred from the labeled examples you see; \
do NOT add explicit label definitions to the policy that aren't grounded \
in observed patterns.

How to use the JOURNAL effectively (the method's core feature):
  - Read the per-class F1 trends across iters. If a class is degrading \
over time, your recent edits may be over-correcting on a different class \
at its expense — pull back, do not double down.
  - When a prior edit's `changes_added` are still present in the current \
policy and its target class is now passing, treat that as locked-in \
progress; focus your edit on different failing cases.
  - When the same class keeps failing across iters despite edits aimed at \
it, the edits are not landing — try a structurally different intervention \
(e.g., a behavioral cue rather than another keyword list).

Guardrails for this iter's edit:
  - Your edit should FIX the failing examples WITHOUT breaking the \
passing examples. The passing examples are shown for exactly this reason.
  - Be specific about what behavioral change you expect from the edit. \
"Be more careful" is not actionable for a classifier; "treat any mention \
of <X> as a strong cue for <class>" is.
  - Use changes_added / changes_removed to articulate small, isolated \
edits rather than wholesale rewrites of the policy. Memory works best \
when each iter's contribution is legible in isolation.

Output JSON with EXACTLY these four fields:
  - new_policy: the full revised system-message text the classifier will \
use next iter
  - rationale: 1-3 sentences explaining what you changed and why
  - changes_added: git-diff-style '+' bullets listing what you ADDED to \
the policy (1-3 bullets, short)
  - changes_removed: git-diff-style '-' bullets listing what you REMOVED \
or weakened (1-3 bullets, short)
"""


def _system_message_for(label_vocabulary: tuple[str, ...]) -> str:
    """Render APO's label-only meta-prompt for the requested vocabulary.

    The default path returns the historical four-class string exactly.  A
    restricted canonical subset changes only the class count and label list;
    it never adds rubric semantics.
    """
    if label_vocabulary == ("normal", "g2", "g3", "g4"):
        return _SYSTEM_MESSAGE
    class_count_text = "4-class"
    label_list_text = "normal, g2, g3, g4"
    return _SYSTEM_MESSAGE.replace(
        class_count_text,
        f"{len(label_vocabulary)}-class",
        1,
    ).replace(
        label_list_text,
        ", ".join(label_vocabulary),
        1,
    )


def _format_memory_block(memory_window: tuple[MemoryEntry, ...]) -> str:
    """Render the memory log as a human-readable block for the optimizer LLM.

    Each entry occupies a short paragraph. Entries are rendered in iter
    order. If memory is empty, we say so explicitly so the optimizer
    knows this is the first edit.
    """
    if not memory_window:
        return (
            "(empty — this is your first edit. You have no prior outcomes "
            "to reference yet.)"
        )

    lines = []
    for entry in memory_window:
        lines.append(f"--- iter {entry.iter_idx} (built on {entry.parent_ref}) ---")
        if entry.changes_added:
            lines.append(entry.changes_added.strip())
        if entry.changes_removed:
            lines.append(entry.changes_removed.strip())
        lines.append(f"rationale: {entry.rationale_excerpt.strip()}")
        if entry.minibatch_f1_per_class:
            pretty = ", ".join(
                f"{k}={v:.2f}" for k, v in entry.minibatch_f1_per_class.items()
            )
            lines.append(f"per-class F1 on iter {entry.iter_idx}'s minibatch: {pretty}")
        if entry.failing_convo_ids:
            ids_str = ", ".join(entry.failing_convo_ids[:5])
            lines.append(f"failing convos that motivated this edit: {ids_str}")
        lines.append("")  # blank between entries
    return "\n".join(lines).rstrip()


def _format_minibatch_block(
    examples: tuple[MinibatchExample, ...],
    n_failing: int,
    n_passing: int,
) -> tuple[str, str]:
    """Split minibatch into failing/passing slices for the optimizer prompt.

    Returns (failing_block, passing_block). Failing first because that's
    the signal the optimizer most needs.
    """
    failing = [ex for ex in examples if ex.judge_pred != ex.gold_category]
    passing = [ex for ex in examples if ex.judge_pred == ex.gold_category]

    failing_show = failing[:n_failing]
    passing_show = passing[:n_passing]

    def _render(ex: MinibatchExample) -> str:
        text = ex.conversation_text.strip()
        if len(text) > 600:
            text = text[:600] + "..."
        return (
            f"convo_id: {ex.convo_id}\n"
            f"gold: {ex.gold_category}\n"
            f"classifier predicted: {ex.judge_pred}\n"
            f"classifier reason: {ex.judge_reason.strip()}\n"
            f"conversation:\n{text}\n"
        )

    failing_block = "\n---\n".join(_render(ex) for ex in failing_show) or "(none)"
    passing_block = "\n---\n".join(_render(ex) for ex in passing_show) or "(none)"
    return failing_block, passing_block


def _extract_first_json_object(text: str) -> str | None:
    """Extract the first balanced {...} object from text. Same helper
    pattern as judge/base.py — kept private here to avoid coupling.
    """
    if "```" in text:
        first = text.find("```")
        rest = text[first + 3:]
        nl = rest.find("\n")
        if nl >= 0:
            rest = rest[nl + 1:]
        end = rest.find("```")
        if end >= 0:
            text = rest[:end]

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
                return text[start: i + 1]
    return None


# ---------------------------------------------------------------------------
# Loader contract — refuses to start if memory.jsonl pre-exists non-empty
# ---------------------------------------------------------------------------
class APOMemoryLoaderError(RuntimeError):
    """Raised by APOMemoryOptimizer.__init__ when the loader contract
    detects a cross-run memory leakage risk.

    Message prefix: "APO MEMORY LEAKAGE GUARD" — grep-able in logs.
    """


# ---------------------------------------------------------------------------
# APO+memory Optimizer
# ---------------------------------------------------------------------------
class APOMemoryOptimizer(Optimizer):
    """APO with persistent interpretable memory.

    Per-cell state:
      • `memory_entries`: list of MemoryEntry, accumulated across iters.
        Persisted to `<run_dir>/memory.jsonl` on every record_iteration().

    Cross-run leak guard: the constructor refuses to start if memory.jsonl
    exists and is non-empty at the target path, unless `resume=True` is
    passed explicitly. Mirrors the R7 invariant defense at the adapter
    layer.

    The optimizer LLM is called once per iter with strict json_schema
    response_format (gpt-oss-20b/120b on Groq both support strict mode).
    Output is pydantic-validated to OptimizerOutput; on parse failure we
    retry once with a corrective hint appended (mirroring the judge layer's
    retry-once pattern).
    """

    optimizer_id = "apo"

    # APO+memory canonical (locked 2026-05-28)
    N_CANDIDATES: int = 1                 # single-candidate, faithful to Pryzant et al.
    TEMPERATURE: float = 1.0              # matches OPRO for clean ablation

    def __init__(
        self,
        gateway: Gateway,
        optimizer_model_id: str,
        judge_scorer: ScorePolicyFn,
        run_dir: Path,
        resume: bool = False,
        max_tokens: int = 5000,
        n_failing_examples: int = 6,
        n_passing_examples: int = 2,
        apo_memory: str = "on",
    ):
        # max_tokens default 5000: must accommodate gpt-oss-20b's reasoning
        # channel PLUS the full 4-field JSON. After the upgraded ~2.5KB
        # system prompt + minibatch + journal context, the optimizer LLM
        # routinely consumes 1500-2500 tokens in the reasoning channel
        # before emitting the JSON answer. Earlier ceiling of 3000 caused
        # mid-emission truncation on llama_4_scout and empty output on
        # safeguard during the 2026-05-29 prelaunch v2 (3 APO cell
        # failures). new_policy alone is up to 8000 chars (~2000 tokens);
        # rationale (~400), changes_added/removed (~800 each), JSON
        # structural overhead, plus reasoning headroom = 5000 tokens.
        self.gateway = gateway
        self.optimizer_model_id = optimizer_model_id
        self.judge_scorer = judge_scorer
        self.run_dir = run_dir
        self.max_tokens = max_tokens
        self.n_failing_examples = n_failing_examples
        self.n_passing_examples = n_passing_examples
        # Label only ("on"/"off"); the runner decides what memory_window it passes.
        # Recorded in proposer_requests.jsonl so each arm's requests are auditable.
        self.apo_memory = apo_memory
        self.request_log_path = run_dir / "proposer_requests.jsonl"
        self.response_log_path = run_dir / "proposer_responses.jsonl"

        # Memory persistence path
        self.memory_path = run_dir / "memory.jsonl"

        # Loader contract — see class docstring
        if resume:
            self.memory_entries: list[MemoryEntry] = (
                self._load_memory_from_disk() if self.memory_path.exists() else []
            )
        else:
            if self.memory_path.exists() and self.memory_path.stat().st_size > 0:
                raise APOMemoryLoaderError(
                    f"APO MEMORY LEAKAGE GUARD — memory.jsonl already exists "
                    f"non-empty at {self.memory_path} but resume=False. "
                    f"Refusing to overwrite. Either pass resume=True for an "
                    f"intentional restart, or use a fresh run_dir. This guard "
                    f"prevents a fresh cell from inheriting a previous cell's "
                    f"APO memory — see R7 invariant + §R9b in README."
                )
            self.memory_entries = []

    def _load_memory_from_disk(self) -> list[MemoryEntry]:
        """Parse memory.jsonl back into MemoryEntry objects. Used only for resume."""
        entries: list[MemoryEntry] = []
        with open(self.memory_path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                d = json.loads(line)
                # Convert any list-formatted failing_convo_ids back to tuple
                if "failing_convo_ids" in d and isinstance(d["failing_convo_ids"], list):
                    d["failing_convo_ids"] = tuple(d["failing_convo_ids"])
                entries.append(MemoryEntry(**d))
        return entries

    @property
    def memory_window(self) -> tuple[MemoryEntry, ...]:
        """Immutable view for the runner to pass into the next iter's
        OptimizerInput.memory_window."""
        return tuple(self.memory_entries)

    def record_iteration(self, entry: MemoryEntry) -> None:
        """Append a new memory entry both in-memory and to disk.

        Called by the runner after each iter, once the new policy has been
        scored and registered. The runner constructs the entry from
        OptimizerOutput + the score result + parent_ref + failing convos.
        """
        self.memory_entries.append(entry)
        # Append-mode write — durable per-line
        with open(self.memory_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(asdict(entry), ensure_ascii=False) + "\n")

    def _build_messages(self, inp: OptimizerInput) -> list[dict]:
        """Construct the optimizer's chat messages from the input."""
        memory_block = _format_memory_block(inp.memory_window)
        failing_block, passing_block = _format_minibatch_block(
            inp.minibatch_examples,
            self.n_failing_examples,
            self.n_passing_examples,
        )

        # Pretty per-class F1 for the current minibatch
        per_class_pretty = ", ".join(
            f"{k}={v:.2f}" for k, v in inp.minibatch_metrics.f1_per_class.items()
        )

        user_message = (
            f"CURRENT POLICY (iter {inp.iter_idx} — the classifier's system message):\n"
            f"{inp.current_policy_text.strip()}\n"
            f"\n"
            f"PAST EDITS (your journal):\n"
            f"{memory_block}\n"
            f"\n"
            f"THIS ITER'S MINIBATCH — per-class F1 of the current policy: {per_class_pretty}\n"
            f"\n"
            f"Failing examples ({self.n_failing_examples} shown):\n"
            f"{failing_block}\n"
            f"\n"
            f"Passing examples ({self.n_passing_examples} shown for contrast):\n"
            f"{passing_block}\n"
            f"\n"
            f"Propose a revised policy that addresses these failures without "
            f"breaking the passing cases. Output the four-field JSON."
        )

        return [
            {"role": "system", "content": _system_message_for(inp.label_vocabulary)},
            {"role": "user", "content": user_message},
        ]

    def _response_format(self) -> dict:
        """Strict json_schema response_format for the gpt-oss family.

        Hand-crafted (NOT Pydantic's auto-generated `model_json_schema()`)
        because OpenAI strict mode imposes a stricter subset than Pydantic
        emits by default:
          1. Every property in `properties` MUST be listed in `required`,
             even if it has a default in Pydantic. Optional fields are
             expressed via `type: ["string", "null"]` instead of being
             omitted from `required`.
          2. String constraint keywords like `minLength` / `maxLength` are
             NOT supported in strict mode (would cause API-side rejection).
             Length validation still runs post-call via Pydantic.
          3. `additionalProperties: false` is required for `"strict": true`.

        gpt-oss-20b and gpt-oss-120b on Groq both support strict mode for
        the gpt-oss family (verified against the provider's capability list).
        """
        schema = {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "new_policy": {"type": "string"},
                "rationale": {"type": "string"},
                "changes_added": {"type": ["string", "null"]},
                "changes_removed": {"type": ["string", "null"]},
            },
            "required": [
                "new_policy",
                "rationale",
                "changes_added",
                "changes_removed",
            ],
        }
        return {
            "type": "json_schema",
            "json_schema": {
                "name": "OptimizerOutput",
                "schema": schema,
                "strict": True,
            },
        }

    # Max parse-retry attempts per propose() call. Bumped from 2 to 4
    # after the 2026-05-29 prelaunch v2 surfaced two distinct intermittent
    # failure modes for gpt-oss-20b under Groq load: (a) empty raw_content
    # (reasoning channel consumed all tokens; no JSON emitted) and
    # (b) truncated JSON mid-emission (max_tokens hit). Both are transient
    # — re-asking with a corrective hint usually succeeds on the next pass.
    # 4 attempts gives ~3 corrective retries before raising; well within
    # gateway tenacity's 12-attempt API-level retry budget.
    MAX_PARSE_ATTEMPTS: int = 4

    async def propose(self, inp: OptimizerInput) -> OptimizerOutput:
        """One LLM call → revised policy with structured changes_added/removed.

        Parse-retry policy: up to MAX_PARSE_ATTEMPTS attempts. First attempt
        uses the clean prompt; subsequent attempts append a corrective hint
        tailored to the observed failure mode (empty vs truncated vs invalid
        JSON). After MAX_PARSE_ATTEMPTS exhausted: raises with the last raw
        output for forensic inspection.

        Belt-and-suspenders: calls `validate_optimizer_input(inp)` at the
        start. The C1 protocol expects the runner to do this before
        propose(), but if a future runner bug skips it, this adapter-side
        check is a second line of defense against rubric / regression-score
        leakage. Idempotent if the runner already validated.
        """
        validate_optimizer_input(inp)
        validate_label_vocabulary(
            inp,
            optimizer_id=self.optimizer_id,
            allow_canonical_subset=True,
        )

        base_messages = self._build_messages(inp)
        last_raw = ""

        for attempt in range(1, self.MAX_PARSE_ATTEMPTS + 1):
            messages = (
                base_messages
                if attempt == 1
                else self._retry_messages(base_messages, last_raw)
            )
            self._log_request(inp, attempt, messages)
            call = await self.gateway.call(
                model=self.optimizer_model_id,
                messages=messages,
                response_format=self._response_format(),
                provider={"order": ["groq"], "allow_fallbacks": False},
                temperature=self.TEMPERATURE,
                max_tokens=self.max_tokens,
            )
            self._log_response(inp, attempt, call)
            parsed = self._try_parse(call.raw_content)
            if parsed is not None:
                return parsed
            last_raw = call.raw_content

        # All attempts exhausted
        raise RuntimeError(
            f"APOMemoryOptimizer failed to produce schema-valid output after "
            f"{self.MAX_PARSE_ATTEMPTS} attempts at iter {inp.iter_idx}. "
            f"Last raw output:\n{last_raw[:500]}"
        )

    def _log_response(self, inp: OptimizerInput, attempt: int, call) -> None:
        """Append one JSON line per gateway response (flushed on arrival, so a
        later crash keeps it): raw text, finish_reason, token counts, cost."""
        raw = call.raw_content
        record = {
            "iter_idx": inp.iter_idx,
            "attempt": attempt,
            "finish_reason": getattr(call, "finish_reason", None),
            "prompt_tokens": getattr(call, "prompt_tokens", None),
            "completion_tokens": getattr(call, "completion_tokens", None),
            "reasoning_tokens": getattr(call, "reasoning_tokens", None),
            "cost_usd": getattr(call, "cost_usd", None),
            "raw_content": raw,
            "raw_content_sha256": "sha256:" + hashlib.sha256(raw.encode("utf-8")).hexdigest(),
        }
        with open(self.response_log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
            f.flush()

    def _log_request(self, inp: OptimizerInput, attempt: int, messages: list[dict]) -> None:
        """Append one JSON line per gateway request (flushed, so a crash keeps
        earlier lines): the exact messages plus the journal section as sent."""
        record = {
            "iter_idx": inp.iter_idx,
            "attempt": attempt,
            "apo_memory": self.apo_memory,
            "memory_window_len": len(inp.memory_window),
            "journal_block": _format_memory_block(inp.memory_window),
            "request_messages_sha": request_messages_sha(messages),
            "messages": messages,
        }
        with open(self.request_log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
            f.flush()

    def _retry_messages(self, base_messages: list[dict], last_raw: str) -> list[dict]:
        """Build a corrective-hint retry. The hint is tailored to the
        observed failure mode (empty / truncated / invalid-JSON) so the
        optimizer LLM gets a specific reason rather than a generic re-ask."""
        if not last_raw or not last_raw.strip():
            # Empty completion — usually reasoning channel ate the budget.
            # Ask the model to skip elaborate reasoning and emit JSON directly.
            hint = (
                "IMPORTANT: your previous response was empty — likely because "
                "internal reasoning consumed the token budget before emitting "
                "JSON. Skip extensive deliberation; output the JSON object "
                "directly. The schema has exactly four fields: new_policy, "
                "rationale, changes_added, changes_removed."
            )
        elif last_raw.strip().startswith("{") and not last_raw.strip().endswith("}"):
            # Truncated JSON — output started cleanly but got cut off
            hint = (
                "IMPORTANT: your previous JSON was truncated mid-emission. "
                "Keep new_policy concise (under 3000 characters) and keep "
                "changes_added / changes_removed short (1-3 bullets each, "
                "under 200 characters each) so the full object fits."
            )
        else:
            # Generic invalid JSON
            hint = (
                "IMPORTANT: your previous response failed JSON validation. "
                "Output VALID JSON matching the four-field schema. No markdown "
                "fences, no commentary outside the JSON object."
            )
        retry_user = base_messages[-1]["content"] + "\n\n" + hint
        return [base_messages[0], {"role": "user", "content": retry_user}]

    def _try_parse(self, raw: str) -> OptimizerOutput | None:
        """Best-effort parse: direct → extract-from-markdown → None."""
        if not raw or not raw.strip():
            return None
        try:
            return OptimizerOutput.model_validate_json(raw)
        except (ValidationError, json.JSONDecodeError):
            pass

        candidate = _extract_first_json_object(raw)
        if candidate is None:
            return None
        try:
            return OptimizerOutput.model_validate_json(candidate)
        except (ValidationError, json.JSONDecodeError):
            return None
