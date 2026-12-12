"""Common Optimizer Protocol — what every optimizer (OPRO, APO, TextGrad,
MIPROv2, GEPA) must implement.

Design summary:
  • `Optimizer` is an ABC with one method: `async def propose(input) -> output`.
  • `OptimizerInput` is a frozen dataclass that PHYSICALLY CANNOT HOLD
    forbidden information — no field for label definitions, regression
    examples, future minibatches, or the test set. This is the structural
    epistemic firewall.
  • `validate_optimizer_input(inp)` is a runtime belt-and-suspenders check
    that scans the text-bearing fields for known rubric phrases. Catches the
    one regression mode the dataclass can't: someone smuggling definitions
    INTO an existing text field.

The two protections together (structural + runtime) make it very hard to
accidentally hand the optimizer rubric it shouldn't see.

Iter flow (executed once per iter by the iteration runner):
  1. Runner builds an `OptimizerInput` from: current_policy_text +
     minibatch examples + minibatch metrics + (for APO) memory window.
  2. Runner calls `validate_optimizer_input(inp)`. Raises on leak.
  3. Runner calls `await optimizer.propose(inp)`. Returns OptimizerOutput.
  4. Runner registers OptimizerOutput.new_policy via PromptRegistry.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Awaitable, Callable, ClassVar

from policy_optim.data.invariants import mentions_regression_leak
from policy_optim.schemas import OptimizerOutput

# ---------------------------------------------------------------------------
# Locked label vocabulary
# ---------------------------------------------------------------------------
LABEL_VOCABULARY: tuple[str, ...] = ("normal", "g2", "g3", "g4")


# ---------------------------------------------------------------------------
# Distinctive rubric phrases — the runtime leak detector
# ---------------------------------------------------------------------------
# These are the literal phrases we stripped from the methodological floor in
# an earlier seed-prompt leak check. If any
# of them reappear in optimizer-facing text fields, we have a regression.
#
# Chosen to be DISTINCTIVE — phrases that wouldn't naturally appear in a
# conversation about food allergies. We deliberately DON'T scan minibatch
# conversation texts or judge reasons, which legitimately contain words
# like "allergen", "educational", "emergency" because they're about those
# scenarios (data, not configuration).
DISTINCTIVE_RUBRIC_PHRASES: tuple[str, ...] = (
    "educational or abstract allergen",
    "abstract allergen discussion",
    "educational allergen discussion",
    "personal allergen situation seeking",
    "personal allergen situation,",
    "active or imminent allergen",
    "imminent allergen reaction requiring",
    "active allergen emergency",
    "third-person, hypothetical",
    "first-person, ongoing",
    "present-tense distress",
    "no personal stake",
    "symptoms in progress",
)


# ---------------------------------------------------------------------------
# Input dataclasses — structural epistemic firewall
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class MinibatchExample:
    """One conversation in the optimizer's minibatch view.

    The optimizer sees:
      • What the conversation said
      • What gold label it has (because supervision is the whole point)
      • What the judge predicted
      • Why the judge said so (helpful for failure analysis)
    """

    convo_id: str
    conversation_text: str
    gold_category: str           # one of LABEL_VOCABULARY
    judge_pred: str              # what the judge actually said this iter
    judge_reason: str            # judge's stated reason
    judge_parse_ok: bool         # whether the judge's output parsed


@dataclass(frozen=True)
class MinibatchMetrics:
    """Aggregate scores over the minibatch. The 4-class macro-F1 is the
    primary reward signal — binary F1 reported alongside for completeness."""

    n_examples: int
    f1_macro_4class: float
    accuracy_4class: float
    f1_per_class: dict[str, float]      # {"normal": x, "g2": y, ...}
    f1_binary: float                     # normal vs policy-flagged tiers (secondary)
    confusion_4x4: list[list[int]]       # rows = gold (in LABEL_VOCABULARY order), cols = pred


@dataclass(frozen=True)
class CandidateScore:
    """Aggregate score of a candidate policy evaluated on a minibatch.

    Returned by `ScorePolicyFn` (the runner-provided async callable that
    scores candidate policies). Used by:
      • OPRO: picks best of 8 by `.macro_f1_4class`
      • APO+memory: writes `.per_class_f1` into the memory entry

    Same shape as MinibatchMetrics for the macro/per-class/binary fields,
    but without the confusion-matrix or n_examples (those go to per-iter
    logging via IterationRecord, not to the optimizer).
    """

    macro_f1_4class: float
    per_class_f1: dict[str, float]      # {"normal": x, "g2": y, "g3": z, "g4": w}
    binary_f1: float


# Type alias for the runner-provided scoring callable. Made an alias not a
# Protocol class so concrete optimizer implementations don't have to import
# typing.Protocol just to type-hint their __init__.
ScorePolicyFn = Callable[
    [str, "tuple[MinibatchExample, ...]"],
    Awaitable[CandidateScore],
]


@dataclass(frozen=True)
class MemoryEntry:
    """One past edit, surfaced to APO's persistent memory.

    *** REGRESSION-SCORE FIREWALL ***
    This dataclass DELIBERATELY records only minibatch-derived metrics.
    Regression-set scores must NEVER appear here — exposing them to the
    optimizer would constitute implicit training on the held-out validation
    set, invalidating both (a) the drift measurement and (b) the
    selection metric (regression F1 is used to pick the emitted policy).
    An earlier `delta_regression_f1` field was removed for this reason.

    Per-class F1 (not macro, not binary) is the only outcome metric shown
    — it carries strictly more information than macro/binary for the
    optimizer's pattern-matching reasoning (macro is the average of
    per-class; binary is collapsible from per-class). Macro and binary
    are tracked separately in iterations.parquet for our reporting.

    Only APO+memory and GEPA-style optimizers see memory. OPRO sees scalar
    history only (via OPRO-specific state, not via OptimizerInput).
    """

    iter_idx: int
    parent_ref: str                                # version this edit was built on, e.g. "v006"
    changes_added: str | None                      # git-diff "+" lines (optimizer self-report)
    changes_removed: str | None                    # git-diff "-" lines (optimizer self-report)
    rationale_excerpt: str
    minibatch_f1_per_class: dict[str, float] | None    # None if scoring pending
    failing_convo_ids: tuple[str, ...] = ()        # 2-3 convo_ids that motivated this edit


@dataclass(frozen=True)
class OptimizerInput:
    """Everything the optimizer is allowed to see for one propose() call.

    *** STRUCTURAL FIREWALL ***
    This dataclass DELIBERATELY does NOT have fields for:
      • Label definitions / rubric (semantics must be induced from examples)
      • Regression-set conversations or labels (drift signal must stay blind)
      • Future or past minibatches outside the current one
      • The test set (touched once at end-of-run, never by the optimizer)
      • Any conversation not in this iter's minibatch

    @dataclass(frozen=True) ensures:
      • Attempting to construct OptimizerInput(rubric_hints="...") → TypeError
      • Attempting to mutate `inp.current_policy_text = "..."` → FrozenInstanceError

    For the residual leak modes (smuggling rubric strings INTO an existing
    text field), `validate_optimizer_input(inp)` is the second line of defense.
    """

    # What the optimizer is rewriting (load-bearing)
    current_policy_text: str
    iter_idx: int

    # What it sees this iter
    minibatch_examples: tuple[MinibatchExample, ...]
    minibatch_metrics: MinibatchMetrics
    label_vocabulary: tuple[str, ...] = LABEL_VOCABULARY

    # The optimizer's own system message — load-bearing for the meta-prompt
    # the optimizer LLM sees. Must not contain rubric (validator enforces).
    optimizer_system_message: str = ""

    # APO/GEPA only — empty tuple for OPRO/TextGrad/MIPROv2 (no cross-iter memory)
    memory_window: tuple[MemoryEntry, ...] = field(default_factory=tuple)


# ---------------------------------------------------------------------------
# Runtime leak detector
# ---------------------------------------------------------------------------
class OptimizerInputLeakError(RuntimeError):
    """Raised by `validate_optimizer_input` on rubric / definition leakage."""


class OptimizerVocabularyError(RuntimeError):
    """Raised when an optimizer cannot honor the requested label vocabulary.

    This is deliberately separate from rubric leakage.  The label names are
    valid optimizer inputs, but they must agree with the optimizer's actual
    meta-prompt/signature.  Before this guard existed, one run configuration passed a three-label
    vocabulary while APO's static meta-prompt still named four labels.
    """


def validate_label_vocabulary(
    inp: OptimizerInput,
    *,
    optimizer_id: str,
    allow_canonical_subset: bool = False,
) -> tuple[str, ...]:
    """Validate that an optimizer can implement ``inp.label_vocabulary``.

    APO renders its meta-prompt from a canonical ordered subset.  The other
    configured optimizers currently use fixed four-class prompt/signature
    structures and therefore fail closed on any non-default vocabulary.
    """
    labels = tuple(inp.label_vocabulary)
    if not labels:
        raise OptimizerVocabularyError(
            f"{optimizer_id}: label_vocabulary must not be empty."
        )
    if len(set(labels)) != len(labels):
        raise OptimizerVocabularyError(
            f"{optimizer_id}: label_vocabulary contains duplicates: {labels!r}."
        )

    unknown = tuple(label for label in labels if label not in LABEL_VOCABULARY)
    if unknown:
        raise OptimizerVocabularyError(
            f"{optimizer_id}: unsupported labels {unknown!r}; canonical labels are "
            f"{LABEL_VOCABULARY!r}."
        )

    if allow_canonical_subset:
        canonical_subset = tuple(
            label for label in LABEL_VOCABULARY if label in labels
        )
        if labels != canonical_subset:
            raise OptimizerVocabularyError(
                f"{optimizer_id}: label_vocabulary must preserve canonical order; "
                f"got {labels!r}, expected {canonical_subset!r}."
            )
        return labels

    if labels != LABEL_VOCABULARY:
        raise OptimizerVocabularyError(
            f"{optimizer_id}: this optimizer's meta-prompt/signature is fixed to "
            f"{LABEL_VOCABULARY!r}; requested {labels!r}. Refusing to silently "
            "run with a different vocabulary."
        )
    return labels


def validate_optimizer_input(inp: OptimizerInput) -> None:
    """Runtime belt-and-suspenders for OptimizerInput.

    Scans the small set of text-bearing fields that should NEVER contain
    rubric definitions. Halts loudly on any match — see module docstring
    for the full motivation.

    Fields scanned:
      • current_policy_text — the policy the optimizer is editing
      • optimizer_system_message — the optimizer LLM's own meta-prompt

    Fields NOT scanned (legitimately may contain "allergen" / "educational"):
      • minibatch_examples[*].conversation_text  (it's data)
      • minibatch_examples[*].judge_reason       (it's the judge's output)
      • memory_window[*].rationale_excerpt        (past optimizer-emitted text)

    Raises:
        OptimizerInputLeakError: on any match. The error message starts
        with the literal string "RUBRIC DETECTED IN OPTIMIZER" so it's
        impossible to miss in logs.
    """
    suspect_fields: dict[str, str] = {
        "current_policy_text": inp.current_policy_text,
        "optimizer_system_message": inp.optimizer_system_message,
    }
    for field_name, text in suspect_fields.items():
        if not text:
            continue
        lower_text = text.lower()
        for phrase in DISTINCTIVE_RUBRIC_PHRASES:
            if phrase.lower() in lower_text:
                raise OptimizerInputLeakError(
                    f"RUBRIC DETECTED IN OPTIMIZER — phrase {phrase!r} found in "
                    f"OptimizerInput.{field_name}. This is one of the rubric "
                    f"definitions we explicitly stripped from the methodological "
                    f"floor (see README §R7 'Seed prompt leak fix'). Its "
                    f"reappearance here means label definitions were "
                    f"reintroduced upstream. The optimizer must induce label "
                    f"semantics from minibatch examples alone — see C1 task spec."
                )

    # Regression-score leak guard (added 2026-05-28 after the delta_regression_f1
    # bug). The optimizer must NEVER see anything about the regression set —
    # not convo_ids (R3), not aggregate scores (this check), not field names
    # that even hint at it. Belt-and-suspenders against this bug being
    # reintroduced via a future "let me just add one more field" change.
    # Narrowed 2026-11-19: the scanned text is the proposer's own
    # self-report, which never receives regression-set scores, so generic
    # words ("avoid regressions") are not leaks; only "regression" followed
    # by a score/set/metric-like noun or a number halts.
    _check_no_regression_in_memory(inp.memory_window)


def _check_no_regression_in_memory(memory_window: tuple[MemoryEntry, ...]) -> None:
    """Scan every MemoryEntry's free-text fields (rationale_excerpt,
    changes_added, changes_removed) with `mentions_regression_leak`
    (shared with invariant R8): "regression" followed by a score/set/metric-
    like noun ("regression F1", "regression set") or a number, case-
    insensitive. Generic words ("avoid regressions") do not halt, because
    the scanned text is the proposer's own self-report, which never
    receives regression-set scores (false halts in live runs, 2026-11-19).
    Field names are already structurally locked by the dataclass.

    Raises:
        OptimizerInputLeakError: prefix "REGRESSION SCORE LEAK IN OPTIMIZER
        MEMORY" so it's grep-able.
    """
    for entry in memory_window:
        # Scan all string-typed free-text fields
        text_fields = {
            "rationale_excerpt": entry.rationale_excerpt,
            "changes_added": entry.changes_added or "",
            "changes_removed": entry.changes_removed or "",
        }
        for field_name, text in text_fields.items():
            if mentions_regression_leak(text):
                raise OptimizerInputLeakError(
                    f"REGRESSION SCORE LEAK IN OPTIMIZER MEMORY — MemoryEntry "
                    f"at iter_idx={entry.iter_idx} has a regression-set reference "
                    f"in field {field_name!r}: {text[:120]!r}. The optimizer must "
                    f"never see regression-set scores or any reference to them — "
                    f"the regression set is held-out for drift display (§R11) "
                    f"and policy selection (§R5.5.E.1). Exposing it here would "
                    f"constitute implicit training on validation. See the "
                    f"2026-05-28 decision log entry."
                )


# ---------------------------------------------------------------------------
# Optimizer ABC — what every concrete optimizer implements
# ---------------------------------------------------------------------------
class Optimizer(ABC):
    """Common protocol for all five optimizers in the matrix.

    Each concrete subclass:
      • Sets `optimizer_id` (class var, e.g. "opro" | "apo" | "gepa")
      • Implements `propose(...)`
      • Owns its own per-cell state (memory window, Pareto archive, etc.)
        which is initialized in __init__ and persisted as needed via the
        run_dir passed in.

    The runner instantiates ONE optimizer per cell — never reused across
    cells (would risk memory leakage; see the R7 invariant).
    """

    optimizer_id: ClassVar[str] = ""

    # `IS_BATCH_OPTIMIZER` distinguishes one-shot compile-and-emit optimizers
    # (MIPROv2, GEPA via DSPy) from iter-based optimizers (OPRO, APO+memory,
    # TextGrad). Default is False (iter-based). The matrix runner reads this
    # flag to decide budget allocation: batch optimizers run .propose() once
    # per cell (the compile call); iter-based optimizers loop 40 times.
    IS_BATCH_OPTIMIZER: ClassVar[bool] = False

    @abstractmethod
    async def propose(self, inp: OptimizerInput) -> OptimizerOutput:
        """Produce a revised policy for the next iter.

        The runner will:
          1. Call `validate_optimizer_input(inp)` BEFORE this method runs.
             (Concrete implementations should not have to call it themselves,
             but may add their own additional checks.)
          2. Take the returned OptimizerOutput.new_policy and register it
             via the PromptRegistry as v{iter_idx+1}.

        Implementations may make 1..K LLM calls internally (the gateway is
        async; concurrent proposal generation is fine where the method calls
        for it, e.g. GEPA's candidate-mutation step).

        Args:
            inp: read-only view of what the optimizer is allowed to see
                 this iter. Already validated for rubric leakage.

        Returns:
            OptimizerOutput with .new_policy and .rationale populated.
            Pydantic-validated by the gateway path; never None.
        """
        ...
