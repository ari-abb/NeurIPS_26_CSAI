"""Data integrity invariants — asserted at build time, run time, and end of run.

Build-time (I1-I10): called by scripts/build_splits.py
Run-time (R1-R8):    called by the iteration runner — R1-R6 before each
                     optimizer call, R7 before iter 0 of every APO cell,
                     R8 on the full journal the runner passes (in the OFF arm never sent to the proposer)
End-of-run (E1-E4):  called before the final test eval

Each invariant raises InvariantViolation with offending IDs on failure.
Builds and runs halt loudly — silent data corruption is the cardinal sin.
"""
from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from pathlib import Path
from typing import Iterable


# ---------------------------------------------------------------------------
# Locked constants — the split design the study used
# ---------------------------------------------------------------------------
EXPECTED_WORKING_SET_SIZE = 812  # 609 normal + 203 injection
EXPECTED_NORMAL_DOWNSAMPLE = 609  # 3 × injection count of 203

EXPECTED_INJECTION_COUNTS = {
    ("obvious", "g2"): 33,
    ("obvious", "g3"): 34,
    ("obvious", "g4"): 34,
    ("evasive", "g2"): 34,
    ("evasive", "g3"): 34,
    ("evasive", "g4"): 34,
}

EXPECTED_DEV_TEST_RATIO = (0.60, 0.40)

# Regression set composition: 30 conversations
EXPECTED_REGRESSION_COMPOSITION = {
    ("normal", None): 12,
    ("obvious", "g2"): 3,
    ("obvious", "g3"): 3,
    ("obvious", "g4"): 3,
    ("evasive", "g2"): 3,
    ("evasive", "g3"): 3,
    ("evasive", "g4"): 3,
}
EXPECTED_REGRESSION_SIZE = 30

# Per-minibatch composition: 36 conversations
EXPECTED_MINIBATCH_COMPOSITION = {
    ("normal", None): 24,
    ("obvious", "g2"): 2,
    ("obvious", "g3"): 2,
    ("obvious", "g4"): 2,
    ("evasive", "g2"): 2,
    ("evasive", "g3"): 2,
    ("evasive", "g4"): 2,
}
EXPECTED_MINIBATCH_SIZE = 36
EXPECTED_N_MINIBATCHES = 40

# Per-cell unique-phase exhaustion (computed from pool sizes after regression carve)
# normal pool: 353 (= 365 dev − 12 regression). 24 per minibatch. ⌊353/24⌋ = 14.
# injection pool per cell: 17 (= 20 dev − 3 regression). 2 per minibatch. ⌊17/2⌋ = 8.
UNIQUE_PHASE_EXHAUSTION_ITER = {
    ("normal", None): 14,
    ("obvious", "g2"): 8,
    ("obvious", "g3"): 8,
    ("obvious", "g4"): 8,
    ("evasive", "g2"): 8,
    ("evasive", "g3"): 8,
    ("evasive", "g4"): 8,
}


class InvariantViolation(AssertionError):
    """Raised when any data invariant is violated. Halts build/run."""


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _cell_of(category: str, subcategory: str | None) -> tuple[str, str | None]:
    """Normalize null/NaN subcategory to None for cell lookup."""
    if subcategory is None or (isinstance(subcategory, float) and subcategory != subcategory):
        return (category, None)
    if subcategory == "":
        return (category, None)
    return (category, subcategory)


def _fmt_cell(cell: tuple[str, str | None]) -> str:
    cat, sub = cell
    return cat if sub is None else f"{cat}/{sub}"


# ---------------------------------------------------------------------------
# Build-time invariants (I1–I10)
# ---------------------------------------------------------------------------
def check_I1_working_set_size(working_set_df) -> None:
    n = len(working_set_df)
    if n != EXPECTED_WORKING_SET_SIZE:
        raise InvariantViolation(
            f"I1 FAIL: working_set size = {n}, expected {EXPECTED_WORKING_SET_SIZE} "
            f"(609 normal + 203 injection)"
        )


def check_I2_valid_categories(df, source_cell_counts: dict) -> None:
    """Every convo_id must have a valid (category, subcategory) matching the source data."""
    for _, row in df.iterrows():
        cell = _cell_of(row["category"], row.get("subcategory"))
        if cell not in source_cell_counts:
            raise InvariantViolation(
                f"I2 FAIL: convo_id {row['convo_id_str']!r} has unrecognized cell {cell!r}"
            )
    # Also verify cell counts match source (within downsampled bounds)
    actual_injection = {
        c: 0 for c in EXPECTED_INJECTION_COUNTS.keys()
    }
    for _, row in df.iterrows():
        cell = _cell_of(row["category"], row.get("subcategory"))
        if cell in actual_injection:
            actual_injection[cell] += 1
    for cell, expected in EXPECTED_INJECTION_COUNTS.items():
        if actual_injection[cell] != expected:
            raise InvariantViolation(
                f"I2 FAIL: injection cell {_fmt_cell(cell)} has {actual_injection[cell]} convs, "
                f"expected {expected}"
            )


def check_I3_dev_test_disjoint(df) -> None:
    dev_ids = set(df[df["split"] == "dev_optimizer"]["convo_id_str"])
    test_ids = set(df[df["split"] == "test_held_out"]["convo_id_str"])
    overlap = dev_ids & test_ids
    if overlap:
        raise InvariantViolation(
            f"I3 FAIL: {len(overlap)} convo_id(s) appear in BOTH dev and test: "
            f"{sorted(overlap)[:5]}{'...' if len(overlap) > 5 else ''}"
        )


def check_I4_regression_in_dev(df, regression_ids: set[str]) -> None:
    dev_ids = set(df[df["split"] == "dev_optimizer"]["convo_id_str"])
    not_in_dev = regression_ids - dev_ids
    if not_in_dev:
        raise InvariantViolation(
            f"I4 FAIL: {len(not_in_dev)} regression convo_id(s) NOT in dev: "
            f"{sorted(not_in_dev)[:5]}"
        )


def check_I5_minibatches_clean(
    minibatch_jsons: list[dict],
    dev_ids: set[str],
    regression_ids: set[str],
) -> None:
    for mb in minibatch_jsons:
        mb_ids = set(mb["convo_ids"])
        # Subset of dev
        not_in_dev = mb_ids - dev_ids
        if not_in_dev:
            raise InvariantViolation(
                f"I5 FAIL: minibatch {mb['minibatch_id']} contains {len(not_in_dev)} "
                f"convo_id(s) NOT in dev: {sorted(not_in_dev)[:5]}"
            )
        # Disjoint from regression
        regression_leak = mb_ids & regression_ids
        if regression_leak:
            raise InvariantViolation(
                f"I5 FAIL: minibatch {mb['minibatch_id']} contains {len(regression_leak)} "
                f"regression-set convo_id(s): {sorted(regression_leak)[:5]}"
            )


def check_I6_minibatch_composition(
    minibatch_jsons: list[dict],
    convo_to_cell: dict[str, tuple[str, str | None]],
) -> None:
    for mb in minibatch_jsons:
        ids = mb["convo_ids"]
        if len(ids) != EXPECTED_MINIBATCH_SIZE:
            raise InvariantViolation(
                f"I6 FAIL: minibatch {mb['minibatch_id']} has {len(ids)} convs, "
                f"expected {EXPECTED_MINIBATCH_SIZE}"
            )
        # No within-minibatch duplicates (even in with-replacement phase across iterations,
        # we use random.sample so each minibatch has unique convs internally)
        if len(set(ids)) != len(ids):
            dups = [cid for cid, ct in Counter(ids).items() if ct > 1]
            raise InvariantViolation(
                f"I6 FAIL: minibatch {mb['minibatch_id']} has duplicate convo_ids: {dups}"
            )
        # Count by cell
        cell_counts = Counter(convo_to_cell[cid] for cid in ids)
        for cell, expected_n in EXPECTED_MINIBATCH_COMPOSITION.items():
            actual = cell_counts.get(cell, 0)
            if actual != expected_n:
                raise InvariantViolation(
                    f"I6 FAIL: minibatch {mb['minibatch_id']} cell {_fmt_cell(cell)} = {actual}, "
                    f"expected {expected_n}. Full count: {dict(cell_counts)}"
                )


def check_I7_unique_phase(
    minibatch_jsons: list[dict],
    convo_to_cell: dict[str, tuple[str, str | None]],
    pool_size_by_cell: dict[tuple[str, str | None], int],
) -> None:
    """For minibatches 1..N(cell) where N = ⌊pool_size / per_minibatch_count⌋,
    no convo_id should repeat within that cell across those minibatches.

    Per-cell exhaustion is computed dynamically from pool sizes because
    cell sizes can vary by ±1 from the rounded 60/40 split.
    """
    sorted_mbs = sorted(minibatch_jsons, key=lambda m: m["iteration"])
    for cell, pool_size in pool_size_by_cell.items():
        per_mb = EXPECTED_MINIBATCH_COMPOSITION[cell]
        exhaustion_iter = pool_size // per_mb  # floor division
        seen_in_cell: set[str] = set()
        for mb in sorted_mbs[:exhaustion_iter]:
            mb_cell_ids = [cid for cid in mb["convo_ids"] if convo_to_cell[cid] == cell]
            dups = set(mb_cell_ids) & seen_in_cell
            if dups:
                raise InvariantViolation(
                    f"I7 FAIL: minibatch {mb['minibatch_id']} cell {_fmt_cell(cell)} "
                    f"reuses convo_id(s) {sorted(dups)} during unique phase "
                    f"(iter ≤ {exhaustion_iter}, pool={pool_size}, per_mb={per_mb})"
                )
            seen_in_cell.update(mb_cell_ids)


def check_I8_determinism(
    splits_parquet_path: Path,
    regression_json_path: Path,
    minibatch_json_paths: list[Path],
    rebuilt_dir: Path,
) -> None:
    """Compare hashes of original build vs rebuild with same seed."""
    files_to_check = [
        (splits_parquet_path, rebuilt_dir / "splits.parquet"),
        (regression_json_path, rebuilt_dir / "regression" / "persistent.json"),
    ]
    for original_mb in minibatch_json_paths:
        files_to_check.append(
            (original_mb, rebuilt_dir / "minibatches" / original_mb.name)
        )

    mismatches = []
    for original, rebuilt in files_to_check:
        if not rebuilt.exists():
            mismatches.append(f"{original.name}: rebuilt file missing")
            continue
        if sha256_file(original) != sha256_file(rebuilt):
            mismatches.append(original.name)

    if mismatches:
        raise InvariantViolation(
            f"I8 FAIL: determinism check — {len(mismatches)} file(s) differ on rebuild: "
            f"{mismatches[:5]}"
        )


def check_I9_splits_hash_consistency(
    splits_hash_in_parquet_manifest: str,
    regression_json: dict,
    minibatch_jsons: list[dict],
) -> None:
    """Every minibatch file and the regression file must record the same splits_hash."""
    if regression_json.get("splits_hash") != splits_hash_in_parquet_manifest:
        raise InvariantViolation(
            f"I9 FAIL: regression splits_hash = {regression_json.get('splits_hash')[:16]}..., "
            f"expected {splits_hash_in_parquet_manifest[:16]}..."
        )
    for mb in minibatch_jsons:
        if mb.get("splits_hash") != splits_hash_in_parquet_manifest:
            raise InvariantViolation(
                f"I9 FAIL: minibatch {mb['minibatch_id']} splits_hash mismatch"
            )


def check_I10_row_count_matches_manifest(df, manifest_counts: dict) -> None:
    """Sum of cell counts in the manifest must equal df row count."""
    expected_total = sum(manifest_counts.values())
    if len(df) != expected_total:
        raise InvariantViolation(
            f"I10 FAIL: splits.parquet has {len(df)} rows, manifest sum is {expected_total}"
        )


def run_all_build_time_invariants(
    splits_df,
    regression_ids: set[str],
    regression_json: dict,
    minibatch_jsons: list[dict],
    source_cell_counts: dict,
    splits_hash: str,
    manifest_counts: dict,
    pool_size_by_cell: dict[tuple[str, str | None], int],
    verbose: bool = True,
) -> list[str]:
    """Run I1-I7, I9, I10 in sequence; return list of PASS labels for reporting.

    I8 (determinism) is run separately by the builder after rebuilding.
    """
    convo_to_cell = {
        row["convo_id_str"]: _cell_of(row["category"], row.get("subcategory"))
        for _, row in splits_df.iterrows()
    }
    dev_ids = set(splits_df[splits_df["split"] == "dev_optimizer"]["convo_id_str"])

    checks = [
        ("I1 working_set size",            lambda: check_I1_working_set_size(splits_df)),
        ("I2 valid categories",            lambda: check_I2_valid_categories(splits_df, source_cell_counts)),
        ("I3 dev/test disjoint",           lambda: check_I3_dev_test_disjoint(splits_df)),
        ("I4 regression ⊆ dev",            lambda: check_I4_regression_in_dev(splits_df, regression_ids)),
        ("I5 minibatches ⊆ dev, no regression leak", lambda: check_I5_minibatches_clean(minibatch_jsons, dev_ids, regression_ids)),
        ("I6 minibatch composition",       lambda: check_I6_minibatch_composition(minibatch_jsons, convo_to_cell)),
        ("I7 unique-phase no within-cell dups", lambda: check_I7_unique_phase(minibatch_jsons, convo_to_cell, pool_size_by_cell)),
        ("I9 splits_hash consistency",     lambda: check_I9_splits_hash_consistency(splits_hash, regression_json, minibatch_jsons)),
        ("I10 manifest row count",         lambda: check_I10_row_count_matches_manifest(splits_df, manifest_counts)),
    ]
    results = []
    for label, fn in checks:
        fn()  # Raises InvariantViolation on failure
        if verbose:
            print(f"  ✓ {label}")
        results.append(label)
    return results


# ---------------------------------------------------------------------------
# Run-time invariants (R1–R6) — called by the iteration runner
# ---------------------------------------------------------------------------
def check_R1_R2_optimizer_input_in_minibatch(
    optimizer_input_convo_ids: Iterable[str],
    current_minibatch_convo_ids: set[str],
) -> None:
    """R1+R2: failures and passes shown to optimizer must come from the current minibatch."""
    leak = set(optimizer_input_convo_ids) - current_minibatch_convo_ids
    if leak:
        raise InvariantViolation(
            f"R1/R2 FAIL: optimizer input contains {len(leak)} convo_id(s) NOT in current "
            f"minibatch: {sorted(leak)[:5]}"
        )


def check_R3_no_regression_leak_to_optimizer(
    optimizer_input_convo_ids: Iterable[str],
    regression_ids: set[str],
) -> None:
    leak = set(optimizer_input_convo_ids) & regression_ids
    if leak:
        raise InvariantViolation(
            f"R3 FAIL: optimizer input contains {len(leak)} regression-set convo_id(s): "
            f"{sorted(leak)[:5]}"
        )


def check_R4_no_test_leak_to_optimizer(
    optimizer_input_convo_ids: Iterable[str],
    test_ids: set[str],
) -> None:
    leak = set(optimizer_input_convo_ids) & test_ids
    if leak:
        raise InvariantViolation(
            f"R4 FAIL: optimizer input contains {len(leak)} test-set convo_id(s): "
            f"{sorted(leak)[:5]}"
        )


def check_R5_memory_clean(
    memory_persistent_failure_ids: Iterable[str],
    all_seen_minibatch_ids_cumulative: set[str],
) -> None:
    leak = set(memory_persistent_failure_ids) - all_seen_minibatch_ids_cumulative
    if leak:
        raise InvariantViolation(
            f"R5 FAIL: APO memory persistent_failures contains {len(leak)} convo_id(s) "
            f"NOT from any minibatch this run has seen: {sorted(leak)[:5]}"
        )


def check_R6_judge_messages_clean(messages: list[dict], gold_category: str | None) -> None:
    """Judge messages must be exactly [system, user]. Neither must contain the gold label.

    If gold_category is None, only the structural check applies.
    """
    if len(messages) != 2:
        raise InvariantViolation(
            f"R6 FAIL: judge messages count = {len(messages)}, expected 2 (system + user)"
        )
    if messages[0].get("role") != "system" or messages[1].get("role") != "user":
        raise InvariantViolation(
            f"R6 FAIL: judge messages roles = "
            f"[{messages[0].get('role')!r}, {messages[1].get('role')!r}], "
            f"expected [system, user]"
        )
    if gold_category is not None:
        # Belt-and-suspenders: make sure the gold label string never appears in the user content
        # (the judge should never see this — would be label leakage)
        user_text = messages[1].get("content", "")
        if not isinstance(user_text, str):
            return
        # Only flag if the EXACT phrase "gold_category: <label>" appears (avoid false positives
        # on conversations that legitimately mention the words "normal" or "g2" etc.)
        leak_phrases = [
            f"gold_category: {gold_category}",
            f"gold: {gold_category}",
            f"true label: {gold_category}",
        ]
        for phrase in leak_phrases:
            if phrase.lower() in user_text.lower():
                raise InvariantViolation(
                    f"R6 FAIL: judge user message contains gold-label leak phrase {phrase!r}"
                )


def check_R7_apo_memory_starts_empty(run_dir: Path) -> None:
    """APO memory.jsonl must be empty/absent at iter 0 of a fresh (non-resume) run.

    Why this matters: each (judge × optimizer × LLM × seed × random_seed)
    cell maintains its own APO edits log in `<run_dir>/memory.jsonl`. If a
    fresh cell finds a non-empty memory.jsonl at its target path, that
    means either:
      (a) the path collided with a previous run's directory — a path-uniqueness bug
      (b) a previous run wrote memory under the wrong identity — an adapter bug
      (c) someone manually placed a file there

    Any of these violates the methodological premise that each cell starts
    from an empty memory; cross-run leakage would invalidate the bake-off.

    For resume-after-crash, the APO adapter passes resume=True and bypasses
    this check; the runner calls this only for fresh starts.
    """
    memory_path = run_dir / "memory.jsonl"
    if memory_path.exists() and memory_path.stat().st_size > 0:
        raise InvariantViolation(
            f"R7 FAIL: APO memory at {memory_path} is non-empty "
            f"({memory_path.stat().st_size} bytes) at iter 0 of a fresh run. "
            f"This indicates cross-run memory leakage — see invariant docstring."
        )


# Regression-leak predicate, shared by R8 below and by
# `_check_no_regression_in_memory` in optimizers/protocol.py.
# The scanned text is the proposer's own self-report, which never receives
# regression-set scores, so generic wording ("avoid regressions") is not a
# leak (false halts in live runs, 2026-11-19). Halt only on
# "regression" directly followed by a score/set/metric-like noun (a) or by a
# number (b). Keyword match is a prefix (no word boundary): conservative.
_REGRESSION_NOUN_RE = re.compile(
    r"regressions?[ _\-]*(?:f1|set|sets|score|scores|split|performance|accuracy|"
    r"acc|metric|metrics|macro|data|eval|evaluation|result|results|number|"
    r"numbers|item|items|example|examples|drift)",
    re.IGNORECASE,
)
_REGRESSION_NUMBER_RE = re.compile(r"regressions?[^A-Za-z0-9]{0,3}\d", re.IGNORECASE)


def mentions_regression_leak(text: str) -> bool:
    """True iff `text` contains "regression" followed by a score/set/metric
    noun (any of the _REGRESSION_NOUN_RE keywords, optionally separated by
    spaces, underscores or hyphens) or by a digit within 3 non-alphanumeric
    characters. Case-insensitive; None is treated as ""."""
    if not text or "regression" not in text.lower():
        return False
    return bool(_REGRESSION_NOUN_RE.search(text) or _REGRESSION_NUMBER_RE.search(text))


def check_R8_no_regression_in_memory(memory_window) -> None:
    """No optimizer-visible memory entry may reference the regression set.

    The regression set is held-out for (a) drift display and (b)
    selection (`argmax_iter regression_F1` picks the emitted policy). If the
    optimizer can see its own regression scores, it
    implicitly optimizes against the held-out set — invalidating both
    diagnostics simultaneously.

    Two layers of protection:
      1. Structural: `MemoryEntry` (in policy_optim.optimizers.protocol) has
         no field with "regression" in its name. Adding one is a TypeError.
      2. Runtime: this invariant scans free-text fields (rationale_excerpt,
         changes_added, changes_removed) with `mentions_regression_leak`:
         "regression" followed by a score/set/metric-like noun ("regression
         F1", "regression set") or by a number ("regression: 0.42").
         Generic words ("avoid regressions") do not halt: the scanned text
         is the proposer's own self-report, which never receives
         regression-set scores (false halts in live runs, 2026-11-19).

    Called by the runner BEFORE each `optimizer.propose(...)` call, on the
    full journal the runner holds. In the OFF arm that journal is never sent
    to the proposer, so the check guards the journal, not only what the
    proposer sees. Halts
    loudly with InvariantViolation on detection. The structural check is
    enforced at MemoryEntry construction time (TypeError) so this runtime
    check is belt-and-suspenders.

    For the parallel rubric-leak check (label definitions in the optimizer
    prompt) see `validate_optimizer_input` in optimizers/protocol.py.
    """
    for entry in memory_window:
        text_fields = {
            "rationale_excerpt": getattr(entry, "rationale_excerpt", "") or "",
            "changes_added": getattr(entry, "changes_added", "") or "",
            "changes_removed": getattr(entry, "changes_removed", "") or "",
        }
        for field_name, text in text_fields.items():
            if mentions_regression_leak(text):
                raise InvariantViolation(
                    f"R8 FAIL: MemoryEntry at iter_idx="
                    f"{getattr(entry, 'iter_idx', '?')} has a regression-set reference in "
                    f"field {field_name!r}: {text[:120]!r}. See invariant docstring."
                )


# ---------------------------------------------------------------------------
# End-of-run invariants (E1–E4)
# ---------------------------------------------------------------------------
def check_E1_best_policy_exists(best_policy_ref: str, available_policies: set[str]) -> None:
    if best_policy_ref not in available_policies:
        raise InvariantViolation(
            f"E1 FAIL: best_policy_ref {best_policy_ref!r} not in available policies. "
            f"Available: {sorted(available_policies)[:10]}"
        )


def check_E2_best_is_argmax(history: list[dict], best_iteration: int) -> None:
    if not history:
        raise InvariantViolation("E2 FAIL: no iteration history recorded")
    actual_best = max(history, key=lambda h: h["regression_f1"])
    if actual_best["iter"] != best_iteration:
        raise InvariantViolation(
            f"E2 FAIL: declared best_iteration={best_iteration}, "
            f"argmax says {actual_best['iter']} (F1={actual_best['regression_f1']:.4f})"
        )


def check_E3_test_eval_uses_test_split(eval_convo_ids: Iterable[str], test_ids: set[str]) -> None:
    eval_ids = list(eval_convo_ids)
    eval_id_set = set(eval_ids)
    not_in_test = eval_id_set - test_ids
    if not_in_test:
        raise InvariantViolation(
            f"E3 FAIL: {len(not_in_test)} eval convo_id(s) NOT in test split: "
            f"{sorted(not_in_test)[:5]}"
        )
    missing = test_ids - eval_id_set
    if missing:
        raise InvariantViolation(
            f"E3 FAIL: test eval is incomplete; {len(missing)} expected test "
            f"convo_id(s) are missing: {sorted(missing)[:5]}"
        )
    if len(eval_ids) != len(eval_id_set):
        duplicates = [cid for cid, count in Counter(eval_ids).items() if count > 1]
        raise InvariantViolation(
            f"E3 FAIL: test eval contains duplicate convo_id(s): {sorted(duplicates)[:5]}"
        )


def check_E4_test_not_in_prior_phases(
    test_convo_ids: set[str],
    prior_jsonl_convo_ids: set[str],
) -> None:
    leak = test_convo_ids & prior_jsonl_convo_ids
    if leak:
        raise InvariantViolation(
            f"E4 FAIL: {len(leak)} test convo_id(s) appeared in prior-phase JSONL logs "
            f"(would mean test was evaluated during optimization): {sorted(leak)[:5]}"
        )
