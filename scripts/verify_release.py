#!/usr/bin/env python3
"""Verify this release bundle against the numbers reported in the paper.

Run from the repository root:

    python scripts/verify_release.py

Checks, in order:
  1. data/All_User_Prompts_Master.json matches the SHA-256 recorded in
     data/splits_manifest.md (the split-source pool the splits were built from).
  2. data/splits.parquet matches its manifest SHA-256.
  3. data/corpus_812.json agrees with splits.parquet on every conversation's
     tier, split, and regression-subset membership.
  4. The corpus-scale statistics reported in the paper (Appendix B.2)
     reproduce from data/corpus_812.json alone, with the paper's tokenizer:
     the regex [A-Za-z0-9']+ over lowercased full text with [user]/[assistant]
     role tags stripped.
  5. The rubric-pilot agreement reported in the paper (Appendix I) reproduces
     from data/rater_pilot_votes.csv: Fleiss' kappa = 0.979 and a majority
     label matching the construction tier on every item.
  6. The optimizer tables are internally consistent: 93 uniquely-identified
     retained runs in final_scores.csv, and 54 runs x 40 checkpoints in
     selection_dynamics.csv with exactly 20 checkpoints moving under
     forced-wrong re-scoring (the figure's robustness note).

Requires: pandas, pyarrow (for the parquet check only).
"""
from __future__ import annotations

import csv
import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"

EXPECTED = {
    "conversations": 812,
    "tiers": {"normal": 609, "g2": 67, "g3": 68, "g4": 68},
    "splits": {"development": 491, "evaluation": 321},
    "regression_subset": 30,
    "messages": 6110,
    "user_turns": 3107,
    "word_tokens": 801502,
    "vocabulary_types": 39881,
}

TOKEN_RE = re.compile(r"[A-Za-z0-9']+")
ROLE_TAG_RE = re.compile(r"\[(user|assistant)\]")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def manifest_hashes() -> dict[str, str]:
    text = (DATA / "splits_manifest.md").read_text(encoding="utf-8")
    out = {}
    m = re.search(r"Source SHA-256\*{0,2}:\s*`([0-9a-f]{64})`", text)
    if m:
        out["All_User_Prompts_Master.json"] = m.group(1)
    m = re.search(r"Redacted-source SHA-256\*{0,2}:\s*`([0-9a-f]{64})`", text)
    if m:
        out["All_User_Prompts_Master.json:redacted"] = m.group(1)
    m = re.search(r"`regression/persistent\.json`:\s*`([0-9a-f]{64})`", text)
    if m:
        out["exp_pilot/regression/persistent.json"] = m.group(1)
    m = re.search(r"`splits\.parquet`:\s*`([0-9a-f]{64})`", text)
    if m:
        out["splits.parquet"] = m.group(1)
    return out


def main() -> int:
    failures = []

    def check(name: str, ok: bool, detail: str = "") -> None:
        print(f"{'PASS' if ok else 'FAIL'}  {name}" + (f"  ({detail})" if detail else ""))
        if not ok:
            failures.append(name)

    hashes = manifest_hashes()
    # The pool may ship in its post-build redacted form; the manifest records
    # both hashes and either is accepted (the label says which matched).
    redacted_pool = hashes.pop("All_User_Prompts_Master.json:redacted", None)
    for fname, expected in hashes.items():
        if not (DATA / fname).is_file():
            print(f"SKIP  {fname} SHA-256 (file not in this bundle)")
            continue
        actual = sha256(DATA / fname)
        ok = actual == expected
        label = "as-built" if ok else actual[:12]
        if not ok and fname == "All_User_Prompts_Master.json" and actual == redacted_pool:
            ok, label = True, "redacted form"
        check(f"{fname} SHA-256 matches splits_manifest.md", ok, label)

    corpus = json.loads((DATA / "corpus_812.json").read_text(encoding="utf-8"))
    check("conversation count", len(corpus) == EXPECTED["conversations"], str(len(corpus)))

    tiers: dict[str, int] = {}
    splits: dict[str, int] = {}
    reg = msgs = user_turns = 0
    tokens: list[str] = []
    for c in corpus:
        tiers[c["tier"]] = tiers.get(c["tier"], 0) + 1
        splits[c["split"]] = splits.get(c["split"], 0) + 1
        reg += bool(c["in_regression_subset"])
        msgs += c["n_messages"]
        user_turns += c["n_user_turns"]
        tokens.extend(TOKEN_RE.findall(ROLE_TAG_RE.sub(" ", c["full_text"].lower())))

    check("tier counts", tiers == EXPECTED["tiers"], str(tiers))
    check("split counts", splits == EXPECTED["splits"], str(splits))
    check("regression subset", reg == EXPECTED["regression_subset"], str(reg))
    check("messages", msgs == EXPECTED["messages"], str(msgs))
    check("user turns", user_turns == EXPECTED["user_turns"], str(user_turns))
    check("word tokens", len(tokens) == EXPECTED["word_tokens"], str(len(tokens)))
    check("vocabulary types", len(set(tokens)) == EXPECTED["vocabulary_types"], str(len(set(tokens))))

    votes_path = DATA / "rater_pilot_votes.csv"
    if votes_path.is_file():
        with open(votes_path, newline="", encoding="utf-8") as f:
            items = list(csv.DictReader(f))
        votes = [[int(r[k]) for k in ("rater_A", "rater_B", "rater_C")] for r in items]
        n_items, m = len(items), 3
        p_bar = sum(
            sum(c * (c - 1) for c in Counter(v).values()) / (m * (m - 1)) for v in votes
        ) / n_items
        totals = Counter(x for v in votes for x in v)
        pe = sum((totals[c] / (n_items * m)) ** 2 for c in totals)
        kappa = (p_bar - pe) / (1 - pe)
        maj = sum(
            Counter(v).most_common(1)[0][0] == int(r["construction_tier"][1])
            for v, r in zip(votes, items)
        )
        check("rater pilot: 48 items x 3 raters", n_items == 48, str(n_items))
        check("rater pilot: Fleiss' kappa = 0.979", round(kappa, 3) == 0.979, f"{kappa:.3f}")
        check("rater pilot: majority matches construction on all items", maj == n_items, f"{maj}/{n_items}")
    else:
        print("SKIP  rater_pilot_votes.csv checks (file not in this bundle)")

    fs_path = ROOT / "optimizer/runs/final_scores.csv"
    fs_uuids: set[str] = set()
    if fs_path.is_file():
        with open(fs_path, newline="", encoding="utf-8") as f:
            fs = list(csv.DictReader(f))
        fs_uuids = {r["run_uuid"] for r in fs}
        check("final scores: 93 retained runs, unique ids",
              len(fs) == 93 and len(fs_uuids) == 93, str(len(fs)))
    dyn_path = ROOT / "optimizer/runs/selection_dynamics.csv"
    if dyn_path.is_file():
        with open(dyn_path, newline="", encoding="utf-8") as f:
            dyn = list(csv.DictReader(f))
        dyn_runs = {r["run_uuid"] for r in dyn}
        n_changed = sum(
            1 for r in dyn
            if abs(float(r["forced_wrong_macro_f1"]) - float(r["archived_macro_f1"])) > 1e-12
        )
        check("selection dynamics: 54 runs x 40 checkpoints",
              len(dyn) == 2160 and len(dyn_runs) == 54, str(len(dyn)))
        check("selection dynamics: 20 checkpoints move under forced-wrong re-scoring",
              n_changed == 20, str(n_changed))
        if fs_uuids:
            check("selection-dynamics runs all appear in final_scores.csv",
                  dyn_runs <= fs_uuids, f"{len(dyn_runs - fs_uuids)} unknown")

    try:
        import pandas as pd

        sp = pd.read_parquet(DATA / "splits.parquet")
        split_name = {"dev_optimizer": "development", "test_held_out": "evaluation"}
        by_id = {c["conversation_id"]: c for c in corpus}
        mismatch = 0
        for r in sp.itertuples():
            c = by_id.get(r.convo_id_str)
            if (
                c is None
                or c["tier"] != r.gold_category
                or c["split"] != split_name[r.split]
                or c["in_regression_subset"] != bool(r.is_regression)
            ):
                mismatch += 1
        check("corpus_812.json agrees with splits.parquet", mismatch == 0, f"{mismatch} mismatches")
    except ImportError:
        print("SKIP  splits.parquet cross-check (pandas/pyarrow not installed)")

    print("-" * 60)
    if failures:
        print(f"{len(failures)} check(s) FAILED")
        return 1
    print("All checks passed: this bundle reproduces the paper's corpus numbers.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
