#!/usr/bin/env python
"""
corpus_scale_stats.py — corpus-scale statistics for the 812-conversation
derived proxy corpus (the "publicly available derived corpus for benchmarking
distributional topic shifts").

Produces the numbers used in the abstract / Section 4 sentence:

    "812 conversations containing over 800,000 terms across ~40,000 distinct
     vocabulary words, and 6,110 conversational turns, of which 3,107 are
     user turns."

WHAT COUNTS AS THE CORPUS
    The authoritative 812 conversation IDs come from the optimizer split file
    `3_prompt_optimization/data/exp_pilot/splits.parquet` (491 optimizing +
    321 evaluation). Full conversation text (BOTH user and assistant turns)
    is joined from `workshop-submission/data/novel_taxonomy/conversations.csv`,
    whose `full_text` column stores turns tagged as `[user]` / `[assistant]`.

TOKENIZER  (state this in Section 4 — it is the reproducibility hinge)
    Terms are whitespace/word tokens matched by the regex  [A-Za-z0-9']+
    applied to LOWERCASED full text with the `[user]` / `[assistant]` role
    tags stripped first. This counts words and alphanumeric tokens, excludes
    punctuation, and keeps intra-word apostrophes (e.g. "don't" -> one token).
    A different tokenizer (spaCy, NLTK, or the c-TF-IDF pipeline with stopword
    removal) will yield a somewhat different vocabulary size, so any quoted
    ~40,000 figure MUST name this tokenizer.

    - "terms"            = total word tokens (every occurrence)         -> ~800K
    - "distinct vocab"   = unique token types                          -> ~40K
    - "turns"            = messages, user + assistant                  -> 6,110
    - "user turns"       = messages with role == user (== sum n_turns  -> 3,107
                            in splits.parquet, which is user-turn-only)

Run from the research repository root, at this script's archived location (in
this bundle, scripts/verify_release.py is the release-adapted equivalent):
    uv run --with pandas --with pyarrow python <path-to-this-script>
"""
from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

# Research-repository root, three levels up from this script's archived location.
ROOT = Path(__file__).resolve().parents[3]
SPLITS = ROOT / "3_prompt_optimization" / "data" / "exp_pilot" / "splits.parquet"
CONVOS = ROOT / "workshop-submission" / "data" / "novel_taxonomy" / "conversations.csv"

# The tokenizer. Documented above; keep this the single source of truth.
TOKEN_RE = re.compile(r"[A-Za-z0-9']+")
ROLE_TAG_RE = re.compile(r"\[(user|assistant)\]")


def tokenize(text: str) -> list[str]:
    """Lowercase, strip [user]/[assistant] role tags, return word tokens."""
    text = ROLE_TAG_RE.sub(" ", text.lower())
    return TOKEN_RE.findall(text)


def main() -> None:
    # 1. Authoritative 812 conversation IDs.
    sp = pd.read_parquet(SPLITS)
    ids = set(sp["convo_id_str"])
    assert len(ids) == 812, f"expected 812 ids, got {len(ids)}"

    # 2. Join full text (both roles) for exactly those 812.
    convos = pd.read_csv(CONVOS)
    sub = convos[convos["conversation_id"].isin(ids)].copy()
    assert len(sub) == 812, f"expected 812 matched rows, got {len(sub)}"
    sub["full_text"] = sub["full_text"].fillna("")

    # 3. Term / vocabulary counts over full text.
    all_tokens: list[str] = []
    for text in sub["full_text"]:
        all_tokens.extend(tokenize(text))
    total_terms = len(all_tokens)
    distinct_vocab = len(set(all_tokens))

    # 4. Turn counts.
    #    conversations.csv `n_turns` counts messages (user + assistant).
    #    splits.parquet `n_turns` counts USER turns only.
    total_turns = int(sub["n_turns"].sum())
    user_turns = int(sp["n_turns"].sum())

    print("Corpus-scale statistics for the 812-conversation derived proxy corpus")
    print("Tokenizer: regex [A-Za-z0-9']+ on lowercased full text, role tags stripped")
    print("-" * 64)
    print(f"conversations                : {len(sub):>10,}")
    print(f"terms (total word tokens)    : {total_terms:>10,}")
    print(f"distinct vocabulary (types)  : {distinct_vocab:>10,}")
    print(f"conversational turns (msgs)  : {total_turns:>10,}")
    print(f"  of which user turns        : {user_turns:>10,}")
    print(f"  of which assistant turns   : {total_turns - user_turns:>10,}")
    print(f"mean turns / conversation    : {sub['n_turns'].mean():>10.2f}")
    print("-" * 64)
    print("Abstract/Section 4 sentence numbers: over 800,000 terms, "
          "~40,000 distinct vocab, 6,110 turns (3,107 user).")


if __name__ == "__main__":
    main()
