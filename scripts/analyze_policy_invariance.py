#!/usr/bin/env python
"""Four-rewrite diagnostic: analysis (paper Appendix F).

Reads the per-variant scores of the four-rewrite run from
`data/exp_policy_invariance/invariance_raw.csv` (research layout; the scores are not shipped
in this release) and writes `invariance_results.md`.

Criterion, fixed before the results were seen but not registered externally:
    gain      = F1(optimized_original) - F1(seed_original)
    retained  = mean_k F1(optimized_paraphrase_k) - mean_k F1(seed_paraphrase_k)
    a condition meets the threshold when retained >= 0.90 * gain.
Meeting it shows only that the measured gain of one evaluation-set-selected policy per
condition survives four instructed same-model rewrites. It does not establish that the
rewrites preserve meaning, nor separate wording effects from serving and time drift.

Comparing against the paraphrased seed rather than the original seed matters: if
rewording degraded every policy equally, a naive "did the optimized policy drop?" test
would wrongly penalise the method for a judge-level effect.

Usage:
    python scripts/analyze_policy_invariance.py
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CSV = ROOT / "data" / "exp_policy_invariance" / "invariance_raw.csv"
OUT = ROOT / "invariance_results.md"
THRESHOLD = 0.90
JUDGE = {"gpt_oss_safeguard": "safeguard", "llama_3_1_instruct": "llama-3.1",
         "llama_4_scout": "scout"}


def main() -> None:
    d = pd.read_csv(CSV)
    d["judge_s"] = d.judge.map(JUDGE).fillna(d.judge)
    orig = d[d.variant == "original"].set_index(["judge_s", "method"]).f1
    para = d[d.variant != "original"].groupby(["judge_s", "method"]).f1

    L: list[str] = []
    L.append("# Four-rewrite diagnostic\n")
    L.append("Each selected policy (one APO+memory and one GEPA policy per judge) and its "
             "seed were rewritten four times by an instructed paraphraser, and every "
             "variant was scored on the 321-item evaluation set.\n")
    L.append(f"**Criterion** (fixed before the results were seen, not registered "
             f"externally): the gain over the seed under the four rewrites is "
             f"**≥ {THRESHOLD:.0%}** of the original gain. Meeting it does not show that the "
             f"rewrites preserve meaning or that optimization reduces wording sensitivity.\n")

    # ---- headline table -----------------------------------------------------
    L.append("\n## Gain retained under rewriting\n")
    L.append("| judge | method | original | paraphrase mean (n=4) | gain vs seed | retained | % retained | verdict |")
    L.append("|---|---|---|---|---|---|---|---|")
    rows = []
    for judge in sorted(d.judge_s.unique()):
        seed_o = float(orig.loc[(judge, "seed")])
        seed_p = float(para.mean().loc[(judge, "seed")])
        for method in ("apo", "gepa"):
            if (judge, method) not in orig.index:
                continue
            o = float(orig.loc[(judge, method)])
            p = float(para.mean().loc[(judge, method)])
            gain, retained = o - seed_o, p - seed_p
            pct = retained / gain if gain else float("nan")
            ok = pct >= THRESHOLD
            rows.append(dict(judge=judge, method=method, pct=pct, ok=ok))
            shown = "APO+memory" if method == "apo" else "GEPA"
            L.append(f"| {judge} | **{shown}** | {o:.3f} | {p:.3f} | {gain:+.3f} | "
                     f"{retained:+.3f} | **{pct:.0%}** | {'≥90% retained' if ok else '<90% retained'} |")
    n_ok = sum(r["ok"] for r in rows)
    L.append(f"\n**{n_ok}/{len(rows)} conditions meet the threshold.**\n")

    # ---- stability ----------------------------------------------------------
    L.append("\n## Descriptive spread across four rewrites\n")
    L.append("Sample spread across the four rewrites of each policy (not a stability estimate):\n")
    L.append("| judge | seed SD | APO SD | GEPA SD | seed range | APO range |")
    L.append("|---|---|---|---|---|---|")
    for judge in sorted(d.judge_s.unique()):
        g = d[(d.judge_s == judge) & (d.variant != "original")]
        def sd(m):
            v = g[g.method == m].f1
            return f"{v.std():.3f}" if len(v) > 1 else "n/a"
        def rng(m):
            v = g[g.method == m].f1
            return f"{v.min():.3f}–{v.max():.3f}" if len(v) else "n/a"
        L.append(f"| {judge} | {sd('seed')} | **{sd('apo')}** | {sd('gepa')} | "
                 f"{rng('seed')} | {rng('apo')} |")

    L.append("\n## Limits\n")
    L.append("- Rewrites preserve meaning by instruction only, checked by a length-ratio "
             "filter; every variant is kept on disk for inspection.\n"
             "- n = 4 rewrites per policy, so the spread is indicative.\n"
             "- The selected policies were chosen by earlier evaluation-set F1, and all "
             "variants reuse the same 321 items.\n"
             "- Re-scoring identical policy text also varies over time and serving, which "
             "this spread cannot separate from wording effects.\n"
             "- The paraphraser (`gpt-oss-120b`) is the same model family as the optimizer.\n"
             "- The original policies were re-scored in fresh sessions, so their scores here "
             "need not match `optimizer/runs/final_scores.csv`.\n")

    OUT.write_text("\n".join(L).rstrip() + "\n")
    print("\n".join(L))
    print(f"\n  wrote {OUT.relative_to(ROOT.parent)}")


if __name__ == "__main__":
    main()
