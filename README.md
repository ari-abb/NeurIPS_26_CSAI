# Adaptive safety-policy enforcement: proxy corpus, map, and optimizer artifacts

Artifact release for the paper *Toward Adaptive Safety Policy Enforcement
for Self-Harm Risk in Conversations with Minors*, accepted at the NeurIPS 2026
Child Safety in AI workshop.

Authors: Arian Abbasi (Accenture), Ted Kwartler (Accenture; Harvard University,
Faculty of Arts and Sciences), Alan Aqrawi (Accenture).

## Abstract

Products that deploy conversational AI for or around minors face a maintenance
gap: youth language, trends, and probing behavior can shift quickly, while
retraining, blocklists, and hand-tuned guardrails update over weeks to months. We
present a human-supervised framework that semi-automates the maintenance of
guardrail policy text, applied here to a proxy for under-18 suicide and self-harm
(U18-SSH) risk. To exercise its components we build and release a synthetic
allergen-severity corpus of 812 multi-turn conversations. Its three risk tiers
(`g2` informational, `g3` personal risk, `g4` emergency in progress) form a
laddered analog to the severity-of-ideation subscale of the Columbia-Suicide
Severity Rating Scale (C-SSRS), a design referent. Three briefed internal human
raters reproduced the tier rubric on a 48-item pilot at Fleiss' κ = 0.979. An
embedding map over the corpus lets a reviewer read concentrated regions before
writing policy, and its label-free fit isolates the `g4` emergency tier at 68 of
69 items (98.6% post-hoc purity), while informational `g2` stays inside the normal
cluster. We then compare five automatic prompt-optimization systems, one our own
(APO+memory), each rewriting the policy text an LLM judge follows, across three
judges and two configured proposer labels. On a separate 321-item evaluation set,
judges following APO+memory's policies agree best with the tier labels: mean
macro-F1 0.955, the highest observed, against 0.449 for the hand-written seed
policy. Without ever seeing a tier definition, APO+memory stays within 0.03
macro-F1 of, or ahead of, a rubric written by the people who defined the tiers
under every judge, in under an hour and at low cost per run.

The corpus is a **synthetic allergen-severity proxy**. It contains no real
under-18 self-harm disclosure; its `g2`-`g4` tiers are generator construction
assignments, not clinically validated labels; and scores on it measure agreement
with same-generator construction labels on a synthetic allergen task, not
child-safety performance. The paper's Section 5 (Limitations) states the full scope; nothing
in this bundle weakens those limits.

## What is here

| Path | Contents |
|---|---|
| [`data/corpus_812.json`](data/corpus_812.json) | the 812-conversation proxy corpus the paper scores on: tier, phrasing (obvious/evasive), split, regression-subset flag, full tagged text ([user]/[assistant] turns) |
| [`data/splits.parquet`](data/splits.parquet) | the split manifest the optimizer study used |
| [`data/splits_manifest.md`](data/splits_manifest.md) | build provenance: source hash, seed, per-cell counts, file hashes |
| [`data/language_diagnostic.csv`](data/language_diagnostic.csv) | per-conversation language-detector output and user-character counts (paper Appendix B.4) |
| [`data/exp_pilot/`](data/exp_pilot) | the split package the runner reads: the 40 fixed minibatch id-lists and the 30-item regression-selection ids (persistent.json; its hash is in the split manifest) |
| [`data/severity_rubric.md`](data/severity_rubric.md) | the severity rubric supplied to raters in the rubric-reproduction pilot (paper Appendix I) |
| [`data/rater_pilot_votes.csv`](data/rater_pilot_votes.csv) | the anonymized per-item votes from that 48-item pilot (three pseudonymous raters); Appendix I's agreement statistics recompute from this table |
| [`scripts/verify_release.py`](scripts/verify_release.py) | recomputes the paper's corpus numbers from this bundle and checks the hash chain; start here |
| [`scripts/build_splits.py`](scripts/build_splits.py) | the split generator (reads the master pool, seed 42, writes splits.parquet); its domain-separation tag is withheld like the pool itself (see Sanitization) |
| [`scripts/corpus_scale_stats.py`](scripts/corpus_scale_stats.py) | the tokenizer script behind the corpus-scale numbers (written against the research-repo layout; verify_release.py is the release-adapted equivalent) |
| [`scripts/run_mini_matrix.py`](scripts/run_mini_matrix.py) | entry point for judge-by-optimizer cells against live API calls (see Re-running below) |
| [`scripts/exp_policy_invariance.py`](scripts/exp_policy_invariance.py) | the four-rewrite diagnostic (paper Appendix F) |
| [`scripts/analyze_policy_invariance.py`](scripts/analyze_policy_invariance.py) | its analysis script (both written against the research-repo layout; the diagnostic's scores are not shipped) |
| [`optimizer/policy_optim/`](optimizer/policy_optim) | the optimization framework: judges, optimizer adapters (APO+memory, OPRO, TextGrad, and the DSPy compilers), runner, event logging |
| [`optimizer/prompts/baselines/`](optimizer/prompts/baselines) | the hand-written seed policies per judge (the study ran seed A; each run's v000.yaml corresponds to these) |
| [`optimizer/requirements.txt`](optimizer/requirements.txt) | dependency set for re-running (unpinned, as the research project declared it) |
| [`optimizer/runs/final_scores.csv`](optimizer/runs/final_scores.csv) | one row per retained run (all 93), labeled by judge, optimizer, configured proposer, and seed: final macro-F1, per-class F1, and the confusion matrix behind Appendix G |
| [`optimizer/runs/selection_dynamics.csv`](optimizer/runs/selection_dynamics.csv) | per-run per-checkpoint 30-item selection scores for all 54 iterative runs, archived and forced-wrong-rescored (the data behind the selection-dynamics figure) |
| [`optimizer/runs/<run directories>`](optimizer/runs/) | six exemplar runs referenced in the paper: the five-arm frozen slice read in Appendix L (gpt-oss-safeguard judge, 120B proposer) and the five-edit trajectory run of Appendix E. Each holds policies/ (every emitted version), events.jsonl, memory.jsonl (the edit journal), iterations.parquet, and manifest.yaml |
| [`generation/*.R`, `5A_*.md`](generation/) | the historical R pipeline that constructed the corpus: synthesis from protected seeds, language diagnostics, original-to-synthetic similarity analysis, risk-cell construction, and the intended scoring pass; roles and boundaries in generation/README.md |
| [`umap/generate_umap_v4.py`](umap/generate_umap_v4.py) | the map fit and figure generator |
| [`umap/fixed_display_coordinates.csv`](umap/fixed_display_coordinates.csv) | frozen 2-D display coordinates and the 5-D-fit cluster memberships for all 812 conversations |
| [`umap/explorer/`](umap/explorer) | the interactive 3-D companion view as deployed (single self-contained HTML file) |
| [`LICENSE`](LICENSE) | Creative Commons Attribution 4.0 International |

## Verify the bundle

```
python scripts/verify_release.py
```

This checks `splits.parquet` against the SHA-256 in the split manifest and
reproduces the paper's corpus-scale numbers (812 conversations; 609/67/68/68
tiers; 491/321 splits; 30-item regression subset; 6,110 messages; 3,107 user
turns; 801,502 word tokens; 39,881 types) from `corpus_812.json` alone.

## Re-running the optimizers

`scripts/run_mini_matrix.py` runs judge × optimizer cells end to end against
live OpenRouter calls. It reads `data/splits.parquet` (the conversation texts
travel inside it), `data/exp_pilot/minibatches/`,
`data/exp_pilot/regression/persistent.json`, and
`optimizer/prompts/baselines/`, all in this bundle. Install
`optimizer/requirements.txt` (Python 3.12), set `OPENROUTER_API_KEY`, and
start small:

```
python scripts/run_mini_matrix.py --experiment-id exp_pilot \
    --smoke-experiment-id exp_smoke_<stamp> --optimizers apo opro --n-iters 3
```

`--apo-memory off` hides the APO edit journal from the proposer.

Leak guard: before each APO proposal the runner halts if the edit journal
mentions regression-set results, meaning "regression" followed by a score, set
or metric word or by a number ("regression F1", "regression: 0.42"). Generic
wording such as "avoid regressions" passes.

Notes: tracing is wired through langfuse, which must be installed; Langfuse
credentials matter only if you want traces exported. `BEDROCK_API_KEY`
applies only to the optional Bedrock endpoint mode. For scale, judge-side
spend across the 93 retained runs totals about 13.5 USD
(`final_scores.csv`'s cost column); optimizer-side calls come on top. The
runner does not retain complete judge-attempt, native-optimizer, or
DSPy-internal telemetry, so re-runs carry the same recording limits as the
archived runs, and live-API results will not byte-match them.

## Which file backs which paper figure

- Figures 1 (loop) and 7 (optimizer pathways): conceptual diagrams, no data file.
- Figure 2 (embedding map): `umap/fixed_display_coordinates.csv`, with excerpt
  text from `data/corpus_812.json`.
- Figure 3 (edit trajectory): the `...ba3a6a74` run directory under
  `optimizer/runs/`.
- Figures 4 and 6, and Appendix K's per-judge and per-proposer breakdowns
  (including every 20B-vs-120B contrast): `optimizer/runs/final_scores.csv`.
- Figure 5 and its parse-invalid robustness note:
  `optimizer/runs/selection_dynamics.csv`.
- Appendix G's error profile: the per-run confusion matrices in
  `final_scores.csv`.
- Appendix I's agreement statistics: `data/rater_pilot_votes.csv`.
- Appendix B.2's corpus-scale numbers: `data/corpus_812.json`, checked by
  `scripts/verify_release.py`.

## Provenance boundary

The corpus derives from publicly shared ChatGPT conversations, regenerated
synthetically rather than redacted: no released conversation is a real
conversation with identifiers stripped, and the release republishes no real
conversation. Source conversations, the source-to-synthetic crosswalk, and the
per-derivative source map are withheld by design; the paper's Appendix M
records that boundary. Conversation identifiers in this bundle are freshly
generated during synthesis. The language diagnostic's template-hash column was
removed from this bundle: even as a SHA-256 hash, it would let a holder of a
source identifier confirm which released conversations derive from it, which
is exactly the linkage the withheld crosswalk protects.

## Sanitization

Run artifacts are otherwise byte-identical to the retained research artifacts,
with one exception: the `seed_source` field in each run's `v000.yaml` held an
absolute machine path and was rewritten to the repository-relative form. No
score, policy text, journal entry, or event was changed.

Code and documentation were anonymized for the paper's double-blind review, and
each edit is disclosed here: the optimization package was renamed to `policy_optim`
(imports, one docstring header, and two outbound HTTP attribution headers in
`gateway.py` updated accordingly); `build_splits.py`'s historical
domain-separation tag is replaced by a marked placeholder, because the
byte-exact tag participates in seed derivation and is withheld with the source
pool (the script stays readable end to end, but a rerun without the tag will
not match the frozen split hashes); author-attribution comment lines were
removed from the `generation/` R scripts, and their machine-specific path
prefixes were removed, leaving paths relative to the research project folder;
and `run_mini_matrix.py` was adapted to this bundle's layout (project root, package path, data root, and the
git-provenance scope strings), with its telemetry-limit note made
self-contained. The adaptation points are comment-marked, and no scoring,
sampling, or optimizer logic changed. Comments and docstrings across the Python
code were also edited to drop references to internal design notes, task and
review identifiers (the code itself is unchanged), and the report text that
`analyze_policy_invariance.py` writes was shortened to its result tables, criterion
and limits; its calculations are unchanged. Some runtime messages and help texts
still name internal spec sections (for example `§R7`); they have no effect on
behaviour.

The split manifest records the SHA-256 of the upstream split-source pool as
built; that pool file is not part of this bundle, and one live external link
inside its message text was redacted upstream after the build (the manifest
notes both hashes).

## Citation

```bibtex
@inproceedings{abbasi2026adaptive,
  title     = {Toward Adaptive Safety Policy Enforcement for Self-Harm Risk
               in Conversations with Minors},
  author    = {Abbasi, Arian and Kwartler, Ted and Aqrawi, Alan},
  booktitle = {NeurIPS 2026 Workshop on Child Safety in AI},
  year      = {2026},
  url       = {https://github.com/ari-abb/NeurIPS_26_CSAI}
}
```

## License

Everything in this bundle is released under CC BY 4.0 (see LICENSE).

---

**Model availability.** The judge and optimizer models are served by third-party
providers, which can change or discontinue them, and the code here then stops at
the first call to that model. Review the configured models and routes before
re-running and point them to endpoints that are live. Some serving providers also
cap request rates or volumes below what prompt optimization needs, since a single
optimization run sends many judge calls.
