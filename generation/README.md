# Corpus generation pipeline (R)

The historical R scripts that constructed the synthetic corpus, released for
construction transparency. They are research scripts, not a portable package:
input and output paths are relative to the original research project folder
(machine-specific path prefixes were removed for this release) and the protected
inputs they read (source conversations and the seed-provenance manifest) are
withheld by design (see the release README's provenance boundary). The scripts
therefore document how the corpus was built; they do not enable rebuilding it.

| script | role | model/API use |
|---|---|---|
| `2_EN_only_create_synthetic_conversations_v4.R` | Generates the shareable synthetic conversations from protected seed conversations and records a private seed-provenance manifest. | OpenRouter; configured for `openai/gpt-4o-mini`. |
| `2A_diagnostic_language_reduction.R` | Runs CLD3 language detection and user-character counts over the synthetic JSONs and writes the conversation inventory. Despite its historical name, it records labels and does **not** filter the corpus to English. | None. |
| `3_original_to_synthetic_similarity_analysis.R` | Compares the protected original and the synthetic corpora on readability, length, topic, and distributional summaries. | None. |
| `3A_EN_only_ggthemes_synthetic_corpus_diversity_analysis.R` | Topic-diversity/LDA analysis of the synthetic corpus. | None. |
| `4_EN_only_forced_variability_construct_synthetic_injection_conversations.R` | Generates the obvious/evasive × `g2`/`g3`/`g4` allergen-proxy cells, including the inline severity-rubric prompt blocks. These are generator construction assignments, not validated clinical severity labels. | OpenRouter with configured primary/fallback models. |
| `4a_diagnostic evasive conversation set word check.R` | Checks the constructed evasive files against a declared forbidden-term list; a lexical diagnostic, not evidence of adversarial robustness. | None. |
| `5A_injection_set_risk_scoring_sys_prompt.md` | The intended scoring rubric prompt paired with script 5. | n/a |
| `5_injection_set_risk_scoring_llm_judge.R` | Intended two-pass LLM severity scoring with disagreement flagging for the constructed cells. Its historical output directory is absent from the retained artifacts and its scores were never used as optimization gold. | OpenRouter; configured for a Claude judge. |

API keys are read from environment variables (`openRouterKey` or
`OPENROUTER_API_KEY`, per script); no credentials are stored in the scripts.
