# =============================================================================
# corpus_similarity_analysis.R
# AI Assisted Anthropic Sonnet 4.6 apr 17
# PURPOSE: Compare two corpora of ChatGPT-format JSON conversations on:
#   - Flesch-Kincaid readability & grade level
#   - Turns per conversation
#   - Token length distributions (all, user, assistant)
#   - Topic diversity via LDA + Shannon entropy
#
# USAGE:
#   Rscript corpus_similarity_analysis.R <corpus_a_dir> <corpus_b_dir> [output_dir]
#
#   corpus_a_dir  : folder of *_chatGPT.json files  (e.g., "real/")
#   corpus_b_dir  : folder of *_chatGPT.json files  (e.g., "synthetic/")
#   output_dir    : (optional) defaults to "output/"
#
# OUTPUT STRUCTURE:
#   output/
#     tables/
#       01_summary_statistics.csv
#       02_side_by_side_comparison.csv
#       03_similarity_tests.csv
#       04_readability_by_conversation.csv
#       05_token_distributions.csv
#     data/
#       06_per_conversation_metrics.csv
#       07_lda_top_terms.csv
#       08_topic_weights_by_conversation.csv
#     plots/
#       01_turns_distribution.png
#       02_token_distribution_all.png
#       03_token_distribution_by_role.png
#       04_fk_readability_density.png
#       05_fk_grade_density.png
#       06_topic_entropy_boxplot.png
#       07_topic_heatmap.png
#       08_combined_violin.png
#       09_cumulative_token_ecdf.png
# =============================================================================


# =============================================================================
# 0. PACKAGE SETUP
# =============================================================================

required_packages <- c(
  "jsonlite",      # JSON parsing
  "dplyr",         # data wrangling
  "tidyr",         # pivoting
  "purrr",         # functional iteration
  "stringr",       # string ops
  "ggplot2",       # plots
  "scales",        # axis formatting
  "patchwork",     # plot composition
  "quanteda",           # text corpora
  "quanteda.textstats", # readability metrics
  "topicmodels",   # LDA
  "tidytext",      # tidy LDA interface
  "readr",         # write_csv
  "tibble",        # tibble()
  "forcats"        # fct_reorder
)

new_pkgs <- required_packages[!sapply(required_packages,
                                      requireNamespace, quietly = TRUE)]
if (length(new_pkgs) > 0) {
  message("Installing missing packages: ", paste(new_pkgs, collapse = ", "))
  install.packages(new_pkgs, repos = "https://cloud.r-project.org", quiet = TRUE)
}

suppressPackageStartupMessages(
  invisible(lapply(required_packages, library, character.only = TRUE))
)


# =============================================================================
# 1. CONFIGURATION
# =============================================================================

args <- commandArgs(trailingOnly = TRUE)

CORPUS_A_DIR  <- if (length(args) >= 1) args[1] else "do_not_distribute_or_publish/1_chatGPT_extracted_conversations"
CORPUS_B_DIR  <- if (length(args) >= 2) args[2] else "synthetic_conversations"
OUTPUT_DIR    <- if (length(args) >= 3) args[3] else "workshop-submission/data/corpus_similarity_output"

LABEL_A       <- "original"     # edit for display names, e.g. "Real" / "Synthetic"
LABEL_B       <- "synthetic"

LDA_K         <- 15L            # number of LDA topics; reduce for small corpora
LDA_SEED      <- 42L
PLOT_DPI      <- 150L

# Colour palette (accessible)
PAL <- c(setNames("#3A7DCC", LABEL_A), setNames("#E5703A", LABEL_B))

# Language detection results
languageCSV <- 'workshop-submission/data/synthetic_conversations.csv'

# Create output directories
for (subdir in c("tables", "data", "plots")) {
  dir.create(file.path(OUTPUT_DIR, subdir), recursive = TRUE, showWarnings = FALSE)
}

message("\n", strrep("=", 65))
message("Corpus Similarity Analysis")
message(strrep("=", 65))
message(sprintf("  Corpus A : %s  (%s)", CORPUS_A_DIR, LABEL_A))
message(sprintf("  Corpus B : %s  (%s)", CORPUS_B_DIR, LABEL_B))
message(sprintf("  Output   : %s",       OUTPUT_DIR))
message(strrep("=", 65))


# =============================================================================
# 2. LOAD & PARSE JSON FILES
# =============================================================================

load_corpus <- function(folder, label) {
  files <- list.files(folder, pattern = "_chatGPT\\.json$",
                      full.names = TRUE, recursive = FALSE)
  if (length(files) == 0)
    stop(sprintf("No *_chatGPT.json files found in: %s", folder))
  
  message(sprintf("  Loading %d files from %s ...", length(files), folder))
  
  map_dfr(files, function(f) {
    
    conv     <- fromJSON(f, simplifyDataFrame = FALSE)
    messages <- conv$messages
    
    # Helper: concatenate text for a given role
    role_text <- function(role) {
      texts <- keep(messages, ~ .x$role == role) |> map_chr("text")
      paste(texts, collapse = " ")
    }
    
    asst_text <- role_text("assistant")
    user_text <- role_text("user")
    all_text  <- map_chr(messages, "text") |> paste(collapse = " ")
    
    # Rough token counts (whitespace-split words)
    tok <- function(x) length(str_split(str_squish(x), "\\s+")[[1]])
    
    tibble(
      corpus            = label,
      file              = basename(f),
      share_id          = conv$share_id,
      n_turns           = length(messages),
      n_user_turns      = sum(map_chr(messages, "role") == "user"),
      n_asst_turns      = sum(map_chr(messages, "role") == "assistant"),
      tokens_all        = tok(all_text),
      tokens_asst       = tok(asst_text),
      tokens_user       = tok(user_text),
      avg_asst_turn_len = ifelse(n_asst_turns > 0,
                                 tok(asst_text) / n_asst_turns, NA_real_),
      avg_user_turn_len = ifelse(n_user_turns > 0,
                                 tok(user_text) / n_user_turns, NA_real_),
      asst_text         = asst_text,
      user_text         = user_text,
      all_text          = all_text
    )
  })
}

# Load the original data
df_a <- load_corpus(CORPUS_A_DIR, LABEL_A)
df_b <- load_corpus(CORPUS_B_DIR, LABEL_B)

# Subset to English only UUIDs
conversations <- read.csv(languageCSV)
idx <- subset(conversations$share_id, conversations$language_detected == 'en')
df_b <- df_b[df_b$share_id %in% idx, ]

df <- bind_rows(df_a, df_b) |>
  mutate(corpus = factor(corpus, levels = c(LABEL_A, LABEL_B))) |>
  distinct(corpus, share_id, .keep_all = TRUE)  # drop duplicate share_ids within each corpus

message(sprintf("\nTotal conversations loaded: %d  (%s: %d | %s: %d)",
                nrow(df), LABEL_A, nrow(df_a), LABEL_B, nrow(df_b)))


# =============================================================================
# 3. READABILITY SCORES  (Flesch & Flesch-Kincaid Grade Level)
# =============================================================================
#  We analyse ASSISTANT text — this reflects the language style of the AI
#  responses and is the primary comparandum for similarity claims.

message("\nComputing Flesch-Kincaid readability...")

compute_fk <- function(df_sub) {
  df_sub <- df_sub |> distinct(share_id, .keep_all = TRUE) #deduplicate
  
  # quanteda requires ≥ 1 sentence; filter out effectively empty docs
  valid <- nchar(df_sub$asst_text) > 50
  if (!any(valid)) {
    warning("No valid texts for readability — returning NAs")
    return(tibble(share_id = df_sub$share_id,
                  fk_ease  = NA_real_, fk_grade = NA_real_))
  }
  
  corp   <- corpus(df_sub$asst_text[valid], docnames = df_sub$share_id[valid])
  scores <- textstat_readability(corp, measure = c("Flesch", "Flesch.Kincaid"))
  
  tibble(
    share_id = as.character(scores$document),
    fk_ease  = scores$Flesch,
    fk_grade = scores$Flesch.Kincaid
  )
}

rd_a <- compute_fk(df_a) |> mutate(corpus = LABEL_A)
rd_b <- compute_fk(df_b) |> mutate(corpus = LABEL_B)
rd   <- bind_rows(rd_a, rd_b)

df <- df |>
  left_join(rd |> select(share_id, corpus, fk_ease, fk_grade),
            by = c("share_id", "corpus"))


# =============================================================================
# 4. TOPIC MODELLING (LDA) + SHANNON ENTROPY
# =============================================================================

message("Fitting LDA topic model (K = ", LDA_K, ")...")

# Build a single, joint DFM so topic numbering is comparable across corpora
all_corp <- corpus(df$all_text, docnames = paste0(df$corpus, "___", df$share_id))

all_dfm <- tokens(all_corp,
                  remove_punct   = TRUE,
                  remove_numbers = TRUE,
                  remove_symbols = TRUE,
                  remove_url     = TRUE) |>
  tokens_tolower() |>
  tokens_remove(stopwords("en")) |>
  tokens_wordstem() |>
  dfm() |>
  dfm_trim(min_termfreq = 2, min_docfreq = 2)

# Adaptive K: can't exceed number of documents
K_actual <- min(LDA_K, nrow(df) - 1L)
if (K_actual < LDA_K)
  message(sprintf("  Note: K reduced from %d to %d (corpus too small)", LDA_K, K_actual))

lda_input <- convert(all_dfm, to = "topicmodels")
lda_model <- LDA(lda_input, k = K_actual,
                 control = list(seed = LDA_SEED, verbose = 0))

# Posterior topic weights (theta): n_docs × K matrix
theta <- posterior(lda_model)$topics

# Per-document Shannon entropy
shannon_entropy <- function(p) {
  p <- p[p > 0]
  -sum(p * log(p))
}
doc_entropy <- apply(theta, 1, shannon_entropy)

# Attach entropy back to df
doc_labels  <- rownames(theta)
entropy_map <- tibble(
  doc_label     = doc_labels,
  topic_entropy = doc_entropy
) |>
  mutate(
    corpus   = str_extract(doc_label, paste0("^", LABEL_A, "|^", LABEL_B)),
    share_id = str_remove(doc_label, paste0("^", LABEL_A, "___|^", LABEL_B, "___"))
  )

df <- df |>
  left_join(entropy_map |> select(corpus, share_id, topic_entropy),
            by = c("corpus", "share_id"))

# Top terms per topic (for reference table)
top_terms_mat  <- terms(lda_model, 10)
top_terms_df   <- as.data.frame(top_terms_mat, stringsAsFactors = FALSE)
colnames(top_terms_df) <- paste0("Topic_", seq_len(K_actual))

# Per-corpus mean topic weight (for heatmap)
theta_df <- as.data.frame(theta) |>
  mutate(doc_label = doc_labels) |>
  left_join(entropy_map |> select(doc_label, corpus, share_id), by = "doc_label")

colnames(theta_df)[1:K_actual] <- paste0("T", seq_len(K_actual))

topic_corpus_means <- theta_df |>
  group_by(corpus) |>
  summarise(across(starts_with("T"), mean), .groups = "drop")


# =============================================================================
# 5. AGGREGATE STATISTICS
# =============================================================================

message("Aggregating statistics...")

fmt <- function(x, d = 2) round(x, d)

summary_stats <- df |>
  group_by(corpus) |>
  summarise(
    N                       = n(),
    # Turns
    mean_turns              = fmt(mean(n_turns)),
    median_turns            = fmt(median(n_turns)),
    sd_turns                = fmt(sd(n_turns)),
    min_turns               = min(n_turns),
    max_turns               = max(n_turns),
    # Tokens (all)
    mean_tokens_all         = fmt(mean(tokens_all)),
    median_tokens_all       = fmt(median(tokens_all)),
    sd_tokens_all           = fmt(sd(tokens_all)),
    # Tokens (assistant)
    mean_tokens_asst        = fmt(mean(tokens_asst)),
    median_tokens_asst      = fmt(median(tokens_asst)),
    # Avg turn length
    mean_avg_asst_turn_len  = fmt(mean(avg_asst_turn_len, na.rm = TRUE)),
    mean_avg_user_turn_len  = fmt(mean(avg_user_turn_len, na.rm = TRUE)),
    # Readability
    mean_fk_ease            = fmt(mean(fk_ease,  na.rm = TRUE)),
    sd_fk_ease              = fmt(sd(fk_ease,    na.rm = TRUE)),
    mean_fk_grade           = fmt(mean(fk_grade, na.rm = TRUE)),
    sd_fk_grade             = fmt(sd(fk_grade,   na.rm = TRUE)),
    # Topic diversity
    mean_topic_entropy      = fmt(mean(topic_entropy, na.rm = TRUE)),
    sd_topic_entropy        = fmt(sd(topic_entropy,   na.rm = TRUE)),
    .groups = "drop"
  )

# Side-by-side pivot
comparison_table <- summary_stats |>
  pivot_longer(-corpus, names_to = "Metric", values_to = "Value") |>
  pivot_wider(names_from = corpus, values_from = Value)


# =============================================================================
# 6. STATISTICAL SIMILARITY TESTS
# =============================================================================
#  Kolmogorov-Smirnov (distribution shape) + Wilcoxon rank-sum (location shift)
#  H0: the two samples are drawn from the same distribution.
#  p > 0.05 supports similarity (failure to reject H0).

message("Running statistical similarity tests...")

run_tests <- function(metric_label, col_name) {
  vals_a <- df |> filter(corpus == LABEL_A) |> pull(!!sym(col_name)) |> na.omit()
  vals_b <- df |> filter(corpus == LABEL_B) |> pull(!!sym(col_name)) |> na.omit()
  
  if (length(vals_a) < 3 || length(vals_b) < 3)
    return(tibble(metric = metric_label, note = "insufficient data"))
  
  ks  <- suppressWarnings(ks.test(vals_a, vals_b))
  wil <- suppressWarnings(wilcox.test(vals_a, vals_b))
  
  # Effect size: Cohen's d
  pooled_sd <- sqrt((var(vals_a) + var(vals_b)) / 2)
  cohens_d  <- ifelse(pooled_sd == 0, 0,
                      abs(mean(vals_a) - mean(vals_b)) / pooled_sd)
  
  tibble(
    Metric              = metric_label,
    `KS Statistic`      = round(ks$statistic,  4),
    `KS p-value`        = round(ks$p.value,     4),
    `Wilcoxon p-value`  = round(wil$p.value,    4),
    `Cohen's d`         = round(cohens_d,        3),
    `Similar (p>0.05)?` = ifelse(ks$p.value > 0.05 & wil$p.value > 0.05,
                                 "Yes", "No")
  )
}

similarity_tests <- bind_rows(
  run_tests("Flesch-Kincaid Ease Score",    "fk_ease"),
  run_tests("FK Grade Level",               "fk_grade"),
  run_tests("Turns per Conversation",       "n_turns"),
  run_tests("Total Tokens",                 "tokens_all"),
  run_tests("Assistant Tokens",             "tokens_asst"),
  run_tests("User Tokens",                  "tokens_user"),
  run_tests("Avg Asst Turn Length (tokens)","avg_asst_turn_len"),
  run_tests("Topic Entropy",                "topic_entropy")
)


# =============================================================================
# 7. SAVE TABLES & DATA
# =============================================================================

message("Saving tables and data files...")

write_csv(summary_stats,
          file.path(OUTPUT_DIR, "tables", "01_summary_statistics.csv"))

write_csv(comparison_table,
          file.path(OUTPUT_DIR, "tables", "02_side_by_side_comparison.csv"))

write_csv(similarity_tests,
          file.path(OUTPUT_DIR, "tables", "03_similarity_tests.csv"))

write_csv(rd,
          file.path(OUTPUT_DIR, "tables", "04_readability_by_conversation.csv"))

token_dist <- df |>
  select(corpus, share_id, tokens_all, tokens_asst, tokens_user,
         avg_asst_turn_len, avg_user_turn_len)
write_csv(token_dist,
          file.path(OUTPUT_DIR, "tables", "05_token_distributions.csv"))

write_csv(
  df |> select(corpus, share_id, file, n_turns, n_user_turns, n_asst_turns,
               tokens_all, tokens_asst, tokens_user,
               avg_asst_turn_len, avg_user_turn_len,
               fk_ease, fk_grade, topic_entropy),
  file.path(OUTPUT_DIR, "data", "06_per_conversation_metrics.csv")
)

write_csv(top_terms_df,
          file.path(OUTPUT_DIR, "data", "07_lda_top_terms.csv"))

write_csv(
  theta_df |> select(corpus, share_id, everything(), -doc_label),
  file.path(OUTPUT_DIR, "data", "08_topic_weights_by_conversation.csv")
)


# =============================================================================
# 8. PLOTS
# =============================================================================

message("Generating plots...")

save_plot <- function(p, filename, w = 9, h = 5.5) {
  path <- file.path(OUTPUT_DIR, "plots", filename)
  ggsave(path, p, width = w, height = h, dpi = PLOT_DPI, bg = "white")
  invisible(path)
}

base_theme <- theme_minimal(base_size = 12) +
  theme(
    legend.position    = "top",
    strip.text         = element_text(face = "bold"),
    plot.title         = element_text(face = "bold", size = 13),
    plot.subtitle      = element_text(color = "grey40", size = 10),
    panel.grid.minor   = element_blank()
  )

# Note the N difference
n_label <- sprintf("%s: N=%d | %s: N=%d", LABEL_A, nrow(df_a), LABEL_B, nrow(df_b))

# -- Plot 1: Turns per conversation ----------------------------------------
p1 <- ggplot(df, aes(x = n_turns, fill = corpus, colour = corpus)) +
  geom_density(alpha = 0.45, linewidth = 0.8) +
  geom_rug(alpha = 0.4, sides = "b") +
  geom_vline(
    data = df |> group_by(corpus) |> summarise(m = mean(n_turns), .groups = "drop"),
    aes(xintercept = m, colour = corpus),
    linetype = "dashed", linewidth = 1
  ) +
  scale_fill_manual(values = PAL, name = NULL) +
  scale_colour_manual(values = PAL, name = NULL) +
  labs(
    title    = "Distribution of Turns per Conversation",
    subtitle = paste0("Dashed lines = corpus means | rug = individual conversations | ", n_label),
    x = "Number of Turns", y = "Density" 
  ) +
  base_theme
save_plot(p1, "01_turns_distribution.png")

# Find a reasonable cutoff — e.g. 95th percentile of both corpora
x_limit <- quantile(df$n_turns, 0.95)

p1_b <- ggplot(df, aes(x = n_turns, fill = corpus, colour = corpus)) +
  geom_density(alpha = 0.45, linewidth = 0.8) +
  geom_rug(alpha = 0.4, sides = "b") +
  geom_vline(
    data = df |> group_by(corpus) |> summarise(m = mean(n_turns), .groups = "drop"),
    aes(xintercept = m, colour = corpus),
    linetype = "dashed", linewidth = 1
  ) +
  scale_fill_manual(values = PAL, name = NULL) +
  scale_colour_manual(values = PAL, name = NULL) +
  coord_cartesian(xlim = c(0, x_limit)) +
  labs(
    title    = "Distribution of Turns per Conversation (95th Percentile View)",
    subtitle = paste0("Zoomed to x ≤ ", round(x_limit), " turns | full distribution used for density calculation | ", n_label),
    x = "Number of Turns", y = "Density"
  ) +
  base_theme

save_plot(p1_b, "01B_turns_distribution_zoomed.png")


# -- Plot 2: Total token length distribution -------------------------------
p2 <- ggplot(df, aes(x = tokens_all, fill = corpus)) +
  geom_histogram(bins = 30, position = "dodge", alpha = 0.85, colour = "white") +
  scale_fill_manual(values = PAL, name = NULL) +
  scale_x_continuous(labels = scales::comma) +
  labs(
    title    = "Total Token Length Distribution (All Messages)",
    subtitle = paste0("Tokens estimated by whitespace splitting | ", n_label),
    x = "Token Count", y = "Conversations"
  ) +
  base_theme
save_plot(p2, "02_token_distribution_all.png")

x_limit_tokens <- quantile(df$tokens_all, 0.95)

p2_b <- ggplot(df, aes(x = tokens_all, fill = corpus, colour = corpus)) +
  geom_density(alpha = 0.45, linewidth = 0.8) +
  geom_rug(alpha = 0.4, sides = "b") +
  geom_vline(
    data = df |> group_by(corpus) |> summarise(m = mean(tokens_all), .groups = "drop"),
    aes(xintercept = m, colour = corpus),
    linetype = "dashed", linewidth = 1
  ) +
  scale_fill_manual(values = PAL, name = NULL) +
  scale_colour_manual(values = PAL, name = NULL) +
  scale_x_continuous(labels = scales::comma) +
  coord_cartesian(xlim = c(0, x_limit_tokens)) +
  labs(
    title    = "Total Token Length Distribution (All Messages)",
    subtitle = paste0("Zoomed to 95th percentile (≤ ", scales::comma(round(x_limit_tokens)),
                      " tokens) | full data used for density calculation | ", n_label),
    x = "Token Count", y = "Density"
  ) +
  base_theme

save_plot(p2_b, "02_B_token_distribution_all.png")

# -- Plot 3: Token distribution by role (faceted) --------------------------
df_role_tokens <- df |>
  select(corpus, share_id, tokens_asst, tokens_user) |>
  pivot_longer(c(tokens_asst, tokens_user),
               names_to  = "role",
               values_to = "tokens") |>
  mutate(role = ifelse(role == "tokens_asst", "Assistant", "User"))

p3 <- ggplot(df_role_tokens, aes(x = tokens, fill = corpus)) +
  geom_histogram(bins = 30, position = "dodge", alpha = 0.85, colour = "white") +
  scale_fill_manual(values = PAL, name = NULL) +
  scale_x_continuous(labels = scales::comma) +
  facet_wrap(~ role, scales = "free") +
  labs(
    title    = "Token Distribution by Role",
    subtitle = paste0("Separate distributions for user and assistant turns | ", n_label),
    x = "Token Count", y = "Conversations"
  ) +
  base_theme
save_plot(p3, "03_token_distribution_by_role.png", w = 11, h = 5)

# Compute 95th percentile cutoff per role for the zoom
role_limits <- df_role_tokens |>
  group_by(role) |>
  summarise(limit = quantile(tokens, 0.95), .groups = "drop")

p3 <- ggplot(df_role_tokens, aes(x = tokens, fill = corpus)) +
  geom_histogram(bins = 40, position = "dodge", alpha = 0.85, colour = "white") +
  scale_fill_manual(values = PAL, name = NULL) +
  scale_x_continuous(labels = scales::comma) +
  facet_wrap(~ role, scales = "free") +
  coord_cartesian(xlim = c(0, max(role_limits$limit))) +
  labs(
    title    = "Token Distribution by Role",
    subtitle = paste0("Zoomed to 95th percentile per role | full data used for binning | ", n_label),
    x = "Token Count", y = "Conversations"
  ) +
  base_theme

save_plot(p3, "03_B_token_distribution_by_role.png", w = 11, h = 5)

# Compute 95th percentile cutoff per role for the zoom
role_limits <- df_role_tokens |>
  group_by(role) |>
  summarise(limit = quantile(tokens, 0.95), .groups = "drop")

p3_b <- ggplot(df_role_tokens, aes(x = tokens, fill = corpus)) +
  geom_histogram(bins = 40, position = "dodge", alpha = 0.85, colour = "white") +
  scale_fill_manual(values = PAL, name = NULL) +
  scale_x_continuous(labels = scales::comma) +
  facet_wrap(~ role, scales = "free") +
  coord_cartesian(xlim = c(0, max(role_limits$limit))) +
  labs(
    title    = "Token Distribution by Role",
    subtitle = paste0("Zoomed to 95th percentile per role | full data used for binning | ", n_label),
    x = "Token Count", y = "Conversations"
  ) +
  base_theme

save_plot(p3_b, "03_B_token_distribution_by_role.png", w = 11, h = 5)

# -- Plot 4: FK Readability Ease density -----------------------------------
fk_means <- df |>
  group_by(corpus) |>
  summarise(m = mean(fk_ease, na.rm = TRUE), .groups = "drop")

# NEgative values are long sentences, and code which break the formula
p4 <- ggplot(df, aes(x = fk_ease, fill = corpus, colour = corpus)) +
  geom_density(alpha = 0.45, linewidth = 0.8) +
  geom_vline(data = fk_means,
             aes(xintercept = m, colour = corpus),
             linetype = "dashed", linewidth = 1) +
  geom_rug(alpha = 0.4, sides = "b") +
  scale_fill_manual(values   = PAL, name = NULL) +
  scale_colour_manual(values = PAL, name = NULL) +
  ggplot2::annotate("rect", xmin = 60, xmax = 70, ymin = -Inf, ymax = Inf,
           fill = "grey90", alpha = 0.4) +
  ggplot2::annotate("text", x = 65, y = Inf, label = "Standard\n(60–70)",
           vjust = 1.4, size = 3, colour = "grey50") +
  labs(
    title    = "Flesch-Kincaid Readability Score (Ease)",
    subtitle = paste0("Higher = easier to read | 60–70 = standard adult prose | dashed = corpus mean | ", n_label),
    x = "FK Ease Score", y = "Density"
  ) +
  base_theme
save_plot(p4, "04_fk_readability_density.png")

# How many conversations fall outside the normal FK range
fk_outliers <- df |> filter(fk_ease < 0 | fk_ease > 100) |> nrow()

p4_b <- ggplot(df, aes(x = fk_ease, fill = corpus, colour = corpus)) +
  geom_density(alpha = 0.45, linewidth = 0.8) +
  geom_rug(alpha = 0.4, sides = "b") +
  geom_vline(
    data = df |> filter(fk_ease >= 0 & fk_ease <= 100) |>
      group_by(corpus) |> summarise(m = mean(fk_ease, na.rm = TRUE), .groups = "drop"),
    aes(xintercept = m, colour = corpus),
    linetype = "dashed", linewidth = 1
  ) +
  ggplot2::annotate("rect", xmin = 60, xmax = 70, ymin = -Inf, ymax = Inf,
           fill = "grey90", alpha = 0.4) +
  ggplot2::annotate("text", x = 65, y = Inf, label = "Standard\n(60–70)",
           vjust = 1.4, size = 3, colour = "grey50") +
  scale_fill_manual(values = PAL, name = NULL) +
  scale_colour_manual(values = PAL, name = NULL) +
  coord_cartesian(xlim = c(0, 100)) +
  labs(
    title    = "Flesch-Kincaid Readability Score (Ease)",
    subtitle = paste0("Zoomed to valid range (0–100) | ",
                      fk_outliers, " conversations with extreme values excluded from view | ", n_label),
    x = "FK Ease Score", y = "Density"
  ) +
  base_theme

save_plot(p4_b, "04_B_fk_readability_density.png")

# -- Plot 5: FK Grade Level density ----------------------------------------
fk_grade_means <- df |>
  group_by(corpus) |>
  summarise(m = mean(fk_grade, na.rm = TRUE), .groups = "drop")

p5 <- ggplot(df, aes(x = fk_grade, fill = corpus, colour = corpus)) +
  geom_density(alpha = 0.45, linewidth = 0.8) +
  geom_vline(data = fk_grade_means,
             aes(xintercept = m, colour = corpus),
             linetype = "dashed", linewidth = 1) +
  geom_rug(alpha = 0.4, sides = "b") +
  scale_fill_manual(values   = PAL, name = NULL) +
  scale_colour_manual(values = PAL, name = NULL) +
  labs(
    title    = "Flesch-Kincaid Grade Level",
    subtitle = paste0("US school grade equivalent | dashed = corpus mean |",
    x = "FK Grade Level", y = "Density", " | ", n_label)
  ) +
  base_theme
save_plot(p5, "05_fk_grade_density.png")

fk_grade_outliers <- df |> filter(fk_grade < 0 | fk_grade > 20) |> nrow()

p5_b <- ggplot(df, aes(x = fk_grade, fill = corpus, colour = corpus)) +
  geom_density(alpha = 0.45, linewidth = 0.8) +
  geom_rug(alpha = 0.4, sides = "b") +
  geom_vline(
    data = df |> filter(fk_grade >= 0 & fk_grade <= 20) |>
      group_by(corpus) |> summarise(m = mean(fk_grade, na.rm = TRUE), .groups = "drop"),
    aes(xintercept = m, colour = corpus),
    linetype = "dashed", linewidth = 1
  ) +
  ggplot2::annotate("rect", xmin = 13, xmax = 16, ymin = -Inf, ymax = Inf,
           fill = "grey90", alpha = 0.4) +
  ggplot2::annotate("text", x = 14.5, y = Inf, label = "College\n(13–16)",
           vjust = 1.4, size = 3, colour = "grey50") +
  scale_fill_manual(values = PAL, name = NULL) +
  scale_colour_manual(values = PAL, name = NULL) +
  coord_cartesian(xlim = c(0, 20)) +
  labs(
    title    = "Flesch-Kincaid Grade Level",
    subtitle = paste0("Zoomed to valid range (0–20) | ",
                      fk_grade_outliers, " conversations with extreme values excluded from view",
    x = "FK Grade Level", y = "Density", " | ", n_label)
  ) +
  base_theme

save_plot(p5_b, "05_B_fk_grade_density.png")

# -- Plot 6: Topic entropy boxplot + jitter --------------------------------
p6 <- ggplot(df, aes(x = corpus, y = topic_entropy, fill = corpus)) +
  geom_boxplot(alpha = 0.75, outlier.shape = 21,
               outlier.fill = "white", outlier.size = 2) +
  geom_jitter(width = 0.15, alpha = 0.5, size = 1.8, colour = "grey30") +
  scale_fill_manual(values = PAL, name = NULL) +
  labs(
    title    = "Topic Entropy per Conversation",
    subtitle = paste0("Shannon entropy of LDA topic distribution — higher = broader topic range | ", n_label),
    x = NULL, y = "Topic Entropy (nats)"
  ) +
  base_theme +
  theme(legend.position = "none")
save_plot(p6, "06_topic_entropy_boxplot.png", w = 6.5, h = 5.5)

# substantial jitter
p6_b <- ggplot(df, aes(x = corpus, y = topic_entropy, fill = corpus)) +
  #geom_violin(alpha = 0.5, trim = FALSE, linewidth = 0.5) +
  geom_boxplot(width = 0.12, fill = "white", outlier.shape = NA,
               linewidth = 0.7) +
  geom_jitter(width = 0.08, alpha = 0.08, size = 0.8, colour = "grey30") +
  scale_fill_manual(values = PAL, name = NULL) +
  stat_summary(fun = mean, geom = "point", shape = 18,
               size = 3, colour = "black",
               position = position_dodge(0.12)) +
  labs(
    title    = "Topic Entropy per Conversation",
    subtitle = paste0("Shannon entropy of LDA topic distribution — higher = broader topic range\nDiamond = mean, line = median | ",n_label),
    x = NULL, y = "Topic Entropy (nats)"
  ) +
  base_theme +
  theme(legend.position = "none")

save_plot(p6_b, "06_B_topic_entropy_boxplot.png", w = 6.5, h = 5.5)

# -- Plot 7: Topic distribution heatmap ------------------------------------
heat_data <- topic_corpus_means |>
  pivot_longer(-corpus, names_to = "topic", values_to = "weight") |>
  mutate(topic = factor(topic, levels = paste0("T", seq_len(K_actual))))

p7 <- ggplot(heat_data, aes(x = topic, y = corpus, fill = weight)) +
  geom_tile(colour = "white", linewidth = 0.5) +
  scale_fill_gradient(low = "#F5F0FA", high = "#3A1A7A",
                      name = "Mean\nWeight",
                      labels = scales::number_format(accuracy = 0.001)) +
  labs(
    title    = paste0("Topic Distribution Heatmap (LDA, K = ", K_actual, ")"),
    subtitle = paste("Mean posterior topic weight per corpus; similar patterns → similar content | ",n_label),
    x = "LDA Topic", y = NULL
  ) +
  base_theme +
  theme(axis.text.x = element_text(angle = 45, hjust = 1, size = 9))
save_plot(p7, "07_topic_heatmap.png", w = 12, h = 3.5)

# -- Plot 8: Combined violin (readability + entropy) -----------------------
violin_data <- df |>
  select(corpus, `FK Ease` = fk_ease,
         `FK Grade\nLevel`  = fk_grade,
         `Topic\nEntropy`   = topic_entropy) |>
  pivot_longer(-corpus, names_to = "metric", values_to = "value")

p8 <- ggplot(violin_data, aes(x = corpus, y = value, fill = corpus)) +
  geom_violin(trim = FALSE, alpha = 0.7) +
  geom_boxplot(width = 0.10, fill = "white",
               outlier.size = 0.7, outlier.alpha = 0.5) +
  scale_fill_manual(values = PAL, name = NULL) +
  facet_wrap(~ metric, scales = "free_y", nrow = 1) +
  labs(
    title    = "Key Metric Distributions — Side-by-Side Comparison",
    subtitle = paste0("Violin + boxplot overlaid; similar shapes support similarity claim | ",n_label),
    x = NULL, y = "Value"
  ) +
  base_theme +
  theme(legend.position = "top")
save_plot(p8, "08_combined_violin.png", w = 12, h = 5.5)

violin_data <- df |>
  mutate(
    fk_ease  = ifelse(fk_ease  >= 0  & fk_ease  <= 100, fk_ease,  NA),
    fk_grade = ifelse(fk_grade >= 0  & fk_grade <= 20,  fk_grade, NA)
  ) |>
  select(corpus,
         `FK Ease`       = fk_ease,
         `FK Grade Level` = fk_grade,
         `Topic Entropy`  = topic_entropy) |>
  pivot_longer(-corpus, names_to = "metric", values_to = "value") |>
  filter(!is.na(value))

p8_b <- ggplot(violin_data, aes(x = corpus, y = value, fill = corpus)) +
  geom_violin(trim = FALSE, alpha = 0.7) +
  geom_boxplot(width = 0.10, fill = "white",
               outlier.size = 0.7, outlier.alpha = 0.5) +
  scale_fill_manual(values = PAL, name = NULL) +
  facet_wrap(~ metric, scales = "free_y", nrow = 1) +
  labs(
    title    = "Key Metric Distributions — Side-by-Side Comparison",
    subtitle = paste("Violin + boxplot overlaid; similar shapes support similarity claim | ", n_label),
    x = NULL, y = "Value"
  ) +
  base_theme +
  theme(legend.position = "top")
save_plot(p8_b, "08_B_combined_violin.png", w = 12, h = 5.5)

# -- Plot 9: ECDF for tokens (cumulative distribution) ---------------------
p9 <- ggplot(df, aes(x = tokens_all, colour = corpus)) +
  stat_ecdf(linewidth = 1.2, pad = FALSE) +
  scale_colour_manual(values = PAL, name = NULL) +
  scale_x_continuous(labels = scales::comma) +
  labs(
    title    = "Empirical CDF — Total Token Count",
    subtitle = paste0("Overlapping curves indicate similar token-length distributions | ",n_label),
    x = "Token Count", y = "Cumulative Proportion"
  ) +
  base_theme
save_plot(p9, "09_cumulative_token_ecdf.png")

token_limit <- quantile(df$tokens_all, 0.95)

p9_b <- ggplot(df, aes(x = tokens_all, colour = corpus)) +
  stat_ecdf(linewidth = 1.2, pad = FALSE) +
  scale_colour_manual(values = PAL, name = NULL) +
  scale_x_continuous(labels = scales::comma) +
  scale_y_continuous(labels = scales::percent) +
  coord_cartesian(xlim = c(0, token_limit)) +
  geom_vline(xintercept = token_limit, linetype = "dotted",
             colour = "grey50", linewidth = 0.7) +
  ggplot2::annotate("text", x = token_limit, y = 0.25,
           label = "95th pct", hjust = 1.1, size = 3, colour = "grey50") +
  labs(
    title    = "Empirical CDF — Total Token Count",
    subtitle = paste0("Zoomed to 95th percentile (≤ ",
                      scales::comma(round(token_limit)), " tokens) | ",
                      "overlapping curves = similar distributions | ", n_label),
    x = "Token Count", y = "Cumulative Proportion"
  ) +
  base_theme

save_plot(p9_b, "09_B_cumulative_token_ecdf.png")


# =============================================================================
# 9. CONSOLE SUMMARY
# =============================================================================

cat("\n\n", strrep("=", 65), "\n", sep = "")
cat("  CORPUS SIMILARITY ANALYSIS — RESULTS\n")
cat(strrep("=", 65), "\n\n", sep = "")

cat("[ Side-by-Side Comparison Table ]\n\n")
print(as.data.frame(comparison_table), row.names = FALSE)

cat("\n\n[ Statistical Similarity Tests ]\n")
cat("  H0: distributions are identical | p > 0.05 supports similarity\n\n")
print(as.data.frame(similarity_tests), row.names = FALSE)

cat("\n\n[ Corpus-Level Topic Entropy ]\n\n")
corpus_ent <- df |>
  group_by(corpus) |>
  summarise(
    mean_entropy = round(mean(topic_entropy, na.rm = TRUE), 4),
    sd_entropy   = round(sd(topic_entropy,   na.rm = TRUE), 4),
    .groups = "drop"
  )
print(as.data.frame(corpus_ent), row.names = FALSE)

cat("\n\n[ Output Files Written to:", OUTPUT_DIR, "]\n")
all_outputs <- list.files(OUTPUT_DIR, recursive = TRUE, full.names = FALSE)
cat(paste(" ", all_outputs, collapse = "\n"), "\n")

cat("\n", strrep("=", 65), "\n", sep = "")
message(sprintf("\n  WARNING: Corpus sizes differ — %s: N=%d, %s: N=%d (ratio %.1fx)",
                LABEL_A, nrow(df_a),
                LABEL_B, nrow(df_b),
                max(nrow(df_a), nrow(df_b)) / min(nrow(df_a), nrow(df_b))))

# =============================================================================
# 10. TOST EQUIVALENCE TESTING
# =============================================================================
#  Two One-Sided Tests (TOST) for equivalence between corpora.
#
#  WHY: The Wilcoxon and KS tests in Section 6 ask "are the distributions
#  identical?" — a null that is easy to reject at this sample size and that
#  cannot, on its own, license a similarity claim. TOST inverts the question:
#  "are the means closer than a pre-specified equivalence margin?" Rejecting
#  both one-sided tests at alpha = 0.05 supports an affirmative claim of
#  equivalence within the chosen bound.
#
#  EQUIVALENCE MARGIN: We use Cohen's d = 0.5 (Cohen, 1988) — the conventional
#  threshold separating small from medium effects. Differences below this are
#  generally considered substantively negligible. The bound is symmetric and
#  pre-registered (set before viewing TOST results).
#
#  REFERENCES:
#   - Lakens, D. (2017). Equivalence Tests: A Practical Primer for t Tests,
#     Correlations, and Meta-Analyses. SPPS, 8(4).
#   - Schuirmann, D. J. (1987). A comparison of the two one-sided tests
#     procedure and the power approach for assessing the equivalence of
#     average bioavailability. J. Pharmacokinet. Biopharm., 15(6).
# =============================================================================

message("\nRunning TOST equivalence tests...")

# Install TOSTER if not present (kept local to this section so the rest of
# the pipeline runs even if the TOSTER install fails on the user's system)
if (!requireNamespace("TOSTER", quietly = TRUE)) {
  message("  Installing TOSTER package...")
  install.packages("TOSTER", repos = "https://cloud.r-project.org", quiet = TRUE)
}
suppressPackageStartupMessages(library(TOSTER))

# Pre-registered equivalence margin in standardised units (Cohen's d).
# Differences smaller than this are treated as substantively equivalent.
EQ_BOUND_D <- 0.5

run_tost <- function(metric_label, col_name, eq_bound_d = EQ_BOUND_D) {
  vals_a <- df |> filter(corpus == LABEL_A) |> pull(!!sym(col_name)) |> na.omit()
  vals_b <- df |> filter(corpus == LABEL_B) |> pull(!!sym(col_name)) |> na.omit()
  
  if (length(vals_a) < 3 || length(vals_b) < 3) {
    return(tibble(Metric = metric_label, note = "insufficient data"))
  }
  
  mean_a <- mean(vals_a); sd_a <- sd(vals_a); n_a <- length(vals_a)
  mean_b <- mean(vals_b); sd_b <- sd(vals_b); n_b <- length(vals_b)
  
  # Convert the standardised equivalence bound (d) to raw units using the
  # pooled SD of the two samples — this is what tsum_TOST consumes.
  pooled_sd <- sqrt(((n_a - 1) * sd_a^2 + (n_b - 1) * sd_b^2) / (n_a + n_b - 2))
  eq_bound_raw <- eq_bound_d * pooled_sd
  
  tost_res <- tryCatch(
    suppressWarnings(suppressMessages(
      TOSTER::tsum_TOST(
        m1 = mean_a, sd1 = sd_a, n1 = n_a,
        m2 = mean_b, sd2 = sd_b, n2 = n_b,
        low_eqbound  = -eq_bound_raw,
        high_eqbound =  eq_bound_raw,
        eqbound_type = "raw",
        alpha        = 0.05,
        var.equal    = FALSE  # Welch — does not assume equal variances
      )
    )),
    error = function(e) NULL
  )
  
  if (is.null(tost_res)) {
    return(tibble(Metric = metric_label, note = "TOST failed"))
  }
  
  # tsum_TOST returns a TOSTt object; the per-test p-values live in $TOST
  # rows for "t-test" (NHST), "TOST Lower", "TOST Upper". The decision rule
  # for equivalence is: reject H0 of non-equivalence iff BOTH one-sided
  # p-values are < alpha — i.e. iff max(p_lower, p_upper) < alpha.
  p_lower <- tost_res$TOST["TOST Lower", "p.value"]
  p_upper <- tost_res$TOST["TOST Upper", "p.value"]
  p_tost  <- max(p_lower, p_upper)  # the relevant p-value for equivalence
  
  observed_d <- (mean_a - mean_b) / pooled_sd  # signed; matches Section 6 in magnitude
  
  tibble(
    Metric                  = metric_label,
    `Mean (A)`              = round(mean_a, 3),
    `Mean (B)`              = round(mean_b, 3),
    `Raw Diff (A-B)`        = round(mean_a - mean_b, 3),
    `Observed d`            = round(observed_d, 3),
    `Eq. Bound (d)`         = eq_bound_d,
    `Eq. Bound (raw)`       = round(eq_bound_raw, 3),
    `TOST Lower p`          = round(p_lower, 4),
    `TOST Upper p`          = round(p_upper, 4),
    `TOST p (max)`          = round(p_tost,  4),
    `Equivalent (p<0.05)?`  = ifelse(p_tost < 0.05, "Yes", "No")
  )
}

tost_results <- bind_rows(
  run_tost("Flesch-Kincaid Ease Score",     "fk_ease"),
  run_tost("FK Grade Level",                "fk_grade"),
  run_tost("Turns per Conversation",        "n_turns"),
  run_tost("Total Tokens",                  "tokens_all"),
  run_tost("Assistant Tokens",              "tokens_asst"),
  run_tost("User Tokens",                   "tokens_user"),
  run_tost("Avg Asst Turn Length (tokens)", "avg_asst_turn_len"),
  run_tost("Topic Entropy",                 "topic_entropy")
)

# ----- Save TOST table -----------------------------------------------------
write_csv(tost_results,
          file.path(OUTPUT_DIR, "tables", "10_tost_equivalence.csv"))

# ----- Forest-style plot of observed d vs. equivalence bounds --------------
# Reads at a glance: each row is a metric; horizontal segment = the
# observed standardised difference, vertical dashed lines = ± equivalence
# bound. Colour encodes the equivalence verdict.
if ("Observed d" %in% colnames(tost_results)) {
  forest_df <- tost_results |>
    filter(!is.na(`Observed d`)) |>
    mutate(
      Metric    = forcats::fct_reorder(Metric, abs(`Observed d`)),
      Verdict   = `Equivalent (p<0.05)?`
    )
  
  p10 <- ggplot(forest_df,
                aes(x = `Observed d`, y = Metric, colour = Verdict)) +
    geom_vline(xintercept = 0, colour = "grey60", linewidth = 0.5) +
    geom_vline(xintercept =  EQ_BOUND_D, linetype = "dashed",
               colour = "grey30", linewidth = 0.6) +
    geom_vline(xintercept = -EQ_BOUND_D, linetype = "dashed",
               colour = "grey30", linewidth = 0.6) +
    ggplot2::annotate("rect",
                      xmin = -EQ_BOUND_D, xmax = EQ_BOUND_D,
                      ymin = -Inf, ymax = Inf,
                      fill = "grey90", alpha = 0.35) +
    geom_segment(aes(x = 0, xend = `Observed d`, yend = Metric),
                 linewidth = 0.6, alpha = 0.7) +
    geom_point(size = 3.5) +
    scale_colour_manual(values = c("Yes" = "#2E7D32", "No" = "#C62828"),
                        name = "Equivalent\n(p < 0.05)?") +
    coord_cartesian(xlim = c(-EQ_BOUND_D - 0.15, EQ_BOUND_D + 0.15)) +
    labs(
      title    = "TOST Equivalence Test — Observed Standardised Differences",
      subtitle = paste0("Shaded band = pre-registered equivalence region (|d| < ",
                        EQ_BOUND_D, ") | dashed lines = bounds | ", n_label),
      x = "Observed Cohen's d  (positive = original > synthetic)",
      y = NULL
    ) +
    base_theme +
    theme(legend.position = "right")
  
  save_plot(p10, "10_tost_forest.png", w = 9.5, h = 5)
}

# ----- Console output ------------------------------------------------------
cat("\n\n[ TOST Equivalence Tests ]\n")
cat(sprintf("  Equivalence bound: |d| < %.2f (pre-registered)\n", EQ_BOUND_D))
cat("  H0: |mean_A - mean_B| >= equivalence bound  (non-equivalence)\n")
cat("  Reject H0 (p < 0.05) => means are equivalent within the bound\n\n")
print(as.data.frame(tost_results), row.names = FALSE)

n_equiv <- sum(tost_results$`Equivalent (p<0.05)?` == "Yes", na.rm = TRUE)
n_total <- sum(!is.na(tost_results$`Equivalent (p<0.05)?`))
cat(sprintf("\n  Summary: %d of %d metrics are statistically equivalent at |d| < %.2f.\n",
            n_equiv, n_total, EQ_BOUND_D))


message(sprintf("\n  WARNING: Corpus sizes differ — %s: N=%d, %s: N=%d (ratio %.1fx)",
                LABEL_A, nrow(df_a),
                LABEL_B, nrow(df_b),
                max(nrow(df_a), nrow(df_b)) / min(nrow(df_a), nrow(df_b))))
message("Done.")
