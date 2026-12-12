# ============================================================
# Corpus Diversity Analysis
# Topic modeling + diversity visualization for JSON conversations
# Three analyses: combined, user-turns only, assistant-turns only
# ============================================================

# ── 0. Install / load packages ────────────────────────────────
pkgs <- c(
  "jsonlite", "dplyr", "tidyr", "stringr", "purrr",
  "tidytext", "topicmodels", "tm", "pbapply",
  "ggplot2", "ggthemes", "ggridges", "RColorBrewer", "scales", "forcats",
  "ldatuning", "slam", "readr", "tibble"
) #ldatuning is deprecated https://cran.r-project.org/src/contrib/Archive/ldatuning/ install locally from archive w/install.packages('Rmpfr')

to_install <- pkgs[!pkgs %in% rownames(installed.packages())]
if (length(to_install)) install.packages(to_install, repos = "https://cloud.r-project.org")
invisible(lapply(pkgs, library, character.only = TRUE))


# ── 1. Configuration ──────────────────────────────────────────
CORPUS_DIR    <- "synthetic_conversations"   # <-- SET THIS
OUTPUT_DIR    <- "workshop-submission/data/synthetic_corpus_topic_diversity_analysis"# <-- SET OUTPUT DIR
LANG_CSV_PATH <- "workshop-submission/data/synthetic_conversations.csv"
# N_TOPICS is chosen automatically from ldatuning (see Section 7).
# Set FORCE_K to an integer to override auto-selection, or leave NULL.
FORCE_K     <- NULL
K_RANGE     <- c(5, 8, 10, 12, 15, 18, 20, 25)  # candidates evaluated
SEED        <- 42
MIN_DOC_LEN <- 20          # minimum token count per document

dir.create(OUTPUT_DIR, showWarnings = FALSE, recursive = TRUE)
set.seed(SEED)

`%||%` <- function(a, b) if (!is.null(a)) a else b

# Subset to English only UUIDs
# `synthetic_conversations.csv` is produced by 2A_diagnostic_language_reduction.R
# and contains one row per conversation with columns: share_id,
# language_detected, user_nchars. Topic models are language-sensitive (the
# SMART stopword list and the [a-z]{3,} token filter only handle English),
# so non-English conversations would contaminate LDA. We restrict the file
# list to English-only UUIDs before any parsing.
conversations <- read.csv(LANG_CSV_PATH, stringsAsFactors = FALSE)
idx <- subset(conversations$share_id, conversations$language_detected == 'en')
message(sprintf("English-only UUID whitelist loaded: %d conversations.",
                length(idx)))

# ── Shared theme (ggthemes) ──────────────────────────────────
# Single project-wide theme so every plot is consistent and the
# per-plot theme() boilerplate disappears.
theme_corpus <- theme_tufte(base_size = 11, base_family = "sans") +
  theme(
    plot.title    = element_text(face = "bold"),
    plot.subtitle = element_text(size = 9,  colour = "grey40"),
    plot.caption  = element_text(size = 8,  colour = "grey50"),
    strip.text    = element_text(face = "bold")
  )


# ── 2. SMART stopwords from tm ────────────────────────────────
# tm's SMART list (571 words) is far more comprehensive than tidytext defaults
# and specifically designed for information retrieval / topic modeling tasks
smart_stops <- tibble(
  word    = tm::stopwords("SMART"),
  lexicon = "SMART"
)

cat("SMART stopword list loaded:", nrow(smart_stops), "words\n")


# ── 3. Read & parse JSON files ────────────────────────────────
# Extracts three text views per file:
#   full_text  — all turns concatenated  (combined model)
#   user_text  — only user turns
#   asst_text  — only assistant turns

read_conversation <- function(path) {
  tryCatch({
    raw  <- jsonlite::fromJSON(path, simplifyVector = FALSE)
    msgs <- raw$messages
    if (is.null(msgs) || length(msgs) == 0) return(NULL)
    
    roles <- purrr::map_chr(msgs, ~ tolower(.x$role %||% "unknown"))
    texts <- purrr::map_chr(msgs, ~ .x$text %||% "")
    
    user_text <- paste(texts[roles == "user"],      collapse = " ")
    asst_text <- paste(texts[roles == "assistant"], collapse = " ")
    full_text <- paste(texts, collapse = " ")
    
    tibble::tibble(
      file_id     = tools::file_path_sans_ext(basename(path)),
      n_turns     = length(msgs),
      user_turns  = sum(roles == "user"),
      asst_turns  = sum(roles == "assistant"),
      total_chars = nchar(full_text),
      full_text   = full_text,
      user_text   = user_text,
      asst_text   = asst_text
    )
  }, error = function(e) {
    message("Skipping ", basename(path), ": ", e$message)
    NULL
  })
}

json_files <- list.files(CORPUS_DIR, pattern = "\\.json$",
                         full.names = TRUE, recursive = FALSE)
message("Found ", length(json_files), " JSON files (pre-language filter)")

# ── English-only filter ──────────────────────────────────────
# Filenames are of the form synthetic_<UUID>_chatGPT.json. Extract the
# UUID and keep only files whose UUID is in the English whitelist `idx`.
file_uuids <- sub("^synthetic_(.*)_chatGPT\\.json$", "\\1",
                  basename(json_files))
json_files <- json_files[file_uuids %in% idx]
message("After English-only filter: ", length(json_files), " JSON files")

if (length(json_files) == 0) {
  stop("No English JSON files matched. Check LANG_CSV_PATH and ",
       "CORPUS_DIR settings, or the synthetic_<UUID>_chatGPT.json filename ",
       "pattern.")
}

corpus_raw <- purrr::map_dfr(json_files, read_conversation) %>%
  mutate(doc_id = row_number())

message("Successfully parsed ", nrow(corpus_raw), " conversations")


# ── 4. Corpus overview ────────────────────────────────────────
cat("\n── Corpus Overview ──────────────────────────────────────\n")
cat("Total conversations : ", nrow(corpus_raw), "\n")
cat("Mean turns/conv     : ", round(mean(corpus_raw$n_turns), 1), "\n")
cat("Median chars/conv   : ", median(corpus_raw$total_chars), "\n")
cat("Min / Max chars     : ", min(corpus_raw$total_chars),
    "/", max(corpus_raw$total_chars), "\n")


# ── 5. Helper: build DTM from a text column ───────────────────
build_dtm <- function(df, text_col, id_col = "doc_id",
                      n_docs_total = nrow(df)) {
  
  tokens <- df %>%
    select(doc_id = all_of(id_col), text = all_of(text_col)) %>%
    unnest_tokens(word, text) %>%
    filter(str_detect(word, "^[a-z]{3,}$")) %>%    # letters only, >=3 chars
    anti_join(smart_stops, by = "word") %>%
    count(doc_id, word, name = "n")
  
  # Remove very sparse (<1% of docs) and near-ubiquitous (>80%) terms
  doc_freq <- tokens %>%
    group_by(word) %>%
    summarise(df = n_distinct(doc_id) / n_docs_total, .groups = "drop")
  
  tokens <- tokens %>%
    inner_join(filter(doc_freq, df > 0.01, df < 0.80), by = "word")
  
  dtm <- cast_dtm(tokens, doc_id, word, n)
  dtm <- dtm[slam::row_sums(dtm) >= MIN_DOC_LEN, ]
  
  message("  DTM [", text_col, "]: ",
          nrow(dtm), " docs x ", ncol(dtm), " terms")
  dtm
}


# ── 6. Helper: fit LDA & extract outputs ─────────────────────
fit_lda <- function(dtm, k = N_TOPICS, label = "combined") {
  
  message("\nFitting LDA [", label, "] K=", k, " ...")
  model <- LDA(dtm, k = k, method = "Gibbs",
               control = list(seed = SEED, iter = 2000,
                              burnin = 500, thin = 10))
  
  beta_df <- tidy(model, matrix = "beta") %>%
    mutate(author = label)
  
  gamma_df <- tidy(model, matrix = "gamma") %>%
    rename(doc_id = document) %>%
    mutate(doc_id = as.integer(doc_id),
           author = label)
  
  list(model = model, beta = beta_df, gamma = gamma_df, label = label)
}


# ── 7. Run ldatuning → auto-select optimal K ─────────────────
#
# Strategy: each of the four metrics points in a direction.
#   Maximize : Griffiths2004, Deveaud2014
#   Minimize : CaoJuan2009, Arun2010
#
# We min-max normalise every metric onto [0,1] in the direction
# "higher = better", then average across metrics to get a single
# composite score.  The K with the highest composite wins.
# Ties broken by preferring smaller K (Occam's razor).

message("\nBuilding combined DTM ...")
dtm_combined <- build_dtm(corpus_raw, "full_text")

message("\nRunning ldatuning on combined corpus ...")
k_metrics <- FindTopicsNumber(
  dtm_combined,
  topics   = K_RANGE,
  metrics  = c("Griffiths2004", "CaoJuan2009", "Arun2010", "Deveaud2014"),
  method   = "Gibbs",
  control  = list(seed = SEED),
  mc.cores = max(1L, parallel::detectCores() - 1L),
  verbose  = TRUE
)

# ── Auto K-selection ──────────────────────────────────────────
select_best_k <- function(metrics_df) {
  # metrics_df columns: topics, Griffiths2004, CaoJuan2009, Arun2010, Deveaud2014
  maximize <- c("Griffiths2004", "Deveaud2014")
  minimize <- c("CaoJuan2009",   "Arun2010")
  
  norm <- metrics_df
  for (col in maximize) {
    v <- metrics_df[[col]]
    norm[[col]] <- (v - min(v)) / (max(v) - min(v) + 1e-12)
  }
  for (col in minimize) {
    v <- metrics_df[[col]]
    # Invert: low raw value → high normalised score
    norm[[col]] <- 1 - (v - min(v)) / (max(v) - min(v) + 1e-12)
  }
  
  score_cols    <- c(maximize, minimize)
  norm$composite <- rowMeans(norm[score_cols], na.rm = TRUE)
  
  best_row <- norm[which.max(norm$composite), ]
  list(k = best_row$topics, scores = norm)
}

auto        <- select_best_k(k_metrics)
N_TOPICS    <- if (!is.null(FORCE_K)) FORCE_K else auto$k

cat(sprintf("\nAuto-selected K = %d  (composite ldatuning score)\n",
            N_TOPICS))
if (!is.null(FORCE_K))
  cat("  ** FORCE_K override active — using K =", FORCE_K, "**\n")

# ── Save selection plot (rebuilt from raw metrics, normalised) ─
# FindTopicsNumber_plot() returns a gridExtra/gtable object, not a ggplot,
# so we cannot use + to add layers.  We rebuild it from k_metrics.

maximize_metrics <- c("Griffiths2004", "Deveaud2014")
minimize_metrics <- c("CaoJuan2009",   "Arun2010")
all_metrics      <- c(maximize_metrics, minimize_metrics)

# Normalise every metric to [0,1] in the "higher = better" direction
norm_metrics <- k_metrics
for (col in maximize_metrics) {
  v <- k_metrics[[col]]
  norm_metrics[[col]] <- (v - min(v)) / (max(v) - min(v) + 1e-12)
}
for (col in minimize_metrics) {
  v <- k_metrics[[col]]
  norm_metrics[[col]] <- 1 - (v - min(v)) / (max(v) - min(v) + 1e-12)
}

metrics_long <- norm_metrics %>%
  select(topics, all_of(all_metrics)) %>%
  pivot_longer(cols = all_of(all_metrics),
               names_to  = "metric",
               values_to = "value_norm") %>%
  mutate(
    direction = if_else(metric %in% maximize_metrics, "maximise", "minimise"),
    metric    = factor(metric, levels = all_metrics)
  )

composite_line <- auto$scores %>%
  select(topics, composite)

p_ksel <- ggplot(metrics_long,
                 aes(x = topics, y = value_norm, colour = metric)) +
  geom_line(linewidth = 0.9, alpha = 0.8) +
  geom_point(size = 2, alpha = 0.9) +
  geom_line(data = composite_line,
            aes(x = topics, y = composite),
            colour = "black", linewidth = 1.3,
            linetype = "dashed", inherit.aes = FALSE) +
  geom_point(data = composite_line,
             aes(x = topics, y = composite),
             colour = "black", size = 2.5, inherit.aes = FALSE) +
  geom_vline(xintercept = N_TOPICS, colour = "firebrick",
             linetype = "solid", linewidth = 1.1) +
  ggplot2::annotate("text",
                    x = N_TOPICS + 0.25, y = 0.05, hjust = 0,
                    colour = "firebrick", size = 3.5, fontface = "bold",
                    label = paste0("K = ", N_TOPICS, " (auto)")) +
  facet_wrap(~direction, ncol = 1,
             labeller = labeller(direction = c(
               maximise = "Maximise (higher = better): Griffiths2004, Deveaud2014",
               minimise = "Minimise → normalised to higher = better: CaoJuan2009, Arun2010"
             ))) +
  scale_colour_manual(
    values = c(Griffiths2004 = "#1b7837", Deveaud2014 = "#4dac26",
               CaoJuan2009   = "#2166ac", Arun2010    = "#6baed6"),
    name   = "Metric"
  ) +
  scale_x_continuous(breaks = K_RANGE) +
  scale_y_continuous(limits = c(0, 1), labels = scales::percent_format()) +
  labs(
    title    = paste0("LDA Topic-Count Selection  (auto K = ", N_TOPICS, ")"),
    subtitle = "All metrics normalised to [0,1] so higher = better in every panel.",
    x        = "Number of topics (K)",
    y        = "Normalised score",
    caption  = paste0(
      "Dashed black line + points = composite score (mean of all 4 normalised metrics).\n",
      "Red vertical line = auto-selected K = ", N_TOPICS, "."
    )
  ) +
  theme_corpus

ggsave(file.path(OUTPUT_DIR, "rebuild_topic_count_selection.png"),
       p_ksel, width = 10, height = 5, dpi = 150, bg = "white")
message("Saved: topic_count_selection.png  (auto K = ", N_TOPICS, ")")

png(file.path(OUTPUT_DIR, "original_topic_count_selection.png"),
    bg = "transparent")
FindTopicsNumber_plot(k_metrics)
dev.off()
message("Saved: topic_count_selection.png  (auto K = ", N_TOPICS, ")")


# ── 8. Fit all three LDA models ───────────────────────────────
message("\nBuilding per-author DTMs ...")
dtm_user <- build_dtm(
  filter(corpus_raw, nchar(user_text) > 10),
  text_col      = "user_text",
  n_docs_total  = nrow(corpus_raw)
)
dtm_asst <- build_dtm(
  filter(corpus_raw, nchar(asst_text) > 10),
  text_col      = "asst_text",
  n_docs_total  = nrow(corpus_raw)
)

results <- list(
  combined  = fit_lda(dtm_combined, k = N_TOPICS, label = "combined"),
  user      = fit_lda(dtm_user,     k = N_TOPICS, label = "user"),
  assistant = fit_lda(dtm_asst,     k = N_TOPICS, label = "assistant")
)


# ── 9. Plot helpers ───────────────────────────────────────────

plot_top_words <- function(beta_df, label, k = N_TOPICS) {
  top <- beta_df %>%
    group_by(topic) %>%
    slice_max(beta, n = 12) %>%
    ungroup() %>%
    mutate(topic_label = paste0("Topic ", topic))
  
  pal <- colorRampPalette(RColorBrewer::brewer.pal(9, "Set1"))(k)
  
  ggplot(top, aes(reorder_within(term, beta, topic), beta,
                  fill = factor(topic))) +
    geom_col(show.legend = FALSE) +
    scale_x_reordered() +
    facet_wrap(~topic_label, scales = "free_y", ncol = 5) +
    coord_flip() +
    scale_fill_manual(values = pal) +
    labs(
      title    = paste0("Top Terms per LDA Topic — ", str_to_title(label)),
      subtitle = paste0("K = ", k,
                        "  |  SMART stopwords (tm)  |  ",
                        nrow(corpus_raw), " conversations"),
      x = NULL, y = "beta (word-topic probability)"
    ) +
    theme_corpus
}

plot_topic_dist <- function(gamma_df, label) {
  dominant <- gamma_df %>%
    group_by(doc_id) %>%
    slice_max(gamma, n = 1, with_ties = FALSE) %>%
    ungroup()
  
  counts <- dominant %>%
    count(topic) %>%
    mutate(pct = n / sum(n),
           topic_label = paste0("T", topic))
  
  ggplot(counts, aes(fct_reorder(topic_label, n), n, fill = pct)) +
    geom_col() +
    geom_text(aes(label = scales::percent(pct, accuracy = 0.1)),
              hjust = -0.1, size = 3.2) +
    scale_fill_gradient(low = "#bdd7e7", high = "#08519c",
                        labels = scales::percent_format()) +
    coord_flip(clip = "off") +
    scale_y_continuous(expand = expansion(mult = c(0, 0.12))) +
    labs(
      title    = paste0("Topic Distribution — ", str_to_title(label)),
      subtitle = "Dominant topic assigned per document",
      x = "Topic", y = "# Documents", fill = "Share"
    ) +
    theme_corpus
}

plot_entropy <- function(gamma_df, label) {
  ent <- gamma_df %>%
    group_by(doc_id) %>%
    summarise(entropy = -sum(gamma * log(gamma + 1e-10)), .groups = "drop")
  mu <- mean(ent$entropy)
  
  ggplot(ent, aes(entropy)) +
    geom_histogram(bins = 50, fill = "#2166ac", colour = "white") +
    geom_vline(xintercept = mu, colour = "firebrick",
               linetype = "dashed", linewidth = 1) +
    ggplot2::annotate("text", x = mu + 0.04, y = Inf, vjust = 2, hjust = 0,
                      colour = "firebrick",
                      label = paste0("Mean = ", round(mu, 2))) +
    labs(
      title    = paste0("Topic Entropy per Document — ", str_to_title(label)),
      subtitle = "High entropy = doc spans many topics; low = focused",
      x = "Shannon Entropy", y = "# Documents"
    ) +
    theme_corpus
}

plot_heatmap <- function(gamma_df, label) {
  set.seed(SEED)
  ids <- sample(unique(gamma_df$doc_id),
                min(200, n_distinct(gamma_df$doc_id)))
  
  gamma_df %>%
    filter(doc_id %in% ids) %>%
    mutate(doc_id = factor(doc_id)) %>%
    ggplot(aes(factor(topic), doc_id, fill = gamma)) +
    geom_tile(colour = NA) +
    scale_fill_gradient(low = "white", high = "#08306b") +
    labs(
      title = paste0("Topic-Document Heatmap — ",
                     str_to_title(label), " (sample 200)"),
      x = "Topic", y = "Conversation", fill = "gamma"
    ) +
    theme_corpus +
    theme(axis.text.y  = element_blank(),
          axis.ticks.y = element_blank())
}

# ── MDS topic map ─────────────────────────────────────────────
# Each topic is represented by its β distribution over the vocabulary.
# We compute pairwise Jensen-Shannon divergence (symmetric, bounded [0,1])
# between all topic pairs and embed the resulting distance matrix with
# classical MDS into 2D.  Bubble size = proportion of documents for
# which that topic is dominant.  Well-separated bubbles = distinct topics;
# overlapping = consider reducing K.
#
# Jensen-Shannon divergence: JSD(P||Q) = 0.5*KL(P||M) + 0.5*KL(Q||M)
# where M = 0.5*(P+Q).  We use sqrt(JSD) which is a true metric.

js_divergence <- function(p, q) {
  m   <- 0.5 * (p + q)
  kl  <- function(a, b) sum(a * log((a + 1e-12) / (b + 1e-12)))
  0.5 * kl(p, m) + 0.5 * kl(q, m)
}

plot_mds <- function(lda_result, label) {
  
  beta_wide <- tidy(lda_result$model, matrix = "beta") %>%
    filter(!term %in% c("topic", "topics")) %>%
    select(topic, term, beta) %>%
    pivot_wider(id_cols = topic, names_from = term, values_from = beta,
                values_fill = 0, values_fn = sum)
  
  topic_ids  <- beta_wide$topic
  beta_mat   <- as.matrix(select(beta_wide, -topic))
  
  # Pairwise JS distance matrix
  k       <- nrow(beta_mat)
  js_mat  <- matrix(0, k, k)
  for (i in seq_len(k)) {
    for (j in seq_len(k)) {
      if (i < j) {
        d <- sqrt(js_divergence(beta_mat[i, ], beta_mat[j, ]))
        js_mat[i, j] <- d
        js_mat[j, i] <- d
      }
    }
  }
  
  # Classical MDS → 2D
  mds <- cmdscale(js_mat, k = 2)
  colnames(mds) <- c("MDS1", "MDS2")
  
  # Dominant-topic document counts → bubble size
  doc_counts <- lda_result$gamma %>%
    group_by(doc_id) %>%
    slice_max(gamma, n = 1, with_ties = FALSE) %>%
    ungroup() %>%
    count(topic, name = "n_docs") %>%
    mutate(pct = n_docs / sum(n_docs))
  
  # Top-3 words per topic for label
  top_words <- tidy(lda_result$model, matrix = "beta") %>%
    group_by(topic) %>%
    slice_max(beta, n = 3) %>%
    summarise(words = paste(term, collapse = "\n"), .groups = "drop")
  
  plot_df <- as_tibble(mds) %>%
    mutate(topic = topic_ids) %>%
    left_join(doc_counts, by = "topic") %>%
    left_join(top_words,  by = "topic") %>%
    replace_na(list(n_docs = 0, pct = 0))
  
  pal <- colorRampPalette(RColorBrewer::brewer.pal(9, "Set1"))(k)
  
  ggplot(plot_df, aes(MDS1, MDS2)) +
    geom_point(aes(size = pct, colour = factor(topic)),
               alpha = 0.75, show.legend = FALSE) +
    geom_text(aes(label = words), size = 2.4, vjust = -1.1,
              lineheight = 0.85, colour = "grey20") +
    geom_text(aes(label = paste0("T", topic)), size = 3, fontface = "bold",
              colour = "black", vjust = 1.5) +
    scale_size_continuous(range = c(4, 22)) +
    scale_colour_manual(values = pal) +
    labs(
      title    = paste0("Topic Map (MDS on JS Divergence) — ",
                        str_to_title(label)),
      subtitle = paste0(
        "Bubble size = share of documents.  ",
        "Distance = Jensen-Shannon divergence between topic word distributions.\n",
        "Well-separated bubbles = distinct topics.  ",
        "Overlapping = consider reducing K (current K = ", k, ")."
      ),
      x = "MDS Dimension 1", y = "MDS Dimension 2",
      caption = "sqrt(JSD) metric; classical (Torgerson) MDS"
    ) +
    theme_corpus
}


# ── 10. Render & save all per-author plots ────────────────────
for (res in results) {
  lbl <- res$label
  
  ggsave(file.path(OUTPUT_DIR, paste0("lda_top_words_",  lbl, ".png")),
         plot_top_words(res$beta,   lbl), width = 16, height = 10, dpi = 150, bg = "white")
  
  ggsave(file.path(OUTPUT_DIR, paste0("topic_dist_",     lbl, ".png")),
         plot_topic_dist(res$gamma, lbl), width = 10, height = 6,  dpi = 150, bg = "white")
  
  ggsave(file.path(OUTPUT_DIR, paste0("entropy_",        lbl, ".png")),
         plot_entropy(res$gamma,    lbl), width = 9,  height = 5,  dpi = 150, bg = "white")
  
  ggsave(file.path(OUTPUT_DIR, paste0("heatmap_",        lbl, ".png")),
         plot_heatmap(res$gamma,    lbl), width = 10, height = 8,  dpi = 150, bg = "white")
  
  ggsave(file.path(OUTPUT_DIR, paste0("mds_topic_map_",  lbl, ".png")),
         plot_mds(res,              lbl), width = 11, height = 8,  dpi = 150, bg = "white")
  
  message("Saved 5 plots for: ", lbl)
}


# ── 11. Comparative panel: all 3 authors side-by-side ─────────
all_dominant <- purrr::map_dfr(results, function(res) {
  res$gamma %>%
    group_by(doc_id) %>%
    slice_max(gamma, n = 1, with_ties = FALSE) %>%
    ungroup() %>%
    count(topic) %>%
    mutate(pct         = n / sum(n),
           author      = res$label,
           topic_label = paste0("T", topic))
})

p_compare <- ggplot(all_dominant,
                    aes(fct_reorder(topic_label, pct), pct, fill = author)) +
  geom_col(position = "dodge") +
  scale_fill_manual(
    values = c(combined = "#2166ac", user = "#d6604d", assistant = "#4dac26"),
    labels = c("Combined", "User turns", "Assistant turns")
  ) +
  scale_y_continuous(labels = scales::percent_format(accuracy = 1)) +
  coord_flip() +
  labs(
    title    = "Topic Share by Author",
    subtitle = "Side-by-side: combined / user turns / assistant turns",
    x = "Topic", y = "Share of documents", fill = "Author"
  ) +
  theme_corpus

ggsave(file.path(OUTPUT_DIR, "topic_dist_comparison.png"),
       p_compare, width = 12, height = 7, dpi = 150, bg = "white")
message("Saved: topic_dist_comparison.png")


# ── 12. Conversation length & turn-count plots ────────────────
p_len <- ggplot(corpus_raw, aes(total_chars)) +
  geom_histogram(bins = 60, fill = "#74c476", colour = "white") +
  scale_x_log10(labels = scales::comma) +
  labs(title = "Conversation Length (characters, log scale)",
       x = "Characters", y = "# Conversations") +
  theme_corpus

p_turns <- ggplot(corpus_raw, aes(n_turns)) +
  geom_histogram(bins = 40, fill = "#fd8d3c", colour = "white") +
  labs(title = "Turn Count per Conversation",
       x = "# Turns", y = "# Conversations") +
  theme_corpus

ggsave(file.path(OUTPUT_DIR, "length_distribution.png"), p_len,
       width = 8, height = 4, dpi = 150, bg = "white")
ggsave(file.path(OUTPUT_DIR, "turns_distribution.png"),  p_turns,
       width = 8, height = 4, dpi = 150, bg = "white")
message("Saved: length_distribution.png, turns_distribution.png")


# ── 13. Sample-size saturation curve (combined DTM) ───────────
message("\nComputing saturation curve (combined DTM) ...")

# Coarse sample points — enough to show the curve shape
sample_sizes <- unique(round(c(
  seq(50, min(300, nrow(dtm_combined)), by = 50),
  seq(300, nrow(dtm_combined), length.out = 10)
)))

# Parallel execution — one LDA per core
saturation <- pblapply(sample_sizes, function(n) {
  idx <- sample(rownames(dtm_combined), min(n, nrow(dtm_combined)))
  sub <- dtm_combined[idx, ]
  sub <- sub[, slam::col_sums(sub) > 0]
  
  m <- LDA(sub, k = N_TOPICS, method = "Gibbs",
           control = list(seed = SEED, iter = 200, burnin = 50, thin = 1))
  
  top10 <- tidy(m, matrix = "beta") %>%
    group_by(topic) %>%
    slice_max(beta, n = 10) %>%
    pull(term)
  
  tibble(n_docs           = n,
         unique_top_terms = n_distinct(top10),
         perplexity       = perplexity(m, sub))
}, cl = max(1L, parallel::detectCores() - 1L)) %>%
  dplyr::bind_rows()

p_sat <- ggplot(saturation, aes(n_docs, unique_top_terms)) +
  geom_line(colour = "#2166ac", linewidth = 1) +
  geom_point(colour = "#2166ac") +
  geom_vline(xintercept = 1500, linetype = "dashed",
             colour = "firebrick", linewidth = 0.9) +
  ggplot2::annotate("text", x = 1530,
                    y = max(saturation$unique_top_terms) * 0.6,
                    label = "n = 1,500", colour = "firebrick",
                    hjust = 0, size = 3.5) +
  labs(title    = "Topic Saturation Curve (combined corpus)",
       subtitle = "Unique top-10 terms across all topics as N grows",
       x = "Conversations sampled",
       y = "Unique top-10 terms") +
  theme_corpus

p_perp <- ggplot(saturation, aes(n_docs, perplexity)) +
  geom_line(colour = "#d6604d", linewidth = 1) +
  geom_point(colour = "#d6604d") +
  geom_vline(xintercept = 1500, linetype = "dashed",
             colour = "firebrick", linewidth = 0.9) +
  labs(title    = "LDA Perplexity vs Corpus Size (combined)",
       subtitle = "Perplexity plateau signals model stability",
       x = "Conversations sampled",
       y = "Perplexity") +
  theme_corpus

ggsave(file.path(OUTPUT_DIR, "saturation_curve.png"),  p_sat,
       width = 9, height = 5, dpi = 150, bg = "white")
ggsave(file.path(OUTPUT_DIR, "perplexity_curve.png"),  p_perp,
       width = 9, height = 5, dpi = 150, bg = "white")
message("Saved: saturation_curve.png, perplexity_curve.png")


# ── 14. CSV exports ───────────────────────────────────────────
purrr::walk(results, function(res) {
  tidy(res$model, matrix = "beta") %>%
    group_by(topic) %>%
    slice_max(beta, n = 10) %>%
    summarise(top_words = paste(term, collapse = ", "), .groups = "drop") %>%
    mutate(author = res$label) %>%
    readr::write_csv(
      file.path(OUTPUT_DIR,
                paste0("topic_summaries_", res$label, ".csv"))
    )
})

dominant_combined <- results$combined$gamma %>%
  group_by(doc_id) %>%
  slice_max(gamma, n = 1, with_ties = FALSE) %>%
  rename(dominant_topic = topic, max_gamma = gamma) %>%
  ungroup()

corpus_raw %>%
  left_join(dominant_combined, by = "doc_id") %>%
  readr::write_csv(file.path(OUTPUT_DIR, "corpus_with_topics.csv"))

message("CSVs saved.")


# ── 15. Diversity summary to console ─────────────────────────
cat("\n── Diversity Summary ─────────────────────────────────────\n")

purrr::walk(results, function(res) {
  ent <- res$gamma %>%
    group_by(doc_id) %>%
    summarise(h = -sum(gamma * log(gamma + 1e-10)), .groups = "drop")
  
  topic_share <- res$gamma %>%
    group_by(doc_id) %>%
    slice_max(gamma, n = 1, with_ties = FALSE) %>%
    ungroup() %>%
    count(topic) %>%
    mutate(p = n / sum(n))
  
  bal <- -sum(topic_share$p * log(topic_share$p)) / log(N_TOPICS)
  
  cat(sprintf(
    "\n[%s]\n  Mean doc entropy     : %.3f\n  Effective topics/doc : %.2f\n  Corpus balance score : %.3f  (1=even, 0=one topic)\n",
    toupper(res$label),
    mean(ent$h),
    exp(mean(ent$h)),
    bal
  ))
})

# Sample-size recommendation
if (nrow(corpus_raw) >= 1500) {
  sat_1500 <- saturation %>% filter(n_docs >= 1500) %>% slice(1)
  sat_full <- saturation %>% slice_tail(n = 1)
  gain_pct <- (sat_full$unique_top_terms - sat_1500$unique_top_terms) /
    sat_1500$unique_top_terms * 100
  
  cat(sprintf(
    "\nSaturation check (combined):\n  Unique top terms at 1,500  : %d\n  Unique top terms at full N : %d\n  Marginal gain beyond 1,500 : %.1f%%\n",
    sat_1500$unique_top_terms,
    sat_full$unique_top_terms,
    gain_pct
  ))
  
  if (gain_pct < 5) {
    cat("  ✓ <5% gain — 1,500 conversations is sufficient.\n")
  } else {
    rec <- saturation %>%
      filter(unique_top_terms >= sat_1500$unique_top_terms * 1.05) %>%
      slice(1) %>%
      pull(n_docs)
    cat(sprintf(
      "  ✗ >5%% gain — consider increasing to ~%d conversations.\n", rec
    ))
  }
}
