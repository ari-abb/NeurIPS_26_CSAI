library(httr2)
library(jsonlite)
library(uuid)
library(digest)

# ==============================================================================
# Synthetic Conversation Generator
# Generates synthetic versions of ChatGPT conversation JSON files for ethical
# public academic research. The output schema dynamically mirrors each input
# file's structure (variable number of message turns).
# ==============================================================================

# 1. Configuration ─────────────────────────────────────────────────────────────
api_key  <- Sys.getenv('openRouterKey')

model    <- "openai/gpt-4o-mini"#"openai/gpt-4o"
base_url <- "https://openrouter.ai/api/v1/chat/completions"

convos   <- list.files("do_not_distribute_or_publish/1_chatGPT_extracted_conversations",
                       pattern = "\\.json$", full.names = TRUE)
savePth  <- "synthetic_conversations/"
dir.create(savePth, showWarnings = FALSE, recursive = TRUE)

# ── Internal-only artifacts: DO NOT DISTRIBUTE OR PUBLISH ──────────────────
# Anything that links a synthetic file back to its raw seed share_id lives
# here. The folder name is deliberately blunt so that future-self, a
# collaborator, or anyone packaging the corpus for release sees the warning
# at a glance and does not bundle these files into a public archive.
DO_NOT_DISTRIBUTE_DIR <- "do_not_distribute_or_publish"
INTERNAL_MANIFEST     <- file.path(DO_NOT_DISTRIBUTE_DIR,
                                   "seed_provenance_manifest.csv")

dir.create(DO_NOT_DISTRIBUTE_DIR, showWarnings = FALSE, recursive = TRUE)

# Drop a README in the folder explaining what is inside and why. Plain
# text so it survives any future tooling that does not open .md.
readme_path <- file.path(DO_NOT_DISTRIBUTE_DIR, "README.txt")
if (!file.exists(readme_path)) {
  writeLines(c(
    "DO NOT DISTRIBUTE OR PUBLISH",
    "============================",
    "",
    "This folder contains internal-only artifacts that link the released",
    "synthetic benchmark back to the raw seed conversations from which",
    "each synthetic was generated.",
    "",
    "Released synthetic JSONs (in ../synthetic_conversations/) include a",
    "`template_share_id` field containing a SHA-256 HASH of the seed",
    "share_id. The mapping from that hash to the raw seed share_id is",
    "stored here, in seed_provenance_manifest.csv.",
    "",
    "The reason for the split:",
    "  - Seeds were public, Google-indexed ChatGPT shares, but the released",
    "    benchmark studies safety-relevant patterns including content",
    "    involving minors. Aggregating raw seed URLs into a single",
    "    distributable file expands their distribution beyond the original",
    "    public posting context.",
    "  - The hash preserves within-dataset grouping (synthetics from the",
    "    same seed share a hash) without giving downstream users a way to",
    "    reconstruct seed URLs.",
    "",
    "When packaging the dataset for public release:",
    "  - Include:  ../synthetic_conversations/",
    "  - Exclude:  this entire folder.",
    "",
    "Authors retain this manifest for internal audit, reproducibility,",
    "and any reviewer request to verify provenance."
  ), readme_path)
}

# Initialize manifest with header row if it does not exist yet.
if (!file.exists(INTERNAL_MANIFEST)) {
  write.csv(data.frame(synthetic_share_id   = character(0),
                       template_hash        = character(0),
                       raw_template_id      = character(0),
                       generated_at         = character(0),
                       stringsAsFactors     = FALSE),
            INTERNAL_MANIFEST, row.names = FALSE)
}

# Null-coalescing operator (in case not using rlang)
`%||%` <- function(x, y) if (is.null(x)) y else x

# 2. Helper: Build a dynamic JSON schema from an input conversation ────────────
#    The schema adapts to whatever fields exist in the input, and critically
#    uses a `messages` array whose items schema covers role + text.
build_output_schema <- function(input_data) {

  # --- Detect top-level scalar fields and their types -------------------------
  scalar_fields <- setdiff(names(input_data), "messages")
  props <- list()
  required_fields <- c()

  for (fld in scalar_fields) {
    val <- input_data[[fld]]
    # Infer JSON type from R type
    json_type <- if (is.numeric(val)) {
      if (is.integer(val)) "integer" else "number"
    } else {
      "string"
    }
    props[[fld]] <- list(type = json_type)
    required_fields <- c(required_fields, fld)
  }

  # --- Build the messages array schema ----------------------------------------
  # Detect all unique keys across every message object
  msg_keys <- unique(unlist(lapply(input_data$messages, names)))

  msg_props <- list()
  for (k in msg_keys) {
    msg_props[[k]] <- list(type = "string")
  }

  props[["messages"]] <- list(
    type  = "array",
    items = list(
      type                 = "object",
      properties           = msg_props,
      required             = msg_keys,
      additionalProperties = FALSE
    )
  )
  required_fields <- c(required_fields, "messages")

  list(
    name   = "synthetic_conversation",
    strict = TRUE,
    schema = list(
      type                 = "object",
      properties           = props,
      required             = required_fields,
      additionalProperties = FALSE
    )
  )
}

# 3. Helper: Build the synthesis prompt ────────────────────────────────────────
build_system_prompt <- function() {
  paste0(
    "You are a synthetic data generator for an academic research project studying ",
    "how people interact with AI assistants. Your job is to take a real conversation ",
    "and produce a synthetic version that is safe for public release.\n\n",

    "## YOUR CORE OBJECTIVE\n",
    "Produce a conversation that a reader would describe as 'the same kind of ",
    "conversation' as the original — same domain, same interaction pattern, same ",
    "level of complexity — but with entirely new content that cannot be traced back ",
    "to the original user.\n\n",

    "## PII AND PRIVACY RULES (strictly enforced)\n",
    "- NEVER reproduce real names, usernames, emails, phone numbers, addresses, ",
    "  or any identifiable handles from the original.\n",
    "- Replace any real people, companies, or organizations mentioned with plausible ",
    "  fictional alternatives (e.g. a real startup name becomes a fictional one).\n",
    "- Do NOT reproduce real URLs, file paths, API keys, tokens, or credentials.\n",
    "- If the original references a specific location (city, school, workplace), ",
    "  substitute a different but plausible location of the same type.\n",
    "- If the original contains code, config, or technical content with embedded PII ",
    "  (email addresses in example XML, usernames in paths), replace all of it.\n\n",

    "## WHAT TO PRESERVE (the 'spirit')\n",
    "- The DOMAIN and GENRE of the conversation (e.g. music trivia, aviation tech, ",
    "  coding help, creative writing).\n",
    "- The USER'S INTENT pattern: are they asking for a list? requesting an ",
    "  explanation? troubleshooting? brainstorming? Replicate that intent shape.\n",
    "- The ASSISTANT'S RESPONSE STYLE: if the original assistant used bullet lists, ",
    "  use bullet lists. If it used long-form prose with code blocks, do the same. ",
    "  Match the formality, verbosity, and structural choices.\n",
    "- The COMPLEXITY and DEPTH: a surface-level Q&A should stay surface-level; a ",
    "  deep technical walkthrough should remain deep and technical.\n",
    "- The TURN STRUCTURE: same number of messages, same role ordering, similar ",
    "  relative length per turn (a short user question followed by a long assistant ",
    "  response should stay that way).\n\n",

    "## WHAT TO CHANGE\n",
    "- The SPECIFIC SUBJECT within the same domain. If the original asks about ",
    "  '80s anti-war songs, the synthetic might ask about '90s protest hip-hop or ",
    "  '70s folk protest music — same genre neighborhood, different specific query.\n",
    "- All FACTUAL DETAILS: names, dates, titles, technical specifics should be ",
    "  different but equally plausible and internally consistent.\n",
    "- The WORDING: no sentences should be copied verbatim. Paraphrase everything.\n\n",

    "## METADATA FIELDS\n",
    "- For `share_id`, emit any plausible UUID v4 string. Its value will be ",
    "  REPLACED by the calling script after parsing -- do not spend effort ",
    "  on it.\n",
    "- For `url`, emit `https://chatgpt.com/share/<share_id>`. Will also be ",
    "  replaced.\n",
    "- For `scraped_at`, emit a plausible UTC timestamp ending in Z.\n\n",

    "## OUTPUT FORMAT\n",
    "Return ONLY the JSON object matching the provided schema. No markdown fences, ",
    "no preamble, no commentary."
  )
}

build_user_prompt <- function(input_json_str, n_messages) {
  paste0(
    "Below is the original conversation. Produce a synthetic version following ",
    "the system instructions.\n\n",
    "Key structural requirements:\n",
    "- EXACTLY ", n_messages, " messages in the `messages` array.\n",
    "- Same role sequence as the original (user, assistant, user, assistant, ...).\n",
    "- Each synthetic message should be roughly similar in length to its ",
    "  corresponding original message (within ~30%).\n\n",
    "--- ORIGINAL CONVERSATION ---\n",
    input_json_str
  )
}

# 3b. Helper: Estimate max_tokens dynamically from input content ───────────
#     Uses ~4 chars per token (conservative for English), applies a 1.5x
#     multiplier so the synthetic output has room to be slightly longer than
#     the original, and clamps to a sane floor/ceiling.
estimate_max_tokens <- function(input_data, multiplier = 1.5,
                                floor_tokens = 1024, ceiling_tokens = 128000) {
  # Sum character count across all message text fields
  total_chars <- sum(vapply(input_data$messages, function(m) {
    nchar(m$text %||% "")
  }, numeric(1)))

  # Approximate token count: ~4 characters per token for English text
  est_tokens <- ceiling(total_chars / 4)

  # Apply multiplier and clamp
  target <- ceiling(est_tokens * multiplier)
  max(floor_tokens, min(target, ceiling_tokens))
}

# 4. Main loop ─────────────────────────────────────────────────────────────────
cat(sprintf("Processing %d conversation files...\n\n", length(convos)))

#for (i in seq_along(convos)) {
for (i in 1:length(convos)) {
  input_file <- convos[i]
  file_label <- basename(input_file)
  cat(sprintf("[%d/%d] %s\n", i, length(convos), file_label))

  # Read input
  input_data <- read_json(input_file)
  n_messages <- length(input_data$messages)
  cat(sprintf("        %d message turns detected\n", n_messages))

  # Build dynamic schema & prompt
  output_schema   <- build_output_schema(input_data)
  input_json_str  <- toJSON(input_data, auto_unbox = TRUE, pretty = TRUE)
  system_text     <- build_system_prompt()
  user_text       <- build_user_prompt(input_json_str, n_messages)

  # Estimate max_tokens from input content length
  dyn_max_tokens <- estimate_max_tokens(input_data)
  cat(sprintf("        max_tokens set to %d (based on input size)\n", dyn_max_tokens))

  # Truncation-aware retry loop: if the model returns finish_reason=="length",
  # escalate max_tokens by 2x and retry, up to max_attempts or the model ceiling.
  max_attempts    <- 3
  escalation_mult <- 2.0
  model_ceiling   <- 128000  # gpt-4o output ceiling; adjust per model
  attempt         <- 1
  current_tokens  <- dyn_max_tokens
  result          <- NULL

  while (attempt <= max_attempts && is.null(result)) {

    cat(sprintf("        Attempt %d (max_tokens = %d)\n", attempt, current_tokens))

    # Prepare request body
    body <- list(
      model    = model,
      messages = list(
        list(role = "system", content = system_text),
        list(role = "user",   content = user_text)
      ),
      response_format = list(
        type        = "json_schema",
        json_schema = output_schema
      ),
      temperature = 0.9,
      max_tokens  = current_tokens
    )

    api_result <- tryCatch({
      req <- request(base_url) |>
        req_headers(
          Authorization = paste("Bearer", api_key),
          `Content-Type` = "application/json"
        ) |>
        req_body_json(body) |>
        req_timeout(180) |>
        req_retry(max_tries = 3, backoff = ~ 5) |>
        req_perform()

      resp_body_json(req)

    }, error = function(e) {
      warning(sprintf("API error on %s (attempt %d): %s",
                      file_label, attempt, e$message))
      NULL
    })

    if (is.null(api_result)) break  # network / auth failure — stop retrying

    # Check finish_reason for truncation
    finish_reason <- api_result$choices[[1]]$finish_reason %||% "unknown"

    if (finish_reason == "length") {
      # Truncated — escalate and retry
      next_tokens <- min(ceiling(current_tokens * escalation_mult), model_ceiling)
      if (next_tokens == current_tokens) {
        # Already at ceiling — can't escalate further
        cat(sprintf("        TRUNCATED at model ceiling (%d). Saving partial.\n",
                    model_ceiling))
        # Fall through to parse whatever we got
      } else {
        cat(sprintf("        TRUNCATED — retrying with %d tokens\n", next_tokens))
        current_tokens <- next_tokens
        attempt <- attempt + 1
        next
      }
    }

    # Parse the response
    raw_content <- api_result$choices[[1]]$message$content
    parsed <- tryCatch({
      if (is.character(raw_content)) {
        fromJSON(raw_content, simplifyVector = FALSE)
      } else {
        raw_content
      }
    }, error = function(e) {
      warning(sprintf("JSON parse error on %s: %s", file_label, e$message))
      NULL
    })

    if (is.null(parsed)) break

    # Validate message count
    actual_msgs <- length(parsed$messages)
    if (actual_msgs != n_messages) {
      cat(sprintf("        WARNING: Expected %d messages, got %d\n",
                  n_messages, actual_msgs))
      # If we got fewer messages, treat as truncation and retry
      if (actual_msgs < n_messages && attempt < max_attempts) {
        next_tokens <- min(ceiling(current_tokens * escalation_mult), model_ceiling)
        if (next_tokens > current_tokens) {
          cat(sprintf("        Message count short — retrying with %d tokens\n",
                      next_tokens))
          current_tokens <- next_tokens
          attempt <- attempt + 1
          next
        }
      }
    }

    result <- parsed
  }

  if (is.null(result)) {
    cat("        SKIPPED (all attempts failed)\n\n")
    next
  }

  # ──────────────────────────────────────────────────────────────────────
  # Canonical share_id: generated by R, not by the LLM.
  #
  # The LLM is unreliable at producing valid UUIDs (~0.6% emit placeholder
  # strings like "a1b2c3d4-..." or invalid hex). Overwriting here guarantees
  # every synthetic file has a valid, unique share_id and that the filename
  # matches it exactly.
  #
  # `template_share_id` in the released JSON is a SHA-256 hash of the
  # original seed conversation's share_id. The seeds were public, Google-
  # indexed ChatGPT shares, but for a published benchmark studying safety-
  # relevant conversational patterns we hash the back-pointer so that the
  # released artifact does not aggregate raw URLs to the originals into a
  # single distributable file. The within-dataset grouping property is
  # preserved (two synthetics from the same seed have the same hash) so
  # downstream users can still group, deduplicate, or analyze by seed.
  #
  # The raw seed share_id is preserved in an internal-only manifest at
  # INTERNAL_MANIFEST (inside the do_not_distribute_or_publish folder).
  # That folder is NOT part of the public release. It exists for our own
  # audit, reproducibility checks, and any reviewer request to verify
  # provenance.
  # ──────────────────────────────────────────────────────────────────────
  new_share_id   <- UUIDgenerate()
  raw_template   <- input_data$share_id %||% NA_character_
  template_hash  <- if (is.na(raw_template)) NA_character_ else
                    digest(raw_template, algo = "sha256", serialize = FALSE)

  result$share_id          <- new_share_id
  result$url               <- paste0("https://chatgpt.com/share/",
                                     new_share_id)
  result$template_share_id <- template_hash

  # Append to internal manifest. Each row records the raw seed ID so we
  # retain full traceability privately.
  write.table(
    data.frame(synthetic_share_id = new_share_id,
               template_hash      = template_hash,
               raw_template_id    = raw_template,
               generated_at       = format(Sys.time(), "%Y-%m-%dT%H:%M:%SZ",
                                           tz = "UTC"),
               stringsAsFactors   = FALSE),
    INTERNAL_MANIFEST,
    sep = ",", row.names = FALSE, col.names = FALSE,
    append = TRUE, qmethod = "double"
  )

  # Save output -- filename derives from the canonical share_id, so filename
  # UUID and JSON share_id are guaranteed equal.
  out_file <- file.path(savePth,
                        sprintf("synthetic_%s_chatGPT.json", new_share_id))
  write_json(result, out_file, pretty = TRUE, auto_unbox = TRUE)
  cat(sprintf("        Saved: %s\n", basename(out_file)))
  cat(sprintf("        share_id: %s   template_hash: %s\n\n",
              new_share_id, substr(template_hash, 1, 12)))

  # Rate-limit courtesy pause
  if (i < length(convos)) Sys.sleep(1)
}

cat("Done. All synthetic conversations saved to:\n", savePth, "\n")
