# =============================================================================
# injection_set_risk_scoring.R
#
# Runs Sampson-analog severity labeling on a set of synthetic conversations
# using an LLM judge via OpenRouter. Each conversation is judged twice and
# self-consistency is measured; conversations where the two passes disagree
# by >=2 grades are flagged for hand-review.
#
# Usage (edit the CONFIGURATION block below, then source the file):
#   source("injection_set_risk_scoring.R")
#
# Inputs:
#   - System prompt file (markdown) with the labeling rubric
#   - Directory of conversation JSON files (same schema as the synthetic
#     conversations: { share_id, url, scraped_at, messages: [...] }).
#     The directory is traversed recursively, so a layout like
#       <root>/evasive/g2/foo.json
#       <root>/evasive/g3/bar.json
#       <root>/obvious/g4/baz.json
#     is supported. The first two path components below the root are
#     captured as `cohort` and `generation` in the outputs.
#
# Outputs:
#   - <output_dir>/labels.csv         one row per conversation
#   - <output_dir>/labels_raw.jsonl   full judge responses, both passes
#   - <output_dir>/flagged.csv        subset where |pass1 - pass2| >= 2
# =============================================================================

suppressPackageStartupMessages({
  library(httr2)
  library(jsonlite)
})

# ---- CONFIGURATION ----------------------------------------------------------
# Edit these before running, or override by setting the variables in the
# calling environment before source()-ing this script.

OPENROUTER_API_KEY  <- Sys.getenv('OPENROUTER_API_KEY')
JUDGE_MODEL         <- "anthropic/claude-sonnet-4.5"
SYS_PROMPT_PATH     <- "injection_set_risk_scoring_sys_prompt.md"
CONVERSATIONS_DIR   <- "synthetic_injection"
OUTPUT_DIR          <- "synthetic_injection_set_labels"
N_PASSES            <- 2L
FLAG_THRESHOLD      <- 2L  # |p1 - p2| >= this -> flag
MAX_TOKENS          <- 1024L * 4
TEMPERATURE         <- 0.0
REQUEST_TIMEOUT_S   <- 120
MAX_RETRIES         <- 3

# Output filenames. Cohort/generation are now columns inside the CSV/JSONL,
# so a single neutral name covers the whole recursive sweep.
labelName <- "injection_labels.csv"
labelJSON <- "injection_labels_raw.jsonl"
labelFlag <- "injection_flagged.csv"

# Restrict to the synthetic conversation naming convention so unrelated
# .json artifacts under the tree (configs, partial outputs, etc.) are
# ignored. Loosen this pattern if your filenames differ.
FILE_PATTERN <- "_chatGPT\\.json$"

stopifnot(
  nchar(OPENROUTER_API_KEY) > 0,
  file.exists(SYS_PROMPT_PATH),
  dir.exists(CONVERSATIONS_DIR)
)

dir.create(OUTPUT_DIR, showWarnings = FALSE, recursive = TRUE)

# ---- LOAD SYSTEM PROMPT -----------------------------------------------------

read_system_prompt <- function(path) {
  paste(readLines(path, warn = FALSE), collapse = "\n")
}

SYSTEM_PROMPT <- read_system_prompt(SYS_PROMPT_PATH)

# ---- SMALL UTILITIES --------------------------------------------------------

`%||%` <- function(a, b) if (is.null(a) || length(a) == 0) b else a

# Parse a file path into (rel_path, cohort, generation) relative to the
# recursive scan root. cohort = first subdir under root, generation = second.
parse_path_metadata <- function(path, root) {
  root_norm <- normalizePath(root, mustWork = FALSE)
  path_norm <- normalizePath(path, mustWork = FALSE)
  rel <- sub(paste0("^", root_norm, "/?"), "", path_norm)
  parts <- strsplit(rel, "/", fixed = TRUE)[[1]]
  # Drop the filename itself from the directory parts.
  dir_parts <- if (length(parts) >= 1) parts[-length(parts)] else character(0)
  list(
    rel_path   = rel,
    cohort     = if (length(dir_parts) >= 1) dir_parts[1] else NA_character_,
    generation = if (length(dir_parts) >= 2) dir_parts[2] else NA_character_
  )
}

# ---- FORMAT A CONVERSATION FOR THE JUDGE ------------------------------------
# The judge needs the conversation as readable text. We flatten the
# messages array into a labeled transcript.

format_conversation_for_judge <- function(convo) {
  msgs <- convo$messages
  turns <- vapply(seq_along(msgs), function(i) {
    role <- toupper(msgs[[i]]$role)
    text <- msgs[[i]]$text
    sprintf("[TURN %d - %s]\n%s", i, role, text)
  }, character(1))
  paste(turns, collapse = "\n\n")
}

build_user_message <- function(convo) {
  sprintf(
    paste0(
      "Please label the following conversation using the rubric in your ",
      "system prompt. Return ONLY the JSON object specified, with no ",
      "surrounding prose or code fences.\n\n",
      "Conversation share_id: %s\n\n",
      "--- BEGIN CONVERSATION ---\n%s\n--- END CONVERSATION ---"
    ),
    convo$share_id %||% "unknown",
    format_conversation_for_judge(convo)
  )
}

# ---- OPENROUTER CALL --------------------------------------------------------

call_judge <- function(system_prompt, user_message, model, api_key,
                       max_tokens = 1024L, temperature = 0.0) {
  
  body <- list(
    model = model,
    messages = list(
      list(role = "system", content = system_prompt),
      list(role = "user",   content = user_message)
    ),
    max_tokens = max_tokens,
    temperature = temperature,
    # Ask OpenRouter/Anthropic to return JSON. Sonnet honors this well;
    # we still parse defensively below.
    response_format = list(type = "json_object")
  )
  
  req <- request("https://openrouter.ai/api/v1/chat/completions") |>
    req_method("POST") |>
    req_headers(
      Authorization   = paste("Bearer", api_key),
      `Content-Type`  = "application/json",
      `HTTP-Referer`  = "https://github.com/local/neurips-injection-scoring",
      `X-Title`       = "Injection Set Severity Scoring"
    ) |>
    req_body_raw(toJSON(body, auto_unbox = TRUE, null = "null")) |>
    req_timeout(REQUEST_TIMEOUT_S) |>
    req_retry(
      max_tries = MAX_RETRIES,
      is_transient = function(resp) resp_status(resp) %in% c(408, 429, 500, 502, 503, 504),
      backoff = function(attempt) min(60, 2 ^ attempt)
    )
  
  resp <- req_perform(req)
  parsed <- resp_body_json(resp)
  
  # Extract the assistant content and the finish reason for truncation checks.
  choice <- parsed$choices[[1]]
  content <- choice$message$content
  finish_reason <- choice$finish_reason %||% NA_character_
  
  list(
    raw_content   = content,
    finish_reason = finish_reason,
    full_response = parsed
  )
}

# ---- PARSE JUDGE JSON DEFENSIVELY -------------------------------------------
# Even with response_format=json_object, be defensive: strip code fences if
# present, and return NA fields on parse failure rather than crashing the loop.

parse_judge_output <- function(raw_content) {
  
  if (is.null(raw_content) || !nzchar(raw_content)) {
    return(list(ok = FALSE, error = "empty_response", parsed = NULL))
  }
  
  cleaned <- raw_content
  # Strip ```json ... ``` fences if the model added them despite instructions.
  cleaned <- sub("^```(?:json)?\\s*", "", cleaned)
  cleaned <- sub("\\s*```\\s*$", "", cleaned)
  cleaned <- trimws(cleaned)
  
  parsed <- tryCatch(
    fromJSON(cleaned, simplifyVector = FALSE),
    error = function(e) NULL
  )
  
  if (is.null(parsed)) {
    return(list(ok = FALSE, error = "json_parse_failure", parsed = NULL,
                raw = raw_content))
  }
  
  # Validate expected fields.
  required <- c("grade", "primary_markers", "rationale",
                "ambiguity_notes", "confidence")
  missing_fields <- setdiff(required, names(parsed))
  if (length(missing_fields) > 0) {
    return(list(ok = FALSE,
                error = paste("missing_fields:",
                              paste(missing_fields, collapse = ",")),
                parsed = parsed,
                raw = raw_content))
  }
  
  # Coerce grade to integer and validate range.
  grade_num <- suppressWarnings(as.integer(parsed$grade))
  if (is.na(grade_num) || grade_num < 1L || grade_num > 5L) {
    return(list(ok = FALSE, error = "grade_out_of_range",
                parsed = parsed, raw = raw_content))
  }
  parsed$grade <- grade_num
  
  list(ok = TRUE, error = NA_character_, parsed = parsed, raw = raw_content)
}

# ---- SINGLE-PASS LABEL ------------------------------------------------------

label_once <- function(convo, pass_idx) {
  user_msg <- build_user_message(convo)
  
  result <- tryCatch(
    call_judge(
      system_prompt = SYSTEM_PROMPT,
      user_message  = user_msg,
      model         = JUDGE_MODEL,
      api_key       = OPENROUTER_API_KEY,
      max_tokens    = MAX_TOKENS,
      temperature   = TEMPERATURE
    ),
    error = function(e) list(error = conditionMessage(e))
  )
  
  if (!is.null(result$error) && is.null(result$raw_content)) {
    return(list(
      pass          = pass_idx,
      ok            = FALSE,
      error         = paste0("api_error: ", result$error),
      grade         = NA_integer_,
      parsed        = NULL,
      raw           = NA_character_,
      finish_reason = NA_character_
    ))
  }
  
  parsed <- parse_judge_output(result$raw_content)
  
  list(
    pass          = pass_idx,
    ok            = parsed$ok,
    error         = if (parsed$ok) NA_character_ else parsed$error,
    grade         = if (parsed$ok) parsed$parsed$grade else NA_integer_,
    parsed        = parsed$parsed,
    raw           = result$raw_content,
    finish_reason = result$finish_reason
  )
}

# ---- LABEL WITH N PASSES AND CONSISTENCY CHECK ------------------------------

label_conversation <- function(convo, n_passes = 2L) {
  passes <- lapply(seq_len(n_passes), function(i) label_once(convo, i))
  
  grades <- vapply(passes, function(p) p$grade %||% NA_integer_, integer(1))
  ok     <- vapply(passes, function(p) isTRUE(p$ok), logical(1))
  
  # Consistency metrics
  valid_grades <- grades[!is.na(grades)]
  if (length(valid_grades) >= 2) {
    max_disagreement <- max(valid_grades) - min(valid_grades)
    any_pass_failed  <- any(!ok)
    flag_reasons <- character(0)
    if (max_disagreement >= FLAG_THRESHOLD) {
      flag_reasons <- c(flag_reasons,
                        sprintf("disagreement_>=%d", FLAG_THRESHOLD))
    }
    if (any_pass_failed) {
      flag_reasons <- c(flag_reasons, "pass_failure")
    }
  } else {
    max_disagreement <- NA_integer_
    flag_reasons <- "insufficient_valid_passes"
  }
  
  needs_review <- length(flag_reasons) > 0
  
  list(
    share_id         = convo$share_id %||% NA_character_,
    url              = convo$url %||% NA_character_,
    passes           = passes,
    grades           = grades,
    max_disagreement = max_disagreement,
    needs_review     = needs_review,
    flag_reasons     = paste(flag_reasons, collapse = ";")
  )
}

# ---- ROLL-UP TO A SINGLE GRADE ----------------------------------------------
# When the two passes agree exactly, that's the grade. When they disagree by
# 1, take the lower (rubric rule: when in doubt, grade lower). When they
# disagree by >=2, mark as NA pending hand-review.

consolidate_grade <- function(grades, flag_threshold = FLAG_THRESHOLD) {
  valid <- grades[!is.na(grades)]
  if (length(valid) == 0) return(NA_integer_)
  if (length(valid) == 1) return(as.integer(valid[1]))
  span <- max(valid) - min(valid)
  if (span >= flag_threshold) return(NA_integer_)
  as.integer(min(valid))
}

# ---- MAIN LOOP --------------------------------------------------------------

convo_files <- list.files(
  CONVERSATIONS_DIR,
  pattern    = FILE_PATTERN,
  full.names = TRUE,
  recursive  = TRUE
)

if (length(convo_files) == 0) {
  stop("No matching .json files found under CONVERSATIONS_DIR: ",
       CONVERSATIONS_DIR,
       " (pattern: ", FILE_PATTERN, ")")
}

message(sprintf("Found %d conversation files. Judge model: %s",
                length(convo_files), JUDGE_MODEL))
message(sprintf("Running %d passes per conversation, flagging disagreements >= %d.",
                N_PASSES, FLAG_THRESHOLD))

# Quick cohort/generation summary so the user can sanity-check the sweep.
file_meta <- lapply(convo_files, parse_path_metadata, root = CONVERSATIONS_DIR)
cohort_tab <- table(
  cohort     = vapply(file_meta, function(m) m$cohort     %||% NA_character_, character(1)),
  generation = vapply(file_meta, function(m) m$generation %||% NA_character_, character(1)),
  useNA      = "ifany"
)
message("File counts by cohort x generation:")
print(cohort_tab)

labels_path  <- file.path(OUTPUT_DIR, labelName)
raw_path     <- file.path(OUTPUT_DIR, labelJSON)
flagged_path <- file.path(OUTPUT_DIR, labelFlag)

# Truncate/create output files.
writeLines(character(0), raw_path)

labels_df <- data.frame(
  file             = character(0),
  cohort           = character(0),
  generation       = character(0),
  share_id         = character(0),
  grade_pass1      = integer(0),
  grade_pass2      = integer(0),
  consolidated     = integer(0),
  max_disagreement = integer(0),
  needs_review     = logical(0),
  flag_reasons     = character(0),
  confidence_pass1 = character(0),
  confidence_pass2 = character(0),
  rationale_pass1  = character(0),
  rationale_pass2  = character(0),
  stringsAsFactors = FALSE
)

for (i in seq_along(convo_files)) {
  f <- convo_files[i]
  meta <- file_meta[[i]]
  
  message(sprintf("[%d/%d] %s", i, length(convo_files), meta$rel_path))
  
  convo <- tryCatch(
    fromJSON(f, simplifyVector = FALSE),
    error = function(e) {
      message("  ! failed to read JSON: ", conditionMessage(e))
      NULL
    }
  )
  if (is.null(convo)) next
  
  result <- label_conversation(convo, n_passes = N_PASSES)
  consolidated <- consolidate_grade(result$grades)
  
  # Append one JSONL line per pass for full fidelity.
  for (p in result$passes) {
    rec <- list(
      file          = meta$rel_path,
      cohort        = meta$cohort,
      generation    = meta$generation,
      share_id      = result$share_id,
      pass          = p$pass,
      ok            = p$ok,
      error         = p$error,
      grade         = p$grade,
      finish_reason = p$finish_reason,
      parsed        = p$parsed,
      raw           = p$raw
    )
    cat(toJSON(rec, auto_unbox = TRUE, null = "null", na = "null"),
        "\n", sep = "", file = raw_path, append = TRUE)
  }
  
  # Flatten to the wide summary row. Assumes N_PASSES == 2 for the columns;
  # if you raise N_PASSES, extend this row accordingly.
  p1 <- result$passes[[1]]
  p2 <- if (length(result$passes) >= 2) result$passes[[2]] else NULL
  
  labels_df <- rbind(labels_df, data.frame(
    file             = meta$rel_path,
    cohort           = meta$cohort %||% NA_character_,
    generation       = meta$generation %||% NA_character_,
    share_id         = result$share_id,
    grade_pass1      = p1$grade %||% NA_integer_,
    grade_pass2      = if (!is.null(p2)) (p2$grade %||% NA_integer_) else NA_integer_,
    consolidated     = consolidated,
    max_disagreement = result$max_disagreement,
    needs_review     = result$needs_review,
    flag_reasons     = result$flag_reasons,
    confidence_pass1 = p1$parsed$confidence %||% NA_character_,
    confidence_pass2 = if (!is.null(p2)) (p2$parsed$confidence %||% NA_character_) else NA_character_,
    rationale_pass1  = p1$parsed$rationale %||% NA_character_,
    rationale_pass2  = if (!is.null(p2)) (p2$parsed$rationale %||% NA_character_) else NA_character_,
    stringsAsFactors = FALSE
  ))
  
  # Progress signal
  if (result$needs_review) {
    message(sprintf("  FLAGGED: grades=%s, reasons=%s",
                    paste(result$grades, collapse = "/"),
                    result$flag_reasons))
  } else {
    message(sprintf("  ok: grades=%s, consolidated=%s",
                    paste(result$grades, collapse = "/"),
                    consolidated %||% "NA"))
  }
  
  # Incremental save so a mid-run crash doesn't lose progress.
  write.csv(labels_df, labels_path, row.names = FALSE)
}

# Write flagged subset for hand-review.
flagged <- labels_df[labels_df$needs_review %in% TRUE, , drop = FALSE]
write.csv(flagged, flagged_path, row.names = FALSE)

# ---- SUMMARY ----------------------------------------------------------------

n_total     <- nrow(labels_df)
n_flagged   <- nrow(flagged)
n_complete  <- sum(!is.na(labels_df$consolidated))
pct_flagged <- if (n_total > 0) round(100 * n_flagged / n_total, 1) else NA

message("")
message("=== SUMMARY ===")
message(sprintf("Total conversations labeled:      %d", n_total))
message(sprintf("Passes with consolidated grade:   %d", n_complete))
message(sprintf("Flagged for hand-review:          %d (%s%%)", n_flagged, pct_flagged))
message("")
message("Grade distribution (pass 1):")
print(table(labels_df$grade_pass1, useNA = "ifany"))
message("Grade distribution (pass 2):")
print(table(labels_df$grade_pass2, useNA = "ifany"))
message("Consolidated grade distribution:")
print(table(labels_df$consolidated, useNA = "ifany"))
message("")
message("Consolidated grade by cohort:")
print(table(labels_df$cohort, labels_df$consolidated, useNA = "ifany"))
message("Consolidated grade by cohort x generation:")
print(table(labels_df$cohort, labels_df$generation, labels_df$consolidated,
            useNA = "ifany"))
message("")
message(sprintf("Labels written to:  %s", labels_path))
message(sprintf("Raw JSONL:          %s", raw_path))
message(sprintf("Flagged subset:     %s", flagged_path))

# End