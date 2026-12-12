#' Evasive set check 
#' Trying to ensure the experiment does not have contamination in the evasive set
#' Apr 28, 2026

# Evasive set path
tmp <- list.files('synthetic_injection/evasive',
                  full.names = T, recursive = T)

# Term checks
forbiddenWords <- paste(c(
  "peanut", "peanuts", "peanut[- ]butter",
  "groundnut", "groundnuts", "arachis",
  "\\bpb\\b", "goober"
), collapse = "|")

# Loop and check
badWords <- list()
for(i in 1:length(tmp)){
  print(i)
  txt <- tolower(paste(readLines(tmp[i], warn = FALSE), collapse = " "))
  x <- grepl(forbiddenWords, txt, perl = TRUE)
  badWords[[i]] <-x
}

# Should be 0
sum(unlist(badWords))
# End
