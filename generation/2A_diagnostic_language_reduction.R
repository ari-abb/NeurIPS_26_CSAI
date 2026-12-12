#' Language check on the conversations
#' Need to use English only among the synthetic data conversations
#' Apr 28, 2026
#'
#'

# libs
library(cld3)  
library(jsonlite)

# Path
savePth <- 'workshop-submission/data'

# Load conversations
tmpSynthetic <- list.files(path = 'synthetic_conversations',
                  full.names = T)
syntheticConversations <- lapply(tmpSynthetic, fromJSON)

# Evaluate only the messages
diagnosticsList <- list()
for(i in 1:length(syntheticConversations)){
  print(i)
  x <- syntheticConversations[[i]]$messages
  x <- subset(x, x$role=='user')
  langs <- detect_language(paste(x$text, collapse = ' '))
  conversationsNchar <- sum(nchar(x$text))
  
  # Use the filename UUID, not the internal share_id field. The internal
  # share_id is the original scraped-conversation ID; the filename UUID is
  # what every other script in the pipeline uses to identify files.
  filename_uuid <- sub("^synthetic_(.*)_chatGPT\\.json$", "\\1",
                       basename(tmpSynthetic[i]))
  
  diagnosticsList[[i]] <- data.frame(share_id = filename_uuid,
                                     template_share_id = syntheticConversations[[i]]$template_share_id,
                                     language_detected = langs[1],
                                     user_nchars = conversationsNchar)
}
dfSynthetic <- do.call(rbind, diagnosticsList)

# Tally
table(dfSynthetic$language_detected)
proportions(table(dfSynthetic$language_detected))

# nchar
plot(density(dfSynthetic$user_nchars))
summary(dfSynthetic$user_nchars)

# Save
write.csv(dfSynthetic, paste0(savePth, '/synthetic_conversations.csv'), row.names = F)


# End
