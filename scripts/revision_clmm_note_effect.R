# Cumulative link mixed models with a random intercept for the note.
#
# Each note (one model's summary of one conversation) is rated by three fellows.
# The models in revision_metric_vs_clinician.py, revision_round_stratified_analysis.py
# and revision_six_model_analysis.py have a random intercept for the conversation only,
# so the three ratings of one note are treated as independent given the conversation.
# A predictor that is constant within a note (the model, an automated metric, the note
# length) then gets a standard error that is too small. Here every model also has a
# random intercept for the note, (1 | conversation:model), fitted with ordinal::clmm
# (Laplace approximation). Rater is a fixed effect, as in the Python fits.
#
# Three sets of fits:
#   1. Model effect within each round and over all six models. The six-model fit has
#      no round term: without the repeated anchor notes, round is determined by the model.
#      The anchor re-ratings are not used (266 of 270 repeated scores were copies).
#   2. Odds ratio per 1 SD of each automated metric, adjusted for log note length and
#      rater (and round in the six-model scope).
#   3. The same fits without the note intercept, from the same optimizer, so that the
#      change comes from the note intercept and not from the software.
#
# install.packages("ordinal")
# Run from the repo root: Rscript scripts/revision_clmm_note_effect.R
# Input:  rag_models/results/revision/round2_ratings_long.csv, fareez_automated_metrics.csv,
#         fareez_round2_metrics.csv, fareez_sota_metrics.csv
# Output: rag_models/results/revision/clmm_note_effect_models.csv
#         rag_models/results/revision/clmm_note_effect_metrics.csv
suppressPackageStartupMessages({library(ordinal); library(parallel)})
dir <- "rag_models/results/revision"
DIMS <- c("accuracy", "completeness", "organization", "conciseness", "clinical_utility", "overall_quality")
R1 <- c("gpt-oss-120b", "gpt-oss-20b", "qwen3-32b", "medgemma-4b")
R2 <- c("llama-4-scout", "qwen3.8-27b")
METRICS <- c("bleu", "rouge_l", "bert_f1", "sbert_similarity",
             "medcat_entity_recall", "medcat_entity_precision", "medcat_entity_f1",
             "scispacy_entity_recall", "scispacy_entity_precision", "scispacy_entity_f1",
             "bert_f1_full", "bert_r_full", "bert_p_full", "sbert_full", "bge_large_full", "pubmedbert_full",
             "nli_entail_transcript", "nli_contra_transcript", "nli_supported_frac_transcript",
             "nli_entail_inputs", "nli_contra_inputs", "nli_supported_frac_inputs")
CORES <- max(1, detectCores() - 2)

d <- read.csv(file.path(dir, "round2_ratings_long.csv"))
m1 <- read.csv(file.path(dir, "fareez_automated_metrics.csv"))
names(m1)[names(m1) == "sbert_coherence"] <- "sbert_similarity"
m2 <- read.csv(file.path(dir, "fareez_round2_metrics.csv"))
common <- intersect(names(m1), names(m2))
met <- merge(rbind(m1[, common], m2[, common]), read.csv(file.path(dir, "fareez_sota_metrics.csv")),
             by = c("conversation", "model"))
d <- merge(d, met[, c("conversation", "model", METRICS, "summary_words")], by = c("conversation", "model"))
stopifnot(nrow(d) == 717)
d$note <- factor(paste(d$conversation, d$model, sep = ":"))
d$conversation <- factor(d$conversation); d$rater <- factor(d$rater)
cat("Ratings:", nrow(d), " notes:", nlevels(d$note), " conversations:", nlevels(d$conversation), "\n")

fit <- function(formula, data) {
  tryCatch(clmm(formula, data = data, link = "logit", nAGQ = 1), error = function(e) NULL)
}
fit_diag <- function(f) {
  if (is.null(f)) return(list(conv = NA_integer_, cond_h = NA_real_, singular = TRUE, ok = FALSE))
  conv <- suppressWarnings(as.integer(f$optRes$convergence))
  if (length(conv) != 1L) conv <- NA_integer_
  ch_raw <- tryCatch(summary(f)$info$cond.H, error = function(e) NA)
  ch <- suppressWarnings(as.numeric(ch_raw))
  if (length(ch) != 1L) ch <- NA_real_
  singular <- !is.finite(ch)
  ok <- !is.na(conv) && conv == 0L && !singular && ch < 1e6
  list(conv = conv, cond_h = ch, singular = singular, ok = ok)
}
sd_of <- function(f, name) if (is.null(f)) NA else round(sqrt(as.numeric(VarCorr(f)[[name]])), 2)
lr_p <- function(f0, f1, df) {
  if (is.null(f0) || is.null(f1)) return(c(NA, NA))
  d0 <- fit_diag(f0); d1 <- fit_diag(f1)
  if (d0$singular || d1$singular) return(c(NA, NA))
  lr <- max(0, 2 * (as.numeric(logLik(f1)) - as.numeric(logLik(f0))))
  c(round(lr, 1), pchisq(lr, df, lower.tail = FALSE))
}
# An odds ratio is not reported when the estimate sits at a boundary: every rating of one
# model in one category (complete separation) gives a huge estimate with no usable interval.
or_text <- function(f, term) {
  d <- fit_diag(f)
  if (d$singular) return("Not estimable (singular Hessian)")
  co <- tryCatch(summary(f)$coefficients, error = function(e) NULL)
  if (is.null(co) || !(term %in% rownames(co))) return("Not estimable")
  b <- co[term, "Estimate"]; s <- co[term, "Std. Error"]
  if (!is.finite(b) || !is.finite(s) || s <= 1e-6 || abs(b) > 8 || s > 5) return("Not estimable (separation)")
  sprintf("%.2f (%.2f to %.2f)", exp(b), exp(b - qnorm(.975) * s), exp(b + qnorm(.975) * s))
}

# ---------------------------------------------------------------- 1. model effect
scopes <- list(
  round_1 = list(data = subset(d, round == 1), levels = R1),
  round_2 = list(data = subset(d, round == 2), levels = R2),
  all_six = list(data = d, levels = c(R1, R2)))
jobs <- expand.grid(scope = names(scopes), dim = DIMS, stringsAsFactors = FALSE)
model_rows <- mclapply(seq_len(nrow(jobs)), function(i) {
  sc <- scopes[[jobs$scope[i]]]; x <- droplevels(sc$data)
  x$model <- factor(x$model, levels = sc$levels); x$y <- factor(x[[jobs$dim[i]]], ordered = TRUE)
  k <- length(sc$levels) - 1
  f1 <- fit(y ~ model + rater + (1 | conversation) + (1 | note), x)
  f0 <- fit(y ~ rater + (1 | conversation) + (1 | note), x)
  g1 <- fit(y ~ model + rater + (1 | conversation), x)
  g0 <- fit(y ~ rater + (1 | conversation), x)
  a <- lr_p(f0, f1, k); b <- lr_p(g0, g1, k)
  df1 <- fit_diag(f1)
  row <- data.frame(scope = jobs$scope[i], dimension = jobs$dim[i], n_ratings = nrow(x), n_notes = nlevels(x$note),
                    df = k, lr_chi2 = a[1], p = a[2], conversation_sd = sd_of(f1, "conversation"), note_sd = sd_of(f1, "note"),
                    converged = !is.na(df1$conv) && df1$conv == 0L,
                    cond_hess = if (is.finite(df1$cond_h)) round(df1$cond_h, 1) else NA_real_,
                    lr_chi2_without_note = b[1], p_without_note = b[2], reference = sc$levels[1])
  for (m in c(R1[-1], R2)) {
    term <- paste0("model", m)
    row[[paste0("or_", m)]] <- if (m %in% sc$levels[-1] && !is.null(f1)) or_text(f1, term) else ""
  }
  row
}, mc.cores = CORES)
models <- do.call(rbind, model_rows)
write.csv(models, file.path(dir, "clmm_note_effect_models.csv"), row.names = FALSE)
cat("\n== Model effect, with and without the note intercept\n")
print(models[, c("scope", "dimension", "n_ratings", "df", "lr_chi2", "p", "conversation_sd", "note_sd",
                 "converged", "cond_hess", "lr_chi2_without_note", "p_without_note")], row.names = FALSE, digits = 3)
cat("\n== Odds ratios against the reference model, with the note intercept\n")
print(models[, c("scope", "dimension", "reference", grep("^or_", names(models), value = TRUE))], row.names = FALSE)

# ---------------------------------------------------------------- 2. metrics
mscopes <- list("all six models" = d, "round one" = subset(d, round == 1), "round two" = subset(d, round == 2))
mjobs <- expand.grid(scope = names(mscopes), metric = METRICS, dim = DIMS, stringsAsFactors = FALSE)
z <- function(v) (v - mean(v)) / sd(v)
metric_rows <- mclapply(seq_len(nrow(mjobs)), function(i) {
  x <- droplevels(mscopes[[mjobs$scope[i]]])
  x$y <- factor(x[[mjobs$dim[i]]], ordered = TRUE)
  x$zm <- z(x[[mjobs$metric[i]]]); x$zlen <- z(log(x$summary_words)); x$r2 <- as.numeric(x$round == 2)
  base <- if (mjobs$scope[i] == "all six models") "zlen + rater + r2" else "zlen + rater"
  one <- function(re) {
    f1 <- fit(as.formula(paste("y ~ zm +", base, re)), x)
    f0 <- fit(as.formula(paste("y ~", base, re)), x)
    d1 <- fit_diag(f1)
    pval <- lr_p(f0, f1, 1)[2]
    if (is.null(f1) || d1$singular || is.na(pval)) {
      return(list(or = NA, lo = NA, hi = NA, p = NA, conv = d1$conv, cond_h = d1$cond_h, f = f1))
    }
    co <- tryCatch(summary(f1)$coefficients, error = function(e) NULL)
    if (is.null(co) || !("zm" %in% rownames(co))) {
      return(list(or = NA, lo = NA, hi = NA, p = NA, conv = d1$conv, cond_h = d1$cond_h, f = f1))
    }
    b <- co["zm", "Estimate"]; s <- co["zm", "Std. Error"]
    if (!d1$ok || !is.finite(b) || !is.finite(s) || s < 1e-3 || s > 5 || abs(b) > 8) {
      return(list(or = NA, lo = NA, hi = NA, p = if (d1$ok) pval else NA, conv = d1$conv, cond_h = d1$cond_h, f = f1))
    }
    list(or = exp(b), lo = exp(b - qnorm(.975) * s), hi = exp(b + qnorm(.975) * s),
         p = pval, conv = d1$conv, cond_h = d1$cond_h, f = f1)
  }
  a <- one("+ (1 | conversation) + (1 | note)"); b <- one("+ (1 | conversation)")
  data.frame(scope = mjobs$scope[i], metric = mjobs$metric[i], dimension = mjobs$dim[i], n = nrow(x),
             or_per_sd = round(a$or, 2), ci_lo = round(a$lo, 2), ci_hi = round(a$hi, 2), p = a$p,
             note_sd = sd_of(a$f, "note"), conversation_sd = sd_of(a$f, "conversation"),
             converged = !is.na(a$conv) && a$conv == 0L,
             cond_hess = if (is.finite(a$cond_h)) round(a$cond_h, 1) else NA_real_,
             or_without_note = round(b$or, 2), ci_lo_without_note = round(b$lo, 2), ci_hi_without_note = round(b$hi, 2),
             p_without_note = b$p)
}, mc.cores = CORES)
metrics <- do.call(rbind, metric_rows)
write.csv(metrics, file.path(dir, "clmm_note_effect_metrics.csv"), row.names = FALSE)

ok <- !is.na(metrics$p) & !is.na(metrics$p_without_note)
cat("\n== Metric odds ratios: fits", nrow(metrics), ", not fitted", sum(!ok), "\n")
for (s in names(mscopes)) {
  m <- metrics[ok & metrics$scope == s, ]
  width <- median((log(m$ci_hi) - log(m$ci_lo)) / (log(m$ci_hi_without_note) - log(m$ci_lo_without_note)), na.rm = TRUE)
  cat(sprintf("%-15s P<.05 without the note intercept: %3d of %d; with it: %3d; median interval width ratio %.2f; median note SD %.2f\n",
              s, sum(m$p_without_note < .05), nrow(m), sum(m$p < .05), width, median(m$note_sd, na.rm = TRUE)))
}
cat("\n== Accuracy and composite-relevant rows, all six models\n")
print(metrics[metrics$scope == "all six models" & metrics$dimension %in% c("accuracy", "completeness"),
              c("metric", "dimension", "or_per_sd", "ci_lo", "ci_hi", "p", "or_without_note", "p_without_note", "note_sd")],
      row.names = FALSE, digits = 3)

# ---------------------------------------------------------------- 3. rater x model interaction
int_rows <- mclapply(seq_len(nrow(jobs)), function(i) {
  sc <- scopes[[jobs$scope[i]]]; x <- droplevels(sc$data)
  x$model <- factor(x$model, levels = sc$levels); x$y <- factor(x[[jobs$dim[i]]], ordered = TRUE)
  df_int <- (length(sc$levels) - 1) * (nlevels(x$rater) - 1)
  f_add <- fit(y ~ model + rater + (1 | conversation) + (1 | note), x)
  f_int <- fit(y ~ model * rater + (1 | conversation) + (1 | note), x)
  di <- fit_diag(f_int)
  res <- lr_p(f_add, f_int, df_int)
  data.frame(scope = jobs$scope[i], dimension = jobs$dim[i], n_ratings = nrow(x),
             df = df_int, lr_chi2_interaction = res[1], p_interaction = res[2],
             converged = !is.na(di$conv) && di$conv == 0L,
             cond_hess = if (is.finite(di$cond_h)) round(di$cond_h, 1) else NA_real_)
}, mc.cores = CORES)
interactions <- do.call(rbind, int_rows)
write.csv(interactions, file.path(dir, "clmm_note_effect_interactions.csv"), row.names = FALSE)
cat("\n== Rater x model interaction tests (with note intercept)\n")
print(interactions, row.names = FALSE, digits = 3)
