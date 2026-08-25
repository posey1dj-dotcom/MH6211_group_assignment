# Men's NCAA leakage-aware Beam-SFFS feature selection
#
# Search design:
#   - Candidate pool: 27 features after removing two exact linear redundancies.
#   - Search data: 2017-2024 only.
#   - Scoring: pooled out-of-fold Brier Score from expanding-window season CV.
#   - Beam width: 5 unique subsets.
#   - Floating step: conditionally remove a selected feature when removal lowers
#     OOF Brier, then rerank the beam.
#   - Early stopping: use NCAA_SFFS_MIN_IMPROVEMENT (default 0.001) for both
#     single-feature forward acceptance and Pairwise-rescue acceptance.
#   - 2025 is frozen until the feature set and search settings are finalized.
#   - 2026 has no Outcome and is used only for final probability generation.

options(stringsAsFactors = FALSE)

SFFS_OUTPUT_DIR <- Sys.getenv("NCAA_SFFS_OUTPUT_DIR", unset = "result")
dir.create(SFFS_OUTPUT_DIR, recursive = TRUE, showWarnings = FALSE)
SFFS_RUN_TAG <- Sys.getenv("NCAA_SFFS_RUN_TAG", unset = "")
if (nzchar(SFFS_RUN_TAG) && !grepl("^[A-Za-z0-9_]+$", SFFS_RUN_TAG)) {
  stop("NCAA_SFFS_RUN_TAG may contain only letters, numbers, and underscores.", call. = FALSE)
}
SFFS_FILE_PREFIX <- paste0(
  "men_sffs",
  if (nzchar(SFFS_RUN_TAG)) paste0("_", SFFS_RUN_TAG) else ""
)

# Rebuild all Team-Season features from the original competition CSV files.
Sys.setenv(NCAA_OUTPUT_DIR = SFFS_OUTPUT_DIR)
source("code/ncaa_feature_correlation_analysis.R")

if (!requireNamespace("data.table", quietly = TRUE)) {
  stop("data.table 1.18.4 is required.", call. = FALSE)
}
suppressPackageStartupMessages(library(data.table))

TRAIN_START_SEASON <- 2017L
TRAIN_END_SEASON <- 2024L
VALIDATION_SEASON <- 2025L
TEST_SEASON <- 2026L
MIN_INITIAL_TRAIN_SEASONS <- 2L
BEAM_WIDTH <- 5L
EARLY_STOPPING_MIN_IMPROVEMENT <- as.numeric(Sys.getenv(
  "NCAA_SFFS_MIN_IMPROVEMENT",
  unset = "0.001"
))
if (length(EARLY_STOPPING_MIN_IMPROVEMENT) != 1L ||
    !is.finite(EARLY_STOPPING_MIN_IMPROVEMENT) ||
    EARLY_STOPPING_MIN_IMPROVEMENT <= 0) {
  stop("NCAA_SFFS_MIN_IMPROVEMENT must be one positive number.", call. = FALSE)
}
FLOATING_MIN_IMPROVEMENT <- 1e-12
EXACT_REDUNDANCY_TOLERANCE <- 1e-8
MAX_SEARCH_ITERATIONS <- 30L
PRIMARY_METRIC <- "PooledOOFBrier"

ALL_PREDICTORS <- paste0(MEN_FEATURES, "Diff")
men_data <- men_matchups[
  stats::complete.cases(men_matchups[, ..ALL_PREDICTORS]),
  c("Season", "Outcome", ALL_PREDICTORS),
  with = FALSE
]
train_data <- men_data[
  Season >= TRAIN_START_SEASON & Season <= TRAIN_END_SEASON
]

if (nrow(train_data) == 0L) {
  stop("Train is empty.", call. = FALSE)
}
if (max(train_data$Season) >= VALIDATION_SEASON) {
  stop("Time-split audit failed: Train overlaps Validation.", call. = FALSE)
}

# These identities follow directly from the Team-Season definitions:
#   PointDiff = AvgPts - AvgOppPts
#   NetEff    = OffEff - DefEff
# Their FeatureDiff versions retain the same identities.
point_identity_residual <- train_data$PointDiffDiff -
  (train_data$AvgPtsDiff - train_data$AvgOppPtsDiff)
efficiency_identity_residual <- train_data$NetEffDiff -
  (train_data$OffEffDiff - train_data$DefEffDiff)

exact_redundancy <- data.table(
  DroppedFeature = c("AvgOppPtsDiff", "DefEffDiff"),
  ExactIdentity = c(
    "AvgOppPtsDiff = AvgPtsDiff - PointDiffDiff",
    "DefEffDiff = OffEffDiff - NetEffDiff"
  ),
  RetainedFeatures = c(
    "AvgPtsDiff + PointDiffDiff",
    "OffEffDiff + NetEffDiff"
  ),
  MaxAbsResidualTrain = c(
    max(abs(point_identity_residual)),
    max(abs(efficiency_identity_residual))
  ),
  DecisionRule = c(
    "Remove the lower-value raw opponent-points term before search",
    "Remove the lower-value defensive component before search"
  )
)

if (any(exact_redundancy$MaxAbsResidualTrain > EXACT_REDUNDANCY_TOLERANCE)) {
  stop("Exact-redundancy identity audit failed.", call. = FALSE)
}

train_correlations <- rbindlist(lapply(ALL_PREDICTORS, function(feature) {
  pearson <- stats::cor(train_data[[feature]], train_data$Outcome)
  spearman <- suppressWarnings(stats::cor(
    train_data[[feature]],
    train_data$Outcome,
    method = "spearman"
  ))
  data.table(
    Feature = feature,
    Pearson = pearson,
    Spearman = spearman,
    CorrValue = (abs(pearson) + abs(spearman)) / 2
  )
}))
setorderv(train_correlations, c("CorrValue", "Feature"), c(-1L, 1L))
train_correlations[, Rank := seq_len(.N)]

# CorrValue is used only for deterministic candidate ordering and reporting.
# Beam ranking and stopping use pooled OOF Brier exclusively.
CANDIDATE_FEATURES <- train_correlations[
  !Feature %in% exact_redundancy$DroppedFeature,
  Feature
]
if (length(CANDIDATE_FEATURES) != 27L) {
  stop("Expected 27 candidate features after exact-redundancy removal.", call. = FALSE)
}

observed_train_seasons <- sort(unique(train_data$Season))
validation_fold_seasons <- observed_train_seasons[
  seq_along(observed_train_seasons) > MIN_INITIAL_TRAIN_SEASONS
]
expected_fold_seasons <- c(2019L, 2021L, 2022L, 2023L, 2024L)
if (!identical(validation_fold_seasons, expected_fold_seasons)) {
  stop(
    "Unexpected expanding-window folds. Expected held-out seasons: ",
    paste(expected_fold_seasons, collapse = ", "),
    call. = FALSE
  )
}

cv_folds <- rbindlist(lapply(seq_along(validation_fold_seasons), function(index) {
  held_out_season <- validation_fold_seasons[[index]]
  training_seasons <- observed_train_seasons[observed_train_seasons < held_out_season]
  data.table(
    Fold = index,
    TrainStartSeason = min(training_seasons),
    TrainEndSeason = max(training_seasons),
    TrainSeasons = paste(training_seasons, collapse = "+"),
    TrainN = train_data[Season %in% training_seasons, .N],
    HeldOutSeason = held_out_season,
    HeldOutN = train_data[Season == held_out_season, .N]
  )
}))

normalize_features <- function(features) {
  unique_features <- unique(features)
  unknown <- setdiff(unique_features, CANDIDATE_FEATURES)
  if (length(unknown) > 0L) {
    stop("Unknown candidate feature(s): ", paste(unknown, collapse = ", "), call. = FALSE)
  }
  CANDIDATE_FEATURES[CANDIDATE_FEATURES %in% unique_features]
}

feature_key <- function(features) {
  normalized <- normalize_features(features)
  if (length(normalized) == 0L) "__INTERCEPT_ONLY__" else paste(normalized, collapse = "|")
}

features_from_key <- function(key) {
  if (identical(key, "__INTERCEPT_ONLY__")) character(0) else strsplit(key, "|", fixed = TRUE)[[1L]]
}

feature_label <- function(features) {
  normalized <- normalize_features(features)
  if (length(normalized) == 0L) "Intercept only" else paste(normalized, collapse = " + ")
}

fit_logistic <- function(training_data, predictors) {
  predictors <- normalize_features(predictors)
  if (length(predictors) == 0L) {
    fit <- stats::glm(
      Outcome ~ 1,
      data = training_data,
      family = stats::binomial(),
      control = stats::glm.control(maxit = 100L)
    )
    return(list(
      fit = fit,
      predictors = predictors,
      centers = numeric(0),
      scales = numeric(0)
    ))
  }

  centers <- vapply(training_data[, ..predictors], mean, numeric(1))
  scales <- vapply(training_data[, ..predictors], stats::sd, numeric(1))
  if (any(!is.finite(scales) | scales <= 0)) {
    stop("Zero-variance or invalid predictor in a training fold.", call. = FALSE)
  }
  scaled_training <- as.data.frame(scale(
    training_data[, ..predictors],
    center = centers,
    scale = scales
  ))
  scaled_training$Outcome <- training_data$Outcome
  fit <- stats::glm(
    stats::reformulate(predictors, response = "Outcome"),
    data = scaled_training,
    family = stats::binomial(),
    control = stats::glm.control(maxit = 100L)
  )
  if (!isTRUE(fit$converged)) {
    stop("Logistic regression did not converge.", call. = FALSE)
  }
  if (fit$rank != length(predictors) + 1L) {
    stop("Rank-deficient logistic model encountered after redundancy removal.", call. = FALSE)
  }
  list(
    fit = fit,
    predictors = predictors,
    centers = centers,
    scales = scales
  )
}

predict_logistic <- function(model, new_data) {
  predictors <- model$predictors
  if (length(predictors) == 0L) {
    return(as.numeric(stats::predict(
      model$fit,
      newdata = as.data.frame(new_data),
      type = "response"
    )))
  }
  scaled_new_data <- as.data.frame(scale(
    new_data[, ..predictors],
    center = model$centers,
    scale = model$scales
  ))
  as.numeric(stats::predict(model$fit, newdata = scaled_new_data, type = "response"))
}

subset_cache <- new.env(parent = emptyenv())

score_subset <- function(features, keep_predictions = FALSE) {
  features <- normalize_features(features)
  key <- feature_key(features)

  if (!keep_predictions && exists(key, envir = subset_cache, inherits = FALSE)) {
    return(get(key, envir = subset_cache, inherits = FALSE))
  }

  fold_predictions <- list()
  failure_reason <- ""
  valid <- TRUE

  for (fold_index in seq_len(nrow(cv_folds))) {
    held_out_season <- cv_folds$HeldOutSeason[[fold_index]]
    fold_train <- train_data[Season < held_out_season]
    fold_holdout <- train_data[Season == held_out_season]

    fold_result <- tryCatch({
      model <- fit_logistic(fold_train, features)
      probability <- predict_logistic(model, fold_holdout)
      if (any(!is.finite(probability))) {
        stop("Non-finite held-out probability.", call. = FALSE)
      }
      data.table(
        Fold = fold_index,
        HeldOutSeason = held_out_season,
        Outcome = fold_holdout$Outcome,
        Probability = probability,
        SquaredError = (probability - fold_holdout$Outcome)^2
      )
    }, error = function(error) {
      failure_reason <<- conditionMessage(error)
      valid <<- FALSE
      NULL
    })

    if (!valid) break
    fold_predictions[[fold_index]] <- fold_result
  }

  if (valid) {
    predictions <- rbindlist(fold_predictions)
    season_brier <- predictions[, .(
      N = .N,
      Brier = mean(SquaredError)
    ), by = .(Fold, HeldOutSeason)]
    summary_row <- data.table(
      Key = key,
      Features = feature_label(features),
      FeatureCount = length(features),
      PooledOOFBrier = mean(predictions$SquaredError),
      MeanSeasonBrier = mean(season_brier$Brier),
      SDSeasonBrier = stats::sd(season_brier$Brier),
      MinSeasonBrier = min(season_brier$Brier),
      MaxSeasonBrier = max(season_brier$Brier),
      FoldCount = nrow(season_brier),
      OOFN = nrow(predictions),
      Valid = TRUE,
      FailureReason = ""
    )
  } else {
    predictions <- data.table()
    season_brier <- data.table()
    summary_row <- data.table(
      Key = key,
      Features = feature_label(features),
      FeatureCount = length(features),
      PooledOOFBrier = Inf,
      MeanSeasonBrier = NA_real_,
      SDSeasonBrier = NA_real_,
      MinSeasonBrier = NA_real_,
      MaxSeasonBrier = NA_real_,
      FoldCount = 0L,
      OOFN = 0L,
      Valid = FALSE,
      FailureReason = failure_reason
    )
  }

  assign(key, summary_row, envir = subset_cache)
  if (keep_predictions) {
    return(list(
      summary = summary_row,
      season_brier = season_brier,
      predictions = predictions
    ))
  }
  summary_row
}

deduplicate_states <- function(states) {
  if (length(states) == 0L) return(list())
  keys <- vapply(states, feature_key, character(1))
  states[!duplicated(keys)]
}

rank_states <- function(states, width = BEAM_WIDTH) {
  states <- deduplicate_states(states)
  if (length(states) == 0L) return(list())
  summaries <- rbindlist(lapply(states, score_subset))
  summaries <- summaries[Valid == TRUE]
  if (nrow(summaries) == 0L) return(list())
  setorder(summaries, PooledOOFBrier, FeatureCount, Key)
  lapply(head(summaries$Key, width), features_from_key)
}

expand_states <- function(states, add_count = 1L) {
  expanded <- list()
  next_index <- 1L
  for (state in states) {
    remaining <- setdiff(CANDIDATE_FEATURES, state)
    if (length(remaining) < add_count) next
    additions <- if (add_count == 1L) {
      as.list(remaining)
    } else {
      utils::combn(remaining, add_count, simplify = FALSE)
    }
    for (addition in additions) {
      expanded[[next_index]] <- normalize_features(c(state, addition))
      next_index <- next_index + 1L
    }
  }
  deduplicate_states(expanded)
}

beam_history_rows <- list()
beam_history_index <- 1L

record_beam <- function(iteration, phase, states, accepted, global_best_key) {
  if (length(states) == 0L) return(invisible(NULL))
  summaries <- rbindlist(lapply(states, score_subset))
  setorder(summaries, PooledOOFBrier, FeatureCount, Key)
  summaries[, `:=`(
    Iteration = iteration,
    Phase = phase,
    BeamRank = seq_len(.N),
    Accepted = accepted,
    IsGlobalBest = Key == global_best_key
  )]
  setcolorder(summaries, c(
    "Iteration", "Phase", "BeamRank", "Accepted", "IsGlobalBest",
    "Key", "Features", "FeatureCount", "PooledOOFBrier",
    "MeanSeasonBrier", "SDSeasonBrier", "MinSeasonBrier",
    "MaxSeasonBrier", "FoldCount", "OOFN", "Valid", "FailureReason"
  ))
  beam_history_rows[[beam_history_index]] <<- summaries
  beam_history_index <<- beam_history_index + 1L
  invisible(NULL)
}

float_beam <- function(states, iteration, phase_prefix) {
  current <- rank_states(states)
  if (length(current) == 0L) return(current)
  floating_pass <- 0L

  repeat {
    floating_pass <- floating_pass + 1L
    improving_removals <- list()
    removal_index <- 1L

    for (state in current) {
      if (length(state) == 0L) next
      parent_brier <- score_subset(state)$PooledOOFBrier[[1L]]
      for (feature in state) {
        child <- normalize_features(setdiff(state, feature))
        child_brier <- score_subset(child)$PooledOOFBrier[[1L]]
        if (is.finite(child_brier) &&
            parent_brier - child_brier > FLOATING_MIN_IMPROVEMENT) {
          improving_removals[[removal_index]] <- child
          removal_index <- removal_index + 1L
        }
      }
    }

    if (length(improving_removals) == 0L) break
    next_beam <- rank_states(c(current, improving_removals))
    current_keys <- sort(vapply(current, feature_key, character(1)))
    next_keys <- sort(vapply(next_beam, feature_key, character(1)))
    if (identical(current_keys, next_keys)) break
    current <- next_beam
    record_beam(
      iteration,
      paste0(phase_prefix, " floating ", floating_pass),
      current,
      FALSE,
      ""
    )
  }
  current
}

search_path_rows <- list()
search_path_index <- 1L

record_search_step <- function(
    iteration,
    phase,
    previous_features,
    candidate_features,
    improvement,
    accepted,
    candidate_count,
    note) {
  candidate_summary <- score_subset(candidate_features)
  search_path_rows[[search_path_index]] <<- data.table(
    Iteration = iteration,
    Phase = phase,
    Accepted = accepted,
    AddedFeatures = paste(setdiff(candidate_features, previous_features), collapse = " + "),
    RemovedFeatures = paste(setdiff(previous_features, candidate_features), collapse = " + "),
    FeatureCount = length(candidate_features),
    Features = feature_label(candidate_features),
    PooledOOFBrier = candidate_summary$PooledOOFBrier,
    ImprovementVsPreviousBest = improvement,
    CandidateSubsetsInPhase = candidate_count,
    Note = note
  )
  search_path_index <<- search_path_index + 1L
  invisible(NULL)
}

# Start from an intercept-only logistic model.
beam <- list(character(0))
global_best <- character(0)
global_best_brier <- score_subset(global_best)$PooledOOFBrier[[1L]]
record_search_step(
  0L,
  "Start",
  character(0),
  character(0),
  NA_real_,
  TRUE,
  1L,
  "Intercept-only logistic model"
)
record_beam(0L, "Start", beam, TRUE, feature_key(global_best))

stop_reason <- "Maximum search iterations reached"
for (iteration in seq_len(MAX_SEARCH_ITERATIONS)) {
  forward_states <- expand_states(beam, add_count = 1L)
  if (length(forward_states) == 0L) {
    stop_reason <- "No remaining single-feature expansion"
    break
  }
  forward_beam <- rank_states(forward_states)
  forward_beam <- float_beam(forward_beam, iteration, "Forward")
  forward_best <- forward_beam[[1L]]
  forward_brier <- score_subset(forward_best)$PooledOOFBrier[[1L]]
  forward_improvement <- global_best_brier - forward_brier
  forward_accepted <- forward_improvement >= EARLY_STOPPING_MIN_IMPROVEMENT
  record_search_step(
    iteration,
    "Single-feature forward",
    global_best,
    forward_best,
    forward_improvement,
    forward_accepted,
    length(forward_states),
    if (forward_accepted) {
      paste0(
        "Accepted: OOF Brier improvement met the ",
        EARLY_STOPPING_MIN_IMPROVEMENT,
        " threshold"
      )
    } else {
      "Not accepted: trigger Pairwise rescue"
    }
  )
  record_beam(
    iteration,
    "Single-feature forward",
    forward_beam,
    forward_accepted,
    if (forward_accepted) feature_key(forward_best) else feature_key(global_best)
  )

  if (forward_accepted) {
    beam <- forward_beam
    global_best <- forward_best
    global_best_brier <- forward_brier
    next
  }

  pair_states <- expand_states(beam, add_count = 2L)
  if (length(pair_states) == 0L) {
    stop_reason <- paste0(
      "Single-feature improvement was below ",
      EARLY_STOPPING_MIN_IMPROVEMENT,
      " and no feature pair remained"
    )
    break
  }
  pair_beam <- rank_states(pair_states)
  pair_beam <- float_beam(pair_beam, iteration, "Pairwise rescue")
  pair_best <- pair_beam[[1L]]
  pair_brier <- score_subset(pair_best)$PooledOOFBrier[[1L]]
  pair_improvement <- global_best_brier - pair_brier
  pair_accepted <- pair_improvement >= EARLY_STOPPING_MIN_IMPROVEMENT
  record_search_step(
    iteration,
    "Pairwise rescue",
    global_best,
    pair_best,
    pair_improvement,
    pair_accepted,
    length(pair_states),
    if (pair_accepted) {
      paste0(
        "Accepted: paired addition met the ",
        EARLY_STOPPING_MIN_IMPROVEMENT,
        " threshold"
      )
    } else {
      "Stopped: neither a single feature nor a feature pair met the threshold"
    }
  )
  record_beam(
    iteration,
    "Pairwise rescue",
    pair_beam,
    pair_accepted,
    if (pair_accepted) feature_key(pair_best) else feature_key(global_best)
  )

  if (!pair_accepted) {
    stop_reason <- paste0(
      "Best single and Pairwise-rescue improvements were both below ",
      EARLY_STOPPING_MIN_IMPROVEMENT
    )
    break
  }
  beam <- pair_beam
  global_best <- pair_best
  global_best_brier <- pair_brier
}

selected_features <- normalize_features(global_best)
if (length(selected_features) == 0L) {
  stop("Search selected no predictors beyond the intercept.", call. = FALSE)
}

search_path <- rbindlist(search_path_rows, fill = TRUE)
beam_history <- rbindlist(beam_history_rows, fill = TRUE)
search_path[, c("PooledOOFBrier", "ImprovementVsPreviousBest") := lapply(
  .SD,
  round,
  digits = 10L
), .SDcols = c("PooledOOFBrier", "ImprovementVsPreviousBest")]
beam_numeric <- c(
  "PooledOOFBrier", "MeanSeasonBrier", "SDSeasonBrier",
  "MinSeasonBrier", "MaxSeasonBrier"
)
beam_history[, (beam_numeric) := lapply(.SD, round, digits = 10L),
             .SDcols = beam_numeric]

selected_oof <- score_subset(selected_features, keep_predictions = TRUE)
selected_season_brier <- merge(
  selected_oof$season_brier,
  cv_folds,
  by.x = c("Fold", "HeldOutSeason"),
  by.y = c("Fold", "HeldOutSeason"),
  all.x = TRUE
)
setcolorder(selected_season_brier, c(
  "Fold", "TrainStartSeason", "TrainEndSeason", "TrainSeasons",
  "TrainN", "HeldOutSeason", "HeldOutN", "N", "Brier"
))
selected_season_brier[, Brier := round(Brier, 10L)]
selected_oof_predictions <- copy(selected_oof$predictions)
selected_oof_predictions[, Probability := round(Probability, 10L)]
selected_oof_predictions[, SquaredError := round(SquaredError, 10L)]

auc_rank <- function(outcome, probability) {
  n1 <- sum(outcome == 1L)
  n0 <- sum(outcome == 0L)
  ranks <- rank(probability, ties.method = "average")
  (sum(ranks[outcome == 1L]) - n1 * (n1 + 1) / 2) / (n1 * n0)
}

calculate_auc <- function(outcome, probability) {
  if (requireNamespace("pROC", quietly = TRUE)) {
    return(as.numeric(pROC::auc(pROC::roc(
      response = outcome,
      predictor = probability,
      levels = c(0, 1),
      direction = "<",
      quiet = TRUE
    ))))
  }
  auc_rank(outcome, probability)
}

calculate_metrics <- function(outcome, probability) {
  clipped <- pmin(pmax(probability, 1e-15), 1 - 1e-15)
  data.table(
    N = length(outcome),
    Outcome1Rate = mean(outcome),
    Brier = mean((probability - outcome)^2),
    LogLoss = -mean(outcome * log(clipped) + (1 - outcome) * log(1 - clipped)),
    AUC = calculate_auc(outcome, probability),
    Accuracy = mean(as.integer(probability >= 0.5) == outcome)
  )
}

# Only now, after the complete search has stopped and selected_features is
# fixed, create the frozen 2025 Validation object. Keeping it out of scope
# during the search makes the timing boundary explicit in the executable code.
validation_data <- men_data[Season == VALIDATION_SEASON]
final_fit_data <- men_data[
  Season >= TRAIN_START_SEASON & Season <= VALIDATION_SEASON
]
if (nrow(validation_data) == 0L) {
  stop("Frozen Validation is empty.", call. = FALSE)
}

comparison_feature_sets <- list(
  `Intercept Only` = character(0),
  `Baseline 1` = "SeedDiff",
  `Baseline 2` = c("SeedDiff", "NetEffDiff", "SOSDiff", "EloDiff"),
  `Full 27` = CANDIDATE_FEATURES,
  `Beam-SFFS Selected` = selected_features
)

comparison_models <- lapply(comparison_feature_sets, function(features) {
  fit_logistic(train_data, features)
})
validation_probabilities <- lapply(comparison_models, function(model) {
  predict_logistic(model, validation_data)
})

validation_performance <- rbindlist(lapply(names(comparison_models), function(name) {
  cbind(
    data.table(
      Model = name,
      FeatureCount = length(comparison_feature_sets[[name]]),
      Features = feature_label(comparison_feature_sets[[name]])
    ),
    calculate_metrics(
      validation_data$Outcome,
      validation_probabilities[[name]]
    )
  )
}))
metric_columns <- c("Outcome1Rate", "Brier", "LogLoss", "AUC", "Accuracy")
validation_performance[, (metric_columns) := lapply(.SD, round, digits = 10L),
                       .SDcols = metric_columns]
setorder(validation_performance, Brier, Model)
validation_performance[, BrierRank := seq_len(.N)]
setcolorder(validation_performance, c(
  "BrierRank", "Model", "FeatureCount", "Features", "N",
  "Outcome1Rate", "Brier", "LogLoss", "AUC", "Accuracy"
))

validation_predictions <- data.table(
  Season = validation_data$Season,
  Outcome = validation_data$Outcome
)
for (name in names(validation_probabilities)) {
  column_name <- paste0(gsub("[^A-Za-z0-9]", "", name), "Probability")
  validation_predictions[, (column_name) := round(
    validation_probabilities[[name]],
    digits = 10L
  )]
}

selected_model <- comparison_models[["Beam-SFFS Selected"]]
selected_coefficient_matrix <- summary(selected_model$fit)$coefficients
selected_coefficients <- data.table(
  Feature = rownames(selected_coefficient_matrix),
  CoefficientPerTrainingSD = selected_coefficient_matrix[, "Estimate"],
  OddsRatioPerTrainingSD = exp(selected_coefficient_matrix[, "Estimate"]),
  StdError = selected_coefficient_matrix[, "Std. Error"],
  ZValue = selected_coefficient_matrix[, "z value"],
  PValue = selected_coefficient_matrix[, "Pr(>|z|)"]
)
coefficient_numeric <- c(
  "CoefficientPerTrainingSD", "OddsRatioPerTrainingSD", "StdError", "ZValue"
)
selected_coefficients[, (coefficient_numeric) := lapply(.SD, round, digits = 10L),
                      .SDcols = coefficient_numeric]
selected_coefficients[, PValue := round(PValue, digits = 15L)]

accepted_additions <- search_path[Accepted == TRUE & nzchar(AddedFeatures)]
feature_entry <- rbindlist(lapply(seq_len(nrow(accepted_additions)), function(row_index) {
  added <- strsplit(
    accepted_additions$AddedFeatures[[row_index]],
    " + ",
    fixed = TRUE
  )[[1L]]
  data.table(
    Feature = added,
    EntryIteration = accepted_additions$Iteration[[row_index]],
    EntryPhase = accepted_additions$Phase[[row_index]]
  )
}))
feature_entry <- feature_entry[Feature %in% selected_features]
setorder(feature_entry, EntryIteration, Feature)
feature_entry <- feature_entry[, .SD[1L], by = Feature]
feature_entry[, SelectionPosition := seq_len(.N)]

selected_feature_table <- merge(
  feature_entry,
  train_correlations[, .(Feature, TrainCorrelationRank = Rank, Pearson, Spearman, CorrValue)],
  by = "Feature",
  all.x = TRUE
)
selected_feature_table <- merge(
  selected_feature_table,
  selected_coefficients[Feature != "(Intercept)"],
  by = "Feature",
  all.x = TRUE
)
setorder(selected_feature_table, SelectionPosition)
selected_feature_table[, c("Pearson", "Spearman", "CorrValue") := lapply(
  .SD,
  round,
  digits = 10L
), .SDcols = c("Pearson", "Spearman", "CorrValue")]

oof_benchmark_performance <- rbindlist(lapply(
  names(comparison_feature_sets),
  function(name) {
    scored <- score_subset(comparison_feature_sets[[name]])
    data.table(
      Model = name,
      FeatureCount = length(comparison_feature_sets[[name]]),
      Features = feature_label(comparison_feature_sets[[name]]),
      PooledOOFBrier = scored$PooledOOFBrier,
      MeanSeasonBrier = scored$MeanSeasonBrier,
      SDSeasonBrier = scored$SDSeasonBrier,
      MinSeasonBrier = scored$MinSeasonBrier,
      MaxSeasonBrier = scored$MaxSeasonBrier,
      FoldCount = scored$FoldCount,
      OOFN = scored$OOFN,
      Valid = scored$Valid,
      FailureReason = scored$FailureReason
    )
  }
))
setorder(oof_benchmark_performance, PooledOOFBrier, Model)
oof_benchmark_performance[, BrierRank := seq_len(.N)]
oof_benchmark_numeric <- c(
  "PooledOOFBrier", "MeanSeasonBrier", "SDSeasonBrier",
  "MinSeasonBrier", "MaxSeasonBrier"
)
oof_benchmark_performance[, (oof_benchmark_numeric) := lapply(
  .SD,
  round,
  digits = 10L
), .SDcols = oof_benchmark_numeric]
setcolorder(oof_benchmark_performance, c(
  "BrierRank", "Model", "FeatureCount", "Features", "PooledOOFBrier",
  "MeanSeasonBrier", "SDSeasonBrier", "MinSeasonBrier",
  "MaxSeasonBrier", "FoldCount", "OOFN", "Valid", "FailureReason"
))

# Build the 2026 seeded-men matchup grid using only pre-tournament inputs.
build_prediction_massey <- function(season) {
  massey <- read_required(
    "MMasseyOrdinals.csv",
    select = c("Season", "RankingDayNum", "SystemName", "TeamID", "OrdinalRank")
  )[Season == season]
  if (nrow(massey) == 0L) {
    stop("No Massey data are available for prediction season ", season, ".", call. = FALSE)
  }
  cutoff_day <- max(massey$RankingDayNum)
  setorder(massey, TeamID, SystemName, RankingDayNum)
  latest_by_system <- massey[
    RankingDayNum <= cutoff_day,
    .SD[.N],
    by = .(Season, TeamID, SystemName)
  ]
  latest_by_system[, .(
    MasseyMean = as.numeric(mean(OrdinalRank)),
    MasseyMedian = as.numeric(stats::median(OrdinalRank)),
    MasseyMin = as.numeric(min(OrdinalRank)),
    MasseyStd = if (.N > 1L) as.numeric(stats::sd(OrdinalRank)) else NA_real_
  ), by = .(Season, TeamID)]
}

make_prediction_matchups <- function(sample_ids, team_features, feature_names) {
  id_parts <- tstrsplit(sample_ids$ID, "_", fixed = TRUE)
  matchups <- data.table(
    ID = sample_ids$ID,
    Season = as.integer(id_parts[[1L]]),
    Team1 = as.integer(id_parts[[2L]]),
    Team2 = as.integer(id_parts[[3L]])
  )
  if (matchups[, any(Team1 >= Team2)]) {
    stop("2026 sample IDs are not oriented as Team1 < Team2.", call. = FALSE)
  }

  team1_features <- team_features[, c("Season", "TeamID", feature_names), with = FALSE]
  team2_features <- copy(team1_features)
  setnames(team1_features, "TeamID", "Team1")
  setnames(team2_features, "TeamID", "Team2")
  setnames(team1_features, feature_names, paste0(feature_names, "_Team1"))
  setnames(team2_features, feature_names, paste0(feature_names, "_Team2"))
  matchups <- merge(matchups, team1_features, by = c("Season", "Team1"), all.x = TRUE)
  matchups <- merge(matchups, team2_features, by = c("Season", "Team2"), all.x = TRUE)

  for (feature in feature_names) {
    set(
      matchups,
      j = paste0(feature, "Diff"),
      value = matchups[[paste0(feature, "_Team1")]] -
        matchups[[paste0(feature, "_Team2")]]
    )
  }
  keep <- c("ID", "Season", "Team1", "Team2", paste0(feature_names, "Diff"))
  matchups[, ..keep]
}

prediction_massey <- build_prediction_massey(TEST_SEASON)
prediction_team_features <- copy(men_team_features[Season == TEST_SEASON])
prediction_team_features[, c(
  "MasseyMean", "MasseyMedian", "MasseyMin", "MasseyStd"
) := NULL]
prediction_team_features <- merge(
  prediction_team_features,
  prediction_massey,
  by = c("Season", "TeamID"),
  all.x = TRUE
)

stage2 <- read_required("SampleSubmissionStage2.csv", select = "ID")
stage2_parts <- tstrsplit(stage2$ID, "_", fixed = TRUE)
stage2[, `:=`(
  Season = as.integer(stage2_parts[[1L]]),
  Team1 = as.integer(stage2_parts[[2L]]),
  Team2 = as.integer(stage2_parts[[3L]])
)]
seeded_men_2026 <- men_seeds[Season == TEST_SEASON, unique(TeamID)]
test_ids <- stage2[
  Season == TEST_SEASON &
    Team1 %in% seeded_men_2026 & Team2 %in% seeded_men_2026,
  .(ID)
]
test_data <- make_prediction_matchups(test_ids, prediction_team_features, MEN_FEATURES)
if (nrow(test_data) != choose(length(seeded_men_2026), 2L)) {
  stop("2026 seeded-men matchup-grid audit failed.", call. = FALSE)
}
if (test_data[, anyNA(.SD), .SDcols = selected_features]) {
  stop("2026 Test contains missing selected features.", call. = FALSE)
}

final_selected_model <- fit_logistic(final_fit_data, selected_features)
test_predictions <- test_data[, .(ID, Season, Team1, Team2)]
test_predictions[, Prediction := round(
  predict_logistic(final_selected_model, test_data),
  digits = 10L
)]

evaluated_keys <- ls(subset_cache, all.names = TRUE)
evaluated_subsets <- rbindlist(lapply(evaluated_keys, function(key) {
  get(key, envir = subset_cache, inherits = FALSE)
}))
setorder(evaluated_subsets, PooledOOFBrier, FeatureCount, Key)
evaluated_subsets[, OverallRank := seq_len(.N)]
evaluated_numeric <- c(
  "PooledOOFBrier", "MeanSeasonBrier", "SDSeasonBrier",
  "MinSeasonBrier", "MaxSeasonBrier"
)
evaluated_subsets[, (evaluated_numeric) := lapply(.SD, round, digits = 10L),
                  .SDcols = evaluated_numeric]
setcolorder(evaluated_subsets, c(
  "OverallRank", "Key", "Features", "FeatureCount", "PooledOOFBrier",
  "MeanSeasonBrier", "SDSeasonBrier", "MinSeasonBrier",
  "MaxSeasonBrier", "FoldCount", "OOFN", "Valid", "FailureReason"
))

config <- data.table(
  Parameter = c(
    "Run tag", "Train", "Expanding CV held-out seasons", "Frozen Validation", "Test",
    "Initial model", "Primary metric", "Beam width",
    "Early-stopping minimum improvement", "Pairwise rescue",
    "Floating deletion threshold", "Starting candidates",
    "Dropped exact redundancies", "Search result", "Stop reason"
  ),
  Value = c(
    if (nzchar(SFFS_RUN_TAG)) SFFS_RUN_TAG else "default",
    "2017-2024; 2020 has no tournament Outcome",
    paste(validation_fold_seasons, collapse = ", "),
    "2025; never used by search, beam ranking, stopping, rescue, or tuning",
    "2026; no Outcome",
    "Intercept-only logistic regression",
    PRIMARY_METRIC,
    as.character(BEAM_WIDTH),
    as.character(EARLY_STOPPING_MIN_IMPROVEMENT),
    paste0(
      "When single-add improvement <", EARLY_STOPPING_MIN_IMPROVEMENT,
      ", test every remaining feature pair; accept only if improvement >=",
      EARLY_STOPPING_MIN_IMPROVEMENT
    ),
    as.character(FLOATING_MIN_IMPROVEMENT),
    as.character(length(ALL_PREDICTORS)),
    paste(exact_redundancy$DroppedFeature, collapse = ", "),
    paste0(length(selected_features), " features: ", feature_label(selected_features)),
    stop_reason
  )
)

output_tables <- list(
  config,
  exact_redundancy,
  cv_folds,
  search_path,
  beam_history,
  evaluated_subsets,
  selected_feature_table,
  selected_season_brier,
  selected_oof_predictions,
  oof_benchmark_performance,
  validation_performance,
  validation_predictions,
  selected_coefficients,
  test_predictions
)
names(output_tables) <- paste0(SFFS_FILE_PREFIX, c(
  "_config.csv",
  "_exact_redundancy.csv",
  "_cv_folds.csv",
  "_search_path.csv",
  "_beam_history.csv",
  "_evaluated_subsets.csv",
  "_selected_features.csv",
  "_selected_oof_season_brier.csv",
  "_selected_oof_predictions.csv",
  "_oof_benchmark_performance.csv",
  "_validation_2025_performance.csv",
  "_validation_2025_predictions.csv",
  "_selected_coefficients.csv",
  "_test_2026_predictions.csv"
))

for (file_name in names(output_tables)) {
  fwrite(
    output_tables[[file_name]],
    file.path(SFFS_OUTPUT_DIR, file_name),
    bom = TRUE,
    na = ""
  )
}

message("Beam-SFFS feature selection complete.")
message("  Output prefix: ", SFFS_FILE_PREFIX)
message("  Early-stopping minimum improvement: ", EARLY_STOPPING_MIN_IMPROVEMENT)
message("  Candidate features after exact redundancy removal: ", length(CANDIDATE_FEATURES))
message("  Expanding-window held-out seasons: ", paste(validation_fold_seasons, collapse = ", "))
message("  Evaluated unique subsets: ", nrow(evaluated_subsets))
message("  Selected features (", length(selected_features), "): ", feature_label(selected_features))
message("  Selected pooled OOF Brier: ", sprintf("%.6f", global_best_brier))
message("  Frozen 2025 Validation Brier: ", sprintf(
  "%.6f",
  validation_performance[Model == "Beam-SFFS Selected", Brier]
))
message("  Stop reason: ", stop_reason)
message("  2026 Test rows (no Outcome): ", nrow(test_predictions))
message("Wrote SFFS results to: ", SFFS_OUTPUT_DIR)
