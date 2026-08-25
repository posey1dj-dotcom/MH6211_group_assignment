# Men's NCAA feature-correlation, baseline, and high-coupling analysis
#
# The script reuses the feature-construction workflow in
# code/ncaa_feature_correlation_analysis.R, then performs leakage-aware model
# selection and out-of-time evaluation.

options(stringsAsFactors = FALSE)

BASELINE_OUTPUT_DIR <- Sys.getenv("NCAA_BASELINE_OUTPUT_DIR", unset = "result")
dir.create(BASELINE_OUTPUT_DIR, recursive = TRUE, showWarnings = FALSE)

# Rebuild the team-season features from the original CSV fields. In the exact
# requested environment this also performs the strict R/package checks.
Sys.setenv(NCAA_OUTPUT_DIR = BASELINE_OUTPUT_DIR)
source("code/ncaa_feature_correlation_analysis.R")

if (!requireNamespace("data.table", quietly = TRUE)) {
  stop("data.table 1.18.4 is required.", call. = FALSE)
}
suppressPackageStartupMessages(library(data.table))

TRAIN_START_SEASON <- 2017L
TRAIN_END_SEASON <- 2024L
VALIDATION_SEASON <- 2025L
TEST_SEASON <- 2026L
COUPLING_THRESHOLD <- 0.90
PRIMARY_METRIC <- "LogLoss"

PREDICTORS <- paste0(MEN_FEATURES, "Diff")
men_data <- men_matchups[
  stats::complete.cases(men_matchups[, ..PREDICTORS]),
  c("Season", "Outcome", PREDICTORS),
  with = FALSE
]

train_data <- men_data[
  Season >= TRAIN_START_SEASON & Season <= TRAIN_END_SEASON
]
validation_data <- men_data[Season == VALIDATION_SEASON]
final_fit_data <- men_data[
  Season >= TRAIN_START_SEASON & Season <= VALIDATION_SEASON
]

if (nrow(train_data) == 0L || nrow(validation_data) == 0L ||
    nrow(final_fit_data) == 0L) {
  stop("One or more labelled modelling splits are empty.", call. = FALSE)
}
if (max(train_data$Season) >= min(validation_data$Season)) {
  stop("Time-split audit failed: Train overlaps Validation.", call. = FALSE)
}

build_prediction_massey <- function(season) {
  massey <- read_required(
    "MMasseyOrdinals.csv",
    select = c("Season", "RankingDayNum", "SystemName", "TeamID", "OrdinalRank")
  )[Season == season]
  if (nrow(massey) == 0L) {
    stop("No Massey data are available for prediction season ", season, ".", call. = FALSE)
  }

  # The 2026 file is a pre-tournament snapshot. RankingDayNum 133 is the last
  # available ranking day, after the regular season ends on DayNum 132.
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

stage2 <- read_required("SampleSubmissionStage2.csv", select = c("ID"))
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
if (test_data[, anyNA(.SD), .SDcols = PREDICTORS]) {
  stop("2026 Test contains missing prediction features.", call. = FALSE)
}

split_summary <- rbindlist(list(
  data.table(
    Split = "Full history",
    StartSeason = min(men_data$Season),
    EndSeason = max(men_data$Season),
    Seasons = uniqueN(men_data$Season),
    N = nrow(men_data),
    Outcome1Rate = mean(men_data$Outcome)
  ),
  data.table(
    Split = "Train",
    StartSeason = min(train_data$Season),
    EndSeason = max(train_data$Season),
    Seasons = uniqueN(train_data$Season),
    N = nrow(train_data),
    Outcome1Rate = mean(train_data$Outcome)
  ),
  data.table(
    Split = "Validation",
    StartSeason = VALIDATION_SEASON,
    EndSeason = VALIDATION_SEASON,
    Seasons = uniqueN(validation_data$Season),
    N = nrow(validation_data),
    Outcome1Rate = mean(validation_data$Outcome)
  ),
  data.table(
    Split = "Final fit for 2026 predictions",
    StartSeason = min(final_fit_data$Season),
    EndSeason = max(final_fit_data$Season),
    Seasons = uniqueN(final_fit_data$Season),
    N = nrow(final_fit_data),
    Outcome1Rate = mean(final_fit_data$Outcome)
  ),
  data.table(
    Split = "Test prediction grid (no Outcome)",
    StartSeason = TEST_SEASON,
    EndSeason = TEST_SEASON,
    Seasons = 1L,
    N = nrow(test_data),
    Outcome1Rate = NA_real_
  )
))
split_summary[, Outcome1Rate := round(Outcome1Rate, 10L)]

calculate_outcome_correlations <- function(data, scope_label) {
  result <- rbindlist(lapply(PREDICTORS, function(feature) {
    x <- data[[feature]]
    y <- data$Outcome
    pearson <- stats::cor(x, y, method = "pearson")
    spearman <- suppressWarnings(stats::cor(x, y, method = "spearman"))
    data.table(
      Scope = scope_label,
      FeatureDiff = feature,
      Pearson = pearson,
      Spearman = spearman,
      CorrValue = (abs(pearson) + abs(spearman)) / 2,
      N = length(y)
    )
  }))
  setorderv(result, c("CorrValue", "FeatureDiff"), c(-1L, 1L))
  result[, Rank := seq_len(.N)]
  result[, c("Pearson", "Spearman", "CorrValue") := lapply(
    .SD,
    round,
    digits = 10L
  ), .SDcols = c("Pearson", "Spearman", "CorrValue")]
  setcolorder(
    result,
    c("Scope", "Rank", "FeatureDiff", "Pearson", "Spearman", "CorrValue", "N")
  )
  result[]
}

full_history_correlations <- calculate_outcome_correlations(
  men_data,
  "Full history: 2003-2025, excluding 2020"
)
train_correlations <- calculate_outcome_correlations(
  train_data,
  "Train: 2017-2024, excluding 2020"
)

calculate_pair_coupling <- function(data) {
  pairs <- utils::combn(PREDICTORS, 2L, simplify = FALSE)
  result <- rbindlist(lapply(pairs, function(pair) {
    pearson <- stats::cor(data[[pair[[1L]]]], data[[pair[[2L]]]])
    spearman <- suppressWarnings(stats::cor(
      data[[pair[[1L]]]],
      data[[pair[[2L]]]],
      method = "spearman"
    ))
    data.table(
      Feature1 = pair[[1L]],
      Feature2 = pair[[2L]],
      Pearson = pearson,
      Spearman = spearman,
      Coupling = (abs(pearson) + abs(spearman)) / 2
    )
  }))
  setorderv(result, c("Coupling", "Feature1", "Feature2"), c(-1L, 1L, 1L))
  result[, PairRank := seq_len(.N)]
  result[, HighCoupling := Coupling >= COUPLING_THRESHOLD]
  result[, c("Pearson", "Spearman", "Coupling") := lapply(
    .SD,
    round,
    digits = 10L
  ), .SDcols = c("Pearson", "Spearman", "Coupling")]
  setcolorder(
    result,
    c(
      "PairRank", "Feature1", "Feature2", "Pearson", "Spearman",
      "Coupling", "HighCoupling"
    )
  )
  result[]
}

pair_coupling <- calculate_pair_coupling(train_data)
top_pair <- pair_coupling[1L]

auc_rank <- function(outcome, probability) {
  n1 <- sum(outcome == 1L)
  n0 <- sum(outcome == 0L)
  ranks <- rank(probability, ties.method = "average")
  (sum(ranks[outcome == 1L]) - n1 * (n1 + 1) / 2) / (n1 * n0)
}

calculate_auc <- function(outcome, probability) {
  if (requireNamespace("pROC", quietly = TRUE)) {
    return(as.numeric(pROC::auc(
      pROC::roc(
        response = outcome,
        predictor = probability,
        levels = c(0, 1),
        direction = "<",
        quiet = TRUE
      )
    )))
  }
  auc_rank(outcome, probability)
}

calculate_metrics <- function(outcome, probability) {
  clipped <- pmin(pmax(probability, 1e-15), 1 - 1e-15)
  data.table(
    N = length(outcome),
    Outcome1Rate = mean(outcome),
    LogLoss = -mean(outcome * log(clipped) + (1 - outcome) * log(1 - clipped)),
    Brier = mean((probability - outcome)^2),
    AUC = calculate_auc(outcome, probability),
    Accuracy = mean(as.integer(probability >= 0.5) == outcome)
  )
}

fit_standardized_logistic <- function(train, predictors) {
  centers <- vapply(train[, ..predictors], mean, numeric(1))
  scales <- vapply(train[, ..predictors], stats::sd, numeric(1))
  if (any(!is.finite(scales) | scales <= 0)) {
    stop("Cannot standardize one or more zero-variance predictors.", call. = FALSE)
  }

  train_scaled <- as.data.frame(scale(
    train[, ..predictors],
    center = centers,
    scale = scales
  ))
  train_scaled$Outcome <- train$Outcome
  fit <- stats::glm(
    stats::reformulate(predictors, response = "Outcome"),
    data = train_scaled,
    family = stats::binomial(),
    control = stats::glm.control(maxit = 100L)
  )
  if (!isTRUE(fit$converged)) {
    stop("A logistic-regression model did not converge.", call. = FALSE)
  }

  list(
    fit = fit,
    predictors = predictors,
    centers = centers,
    scales = scales
  )
}

predict_standardized_logistic <- function(model, new_data) {
  predictors <- model$predictors
  new_scaled <- as.data.frame(scale(
    new_data[, ..predictors],
    center = model$centers,
    scale = model$scales
  ))
  as.numeric(stats::predict(model$fit, newdata = new_scaled, type = "response"))
}

extract_coefficients <- function(model_name, model, candidate_predictors = NULL) {
  coefficient_matrix <- summary(model$fit)$coefficients
  result <- data.table(
    Model = model_name,
    Feature = rownames(coefficient_matrix),
    Status = "Estimated",
    CoefficientPerTrainingSD = coefficient_matrix[, "Estimate"],
    OddsRatioPerTrainingSD = exp(coefficient_matrix[, "Estimate"]),
    StdError = coefficient_matrix[, "Std. Error"],
    ZValue = coefficient_matrix[, "z value"],
    PValue = coefficient_matrix[, "Pr(>|z|)"]
  )

  if (!is.null(candidate_predictors)) {
    dropped <- setdiff(candidate_predictors, model$predictors)
    if (length(dropped) > 0L) {
      result <- rbind(
        result,
        data.table(
          Model = model_name,
          Feature = dropped,
          Status = "DroppedExactLinearDependency",
          CoefficientPerTrainingSD = NA_real_,
          OddsRatioPerTrainingSD = NA_real_,
          StdError = NA_real_,
          ZValue = NA_real_,
          PValue = NA_real_
        ),
        use.names = TRUE
      )
    }
  }
  result[]
}

select_full_rank_predictors <- function(train, ordered_predictors) {
  centers <- vapply(train[, ..ordered_predictors], mean, numeric(1))
  scales <- vapply(train[, ..ordered_predictors], stats::sd, numeric(1))
  x <- scale(train[, ..ordered_predictors], center = centers, scale = scales)
  decomposition <- qr(x, tol = 1e-8, LAPACK = FALSE)
  keep_indices <- sort(decomposition$pivot[seq_len(decomposition$rank)])
  ordered_predictors[keep_indices]
}

# Baseline 2 deliberately represents four different domains. NetEffDiff is
# used instead of the near-duplicate PointDiffDiff because it is normalized by
# possessions. EloDiff is used instead of the near-duplicate WinPctDiff because
# it incorporates opponent strength and had the higher Train CorrValue.
# SOSDiff adds schedule strength, while SeedDiff keeps the most interpretable
# NCAA prior. This choice uses Train correlations and basketball meaning only.
BASELINE_1_FEATURES <- c("SeedDiff")
BASELINE_2_FEATURES <- c("SeedDiff", "NetEffDiff", "SOSDiff", "EloDiff")

baseline_definitions <- data.table(
  Model = c("Baseline 0", "Baseline 1", "Baseline 2", "Full Model"),
  CandidateFeatureCount = c(0L, 1L, length(BASELINE_2_FEATURES), length(PREDICTORS)),
  Features = c(
    "None; fixed p=0.5",
    paste(BASELINE_1_FEATURES, collapse = " + "),
    paste(BASELINE_2_FEATURES, collapse = " + "),
    "All 29 candidate features; exact linear dependencies removed before glm"
  ),
  Purpose = c(
    "Weakest reference",
    "Simplest meaningful NCAA baseline",
    "Compact multi-domain baseline selected without test outcomes",
    "Unpenalized logistic benchmark for feature-screening diagnostics"
  )
)

# The top coupled pair is analysed on 2017-2024 Train and judged on the
# untouched 2025 Validation season.
top_pair_features <- c(top_pair$Feature1, top_pair$Feature2)
univariate_models <- lapply(top_pair_features, function(feature) {
  fit_standardized_logistic(train_data, feature)
})
names(univariate_models) <- top_pair_features
joint_pair_model <- fit_standardized_logistic(train_data, top_pair_features)

univariate_results <- rbindlist(lapply(top_pair_features, function(feature) {
  model <- univariate_models[[feature]]
  probability <- predict_standardized_logistic(model, validation_data)
  coefficient <- summary(model$fit)$coefficients[feature, ]
  metrics <- calculate_metrics(validation_data$Outcome, probability)
  data.table(
    PairRank = top_pair$PairRank,
    Feature1 = top_pair$Feature1,
    Feature2 = top_pair$Feature2,
    Coupling = top_pair$Coupling,
    AnalysisModel = "Univariate",
    Feature = feature,
    CoefficientPerTrainSD = coefficient[["Estimate"]],
    OddsRatioPerTrainSD = exp(coefficient[["Estimate"]]),
    StdError = coefficient[["Std. Error"]],
    ZValue = coefficient[["z value"]],
    PValue = coefficient[["Pr(>|z|)"]],
    ValidationLogLoss = metrics$LogLoss,
    ValidationBrier = metrics$Brier,
    ValidationAUC = metrics$AUC,
    ValidationAccuracy = metrics$Accuracy
  )
}))

joint_probability <- predict_standardized_logistic(joint_pair_model, validation_data)
joint_metrics <- calculate_metrics(validation_data$Outcome, joint_probability)
joint_coefficients <- summary(joint_pair_model$fit)$coefficients
joint_results <- rbindlist(lapply(top_pair_features, function(feature) {
  coefficient <- joint_coefficients[feature, ]
  data.table(
    PairRank = top_pair$PairRank,
    Feature1 = top_pair$Feature1,
    Feature2 = top_pair$Feature2,
    Coupling = top_pair$Coupling,
    AnalysisModel = "Joint pair",
    Feature = feature,
    CoefficientPerTrainSD = coefficient[["Estimate"]],
    OddsRatioPerTrainSD = exp(coefficient[["Estimate"]]),
    StdError = coefficient[["Std. Error"]],
    ZValue = coefficient[["z value"]],
    PValue = coefficient[["Pr(>|z|)"]],
    ValidationLogLoss = joint_metrics$LogLoss,
    ValidationBrier = joint_metrics$Brier,
    ValidationAUC = joint_metrics$AUC,
    ValidationAccuracy = joint_metrics$Accuracy
  )
}))

high_coupling_logistic <- rbind(univariate_results, joint_results)
preferred_feature <- univariate_results[
  order(ValidationLogLoss, -ValidationAUC),
  Feature
][[1L]]
redundant_feature <- setdiff(top_pair_features, preferred_feature)

high_coupling_logistic[, Recommendation := fifelse(
  AnalysisModel == "Univariate" & Feature == preferred_feature,
  "Preferred representative for a reduced model",
  fifelse(
    AnalysisModel == "Univariate",
    "Valid alone, but redundant with preferred feature",
    fifelse(
      Feature == preferred_feature,
      "Retain if one representative is required",
      "Remove from reduced unpenalized model; joint sign instability"
    )
  )
)]
high_coupling_logistic[, c(
  "Coupling", "CoefficientPerTrainSD", "OddsRatioPerTrainSD",
  "StdError", "ZValue", "ValidationLogLoss", "ValidationBrier",
  "ValidationAUC", "ValidationAccuracy"
) := lapply(.SD, round, digits = 10L), .SDcols = c(
  "Coupling", "CoefficientPerTrainSD", "OddsRatioPerTrainSD",
  "StdError", "ZValue", "ValidationLogLoss", "ValidationBrier",
  "ValidationAUC", "ValidationAccuracy"
)]
high_coupling_logistic[, PValue := round(PValue, digits = 15L)]

# Fit the requested baselines on 2017-2024 Train and evaluate on the untouched
# 2025 Validation season. Full-model columns are ordered by Train CorrValue so
# the QR audit retains the stronger representative when an exact identity exists.
baseline_1_model <- fit_standardized_logistic(train_data, BASELINE_1_FEATURES)
baseline_2_model <- fit_standardized_logistic(train_data, BASELINE_2_FEATURES)
full_candidate_order <- train_correlations$FeatureDiff
full_rank_predictors <- select_full_rank_predictors(
  train_data,
  full_candidate_order
)
full_model <- fit_standardized_logistic(train_data, full_rank_predictors)

model_probabilities <- list(
  `Baseline 0` = list(
    Train = rep(0.5, nrow(train_data)),
    Validation = rep(0.5, nrow(validation_data))
  ),
  `Baseline 1` = list(
    Train = predict_standardized_logistic(baseline_1_model, train_data),
    Validation = predict_standardized_logistic(baseline_1_model, validation_data)
  ),
  `Baseline 2` = list(
    Train = predict_standardized_logistic(baseline_2_model, train_data),
    Validation = predict_standardized_logistic(baseline_2_model, validation_data)
  ),
  `Full Model` = list(
    Train = predict_standardized_logistic(full_model, train_data),
    Validation = predict_standardized_logistic(full_model, validation_data)
  )
)

candidate_counts <- c(
  `Baseline 0` = 0L,
  `Baseline 1` = length(BASELINE_1_FEATURES),
  `Baseline 2` = length(BASELINE_2_FEATURES),
  `Full Model` = length(PREDICTORS)
)
effective_counts <- c(
  `Baseline 0` = 0L,
  `Baseline 1` = length(BASELINE_1_FEATURES),
  `Baseline 2` = length(BASELINE_2_FEATURES),
  `Full Model` = length(full_rank_predictors)
)

model_performance <- rbindlist(lapply(names(model_probabilities), function(model_name) {
  rbindlist(list(
    cbind(
      data.table(
        Model = model_name,
        Split = "Train: 2017-2024",
        CandidateFeatures = candidate_counts[[model_name]],
        EffectiveFeatures = effective_counts[[model_name]]
      ),
      calculate_metrics(
        train_data$Outcome,
        model_probabilities[[model_name]]$Train
      )
    ),
    cbind(
      data.table(
        Model = model_name,
        Split = "Validation: 2025",
        CandidateFeatures = candidate_counts[[model_name]],
        EffectiveFeatures = effective_counts[[model_name]]
      ),
      calculate_metrics(
        validation_data$Outcome,
        model_probabilities[[model_name]]$Validation
      )
    )
  ))
}))
metric_columns <- c("Outcome1Rate", "LogLoss", "Brier", "AUC", "Accuracy")
model_performance[, (metric_columns) := lapply(.SD, round, digits = 10L),
                  .SDcols = metric_columns]

model_coefficients <- rbindlist(list(
  extract_coefficients("Baseline 1", baseline_1_model),
  extract_coefficients("Baseline 2", baseline_2_model),
  extract_coefficients("Full Model", full_model, PREDICTORS)
), use.names = TRUE)
coefficient_numeric <- c(
  "CoefficientPerTrainingSD", "OddsRatioPerTrainingSD", "StdError", "ZValue"
)
model_coefficients[, (coefficient_numeric) := lapply(.SD, round, digits = 10L),
                   .SDcols = coefficient_numeric]
model_coefficients[, PValue := round(PValue, digits = 15L)]

screening_recommendations <- rbindlist(list(
  data.table(
    Feature = preferred_feature,
    Decision = "Retain as representative",
    Reason = paste0(
      "Top coupled pair (Coupling=", sprintf("%.4f", top_pair$Coupling),
      "); slightly better standalone validation LogLoss/AUC."
    )
  ),
  data.table(
    Feature = redundant_feature,
    Decision = "Remove only from a reduced unpenalized model",
    Reason = paste0(
      "Near-perfect coupling with ", preferred_feature,
      "; valid and significant alone, but joint coefficients are unstable."
    )
  ),
  data.table(
    Feature = setdiff(PREDICTORS, full_rank_predictors),
    Decision = "Dropped from unpenalized Full Model",
    Reason = "Exact linear dependency detected by QR rank audit; not a negative standalone effect."
  )
), use.names = TRUE)

# Validation predictions remain separate from the 2026 test grid so no
# unknown Outcome can accidentally enter evaluation metrics.
validation_predictions <- data.table(
  Season = validation_data$Season,
  Outcome = validation_data$Outcome,
  Baseline0Probability = model_probabilities[["Baseline 0"]]$Validation,
  Baseline1Probability = model_probabilities[["Baseline 1"]]$Validation,
  Baseline2Probability = model_probabilities[["Baseline 2"]]$Validation,
  FullModelProbability = model_probabilities[["Full Model"]]$Validation
)
validation_probability_columns <- grep(
  "Probability$",
  names(validation_predictions),
  value = TRUE
)
validation_predictions[, (validation_probability_columns) := lapply(
  .SD,
  round,
  digits = 10L
), .SDcols = validation_probability_columns]

# After validation, refit on every labelled season from 2017 through 2025 and
# generate probabilities for all 2,278 pairings among the 68 seeded men's
# teams in the 2026 Stage 2 grid. The 2026 rows have no Outcome.
final_baseline_1_model <- fit_standardized_logistic(
  final_fit_data,
  BASELINE_1_FEATURES
)
final_baseline_2_model <- fit_standardized_logistic(
  final_fit_data,
  BASELINE_2_FEATURES
)
final_full_model <- fit_standardized_logistic(
  final_fit_data,
  full_rank_predictors
)

test_predictions <- test_data[, .(ID, Season, Team1, Team2)]
test_predictions[, Baseline0Probability := 0.5]
test_predictions[, Baseline1Probability := predict_standardized_logistic(
  final_baseline_1_model,
  test_data
)]
test_predictions[, Baseline2Probability := predict_standardized_logistic(
  final_baseline_2_model,
  test_data
)]
test_predictions[, FullModelProbability := predict_standardized_logistic(
  final_full_model,
  test_data
)]
test_probability_columns <- grep("Probability$", names(test_predictions), value = TRUE)
test_predictions[, (test_probability_columns) := lapply(
  .SD,
  round,
  digits = 10L
), .SDcols = test_probability_columns]

output_tables <- list(
  men_baseline_split_summary.csv = split_summary,
  men_feature_correlation_full_history.csv = full_history_correlations,
  men_feature_correlation_train_2017_2024.csv = train_correlations,
  men_feature_pair_coupling_train_2017_2024.csv = pair_coupling,
  men_high_coupling_logistic_analysis.csv = high_coupling_logistic,
  men_baseline_definitions.csv = baseline_definitions,
  men_baseline_performance.csv = model_performance,
  men_baseline_coefficients.csv = model_coefficients,
  men_feature_screening_recommendations.csv = screening_recommendations,
  men_baseline_validation_2025_predictions.csv = validation_predictions,
  men_baseline_test_2026_predictions.csv = test_predictions
)

for (file_name in names(output_tables)) {
  fwrite(
    output_tables[[file_name]],
    file.path(BASELINE_OUTPUT_DIR, file_name),
    bom = TRUE,
    na = ""
  )
}

message("Men's baseline analysis complete.")
message("  Train rows (2017-2024): ", nrow(train_data))
message("  Validation rows: ", nrow(validation_data))
message("  Final-fit rows (2017-2025): ", nrow(final_fit_data))
message("  Test rows (2026, no Outcome): ", nrow(test_data))
message(
  "  Top coupled pair: ", top_pair$Feature1, " + ", top_pair$Feature2,
  " (", sprintf("%.4f", top_pair$Coupling), ")"
)
message("  Preferred representative: ", preferred_feature)
message(
  "  Full Model: ", length(PREDICTORS), " candidates, ",
  length(full_rank_predictors), " estimable predictors"
)
message("Wrote baseline results to: ", BASELINE_OUTPUT_DIR)
