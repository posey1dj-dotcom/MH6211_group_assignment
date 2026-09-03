# Men's NCAA rolling validation optimization with fixed features
#
# Scope locked for this experiment:
# - Features: MasseyStdDiff, OffEffDiff, ConferenceStrengthDiff
# - Models: ElasticNetLinear and XGBoost only
# - Selection metric: equal-weight Mean Rolling Brier across held-out seasons
# - 2025: frozen until all hyperparameters and ensemble weights are selected

options(stringsAsFactors = FALSE)

OUTPUT_DIR <- Sys.getenv("NCAA_ROLLING_TUNING_OUTPUT_DIR", unset = "result")
dir.create(OUTPUT_DIR, recursive = TRUE, showWarnings = FALSE)

MASTER_SEED <- 20260903L
THREADS <- 1L
PROBABILITY_EPSILON <- 1e-6
FEATURES <- c(
  "MasseyStdDiff",
  "OffEffDiff",
  "ConferenceStrengthDiff"
)
EXPECTED_HELD_OUT_SEASONS <- c(2019L, 2021L, 2022L, 2023L, 2024L)
EXPECTED_TRAIN_ROWS <- 468L
EXPECTED_VALIDATION_ROWS <- 67L
EXPECTED_OOF_ROWS <- 334L
EXPECTED_CURRENT_MEAN_ROLLING_BRIER <- 0.195972450530692

EXPECTED_PACKAGES <- c(
  tidyverse = "2.0.0",
  data.table = "1.18.4",
  tidymodels = "1.5.0",
  glmnet = "5.0",
  xgboost = "3.2.1.1",
  lightgbm = "4.7.0",
  randomForest = "4.7-1.2",
  pROC = "1.19.0.1",
  ggplot2 = "4.0.3",
  renv = "1.2.4",
  catboost = "1.2.10"
)

if (!identical(as.character(getRversion()), "4.6.0")) {
  stop(
    "This script requires R 4.6.0 exactly; found ",
    as.character(getRversion()),
    call. = FALSE
  )
}

package_versions <- vapply(names(EXPECTED_PACKAGES), function(package) {
  if (!requireNamespace(package, quietly = TRUE)) return(NA_character_)
  packageDescription(package, fields = "Version")[[1L]]
}, character(1))

bad_packages <- names(EXPECTED_PACKAGES)[
  is.na(package_versions) | package_versions != EXPECTED_PACKAGES
]
if (length(bad_packages) > 0L) {
  details <- paste0(
    bad_packages,
    " expected=", EXPECTED_PACKAGES[bad_packages],
    " found=", package_versions[bad_packages],
    collapse = "; "
  )
  stop("Package version audit failed: ", details, call. = FALSE)
}

suppressPackageStartupMessages(library(data.table))

environment_audit <- data.table(
  Component = c("R", names(EXPECTED_PACKAGES)),
  RequiredVersion = c("4.6.0", unname(EXPECTED_PACKAGES)),
  ActualVersion = c(as.character(getRversion()), unname(package_versions)),
  Status = "OK"
)

clip_probability <- function(probability) {
  pmin(pmax(as.numeric(probability), PROBABILITY_EPSILON), 1 - PROBABILITY_EPSILON)
}

brier_score <- function(outcome, probability) {
  mean((outcome - clip_probability(probability))^2)
}

seed_from <- function(...) {
  text <- paste(..., collapse = "|")
  integers <- utf8ToInt(text)
  value <- sum(integers * seq_along(integers))
  as.integer((MASTER_SEED + value) %% .Machine$integer.max)
}

matrix_from <- function(data) {
  result <- as.matrix(data[, ..FEATURES])
  storage.mode(result) <- "double"
  result
}

parameter_text <- function(parameters) {
  paste(
    paste0(
      names(parameters),
      "=",
      vapply(parameters, function(value) paste(value, collapse = "/"), character(1))
    ),
    collapse = "; "
  )
}

fit_elasticnet <- function(training_data, parameters) {
  glmnet::glmnet(
    x = matrix_from(training_data),
    y = training_data$Outcome,
    family = "binomial",
    alpha = parameters$alpha,
    lambda = parameters$lambda,
    standardize = TRUE,
    intercept = TRUE,
    control = list(thresh = 1e-9, maxit = 100000L)
  )
}

predict_elasticnet <- function(fit, new_data, lambda) {
  clip_probability(predict(
    fit,
    newx = matrix_from(new_data),
    s = lambda,
    type = "response"
  ))
}

fit_xgboost <- function(training_data, parameters, seed) {
  xgboost::xgboost(
    x = matrix_from(training_data),
    y = factor(training_data$Outcome, levels = c(0, 1)),
    objective = "binary:logistic",
    eval_metric = "logloss",
    nrounds = parameters$nrounds,
    max_depth = parameters$max_depth,
    learning_rate = parameters$learning_rate,
    min_child_weight = parameters$min_child_weight,
    subsample = parameters$subsample,
    colsample_bytree = parameters$colsample_bytree,
    reg_lambda = parameters$reg_lambda,
    reg_alpha = parameters$reg_alpha,
    nthreads = THREADS,
    seed = seed,
    verbosity = 0L,
    tree_method = "hist"
  )
}

predict_xgboost <- function(fit, new_data) {
  clip_probability(predict(fit, matrix_from(new_data)))
}

make_folds <- function(train_data) {
  observed_seasons <- sort(unique(train_data$Season))
  held_out_seasons <- observed_seasons[seq_along(observed_seasons) > 2L]
  if (!identical(held_out_seasons, EXPECTED_HELD_OUT_SEASONS)) {
    stop("Unexpected held-out seasons.", call. = FALSE)
  }

  folds <- data.table(
    Fold = seq_along(held_out_seasons),
    TrainStartSeason = min(observed_seasons),
    TrainEndSeason = vapply(held_out_seasons, function(season) {
      max(observed_seasons[observed_seasons < season])
    }, integer(1)),
    HeldOutSeason = held_out_seasons,
    TrainN = vapply(held_out_seasons, function(season) {
      train_data[Season < season, .N]
    }, integer(1)),
    HeldOutN = vapply(held_out_seasons, function(season) {
      train_data[Season == season, .N]
    }, integer(1))
  )

  if (!identical(folds$TrainEndSeason, c(2018L, 2019L, 2021L, 2022L, 2023L))) {
    stop("Expanding-window train-end audit failed.", call. = FALSE)
  }
  folds
}

evaluate_configuration <- function(model, config_id, parameters, train_data, folds, seed_mode) {
  prediction_parts <- vector("list", nrow(folds))

  for (fold_index in seq_len(nrow(folds))) {
    held_out_season <- folds$HeldOutSeason[[fold_index]]
    fold_train <- train_data[Season < held_out_season]
    fold_validation <- train_data[Season == held_out_season]

    probability <- if (model == "ElasticNet") {
      fit <- fit_elasticnet(fold_train, parameters)
      predict_elasticnet(fit, fold_validation, parameters$lambda)
    } else if (model == "XGBoost") {
      fold_seed <- if (seed_mode == "current-baseline") {
        seed_from("XGBoost", "XGBoost_003", held_out_season)
      } else {
        # Every candidate receives the same fold seed for controlled comparison.
        seed_from("rolling-xgboost", held_out_season)
      }
      fit <- fit_xgboost(fold_train, parameters, fold_seed)
      predict_xgboost(fit, fold_validation)
    } else {
      stop("Unsupported model.", call. = FALSE)
    }

    prediction_parts[[fold_index]] <- data.table(
      RowID = fold_validation$RowID,
      Fold = fold_index,
      HeldOutSeason = held_out_season,
      Outcome = fold_validation$Outcome,
      Pred = probability
    )
  }

  predictions <- rbindlist(prediction_parts)
  setorder(predictions, RowID)
  yearly <- predictions[, .(
    Brier = brier_score(Outcome, Pred),
    N = .N
  ), by = HeldOutSeason]
  setorder(yearly, HeldOutSeason)

  summary <- data.table(
    Model = model,
    ConfigID = config_id,
    Parameters = parameter_text(parameters),
    MeanRollingBrier = mean(yearly$Brier),
    SDRollingBrier = stats::sd(yearly$Brier),
    PooledOOFBrier = brier_score(predictions$Outcome, predictions$Pred),
    PredictionN = nrow(predictions)
  )

  list(Summary = summary, Predictions = predictions, Yearly = yearly)
}

evaluate_grid <- function(model, grid, train_data, folds, phase) {
  summaries <- vector("list", nrow(grid))
  predictions <- vector("list", nrow(grid))

  for (index in seq_len(nrow(grid))) {
    config_id <- sprintf("%s_%s_%03d", model, phase, index)
    parameters <- as.list(grid[index])
    evaluated <- evaluate_configuration(
      model = model,
      config_id = config_id,
      parameters = parameters,
      train_data = train_data,
      folds = folds,
      seed_mode = "controlled-search"
    )
    evaluated$Summary[, Phase := phase]
    summaries[[index]] <- evaluated$Summary
    predictions[[index]] <- evaluated$Predictions
    names(predictions)[[index]] <- config_id

    if (index %% 20L == 0L || index == nrow(grid)) {
      message(model, " ", phase, ": completed ", index, "/", nrow(grid))
    }
  }

  list(
    Summary = rbindlist(summaries, fill = TRUE),
    Predictions = predictions
  )
}

find_predictions <- function(evaluated_grid, config_id) {
  selected <- evaluated_grid$Predictions[[config_id]]
  if (is.null(selected)) stop("Selected predictions not found.", call. = FALSE)
  copy(selected)
}

history_path <- "result/men_sffs_threshold_001_train_validation.csv"
if (!file.exists(history_path)) {
  stop("Missing fixed-feature history table: ", history_path, call. = FALSE)
}

history <- fread(history_path)
required_columns <- c("Season", "Split", "Outcome", FEATURES)
if (!all(required_columns %in% names(history))) {
  stop("Input schema does not contain the fixed experiment columns.", call. = FALSE)
}
if (anyNA(history[, ..required_columns])) {
  stop("Input contains missing required values.", call. = FALSE)
}

train_data <- copy(history[Split == "Train"])
frozen_2025 <- copy(history[Split == "Validation"])
setorder(train_data, Season)
train_data[, RowID := .I]

if (nrow(train_data) != EXPECTED_TRAIN_ROWS || nrow(frozen_2025) != EXPECTED_VALIDATION_ROWS) {
  stop("Train / frozen-validation row count audit failed.", call. = FALSE)
}
if (any(train_data$Season >= 2025L) || any(frozen_2025$Season != 2025L)) {
  stop("Time split audit failed.", call. = FALSE)
}
if (2020L %in% train_data$Season) {
  stop("2020 should not have tournament outcomes.", call. = FALSE)
}
if (!setequal(unique(train_data$Outcome), c(0L, 1L))) {
  stop("Outcome must contain only 0 and 1.", call. = FALSE)
}

folds <- make_folds(train_data)

# Current model, evaluated exactly as previously implemented.
current_elasticnet_parameters <- list(
  alpha = 0,
  lambda = 0.0316227766016838
)
current_xgboost_parameters <- list(
  nrounds = 600L,
  max_depth = 1L,
  learning_rate = 0.05,
  min_child_weight = 10,
  subsample = 0.8,
  colsample_bytree = 0.75,
  reg_lambda = 1,
  reg_alpha = 0.1
)

message("Reproducing the current 50/50 baseline ...")
current_elasticnet <- evaluate_configuration(
  "ElasticNet",
  "Current_ElasticNetLinear_006",
  current_elasticnet_parameters,
  train_data,
  folds,
  "current-baseline"
)
current_xgboost <- evaluate_configuration(
  "XGBoost",
  "Current_XGBoost_003",
  current_xgboost_parameters,
  train_data,
  folds,
  "current-baseline"
)

current_merged <- merge(
  current_elasticnet$Predictions[, .(
    RowID, Fold, HeldOutSeason, Outcome, ElasticNetPred = Pred
  )],
  current_xgboost$Predictions[, .(RowID, XGBoostPred = Pred)],
  by = "RowID",
  all = FALSE
)
current_merged[, Pred := clip_probability(
  0.50 * ElasticNetPred + 0.50 * XGBoostPred
)]
current_yearly <- current_merged[, .(
  Brier = brier_score(Outcome, Pred),
  N = .N
), by = HeldOutSeason]
setorder(current_yearly, HeldOutSeason)
current_mean_rolling_brier <- mean(current_yearly$Brier)

if (abs(current_mean_rolling_brier - EXPECTED_CURRENT_MEAN_ROLLING_BRIER) > 1e-9) {
  stop(
    "Current 50/50 baseline reproduction failed: expected ",
    EXPECTED_CURRENT_MEAN_ROLLING_BRIER,
    " observed ", current_mean_rolling_brier,
    call. = FALSE
  )
}

# Elastic Net: expanded deterministic grid around and beyond the current optimum.
elasticnet_grid <- CJ(
  alpha = c(0, 0.10, 0.25, 0.50, 0.75, 0.90, 1.00),
  lambda = c(
    0.0003, 0.001, 0.003, 0.01, 0.02, 0.0316227766016838,
    0.05, 0.075, 0.10, 0.20, 0.316227766016838, 0.50, 1.00
  ),
  sorted = TRUE
)

message("Searching ElasticNet by Mean Rolling Brier ...")
elasticnet_search <- evaluate_grid(
  "ElasticNet", elasticnet_grid, train_data, folds, "grid"
)
setorder(
  elasticnet_search$Summary,
  MeanRollingBrier, SDRollingBrier, PooledOOFBrier, ConfigID
)
best_elasticnet <- elasticnet_search$Summary[1L]
best_elasticnet_predictions <- find_predictions(
  elasticnet_search,
  best_elasticnet$ConfigID
)
best_elasticnet_parameters <- as.list(
  elasticnet_grid[as.integer(sub(".*_", "", best_elasticnet$ConfigID))]
)

# XGBoost stage 1: deterministic sample of a broad, shallow-tree search space.
xgboost_full_grid <- CJ(
  nrounds = c(100L, 200L, 300L, 450L, 600L, 800L),
  max_depth = c(1L, 2L, 3L),
  learning_rate = c(0.01, 0.02, 0.03, 0.05, 0.075, 0.10),
  min_child_weight = c(1, 3, 5, 10, 20),
  subsample = c(0.70, 0.85, 1.00),
  colsample_bytree = c(0.67, 0.85, 1.00),
  reg_lambda = c(0.10, 1, 5, 10, 20),
  reg_alpha = c(0, 0.01, 0.10, 0.50, 1.00),
  sorted = TRUE
)
set.seed(seed_from("xgboost", "coarse-grid"))
xgboost_coarse_grid <- xgboost_full_grid[
  sample.int(.N, 240L)
]
xgboost_coarse_grid <- unique(rbindlist(list(
  xgboost_coarse_grid,
  as.data.table(current_xgboost_parameters)
)), by = names(xgboost_full_grid))

message("Searching XGBoost coarse grid by Mean Rolling Brier ...")
xgboost_coarse_search <- evaluate_grid(
  "XGBoost", xgboost_coarse_grid, train_data, folds, "coarse"
)
setorder(
  xgboost_coarse_search$Summary,
  MeanRollingBrier, SDRollingBrier, PooledOOFBrier, ConfigID
)
best_xgboost_coarse <- xgboost_coarse_search$Summary[1L]
best_coarse_index <- as.integer(sub(".*_", "", best_xgboost_coarse$ConfigID))
best_coarse_parameters <- as.list(xgboost_coarse_grid[best_coarse_index])

# XGBoost stage 2: deterministic local search around the best coarse candidate.
around_integer <- function(value, offsets, lower, upper) {
  sort(unique(as.integer(pmin(pmax(value + offsets, lower), upper))))
}
around_numeric <- function(values, lower, upper, digits = 6L) {
  sort(unique(round(pmin(pmax(values, lower), upper), digits)))
}

xgboost_local_full <- CJ(
  nrounds = around_integer(
    best_coarse_parameters$nrounds,
    c(-200L, -100L, 0L, 100L, 200L),
    50L, 1000L
  ),
  max_depth = around_integer(
    best_coarse_parameters$max_depth,
    c(-1L, 0L, 1L),
    1L, 4L
  ),
  learning_rate = around_numeric(
    best_coarse_parameters$learning_rate * c(0.60, 0.80, 1.00, 1.20, 1.50),
    0.005, 0.15
  ),
  min_child_weight = around_numeric(
    best_coarse_parameters$min_child_weight * c(0.50, 1.00, 2.00),
    0.50, 30
  ),
  subsample = around_numeric(
    best_coarse_parameters$subsample + c(-0.10, 0, 0.10),
    0.60, 1.00
  ),
  colsample_bytree = around_numeric(
    best_coarse_parameters$colsample_bytree + c(-0.15, 0, 0.15),
    0.67, 1.00
  ),
  reg_lambda = around_numeric(
    best_coarse_parameters$reg_lambda * c(0.50, 1.00, 2.00),
    0.01, 50
  ),
  reg_alpha = around_numeric(
    c(0, best_coarse_parameters$reg_alpha * c(0.50, 1.00, 2.00)),
    0, 5
  ),
  sorted = TRUE
)
set.seed(seed_from("xgboost", "local-grid"))
local_sample_size <- min(120L, nrow(xgboost_local_full))
xgboost_local_grid <- xgboost_local_full[sample.int(.N, local_sample_size)]
xgboost_local_grid <- unique(rbindlist(list(
  xgboost_local_grid,
  as.data.table(best_coarse_parameters)
)), by = names(xgboost_full_grid))

message("Searching XGBoost local grid by Mean Rolling Brier ...")
xgboost_local_search <- evaluate_grid(
  "XGBoost", xgboost_local_grid, train_data, folds, "local"
)

xgboost_summary <- rbindlist(list(
  xgboost_coarse_search$Summary,
  xgboost_local_search$Summary
), fill = TRUE)
setorder(
  xgboost_summary,
  MeanRollingBrier, SDRollingBrier, PooledOOFBrier, ConfigID
)
best_xgboost <- xgboost_summary[1L]

if (grepl("_coarse_", best_xgboost$ConfigID)) {
  best_xgboost_predictions <- find_predictions(
    xgboost_coarse_search,
    best_xgboost$ConfigID
  )
  best_xgboost_index <- as.integer(sub(".*_", "", best_xgboost$ConfigID))
  best_xgboost_parameters <- as.list(xgboost_coarse_grid[best_xgboost_index])
} else {
  best_xgboost_predictions <- find_predictions(
    xgboost_local_search,
    best_xgboost$ConfigID
  )
  best_xgboost_index <- as.integer(sub(".*_", "", best_xgboost$ConfigID))
  best_xgboost_parameters <- as.list(xgboost_local_grid[best_xgboost_index])
}

# Ensemble weights: coarse 0.05 grid, followed by 0.01 local search.
# Search both the newly tuned component pair and the exact current component
# pair. This prevents a newly tuned single model from destroying useful error
# complementarity that already exists in the current ensemble.
tuned_pair_predictions <- merge(
  best_elasticnet_predictions[, .(
    RowID, Fold, HeldOutSeason, Outcome, ElasticNetPred = Pred
  )],
  best_xgboost_predictions[, .(RowID, XGBoostPred = Pred)],
  by = "RowID",
  all = FALSE
)
setorder(tuned_pair_predictions, RowID)

evaluate_weight <- function(pair_predictions, elasticnet_weight, phase, pair_type) {
  probability <- clip_probability(
    elasticnet_weight * pair_predictions$ElasticNetPred +
      (1 - elasticnet_weight) * pair_predictions$XGBoostPred
  )
  yearly <- data.table(
    HeldOutSeason = pair_predictions$HeldOutSeason,
    Outcome = pair_predictions$Outcome,
    Pred = probability
  )[, .(
    Brier = brier_score(Outcome, Pred),
    N = .N
  ), by = HeldOutSeason]
  data.table(
    PairType = pair_type,
    Phase = phase,
    ElasticNetWeight = elasticnet_weight,
    XGBoostWeight = 1 - elasticnet_weight,
    MeanRollingBrier = mean(yearly$Brier),
    SDRollingBrier = stats::sd(yearly$Brier),
    PooledOOFBrier = brier_score(pair_predictions$Outcome, probability)
  )
}

search_pair_weights <- function(pair_predictions, pair_type) {
  coarse_weights <- seq(0, 1, by = 0.05)
  coarse_results <- rbindlist(lapply(coarse_weights, function(weight) {
    evaluate_weight(pair_predictions, weight, "coarse_0.05", pair_type)
  }))
  setorder(coarse_results, MeanRollingBrier, SDRollingBrier, ElasticNetWeight)
  best_coarse_weight <- coarse_results$ElasticNetWeight[[1L]]

  local_lower <- max(0, best_coarse_weight - 0.05)
  local_upper <- min(1, best_coarse_weight + 0.05)
  local_weights <- round(seq(local_lower, local_upper, by = 0.01), 2L)
  local_results <- rbindlist(lapply(local_weights, function(weight) {
    evaluate_weight(pair_predictions, weight, "local_0.01", pair_type)
  }))

  all_results <- unique(
    rbindlist(list(coarse_results, local_results)),
    by = c("PairType", "ElasticNetWeight", "XGBoostWeight")
  )
  setorder(all_results, MeanRollingBrier, SDRollingBrier, ElasticNetWeight)
  list(All = all_results, Best = all_results[1L])
}

current_pair_weight_search <- search_pair_weights(
  current_merged,
  "Current parameters"
)
tuned_pair_weight_search <- search_pair_weights(
  tuned_pair_predictions,
  "Retuned single-model parameters"
)

weight_results <- rbindlist(list(
  current_pair_weight_search$All,
  tuned_pair_weight_search$All
))
setorder(
  weight_results,
  MeanRollingBrier, SDRollingBrier, PairType, ElasticNetWeight
)
best_current_pair_weight <- current_pair_weight_search$Best
best_tuned_pair_weight <- tuned_pair_weight_search$Best
best_weight <- weight_results[1L]

selected_pair_predictions <- if (best_weight$PairType == "Current parameters") {
  copy(current_merged)
} else {
  copy(tuned_pair_predictions)
}
selected_pair_predictions[, EnsemblePred := clip_probability(
  best_weight$ElasticNetWeight * ElasticNetPred +
    best_weight$XGBoostWeight * XGBoostPred
)]
tuned_pair_predictions[, EnsemblePred := clip_probability(
  best_tuned_pair_weight$ElasticNetWeight * ElasticNetPred +
    best_tuned_pair_weight$XGBoostWeight * XGBoostPred
)]

# All selection is frozen above. Only now fit on full 2017-2024 and score 2025 once.
message("All choices frozen. Running the one-time 2025 validation ...")
current_elasticnet_full_fit <- fit_elasticnet(
  train_data,
  current_elasticnet_parameters
)
current_xgboost_full_fit <- fit_xgboost(
  train_data,
  current_xgboost_parameters,
  seed_from("XGBoost", "XGBoost_003", "validation-fit")
)
best_elasticnet_full_fit <- fit_elasticnet(
  train_data,
  best_elasticnet_parameters
)
best_xgboost_full_fit <- fit_xgboost(
  train_data,
  best_xgboost_parameters,
  seed_from("rolling-xgboost", "frozen-2025")
)

frozen_predictions <- data.table(
  Season = frozen_2025$Season,
  Outcome = frozen_2025$Outcome,
  CurrentElasticNetPred = predict_elasticnet(
    current_elasticnet_full_fit,
    frozen_2025,
    current_elasticnet_parameters$lambda
  ),
  CurrentXGBoostPred = predict_xgboost(
    current_xgboost_full_fit,
    frozen_2025
  ),
  BestElasticNetPred = predict_elasticnet(
    best_elasticnet_full_fit,
    frozen_2025,
    best_elasticnet_parameters$lambda
  ),
  BestXGBoostPred = predict_xgboost(
    best_xgboost_full_fit,
    frozen_2025
  )
)
frozen_predictions[, Current5050Pred := clip_probability(
  0.50 * CurrentElasticNetPred + 0.50 * CurrentXGBoostPred
)]
frozen_predictions[, TunedComponentsEnsemblePred := clip_probability(
  best_tuned_pair_weight$ElasticNetWeight * BestElasticNetPred +
    best_tuned_pair_weight$XGBoostWeight * BestXGBoostPred
)]
if (best_weight$PairType == "Current parameters") {
  frozen_predictions[, BestOverallEnsemblePred := clip_probability(
    best_weight$ElasticNetWeight * CurrentElasticNetPred +
      best_weight$XGBoostWeight * CurrentXGBoostPred
  )]
} else {
  frozen_predictions[, BestOverallEnsemblePred := clip_probability(
    best_weight$ElasticNetWeight * BestElasticNetPred +
      best_weight$XGBoostWeight * BestXGBoostPred
  )]
}

frozen_performance <- rbindlist(list(
  data.table(
    Model = "Current 50/50 baseline",
    Brier2025 = brier_score(frozen_predictions$Outcome, frozen_predictions$Current5050Pred)
  ),
  data.table(
    Model = "Best ElasticNet",
    Brier2025 = brier_score(frozen_predictions$Outcome, frozen_predictions$BestElasticNetPred)
  ),
  data.table(
    Model = "Best XGBoost",
    Brier2025 = brier_score(frozen_predictions$Outcome, frozen_predictions$BestXGBoostPred)
  ),
  data.table(
    Model = "Tuned-components ensemble",
    Brier2025 = brier_score(
      frozen_predictions$Outcome,
      frozen_predictions$TunedComponentsEnsemblePred
    )
  ),
  data.table(
    Model = "Best overall ensemble",
    Brier2025 = brier_score(
      frozen_predictions$Outcome,
      frozen_predictions$BestOverallEnsemblePred
    )
  )
))

selected_yearly <- rbindlist(list(
  current_yearly[, `:=`(
    Model = "Current 50/50 baseline",
    ElasticNetWeight = 0.50,
    XGBoostWeight = 0.50
  )],
  best_elasticnet_predictions[, .(
    Brier = brier_score(Outcome, Pred),
    N = .N
  ), by = HeldOutSeason][, `:=`(
    Model = "Best ElasticNet",
    ElasticNetWeight = 1.00,
    XGBoostWeight = 0.00
  )],
  best_xgboost_predictions[, .(
    Brier = brier_score(Outcome, Pred),
    N = .N
  ), by = HeldOutSeason][, `:=`(
    Model = "Best XGBoost",
    ElasticNetWeight = 0.00,
    XGBoostWeight = 1.00
  )],
  tuned_pair_predictions[, .(
    Brier = brier_score(Outcome, EnsemblePred),
    N = .N
  ), by = HeldOutSeason][, `:=`(
    Model = "Tuned-components ensemble",
    ElasticNetWeight = best_tuned_pair_weight$ElasticNetWeight,
    XGBoostWeight = best_tuned_pair_weight$XGBoostWeight
  )],
  selected_pair_predictions[, .(
    Brier = brier_score(Outcome, EnsemblePred),
    N = .N
  ), by = HeldOutSeason][, `:=`(
    Model = "Best overall ensemble",
    ElasticNetWeight = best_weight$ElasticNetWeight,
    XGBoostWeight = best_weight$XGBoostWeight
  )]
), fill = TRUE)
setcolorder(selected_yearly, c(
  "Model", "ElasticNetWeight", "XGBoostWeight",
  "HeldOutSeason", "Brier", "N"
))
setorder(selected_yearly, Model, HeldOutSeason)

summary_results <- rbindlist(list(
  data.table(
    Result = "Current 50/50 baseline",
    MeanRollingBrier = current_mean_rolling_brier,
    SDRollingBrier = stats::sd(current_yearly$Brier),
    PooledOOFBrier = brier_score(current_merged$Outcome, current_merged$Pred),
    ElasticNetWeight = 0.50,
    XGBoostWeight = 0.50,
    Parameters = paste0(
      "ElasticNet[", parameter_text(current_elasticnet_parameters), "]; ",
      "XGBoost[", parameter_text(current_xgboost_parameters), "]"
    )
  ),
  data.table(
    Result = "Best ElasticNet",
    MeanRollingBrier = best_elasticnet$MeanRollingBrier,
    SDRollingBrier = best_elasticnet$SDRollingBrier,
    PooledOOFBrier = best_elasticnet$PooledOOFBrier,
    ElasticNetWeight = 1.00,
    XGBoostWeight = 0.00,
    Parameters = best_elasticnet$Parameters
  ),
  data.table(
    Result = "Best XGBoost",
    MeanRollingBrier = best_xgboost$MeanRollingBrier,
    SDRollingBrier = best_xgboost$SDRollingBrier,
    PooledOOFBrier = best_xgboost$PooledOOFBrier,
    ElasticNetWeight = 0.00,
    XGBoostWeight = 1.00,
    Parameters = best_xgboost$Parameters
  ),
  data.table(
    Result = "Tuned-components ensemble",
    MeanRollingBrier = best_tuned_pair_weight$MeanRollingBrier,
    SDRollingBrier = best_tuned_pair_weight$SDRollingBrier,
    PooledOOFBrier = best_tuned_pair_weight$PooledOOFBrier,
    ElasticNetWeight = best_tuned_pair_weight$ElasticNetWeight,
    XGBoostWeight = best_tuned_pair_weight$XGBoostWeight,
    Parameters = paste0(
      sprintf("%.2f", best_tuned_pair_weight$ElasticNetWeight),
      "*Best ElasticNet + ",
      sprintf("%.2f", best_tuned_pair_weight$XGBoostWeight),
      "*Best XGBoost"
    )
  ),
  data.table(
    Result = "Best overall ensemble",
    MeanRollingBrier = best_weight$MeanRollingBrier,
    SDRollingBrier = best_weight$SDRollingBrier,
    PooledOOFBrier = best_weight$PooledOOFBrier,
    ElasticNetWeight = best_weight$ElasticNetWeight,
    XGBoostWeight = best_weight$XGBoostWeight,
    Parameters = paste0(
      best_weight$PairType, "; ",
      sprintf("%.2f", best_weight$ElasticNetWeight),
      "*ElasticNet + ",
      sprintf("%.2f", best_weight$XGBoostWeight),
      "*XGBoost"
    )
  )
))
summary_results <- merge(summary_results, frozen_performance, by.x = "Result", by.y = "Model")
summary_results[, ImprovementVsCurrent5050 :=
  current_mean_rolling_brier - MeanRollingBrier]
setorder(summary_results, MeanRollingBrier, Result)

config <- data.table(
  Setting = c(
    "Fixed features",
    "Selection metric",
    "Train seasons",
    "Rolling held-out seasons",
    "Frozen validation season",
    "ElasticNet configurations",
    "XGBoost coarse configurations",
    "XGBoost local configurations",
    "Coarse ensemble weight step",
    "Local ensemble weight step",
    "Master seed",
    "Threads per XGBoost fit",
    "2025 policy"
  ),
  Value = c(
    paste(FEATURES, collapse = ", "),
    "Equal-weight mean of the five held-out season Brier scores",
    "2017-2024; 2020 absent",
    paste(EXPECTED_HELD_OUT_SEASONS, collapse = ", "),
    "2025",
    nrow(elasticnet_grid),
    nrow(xgboost_coarse_grid),
    nrow(xgboost_local_grid),
    "0.05 from 0 to 1",
    "0.01 around the best coarse weight",
    MASTER_SEED,
    THREADS,
    "Used exactly once after all parameters and weights were frozen"
  )
)

if (nrow(selected_pair_predictions) != EXPECTED_OOF_ROWS ||
    anyNA(selected_pair_predictions)) {
  stop("Selected OOF prediction audit failed.", call. = FALSE)
}
if (any(weight_results$ElasticNetWeight < 0 | weight_results$ElasticNetWeight > 1)) {
  stop("Ensemble weight audit failed.", call. = FALSE)
}
if (any(!is.finite(summary_results$MeanRollingBrier)) ||
    any(!is.finite(frozen_performance$Brier2025))) {
  stop("Final metric audit failed.", call. = FALSE)
}

elasticnet_grid_results <- copy(elasticnet_search$Summary)
setorder(elasticnet_grid_results, MeanRollingBrier, SDRollingBrier, ConfigID)
elasticnet_grid_results[, Rank := seq_len(.N)]

xgboost_grid_results <- copy(xgboost_summary)
setorder(xgboost_grid_results, MeanRollingBrier, SDRollingBrier, ConfigID)
xgboost_grid_results[, Rank := seq_len(.N)]

weight_results[, Rank := seq_len(.N)]

write_output <- function(data, file_name) {
  fwrite(data, file.path(OUTPUT_DIR, file_name), bom = TRUE)
}

write_output(environment_audit, "men_rolling_tuning_environment.csv")
write_output(config, "men_rolling_tuning_config.csv")
write_output(folds, "men_rolling_tuning_folds.csv")
write_output(elasticnet_grid_results, "men_rolling_tuning_elasticnet_grid.csv")
write_output(xgboost_grid_results, "men_rolling_tuning_xgboost_grid.csv")
write_output(weight_results, "men_rolling_tuning_ensemble_weights.csv")
write_output(summary_results, "men_rolling_tuning_summary.csv")
write_output(selected_yearly, "men_rolling_tuning_yearly_brier.csv")
write_output(frozen_performance, "men_rolling_tuning_frozen_2025.csv")
write_output(frozen_predictions, "men_rolling_tuning_frozen_2025_predictions.csv")

message("Rolling optimization completed.")
message(sprintf("Current 50/50 Mean Rolling Brier: %.6f", current_mean_rolling_brier))
message(sprintf("Best ElasticNet Mean Rolling Brier: %.6f", best_elasticnet$MeanRollingBrier))
message(sprintf("Best XGBoost Mean Rolling Brier: %.6f", best_xgboost$MeanRollingBrier))
message(sprintf(
  "Best overall ensemble (%s): ElasticNet %.2f / XGBoost %.2f; Mean Rolling Brier %.6f",
  best_weight$PairType,
  best_weight$ElasticNetWeight,
  best_weight$XGBoostWeight,
  best_weight$MeanRollingBrier
))
message(sprintf(
  "One-time frozen 2025 ensemble Brier: %.6f",
  frozen_performance[Model == "Best overall ensemble", Brier2025]
))
