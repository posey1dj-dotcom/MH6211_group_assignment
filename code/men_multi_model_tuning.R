# Men's NCAA multi-model tuning after Beam-SFFS feature selection
#
# Experimental design
# -------------------
# 1. Run the same model families on both frozen SFFS feature schemes.
# 2. Use 2017-2024 only for model / hyperparameter selection.
# 3. Use expanding-window season folds with held-out seasons
#    2019, 2021, 2022, 2023 and 2024.
# 4. Rank configurations by pooled OOF Brier Score. Retain yearly Brier,
#    LogLoss, AUC and calibration statistics as diagnostics.
# 5. Keep 2025 completely outside tuning. Evaluate it only after every
#    model configuration and blend weight has been frozen.
# 6. Refit frozen winners on 2017-2025 before predicting 2026.
#
# Run from the project root in the requested R 4.6.0 environment.

options(stringsAsFactors = FALSE)

OUTPUT_DIR <- Sys.getenv("NCAA_MODEL_TUNING_OUTPUT_DIR", unset = "result")
dir.create(OUTPUT_DIR, recursive = TRUE, showWarnings = FALSE)

MASTER_SEED <- 20260903L
THREADS <- 1L
EXPECTED_FOLD_SEASONS <- c(2019L, 2021L, 2022L, 2023L, 2024L)
EXPECTED_OOF_ROWS <- 334L
PROBABILITY_EPSILON <- 1e-6
PRACTICAL_BRIER_IMPROVEMENT <- 0.001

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

SCHEMES <- list(
  threshold_001 = list(
    Scheme = "SFFS threshold 0.001",
    ThresholdLabel = "0.001",
    Threshold = 0.001,
    HistoryFile = "result/men_sffs_threshold_001_train_validation.csv",
    TestFile = "result/men_sffs_threshold_001_test_2026.csv",
    Features = c(
      "MasseyStdDiff",
      "OffEffDiff",
      "ConferenceStrengthDiff"
    ),
    ExpectedLogisticOOFBrier = 0.2005925660
  ),
  threshold_0005 = list(
    Scheme = "SFFS threshold 0.0005",
    ThresholdLabel = "0.0005",
    Threshold = 0.0005,
    HistoryFile = "result/men_sffs_threshold_0005_train_validation.csv",
    TestFile = "result/men_sffs_threshold_0005_test_2026.csv",
    Features = c(
      "MasseyStdDiff",
      "OffEffDiff",
      "ConferenceStrengthDiff",
      "AvgBlkDiff"
    ),
    ExpectedLogisticOOFBrier = 0.2000286194
  )
)

clip_probability <- function(probability) {
  pmin(pmax(as.numeric(probability), PROBABILITY_EPSILON), 1 - PROBABILITY_EPSILON)
}

brier_score <- function(outcome, probability) {
  mean((clip_probability(probability) - outcome)^2)
}

log_loss <- function(outcome, probability) {
  probability <- clip_probability(probability)
  -mean(outcome * log(probability) + (1 - outcome) * log(1 - probability))
}

auc_score <- function(outcome, probability) {
  if (length(unique(outcome)) < 2L) return(NA_real_)
  as.numeric(pROC::auc(pROC::roc(
    response = outcome,
    predictor = probability,
    levels = c(0, 1),
    direction = "<",
    quiet = TRUE
  )))
}

calibration_stats <- function(outcome, probability) {
  probability <- clip_probability(probability)
  linear_predictor <- stats::qlogis(probability)
  fit <- tryCatch(
    suppressWarnings(stats::glm(
      outcome ~ linear_predictor,
      family = stats::binomial(),
      control = stats::glm.control(maxit = 100L)
    )),
    error = function(error) NULL
  )
  if (is.null(fit) || !isTRUE(fit$converged)) {
    return(c(Intercept = NA_real_, Slope = NA_real_))
  }
  coefficients <- stats::coef(fit)
  c(
    Intercept = unname(coefficients[[1L]]),
    Slope = unname(coefficients[[2L]])
  )
}

seed_from <- function(...) {
  text <- paste(..., collapse = "|")
  value <- sum(utf8ToInt(text) * seq_along(utf8ToInt(text)))
  as.integer((MASTER_SEED + value) %% .Machine$integer.max)
}

parameter_text <- function(parameters) {
  if (length(parameters) == 0L) return("None")
  paste(
    paste0(
      names(parameters),
      "=",
      vapply(parameters, function(value) paste(value, collapse = "/"), character(1))
    ),
    collapse = "; "
  )
}

matrix_from <- function(data, features) {
  matrix <- as.matrix(data[, ..features])
  storage.mode(matrix) <- "double"
  matrix
}

quadratic_matrix <- function(data, features) {
  linear <- matrix_from(data, features)
  pieces <- list(linear)
  names_list <- list(features)

  squares <- linear^2
  colnames(squares) <- paste0(features, "_Sq")
  pieces[[length(pieces) + 1L]] <- squares
  names_list[[length(names_list) + 1L]] <- colnames(squares)

  if (length(features) >= 2L) {
    interaction_pairs <- utils::combn(seq_along(features), 2L)
    interactions <- vapply(seq_len(ncol(interaction_pairs)), function(index) {
      linear[, interaction_pairs[1L, index]] * linear[, interaction_pairs[2L, index]]
    }, numeric(nrow(linear)))
    if (is.null(dim(interactions))) interactions <- matrix(interactions, ncol = 1L)
    colnames(interactions) <- vapply(seq_len(ncol(interaction_pairs)), function(index) {
      paste0(
        features[interaction_pairs[1L, index]],
        "_X_",
        features[interaction_pairs[2L, index]]
      )
    }, character(1))
    pieces[[length(pieces) + 1L]] <- interactions
    names_list[[length(names_list) + 1L]] <- colnames(interactions)
  }

  result <- do.call(cbind, pieces)
  colnames(result) <- unlist(names_list, use.names = FALSE)
  storage.mode(result) <- "double"
  result
}

fit_model <- function(model_name, training_data, features, parameters, seed) {
  outcome <- training_data$Outcome
  linear_matrix <- matrix_from(training_data, features)

  if (model_name == "Intercept") {
    return(list(Type = model_name, Probability = mean(outcome)))
  }

  if (model_name == "Logistic") {
    centers <- colMeans(linear_matrix)
    scales <- apply(linear_matrix, 2L, stats::sd)
    if (any(!is.finite(scales) | scales <= 0)) {
      stop("Invalid training-fold scale in Logistic.", call. = FALSE)
    }
    scaled <- scale(linear_matrix, center = centers, scale = scales)
    fit_data <- as.data.frame(scaled)
    fit_data$Outcome <- outcome
    fit <- suppressWarnings(stats::glm(
      Outcome ~ ., data = fit_data, family = stats::binomial(),
      control = stats::glm.control(maxit = 100L)
    ))
    if (!isTRUE(fit$converged)) stop("Logistic did not converge.", call. = FALSE)
    return(list(
      Type = model_name,
      Fit = fit,
      Centers = centers,
      Scales = scales,
      FeatureNames = features
    ))
  }

  if (model_name %in% c("ElasticNetLinear", "ElasticNetQuadratic")) {
    design <- if (model_name == "ElasticNetLinear") {
      linear_matrix
    } else {
      quadratic_matrix(training_data, features)
    }
    fit <- glmnet::glmnet(
      x = design,
      y = outcome,
      family = "binomial",
      alpha = parameters$alpha,
      lambda = parameters$lambda,
      standardize = TRUE,
      intercept = TRUE,
      control = list(thresh = 1e-9, maxit = 100000L)
    )
    return(list(
      Type = model_name,
      Fit = fit,
      Lambda = parameters$lambda,
      Features = features
    ))
  }

  if (model_name == "RandomForest") {
    set.seed(seed)
    fit <- randomForest::randomForest(
      x = linear_matrix,
      y = factor(outcome, levels = c(0, 1)),
      ntree = parameters$ntree,
      mtry = parameters$mtry,
      nodesize = parameters$nodesize,
      maxnodes = parameters$maxnodes,
      keep.forest = TRUE
    )
    return(list(Type = model_name, Fit = fit, Features = features))
  }

  if (model_name == "XGBoost") {
    fit <- xgboost::xgboost(
      x = linear_matrix,
      y = factor(outcome, levels = c(0, 1)),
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
    return(list(Type = model_name, Fit = fit, Features = features))
  }

  if (model_name == "LightGBM") {
    dataset <- lightgbm::lgb.Dataset(linear_matrix, label = outcome)
    fit <- lightgbm::lgb.train(
      params = list(
        objective = "binary",
        metric = "binary_logloss",
        learning_rate = parameters$learning_rate,
        num_leaves = parameters$num_leaves,
        max_depth = parameters$max_depth,
        min_data_in_leaf = parameters$min_data_in_leaf,
        feature_fraction = parameters$feature_fraction,
        bagging_fraction = parameters$bagging_fraction,
        bagging_freq = if (parameters$bagging_fraction < 1) 1L else 0L,
        lambda_l1 = parameters$lambda_l1,
        lambda_l2 = parameters$lambda_l2,
        seed = seed,
        feature_fraction_seed = seed,
        bagging_seed = seed,
        data_random_seed = seed,
        deterministic = TRUE,
        force_col_wise = TRUE,
        num_threads = THREADS,
        verbosity = -1L
      ),
      data = dataset,
      nrounds = parameters$nrounds,
      verbose = -1L
    )
    return(list(Type = model_name, Fit = fit, Features = features))
  }

  if (model_name == "CatBoost") {
    pool <- catboost::catboost.load_pool(linear_matrix, label = outcome)
    fit <- catboost::catboost.train(
      pool,
      NULL,
      params = list(
        loss_function = "Logloss",
        eval_metric = "Logloss",
        iterations = parameters$iterations,
        depth = parameters$depth,
        learning_rate = parameters$learning_rate,
        l2_leaf_reg = parameters$l2_leaf_reg,
        random_strength = parameters$random_strength,
        bagging_temperature = parameters$bagging_temperature,
        rsm = parameters$rsm,
        random_seed = seed,
        thread_count = THREADS,
        logging_level = "Silent",
        allow_writing_files = FALSE
      )
    )
    return(list(Type = model_name, Fit = fit, Features = features))
  }

  stop("Unknown model: ", model_name, call. = FALSE)
}

predict_model <- function(fitted_model, new_data) {
  model_name <- fitted_model$Type

  if (model_name == "Intercept") {
    return(rep(fitted_model$Probability, nrow(new_data)))
  }

  if (model_name == "Logistic") {
    matrix <- matrix_from(new_data, fitted_model$FeatureNames)
    scaled <- scale(
      matrix,
      center = fitted_model$Centers,
      scale = fitted_model$Scales
    )
    return(as.numeric(stats::predict(
      fitted_model$Fit,
      newdata = as.data.frame(scaled),
      type = "response"
    )))
  }

  if (model_name %in% c("ElasticNetLinear", "ElasticNetQuadratic")) {
    design <- if (model_name == "ElasticNetLinear") {
      matrix_from(new_data, fitted_model$Features)
    } else {
      quadratic_matrix(new_data, fitted_model$Features)
    }
    return(as.numeric(predict(
      fitted_model$Fit,
      newx = design,
      s = fitted_model$Lambda,
      type = "response"
    )))
  }

  if (model_name == "RandomForest") {
    matrix <- matrix_from(new_data, fitted_model$Features)
    return(as.numeric(predict(fitted_model$Fit, matrix, type = "prob")[, "1"]))
  }

  if (model_name == "XGBoost") {
    matrix <- matrix_from(new_data, fitted_model$Features)
    return(as.numeric(predict(fitted_model$Fit, matrix)))
  }

  if (model_name == "LightGBM") {
    matrix <- matrix_from(new_data, fitted_model$Features)
    return(as.numeric(predict(fitted_model$Fit, matrix)))
  }

  if (model_name == "CatBoost") {
    matrix <- matrix_from(new_data, fitted_model$Features)
    pool <- catboost::catboost.load_pool(matrix)
    return(as.numeric(catboost::catboost.predict(
      fitted_model$Fit,
      pool,
      prediction_type = "Probability"
    )))
  }

  stop("Unknown fitted model type: ", model_name, call. = FALSE)
}

sample_grid <- function(grid, size, seed) {
  grid <- unique(as.data.table(grid))
  if (nrow(grid) <= size) return(grid)
  set.seed(seed)
  grid[sample.int(.N, size)]
}

rows_to_parameters <- function(grid) {
  lapply(seq_len(nrow(grid)), function(index) as.list(grid[index]))
}

make_model_configurations <- function(model_name, feature_count, seed) {
  if (model_name %in% c("Intercept", "Logistic")) return(list(list()))

  if (model_name %in% c("ElasticNetLinear", "ElasticNetQuadratic")) {
    grid <- CJ(
      alpha = c(0, 0.25, 0.5, 0.75, 1),
      lambda = 10^seq(-4, 0, length.out = 9),
      sorted = TRUE
    )
    return(rows_to_parameters(grid))
  }

  if (model_name == "RandomForest") {
    grid <- CJ(
      mtry = seq_len(feature_count),
      nodesize = c(3L, 8L, 15L),
      maxnodes = c(6L, 12L, 24L),
      sorted = TRUE
    )
    grid[, ntree := 1000L]
    return(rows_to_parameters(grid))
  }

  if (model_name == "XGBoost") {
    grid <- CJ(
      nrounds = c(50L, 150L, 300L, 600L),
      max_depth = c(1L, 2L, 3L),
      learning_rate = c(0.02, 0.05, 0.10),
      min_child_weight = c(1, 5, 10),
      subsample = c(0.8, 1.0),
      colsample_bytree = c(0.75, 1.0),
      reg_lambda = c(1, 5),
      reg_alpha = c(0, 0.1),
      sorted = TRUE
    )
    return(rows_to_parameters(sample_grid(grid, 40L, seed)))
  }

  if (model_name == "LightGBM") {
    grid <- CJ(
      nrounds = c(50L, 150L, 300L, 600L),
      learning_rate = c(0.02, 0.05, 0.10),
      num_leaves = c(3L, 5L, 7L, 15L),
      max_depth = c(2L, 3L, 4L),
      min_data_in_leaf = c(5L, 10L, 20L),
      feature_fraction = c(0.75, 1.0),
      bagging_fraction = c(0.8, 1.0),
      lambda_l1 = c(0, 0.1),
      lambda_l2 = c(1, 5),
      sorted = TRUE
    )
    grid <- grid[num_leaves <= 2^max_depth]
    return(rows_to_parameters(sample_grid(grid, 40L, seed)))
  }

  if (model_name == "CatBoost") {
    grid <- CJ(
      iterations = c(100L, 250L, 500L),
      depth = c(2L, 3L, 4L, 5L),
      learning_rate = c(0.02, 0.05, 0.10),
      l2_leaf_reg = c(1, 3, 10),
      random_strength = c(0, 1),
      bagging_temperature = c(0, 1, 3),
      rsm = c(0.75, 1.0),
      sorted = TRUE
    )
    return(rows_to_parameters(sample_grid(grid, 30L, seed)))
  }

  stop("Unknown model for configuration grid: ", model_name, call. = FALSE)
}

evaluate_configuration <- function(
  scheme_key,
  scheme,
  model_name,
  config_id,
  parameters,
  train_data,
  folds
) {
  prediction_parts <- vector("list", nrow(folds))
  error_text <- NA_character_

  for (fold_index in seq_len(nrow(folds))) {
    held_out_season <- folds$HeldOutSeason[[fold_index]]
    fold_train <- train_data[Season < held_out_season]
    fold_test <- train_data[Season == held_out_season]
    # Use the same fold seed across feature schemes for a fairer comparison.
    fold_seed <- seed_from(model_name, config_id, held_out_season)

    result <- tryCatch({
      fitted <- fit_model(
        model_name,
        fold_train,
        scheme$Features,
        parameters,
        fold_seed
      )
      probability <- clip_probability(predict_model(fitted, fold_test))
      if (length(probability) != nrow(fold_test) || any(!is.finite(probability))) {
        stop("Invalid held-out probabilities.", call. = FALSE)
      }
      data.table(
        RowID = fold_test$RowID,
        Fold = fold_index,
        HeldOutSeason = held_out_season,
        Outcome = fold_test$Outcome,
        Pred = probability
      )
    }, error = function(error) {
      error_text <<- conditionMessage(error)
      NULL
    })

    if (is.null(result)) break
    prediction_parts[[fold_index]] <- result
  }

  if (!is.na(error_text)) {
    summary <- data.table(
      SchemeKey = scheme_key,
      Scheme = scheme$Scheme,
      ThresholdLabel = scheme$ThresholdLabel,
      Model = model_name,
      ConfigID = config_id,
      Parameters = parameter_text(parameters),
      PooledOOFBrier = NA_real_,
      MeanSeasonBrier = NA_real_,
      SDSeasonBrier = NA_real_,
      OOFLogLoss = NA_real_,
      OOFAUC = NA_real_,
      CalibrationIntercept = NA_real_,
      CalibrationSlope = NA_real_,
      PredictionN = 0L,
      Status = "ERROR",
      Error = error_text
    )
    return(list(Summary = summary, Predictions = NULL))
  }

  predictions <- rbindlist(prediction_parts)
  setorder(predictions, RowID)
  season_metrics <- predictions[, .(
    SeasonBrier = brier_score(Outcome, Pred)
  ), by = HeldOutSeason]
  calibration <- calibration_stats(predictions$Outcome, predictions$Pred)

  summary <- data.table(
    SchemeKey = scheme_key,
    Scheme = scheme$Scheme,
    ThresholdLabel = scheme$ThresholdLabel,
    Model = model_name,
    ConfigID = config_id,
    Parameters = parameter_text(parameters),
    PooledOOFBrier = brier_score(predictions$Outcome, predictions$Pred),
    MeanSeasonBrier = mean(season_metrics$SeasonBrier),
    SDSeasonBrier = stats::sd(season_metrics$SeasonBrier),
    OOFLogLoss = log_loss(predictions$Outcome, predictions$Pred),
    OOFAUC = auc_score(predictions$Outcome, predictions$Pred),
    CalibrationIntercept = calibration[["Intercept"]],
    CalibrationSlope = calibration[["Slope"]],
    PredictionN = nrow(predictions),
    Status = "OK",
    Error = NA_character_
  )

  predictions[, `:=`(
    SchemeKey = scheme_key,
    Scheme = scheme$Scheme,
    ThresholdLabel = scheme$ThresholdLabel,
    Model = model_name,
    ConfigID = config_id
  )]
  setcolorder(predictions, c(
    "SchemeKey", "Scheme", "ThresholdLabel", "Model", "ConfigID",
    "RowID", "Fold", "HeldOutSeason", "Outcome", "Pred"
  ))

  list(Summary = summary, Predictions = predictions)
}

MODEL_NAMES <- c(
  "Intercept",
  "Logistic",
  "ElasticNetLinear",
  "ElasticNetQuadratic",
  "RandomForest",
  "XGBoost",
  "LightGBM",
  "CatBoost"
)

tuning_summaries <- list()
prediction_registry <- list()
configuration_registry <- list()
scheme_data_registry <- list()
summary_index <- 0L

for (scheme_key in names(SCHEMES)) {
  scheme <- SCHEMES[[scheme_key]]
  message("Preparing ", scheme$Scheme, " ...")

  if (!file.exists(scheme$HistoryFile) || !file.exists(scheme$TestFile)) {
    stop("Missing scheme input file(s) for ", scheme_key, call. = FALSE)
  }

  history <- fread(scheme$HistoryFile)
  test <- fread(scheme$TestFile)

  required_history <- c("Season", "Split", "Outcome", scheme$Features)
  required_test <- c("ID", "Season", "Team1", "Team2", scheme$Features)
  if (!all(required_history %in% names(history))) {
    stop("History schema mismatch for ", scheme_key, call. = FALSE)
  }
  if (!all(required_test %in% names(test))) {
    stop("Test schema mismatch for ", scheme_key, call. = FALSE)
  }
  if (anyNA(history[, ..required_history]) || anyNA(test[, ..required_test])) {
    stop("Missing selected-feature values for ", scheme_key, call. = FALSE)
  }

  train_data <- copy(history[Split == "Train"])
  validation_data <- copy(history[Split == "Validation"])
  setorder(train_data, Season)
  train_data[, RowID := .I]

  if (nrow(train_data) != 468L || nrow(validation_data) != 67L) {
    stop("Unexpected Train/Validation row count for ", scheme_key, call. = FALSE)
  }
  if (any(train_data$Season >= 2025L) || any(validation_data$Season != 2025L)) {
    stop("Time split audit failed for ", scheme_key, call. = FALSE)
  }
  if (!setequal(unique(train_data$Outcome), c(0L, 1L))) {
    stop("Outcome audit failed for ", scheme_key, call. = FALSE)
  }
  if ("Outcome" %in% names(test)) {
    stop("2026 Test unexpectedly contains Outcome for ", scheme_key, call. = FALSE)
  }
  if (any(test$Team1 >= test$Team2) || anyDuplicated(test$ID)) {
    stop("2026 pair orientation/ID audit failed for ", scheme_key, call. = FALSE)
  }

  observed_seasons <- sort(unique(train_data$Season))
  fold_seasons <- observed_seasons[seq_along(observed_seasons) > 2L]
  if (!identical(fold_seasons, EXPECTED_FOLD_SEASONS)) {
    stop("Unexpected held-out seasons for ", scheme_key, call. = FALSE)
  }
  folds <- data.table(
    Fold = seq_along(fold_seasons),
    HeldOutSeason = fold_seasons,
    TrainStartSeason = min(observed_seasons),
    TrainEndSeason = vapply(fold_seasons, function(season) {
      max(observed_seasons[observed_seasons < season])
    }, integer(1)),
    TrainN = vapply(fold_seasons, function(season) {
      train_data[Season < season, .N]
    }, integer(1)),
    HeldOutN = vapply(fold_seasons, function(season) {
      train_data[Season == season, .N]
    }, integer(1))
  )

  scheme_data_registry[[scheme_key]] <- list(
    Train = train_data,
    Validation = validation_data,
    Test = test,
    Folds = folds
  )

  for (model_name in MODEL_NAMES) {
    configurations <- make_model_configurations(
      model_name,
      length(scheme$Features),
      # XGBoost, LightGBM and CatBoost receive the same sampled grid in both
      # feature schemes. Random Forest enumerates its feature-count-specific grid.
      seed_from(model_name, "shared-grid")
    )
    message(
      "Tuning ", scheme$Scheme, " / ", model_name,
      " (", length(configurations), " configurations)"
    )

    for (config_index in seq_along(configurations)) {
      config_id <- sprintf("%s_%03d", model_name, config_index)
      parameters <- configurations[[config_index]]
      registry_key <- paste(scheme_key, model_name, config_id, sep = "|")
      configuration_registry[[registry_key]] <- parameters

      evaluated <- evaluate_configuration(
        scheme_key = scheme_key,
        scheme = scheme,
        model_name = model_name,
        config_id = config_id,
        parameters = parameters,
        train_data = train_data,
        folds = folds
      )

      summary_index <- summary_index + 1L
      tuning_summaries[[summary_index]] <- evaluated$Summary
      if (!is.null(evaluated$Predictions)) {
        prediction_registry[[registry_key]] <- evaluated$Predictions
      }

      if (config_index %% 10L == 0L || config_index == length(configurations)) {
        message("  completed ", config_index, "/", length(configurations))
      }
    }
  }
}

tuning_results <- rbindlist(tuning_summaries, fill = TRUE)
setorder(tuning_results, SchemeKey, Model, PooledOOFBrier, SDSeasonBrier, ConfigID)

if (tuning_results[Status == "OK", any(PredictionN != EXPECTED_OOF_ROWS)]) {
  stop("OOF prediction count audit failed.", call. = FALSE)
}

best_by_model <- tuning_results[Status == "OK", .SD[1L], by = .(SchemeKey, Model)]
best_by_model[, ModelRankWithinScheme := frank(
  PooledOOFBrier,
  ties.method = "first"
), by = SchemeKey]

# Reproduce the already-audited unpenalized SFFS logistic Brier values.
for (scheme_key in names(SCHEMES)) {
  observed <- best_by_model[
    SchemeKey == scheme_key & Model == "Logistic",
    PooledOOFBrier
  ]
  expected <- SCHEMES[[scheme_key]]$ExpectedLogisticOOFBrier
  if (length(observed) != 1L || abs(observed - expected) > 1e-6) {
    stop(
      "Logistic reproduction check failed for ", scheme_key,
      ": expected ", expected, " observed ", observed,
      call. = FALSE
    )
  }
}

selected_oof_parts <- list()
selected_season_parts <- list()
oof_index <- 0L

for (index in seq_len(nrow(best_by_model))) {
  row <- best_by_model[index]
  key <- paste(row$SchemeKey, row$Model, row$ConfigID, sep = "|")
  predictions <- copy(prediction_registry[[key]])
  predictions[, Parameters := row$Parameters]
  oof_index <- oof_index + 1L
  selected_oof_parts[[oof_index]] <- predictions
  selected_season_parts[[oof_index]] <- predictions[, .(
    SeasonBrier = brier_score(Outcome, Pred),
    SeasonLogLoss = log_loss(Outcome, Pred),
    SeasonAUC = auc_score(Outcome, Pred),
    N = .N
  ), by = .(
    SchemeKey, Scheme, ThresholdLabel, Model, ConfigID, Parameters,
    HeldOutSeason
  )]
}

selected_oof <- rbindlist(selected_oof_parts, fill = TRUE)
selected_season_brier <- rbindlist(selected_season_parts, fill = TRUE)

# Simple OOF blend search: pairwise blends among the three strongest base-model
# winners within each scheme. Weights are frozen before 2025 is touched.
blend_rows <- list()
blend_prediction_rows <- list()
blend_registry <- list()
blend_index <- 0L

for (scheme_key in names(SCHEMES)) {
  candidates <- best_by_model[
    SchemeKey == scheme_key & !Model %in% c("Intercept"),
  ][order(PooledOOFBrier)][1:min(3L, .N)]

  pairs <- utils::combn(candidates$Model, 2L, simplify = FALSE)
  for (pair in pairs) {
    first <- selected_oof[SchemeKey == scheme_key & Model == pair[[1L]]]
    second <- selected_oof[SchemeKey == scheme_key & Model == pair[[2L]]]
    merged <- merge(
      first[, .(RowID, Fold, HeldOutSeason, Outcome, Pred1 = Pred)],
      second[, .(RowID, Pred2 = Pred)],
      by = "RowID",
      all = FALSE
    )
    setorder(merged, RowID)

    for (weight_first in seq(0.10, 0.90, by = 0.05)) {
      weight_second <- 1 - weight_first
      probability <- clip_probability(
        weight_first * merged$Pred1 + weight_second * merged$Pred2
      )
      season_metrics <- data.table(
        HeldOutSeason = merged$HeldOutSeason,
        Outcome = merged$Outcome,
        Pred = probability
      )[, .(SeasonBrier = brier_score(Outcome, Pred)), by = HeldOutSeason]
      calibration <- calibration_stats(merged$Outcome, probability)
      blend_index <- blend_index + 1L
      config_id <- sprintf("Blend_%03d", blend_index)
      parameter_label <- paste0(
        sprintf("%.2f", weight_first), "*", pair[[1L]], " + ",
        sprintf("%.2f", weight_second), "*", pair[[2L]]
      )
      blend_rows[[blend_index]] <- data.table(
        SchemeKey = scheme_key,
        Scheme = SCHEMES[[scheme_key]]$Scheme,
        ThresholdLabel = SCHEMES[[scheme_key]]$ThresholdLabel,
        Model = "Blend",
        ConfigID = config_id,
        Parameters = parameter_label,
        PooledOOFBrier = brier_score(merged$Outcome, probability),
        MeanSeasonBrier = mean(season_metrics$SeasonBrier),
        SDSeasonBrier = stats::sd(season_metrics$SeasonBrier),
        OOFLogLoss = log_loss(merged$Outcome, probability),
        OOFAUC = auc_score(merged$Outcome, probability),
        CalibrationIntercept = calibration[["Intercept"]],
        CalibrationSlope = calibration[["Slope"]],
        PredictionN = nrow(merged),
        Status = "OK",
        Error = NA_character_
      )
      blend_prediction_rows[[blend_index]] <- data.table(
        SchemeKey = scheme_key,
        Scheme = SCHEMES[[scheme_key]]$Scheme,
        ThresholdLabel = SCHEMES[[scheme_key]]$ThresholdLabel,
        Model = "Blend",
        ConfigID = config_id,
        RowID = merged$RowID,
        Fold = merged$Fold,
        HeldOutSeason = merged$HeldOutSeason,
        Outcome = merged$Outcome,
        Pred = probability,
        Parameters = parameter_label
      )
      blend_registry[[paste(scheme_key, config_id, sep = "|")]] <- list(
        Model1 = pair[[1L]],
        Model2 = pair[[2L]],
        Weight1 = weight_first,
        Weight2 = weight_second
      )
    }
  }
}

blend_results <- rbindlist(blend_rows)
best_blends <- blend_results[, .SD[order(
  PooledOOFBrier, SDSeasonBrier, ConfigID
)[1L]], by = SchemeKey]

for (index in seq_len(nrow(best_blends))) {
  row <- best_blends[index]
  key <- paste(row$SchemeKey, row$ConfigID, sep = "|")
  selected <- blend_prediction_rows[[which(vapply(
    blend_prediction_rows,
    function(item) item$SchemeKey[[1L]] == row$SchemeKey &&
      item$ConfigID[[1L]] == row$ConfigID,
    logical(1)
  ))[[1L]]]]
  selected_oof <- rbind(selected_oof, selected, fill = TRUE)
  selected_season_brier <- rbind(
    selected_season_brier,
    selected[, .(
      SeasonBrier = brier_score(Outcome, Pred),
      SeasonLogLoss = log_loss(Outcome, Pred),
      SeasonAUC = auc_score(Outcome, Pred),
      N = .N
    ), by = .(
      SchemeKey, Scheme, ThresholdLabel, Model, ConfigID, Parameters,
      HeldOutSeason
    )],
    fill = TRUE
  )
}

best_by_model <- rbind(best_by_model, best_blends, fill = TRUE)
setorder(best_by_model, SchemeKey, PooledOOFBrier, SDSeasonBrier, Model)
best_by_model[, ModelRankWithinScheme := seq_len(.N), by = SchemeKey]
best_by_model[, LogisticOOFBrier := PooledOOFBrier[Model == "Logistic"], by = SchemeKey]
best_by_model[, DeltaBrierVsLogistic := LogisticOOFBrier - PooledOOFBrier]
best_by_model[, PracticalImprovementVsLogistic :=
  DeltaBrierVsLogistic >= PRACTICAL_BRIER_IMPROVEMENT]

# Freeze all winners here. Only now are 2025 labels used for evaluation.
validation_prediction_parts <- list()
test_prediction_parts <- list()
validation_summary_parts <- list()
prediction_index <- 0L

base_winners <- best_by_model[Model != "Blend"]

for (index in seq_len(nrow(base_winners))) {
  row <- base_winners[index]
  scheme_key <- row$SchemeKey
  scheme <- SCHEMES[[scheme_key]]
  data_parts <- scheme_data_registry[[scheme_key]]
  registry_key <- paste(scheme_key, row$Model, row$ConfigID, sep = "|")
  parameters <- configuration_registry[[registry_key]]

  validation_fit <- fit_model(
    row$Model,
    data_parts$Train,
    scheme$Features,
    parameters,
    seed_from(row$Model, row$ConfigID, "validation-fit")
  )
  validation_probability <- clip_probability(predict_model(
    validation_fit,
    data_parts$Validation
  ))

  prediction_index <- prediction_index + 1L
  validation_prediction_parts[[prediction_index]] <- data.table(
    SchemeKey = scheme_key,
    Scheme = scheme$Scheme,
    ThresholdLabel = scheme$ThresholdLabel,
    Model = row$Model,
    ConfigID = row$ConfigID,
    Parameters = row$Parameters,
    Season = data_parts$Validation$Season,
    Outcome = data_parts$Validation$Outcome,
    Pred = validation_probability
  )

  calibration <- calibration_stats(
    data_parts$Validation$Outcome,
    validation_probability
  )
  validation_summary_parts[[prediction_index]] <- data.table(
    SchemeKey = scheme_key,
    Scheme = scheme$Scheme,
    ThresholdLabel = scheme$ThresholdLabel,
    Model = row$Model,
    ConfigID = row$ConfigID,
    Parameters = row$Parameters,
    Validation2025Brier = brier_score(
      data_parts$Validation$Outcome,
      validation_probability
    ),
    Validation2025LogLoss = log_loss(
      data_parts$Validation$Outcome,
      validation_probability
    ),
    Validation2025AUC = auc_score(
      data_parts$Validation$Outcome,
      validation_probability
    ),
    CalibrationIntercept = calibration[["Intercept"]],
    CalibrationSlope = calibration[["Slope"]],
    N = nrow(data_parts$Validation)
  )

  refit_data <- rbindlist(list(
    data_parts$Train[, c("Outcome", scheme$Features), with = FALSE],
    data_parts$Validation[, c("Outcome", scheme$Features), with = FALSE]
  ), use.names = TRUE)
  test_fit <- fit_model(
    row$Model,
    refit_data,
    scheme$Features,
    parameters,
    seed_from(row$Model, row$ConfigID, "test-refit")
  )
  test_probability <- clip_probability(predict_model(test_fit, data_parts$Test))
  test_prediction_parts[[prediction_index]] <- data.table(
    SchemeKey = scheme_key,
    Scheme = scheme$Scheme,
    ThresholdLabel = scheme$ThresholdLabel,
    Model = row$Model,
    ConfigID = row$ConfigID,
    Parameters = row$Parameters,
    ID = data_parts$Test$ID,
    Season = data_parts$Test$Season,
    Team1 = data_parts$Test$Team1,
    Team2 = data_parts$Test$Team2,
    Pred = test_probability
  )
}

validation_predictions <- rbindlist(validation_prediction_parts)
validation_performance <- rbindlist(validation_summary_parts)
test_predictions <- rbindlist(test_prediction_parts)

# Apply each frozen blend to the already-generated base-model predictions.
for (index in seq_len(nrow(best_blends))) {
  row <- best_blends[index]
  scheme_key <- row$SchemeKey
  blend_spec <- blend_registry[[paste(scheme_key, row$ConfigID, sep = "|")]]

  validation_first <- validation_predictions[
    SchemeKey == scheme_key & Model == blend_spec$Model1
  ]
  validation_second <- validation_predictions[
    SchemeKey == scheme_key & Model == blend_spec$Model2
  ]
  if (nrow(validation_first) != nrow(validation_second)) {
    stop("Validation blend alignment failed.", call. = FALSE)
  }
  validation_probability <- clip_probability(
    blend_spec$Weight1 * validation_first$Pred +
      blend_spec$Weight2 * validation_second$Pred
  )
  validation_predictions <- rbind(
    validation_predictions,
    data.table(
      SchemeKey = scheme_key,
      Scheme = row$Scheme,
      ThresholdLabel = row$ThresholdLabel,
      Model = "Blend",
      ConfigID = row$ConfigID,
      Parameters = row$Parameters,
      Season = validation_first$Season,
      Outcome = validation_first$Outcome,
      Pred = validation_probability
    ),
    fill = TRUE
  )
  calibration <- calibration_stats(validation_first$Outcome, validation_probability)
  validation_performance <- rbind(
    validation_performance,
    data.table(
      SchemeKey = scheme_key,
      Scheme = row$Scheme,
      ThresholdLabel = row$ThresholdLabel,
      Model = "Blend",
      ConfigID = row$ConfigID,
      Parameters = row$Parameters,
      Validation2025Brier = brier_score(
        validation_first$Outcome,
        validation_probability
      ),
      Validation2025LogLoss = log_loss(
        validation_first$Outcome,
        validation_probability
      ),
      Validation2025AUC = auc_score(
        validation_first$Outcome,
        validation_probability
      ),
      CalibrationIntercept = calibration[["Intercept"]],
      CalibrationSlope = calibration[["Slope"]],
      N = nrow(validation_first)
    ),
    fill = TRUE
  )

  test_first <- test_predictions[
    SchemeKey == scheme_key & Model == blend_spec$Model1
  ]
  test_second <- test_predictions[
    SchemeKey == scheme_key & Model == blend_spec$Model2
  ]
  if (!identical(test_first$ID, test_second$ID)) {
    stop("Test blend alignment failed.", call. = FALSE)
  }
  test_predictions <- rbind(
    test_predictions,
    data.table(
      SchemeKey = scheme_key,
      Scheme = row$Scheme,
      ThresholdLabel = row$ThresholdLabel,
      Model = "Blend",
      ConfigID = row$ConfigID,
      Parameters = row$Parameters,
      ID = test_first$ID,
      Season = test_first$Season,
      Team1 = test_first$Team1,
      Team2 = test_first$Team2,
      Pred = clip_probability(
        blend_spec$Weight1 * test_first$Pred +
          blend_spec$Weight2 * test_second$Pred
      )
    ),
    fill = TRUE
  )
}

setorder(validation_performance, Validation2025Brier, Model, SchemeKey)
validation_performance[, ValidationRank := seq_len(.N)]

setorder(best_by_model, PooledOOFBrier, SDSeasonBrier, Model, SchemeKey)
best_by_model[, OverallOOFRank := seq_len(.N)]

overall_winner <- copy(best_by_model[1L])
overall_winner[, SelectionRule := paste0(
  "Minimum pooled tuning OOF Brier; 2025 excluded from selection. ",
  "Tie-breakers: lower season Brier SD, then model name."
)]
overall_winner <- merge(
  overall_winner,
  validation_performance[, .(
    SchemeKey, Model, Validation2025Brier,
    Validation2025LogLoss, Validation2025AUC
  )],
  by = c("SchemeKey", "Model"),
  all.x = TRUE,
  sort = FALSE
)

final_test_predictions <- test_predictions[
  SchemeKey == overall_winner$SchemeKey & Model == overall_winner$Model
]
if (nrow(final_test_predictions) != 2278L || anyDuplicated(final_test_predictions$ID)) {
  stop("Final 2026 prediction audit failed.", call. = FALSE)
}
submission_2026 <- final_test_predictions[, .(ID, Pred)]

run_config <- data.table(
  Setting = c(
    "Primary metric",
    "Train seasons",
    "Held-out CV seasons",
    "Frozen validation season",
    "Test season",
    "Master seed",
    "Threads per model",
    "Practical Brier improvement flag",
    "2025 role",
    "2026 refit data"
  ),
  Value = c(
    "Pooled OOF Brier Score",
    "2017-2024; 2020 absent",
    paste(EXPECTED_FOLD_SEASONS, collapse = ", "),
    "2025",
    "2026",
    as.character(MASTER_SEED),
    as.character(THREADS),
    as.character(PRACTICAL_BRIER_IMPROVEMENT),
    "Diagnostic only; never used in tuning/ranking/blend weights",
    "2017-2025 after all choices were frozen"
  )
)

output_files <- list(
  men_model_tuning_environment = environment_audit,
  men_model_tuning_config = run_config,
  men_model_tuning_all_configurations = tuning_results,
  men_model_tuning_best_by_model = best_by_model,
  men_model_tuning_selected_oof_predictions = selected_oof,
  men_model_tuning_selected_oof_season_metrics = selected_season_brier,
  men_model_tuning_validation_2025_performance = validation_performance,
  men_model_tuning_validation_2025_predictions = validation_predictions,
  men_model_tuning_test_2026_predictions = test_predictions,
  men_model_tuning_final_selection = overall_winner,
  men_model_tuning_submission_2026 = submission_2026
)

for (name in names(output_files)) {
  fwrite(
    output_files[[name]],
    file.path(OUTPUT_DIR, paste0(name, ".csv")),
    bom = TRUE
  )
}

message("Multi-model tuning completed.")
message(
  "OOF winner: ", overall_winner$Scheme, " / ", overall_winner$Model,
  " / Brier=", sprintf("%.6f", overall_winner$PooledOOFBrier)
)
message(
  "Frozen 2025 diagnostic Brier=",
  sprintf("%.6f", overall_winner$Validation2025Brier)
)
message("Final 2026 predictions: ", nrow(submission_2026), " rows")
