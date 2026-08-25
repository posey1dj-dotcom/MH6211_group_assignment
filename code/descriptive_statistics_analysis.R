# Descriptive statistics for the model-ready NCAA tournament datasets
#
# Run from the RStudio project root after the model_data_*.csv files have been
# generated. All paths are relative so the analysis is portable.

options(stringsAsFactors = FALSE)

if (dir.exists(".r-lib")) {
  .libPaths(c(normalizePath(".r-lib", mustWork = TRUE), .libPaths()))
}

EXPECTED_R <- "4.6.0"
EXPECTED_DATA_TABLE <- "1.18.4"
ALLOW_ENV_MISMATCH <- tolower(Sys.getenv(
  "NCAA_ALLOW_ENV_MISMATCH", unset = "false"
)) %in% c("1", "true", "yes")

check_environment <- function(allow_mismatch = FALSE) {
  actual_r <- as.character(getRversion())
  actual_data_table <- if (requireNamespace("data.table", quietly = TRUE)) {
    as.character(utils::packageVersion("data.table"))
  } else {
    "NOT_INSTALLED"
  }

  problems <- c(
    if (!identical(actual_r, EXPECTED_R)) {
      sprintf("R: expected %s, found %s", EXPECTED_R, actual_r)
    },
    if (!identical(actual_data_table, EXPECTED_DATA_TABLE)) {
      sprintf(
        "data.table: expected %s, found %s",
        EXPECTED_DATA_TABLE,
        actual_data_table
      )
    }
  )

  if (length(problems) > 0L) {
    text <- paste(
      "Environment version check failed:",
      paste0("  - ", problems, collapse = "\n"),
      sep = "\n"
    )
    if (!allow_mismatch) {
      stop(
        text,
        "\nUse the requested environment, or set ",
        "NCAA_ALLOW_ENV_MISMATCH=true only for a labelled compatibility run.",
        call. = FALSE
      )
    }
    warning(text, call. = FALSE)
  }

  invisible(TRUE)
}

check_environment(ALLOW_ENV_MISMATCH)

if (!requireNamespace("data.table", quietly = TRUE)) {
  stop("data.table 1.18.4 is required.", call. = FALSE)
}
suppressPackageStartupMessages(library(data.table))

INPUT_DIR <- Sys.getenv("NCAA_MODEL_DATA_DIR", unset = "result")
OUTPUT_DIR <- Sys.getenv("NCAA_OUTPUT_DIR", unset = "result")
dir.create(OUTPUT_DIR, recursive = TRUE, showWarnings = FALSE)

DATASETS <- data.table(
  Dataset = c("Men", "Women", "Overall shared features"),
  InputFile = c(
    "model_data_men.csv",
    "model_data_women.csv",
    "model_data_overall_shared_features.csv"
  ),
  OutputFile = c(
    "descriptive_statistics_men.csv",
    "descriptive_statistics_women.csv",
    "descriptive_statistics_overall_shared_features.csv"
  )
)

MEANINGS_FILE <- file.path(INPUT_DIR, "model_variable_meanings.csv")
if (!file.exists(MEANINGS_FILE)) {
  stop("Missing variable meanings file: ", MEANINGS_FILE, call. = FALSE)
}

meanings <- fread(MEANINGS_FILE, encoding = "UTF-8", showProgress = FALSE)
required_meaning_columns <- c("VariableName", "Meaning")
if (!all(required_meaning_columns %in% names(meanings))) {
  stop(
    "model_variable_meanings.csv must contain: ",
    paste(required_meaning_columns, collapse = ", "),
    call. = FALSE
  )
}
meanings <- unique(meanings[, .(VariableName, Meaning)], by = "VariableName")

safe_stat <- function(x, fun, ...) {
  if (all(is.na(x))) return(NA_real_)
  as.numeric(fun(x, na.rm = TRUE, ...))
}

summarise_predictor <- function(data, variable, order_index, meaning) {
  x <- data[[variable]]
  outcome0 <- x[data$Outcome == 0L]
  outcome1 <- x[data$Outcome == 1L]
  non_missing <- sum(!is.na(x))

  data.table(
    ValueOrder = order_index,
    VariableName = variable,
    Meaning = meaning,
    N = non_missing,
    Missing = sum(is.na(x)),
    MissingPct = mean(is.na(x)),
    Mean = safe_stat(x, mean),
    SD = if (non_missing > 1L) safe_stat(x, stats::sd) else NA_real_,
    Min = safe_stat(x, min),
    Q1 = safe_stat(x, stats::quantile, probs = 0.25, names = FALSE),
    Median = safe_stat(x, stats::median),
    Q3 = safe_stat(x, stats::quantile, probs = 0.75, names = FALSE),
    Max = safe_stat(x, max),
    Outcome0N = sum(!is.na(outcome0)),
    Outcome0Mean = safe_stat(outcome0, mean),
    Outcome1N = sum(!is.na(outcome1)),
    Outcome1Mean = safe_stat(outcome1, mean),
    MeanDifference1Minus0 = safe_stat(outcome1, mean) - safe_stat(outcome0, mean)
  )
}

analyse_dataset <- function(dataset_name, input_file, output_file) {
  input_path <- file.path(INPUT_DIR, input_file)
  if (!file.exists(input_path)) {
    stop("Missing model dataset: ", input_path, call. = FALSE)
  }

  data <- fread(input_path, showProgress = FALSE)
  if (!("Outcome" %in% names(data))) {
    stop(input_file, " does not contain Outcome.", call. = FALSE)
  }
  if (!all(data$Outcome %in% c(0L, 1L))) {
    stop(input_file, " contains Outcome values other than 0 and 1.", call. = FALSE)
  }

  predictors <- setdiff(names(data), "Outcome")
  non_numeric <- predictors[!vapply(data[, ..predictors], is.numeric, logical(1))]
  if (length(non_numeric) > 0L) {
    stop(
      input_file, " contains non-numeric predictors: ",
      paste(non_numeric, collapse = ", "),
      call. = FALSE
    )
  }

  missing_meanings <- setdiff(predictors, meanings$VariableName)
  if (length(missing_meanings) > 0L) {
    stop(
      "Missing meanings for: ", paste(missing_meanings, collapse = ", "),
      call. = FALSE
    )
  }

  stats_table <- rbindlist(lapply(seq_along(predictors), function(i) {
    variable <- predictors[[i]]
    variable_meaning <- meanings[VariableName == variable, Meaning][[1L]]
    summarise_predictor(data, variable, i, variable_meaning)
  }))

  numeric_columns <- setdiff(names(stats_table), c("VariableName", "Meaning"))
  decimal_columns <- setdiff(
    numeric_columns,
    c("ValueOrder", "N", "Missing", "Outcome0N", "Outcome1N")
  )
  stats_table[, (decimal_columns) := lapply(.SD, round, digits = 10L),
              .SDcols = decimal_columns]

  fwrite(
    stats_table,
    file.path(OUTPUT_DIR, output_file),
    bom = TRUE,
    na = ""
  )

  outcome_counts <- table(factor(data$Outcome, levels = c(0L, 1L)))
  overview <- data.table(
    Dataset = dataset_name,
    Observations = nrow(data),
    Predictors = length(predictors),
    MissingCells = sum(is.na(data)),
    DuplicateRows = sum(duplicated(data)),
    Outcome0Count = as.integer(outcome_counts[[1L]]),
    Outcome0Pct = as.integer(outcome_counts[[1L]]) / nrow(data),
    Outcome1Count = as.integer(outcome_counts[[2L]]),
    Outcome1Pct = as.integer(outcome_counts[[2L]]) / nrow(data)
  )

  list(stats = stats_table, overview = overview)
}

results <- lapply(seq_len(nrow(DATASETS)), function(i) {
  analyse_dataset(
    DATASETS$Dataset[[i]],
    DATASETS$InputFile[[i]],
    DATASETS$OutputFile[[i]]
  )
})

overview <- rbindlist(lapply(results, `[[`, "overview"))
overview[, c("Outcome0Pct", "Outcome1Pct") := lapply(
  .SD,
  round,
  digits = 10L
), .SDcols = c("Outcome0Pct", "Outcome1Pct")]

fwrite(
  overview,
  file.path(OUTPUT_DIR, "descriptive_dataset_overview.csv"),
  bom = TRUE,
  na = ""
)

message("Descriptive statistics written to: ", OUTPUT_DIR)
print(overview)
