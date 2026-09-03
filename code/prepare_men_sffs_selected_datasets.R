# Prepare model-ready datasets for both accepted men's Beam-SFFS threshold schemes.
#
# Outputs:
#   - one scheme guide;
#   - one selected-feature dictionary;
#   - separate 2017-2025 Train/Validation data for thresholds 0.001 and 0.0005;
#   - separate 2026 Test inputs for thresholds 0.001 and 0.0005.
#
# Run from the RStudio project root. All paths are relative.

options(stringsAsFactors = FALSE)

SELECTED_DATA_OUTPUT_DIR <- Sys.getenv(
  "NCAA_SELECTED_DATA_OUTPUT_DIR",
  unset = "result"
)
dir.create(SELECTED_DATA_OUTPUT_DIR, recursive = TRUE, showWarnings = FALSE)

# Rebuild the audited Team-Season features and historical tournament matchups.
Sys.setenv(NCAA_OUTPUT_DIR = SELECTED_DATA_OUTPUT_DIR)
source("code/ncaa_feature_correlation_analysis.R")

if (!requireNamespace("data.table", quietly = TRUE)) {
  stop("data.table 1.18.4 is required.", call. = FALSE)
}
suppressPackageStartupMessages(library(data.table))

TRAIN_START_SEASON <- 2017L
TRAIN_END_SEASON <- 2024L
VALIDATION_SEASON <- 2025L
TEST_SEASON <- 2026L

SCHEMES <- list(
  threshold_001 = list(
    Scheme = "SFFS threshold 0.001",
    Threshold = 0.001,
    ThresholdLabel = "0.001",
    FeatureFileTag = "001",
    Features = c(
      "MasseyStdDiff",
      "OffEffDiff",
      "ConferenceStrengthDiff"
    ),
    PooledOOFBrier = 0.2005925660,
    SDSeasonBrier = 0.0174450666,
    Validation2025Brier = 0.1662406879
  ),
  threshold_0005 = list(
    Scheme = "SFFS threshold 0.0005",
    Threshold = 0.0005,
    ThresholdLabel = "0.0005",
    FeatureFileTag = "0005",
    Features = c(
      "MasseyStdDiff",
      "OffEffDiff",
      "ConferenceStrengthDiff",
      "AvgBlkDiff"
    ),
    PooledOOFBrier = 0.2000286194,
    SDSeasonBrier = 0.0190602591,
    Validation2025Brier = 0.1633458898
  )
)

validate_scheme <- function(scheme) {
  unknown <- setdiff(scheme$Features, paste0(MEN_FEATURES, "Diff"))
  if (length(unknown) > 0L) {
    stop("Unknown selected feature(s): ", paste(unknown, collapse = ", "), call. = FALSE)
  }
  if (anyDuplicated(scheme$Features)) {
    stop("A selected-feature scheme contains duplicated features.", call. = FALSE)
  }
  invisible(TRUE)
}
invisible(lapply(SCHEMES, validate_scheme))

# If the original search outputs are present, verify that the frozen selections
# still match the two declared schemes before exporting any classmate-facing data.
REFERENCE_SELECTION_FILES <- c(
  threshold_001 = file.path(SELECTED_DATA_OUTPUT_DIR, "men_sffs_selected_features.csv"),
  threshold_0005 = file.path(
    SELECTED_DATA_OUTPUT_DIR,
    "men_sffs_threshold_0005_selected_features.csv"
  )
)
for (scheme_name in names(SCHEMES)) {
  reference_path <- REFERENCE_SELECTION_FILES[[scheme_name]]
  if (file.exists(reference_path)) {
    reference <- fread(reference_path, encoding = "UTF-8", showProgress = FALSE)
    if (!("Feature" %in% names(reference))) {
      stop("Reference selection file does not contain Feature: ", reference_path, call. = FALSE)
    }
    if (!identical(reference$Feature, SCHEMES[[scheme_name]]$Features)) {
      stop("Declared scheme does not match: ", reference_path, call. = FALSE)
    }
  }
}

history_source <- copy(men_matchups[
  Season >= TRAIN_START_SEASON & Season <= VALIDATION_SEASON
])
setorder(history_source, Season, DayNum, Team1, Team2)

if (history_source[Season <= TRAIN_END_SEASON, .N] != 468L) {
  stop("Expected 468 Train games for 2017-2024.", call. = FALSE)
}
if (history_source[Season == VALIDATION_SEASON, .N] != 67L) {
  stop("Expected 67 Validation games for 2025.", call. = FALSE)
}

make_history_table <- function(scheme) {
  keep <- c("Season", "Outcome", scheme$Features)
  result <- history_source[, ..keep]
  result[, Split := ifelse(Season <= TRAIN_END_SEASON, "Train", "Validation")]
  result[, Scheme := scheme$Scheme]
  result[, ThresholdLabel := scheme$ThresholdLabel]
  result[, Threshold := scheme$Threshold]
  result[, (scheme$Features) := lapply(.SD, round, digits = 10L),
         .SDcols = scheme$Features]
  setcolorder(
    result,
    c(
      "Scheme", "ThresholdLabel", "Threshold", "Season", "Split", "Outcome",
      scheme$Features
    )
  )

  if (nrow(result) != 535L || result[, anyNA(.SD)]) {
    stop("Historical selected-feature table failed row-count or missing-value audit.", call. = FALSE)
  }
  if (!all(result$Outcome %in% c(0L, 1L))) {
    stop("Historical Outcome must contain only 0 and 1.", call. = FALSE)
  }
  if (!identical(result[Split == "Train", unique(Season)], c(
    2017L, 2018L, 2019L, 2021L, 2022L, 2023L, 2024L
  ))) {
    stop("Unexpected Train seasons in selected-feature table.", call. = FALSE)
  }
  if (!identical(result[Split == "Validation", unique(Season)], 2025L)) {
    stop("Unexpected Validation season in selected-feature table.", call. = FALSE)
  }
  result[]
}

build_prediction_massey <- function(season) {
  massey <- read_required(
    "MMasseyOrdinals.csv",
    select = c("Season", "RankingDayNum", "SystemName", "TeamID", "OrdinalRank")
  )[Season == season]
  if (nrow(massey) == 0L) {
    stop("No Massey data available for prediction season ", season, ".", call. = FALSE)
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

stage2_path <- file.path(DATA_DIR, "SampleSubmissionStage2.csv")
if (!file.exists(stage2_path)) {
  stop("Missing SampleSubmissionStage2.csv in the Kaggle data folder.", call. = FALSE)
}
if (!("ID" %in% names(fread(stage2_path, nrows = 0L, showProgress = FALSE)))) {
  stop("SampleSubmissionStage2.csv does not contain ID.", call. = FALSE)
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

stage2 <- fread(stage2_path, select = "ID", showProgress = FALSE)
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
test_source <- make_prediction_matchups(
  test_ids,
  prediction_team_features,
  MEN_FEATURES
)
setorder(test_source, Team1, Team2)

if (nrow(test_source) != choose(length(seeded_men_2026), 2L) || nrow(test_source) != 2278L) {
  stop("2026 seeded-men matchup-grid audit failed.", call. = FALSE)
}
if (test_source[, any(Team1 >= Team2)] || anyDuplicated(test_source$ID)) {
  stop("2026 ID orientation or uniqueness audit failed.", call. = FALSE)
}

make_test_table <- function(scheme) {
  keep <- c("ID", "Season", "Team1", "Team2", scheme$Features)
  result <- test_source[, ..keep]
  result[, Scheme := scheme$Scheme]
  result[, ThresholdLabel := scheme$ThresholdLabel]
  result[, Threshold := scheme$Threshold]
  result[, (scheme$Features) := lapply(.SD, round, digits = 10L),
         .SDcols = scheme$Features]
  setcolorder(
    result,
    c(
      "Scheme", "ThresholdLabel", "Threshold", "ID", "Season", "Team1", "Team2",
      scheme$Features
    )
  )
  if (nrow(result) != 2278L || result[, anyNA(.SD)]) {
    stop("2026 selected-feature table failed row-count or missing-value audit.", call. = FALSE)
  }
  if ("Outcome" %in% names(result)) {
    stop("2026 Test selected-feature table must not contain Outcome.", call. = FALSE)
  }
  result[]
}

history_tables <- lapply(SCHEMES, make_history_table)
test_tables <- lapply(SCHEMES, make_test_table)

scheme_guide <- rbindlist(lapply(SCHEMES, function(scheme) {
  data.table(
    Scheme = scheme$Scheme,
    ThresholdLabel = scheme$ThresholdLabel,
    Threshold = scheme$Threshold,
    FeatureCount = length(scheme$Features),
    SelectedFeatures = paste(scheme$Features, collapse = " + "),
    PredictorColumns = paste(scheme$Features, collapse = ", "),
    TrainRows = 468L,
    TrainSeasons = "2017, 2018, 2019, 2021, 2022, 2023, 2024",
    ValidationRows = 67L,
    ValidationSeason = 2025L,
    TestRows = 2278L,
    TestSeason = 2026L,
    PooledOOFBrier = scheme$PooledOOFBrier,
    SDSeasonBrier = scheme$SDSeasonBrier,
    Validation2025Brier = scheme$Validation2025Brier,
    UsageNote = paste(
      "Use only the listed *Diff columns as predictors;",
      "Scheme, Threshold, Season, Split, ID, Team1 and Team2 are metadata."
    )
  )
}))

feature_meanings <- c(
  MasseyStdDiff = paste(
    "Team1 minus Team2 difference in the standard deviation of pre-tournament",
    "Massey rankings; lower dispersion means ranking systems agree more."
  ),
  OffEffDiff = paste(
    "Team1 minus Team2 difference in regular-season points scored per 100 possessions."
  ),
  ConferenceStrengthDiff = paste(
    "Team1 minus Team2 difference in leave-one-team-out conference mean NetEff."
  ),
  AvgBlkDiff = paste(
    "Team1 minus Team2 difference in regular-season average blocks per game."
  )
)

feature_dictionary <- rbindlist(lapply(SCHEMES, function(scheme) {
  data.table(
    Scheme = scheme$Scheme,
    ThresholdLabel = scheme$ThresholdLabel,
    Threshold = scheme$Threshold,
    FeatureOrder = seq_along(scheme$Features),
    Feature = scheme$Features,
    Meaning = unname(feature_meanings[scheme$Features]),
    SelectedInBothSchemes = scheme$Features %in%
      intersect(SCHEMES$threshold_001$Features, SCHEMES$threshold_0005$Features)
  )
}))

OUTPUTS <- list(
  men_sffs_scheme_guide.csv = scheme_guide,
  men_sffs_selected_feature_dictionary.csv = feature_dictionary,
  men_sffs_threshold_001_train_validation.csv = history_tables$threshold_001,
  men_sffs_threshold_001_test_2026.csv = test_tables$threshold_001,
  men_sffs_threshold_0005_train_validation.csv = history_tables$threshold_0005,
  men_sffs_threshold_0005_test_2026.csv = test_tables$threshold_0005
)

for (file_name in names(OUTPUTS)) {
  fwrite(
    OUTPUTS[[file_name]],
    file.path(SELECTED_DATA_OUTPUT_DIR, file_name),
    bom = TRUE,
    na = ""
  )
}

message("Selected-feature datasets complete.")
message("  0.001 features: ", paste(SCHEMES$threshold_001$Features, collapse = " + "))
message("  0.0005 features: ", paste(SCHEMES$threshold_0005$Features, collapse = " + "))
message("  Historical rows per scheme: 535 (468 Train + 67 Validation)")
message("  2026 Test rows per scheme: 2278 (no Outcome)")
message("Wrote selected-feature tables to: ", SELECTED_DATA_OUTPUT_DIR)
