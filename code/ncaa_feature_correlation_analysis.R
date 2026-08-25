# NCAA March Machine Learning Mania 2026
# Team-season feature construction and tournament correlation analysis
#
# Run from the project folder in RStudio. The script searches for either an
# extracted Kaggle data folder or the original zip file in . and data/.

options(stringsAsFactors = FALSE)

# Prefer a project-local package library when one exists. This is still a
# relative, portable path and does not change a user's normal R libraries.
if (dir.exists(".r-lib")) {
  .libPaths(c(normalizePath(".r-lib", mustWork = TRUE), .libPaths()))
}

EXPECTED_R <- "4.6.0"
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

# The requested environment check is strict by default. For an audit run on a
# nearby R installation, set NCAA_ALLOW_ENV_MISMATCH=true before sourcing.
ALLOW_ENV_MISMATCH <- tolower(Sys.getenv(
  "NCAA_ALLOW_ENV_MISMATCH", unset = "false"
)) %in% c("1", "true", "yes")

check_environment <- function(allow_mismatch = FALSE) {
  actual_r <- as.character(getRversion())
  package_status <- vapply(names(EXPECTED_PACKAGES), function(pkg) {
    if (!requireNamespace(pkg, quietly = TRUE)) {
      return("NOT_INSTALLED")
    }
    as.character(utils::packageVersion(pkg))
  }, character(1))

  r_ok <- identical(actual_r, EXPECTED_R)
  packages_ok <- package_status == EXPECTED_PACKAGES
  problems <- c(
    if (!r_ok) sprintf("R: expected %s, found %s", EXPECTED_R, actual_r),
    sprintf(
      "%s: expected %s, found %s",
      names(EXPECTED_PACKAGES)[!packages_ok],
      EXPECTED_PACKAGES[!packages_ok],
      package_status[!packages_ok]
    )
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
        "\nUse R 4.6.0 with the exact requested package versions, or set ",
        "NCAA_ALLOW_ENV_MISMATCH=true only for a clearly labelled audit run.",
        call. = FALSE
      )
    }
    warning(text, call. = FALSE)
  }

  invisible(data.frame(
    Component = c("R", names(EXPECTED_PACKAGES)),
    Expected = c(EXPECTED_R, unname(EXPECTED_PACKAGES)),
    Actual = c(actual_r, unname(package_status)),
    stringsAsFactors = FALSE
  ))
}

environment_status <- check_environment(ALLOW_ENV_MISMATCH)

if (!requireNamespace("data.table", quietly = TRUE)) {
  stop("data.table 1.18.4 is required to run this analysis.", call. = FALSE)
}
suppressPackageStartupMessages(library(data.table))

OUTPUT_DIR <- Sys.getenv("NCAA_OUTPUT_DIR", unset = ".")
dir.create(OUTPUT_DIR, recursive = TRUE, showWarnings = FALSE)

REQUIRED_FILES <- c(
  "MRegularSeasonDetailedResults.csv",
  "WRegularSeasonDetailedResults.csv",
  "MRegularSeasonCompactResults.csv",
  "WRegularSeasonCompactResults.csv",
  "MNCAATourneyCompactResults.csv",
  "WNCAATourneyCompactResults.csv",
  "MTeamConferences.csv",
  "WTeamConferences.csv",
  "MMasseyOrdinals.csv",
  "MNCAATourneySeeds.csv"
)

find_data_source <- function() {
  directory_candidates <- c(
    "march-machine-learning-mania-2026",
    "march-machine-learning-mania-2026 (1)",
    file.path("data", "march-machine-learning-mania-2026"),
    file.path("data", "march-machine-learning-mania-2026 (1)")
  )
  for (candidate in directory_candidates) {
    if (dir.exists(candidate) && all(file.exists(file.path(candidate, REQUIRED_FILES)))) {
      message("Using extracted CSV folder: ", candidate)
      return(candidate)
    }
  }

  zip_candidates <- c(
    "march-machine-learning-mania-2026.zip",
    "march-machine-learning-mania-2026 (1).zip",
    file.path("data", "march-machine-learning-mania-2026.zip"),
    file.path("data", "march-machine-learning-mania-2026 (1).zip")
  )
  zip_path <- zip_candidates[file.exists(zip_candidates)][1L]
  if (is.na(zip_path)) {
    stop(
      "Could not find the extracted CSV folder or march-machine-learning-mania-2026.zip ",
      "in the project folder or data/.",
      call. = FALSE
    )
  }

  zip_listing <- utils::unzip(zip_path, list = TRUE)$Name
  archive_paths <- vapply(REQUIRED_FILES, function(file_name) {
    hits <- zip_listing[basename(zip_listing) == file_name]
    if (length(hits) != 1L) NA_character_ else hits
  }, character(1))
  if (anyNA(archive_paths)) {
    stop(
      "The zip file is missing required CSV files: ",
      paste(names(archive_paths)[is.na(archive_paths)], collapse = ", "),
      call. = FALSE
    )
  }

  extract_dir <- file.path(tempdir(), "march-machine-learning-mania-2026")
  dir.create(extract_dir, recursive = TRUE, showWarnings = FALSE)
  utils::unzip(zip_path, files = archive_paths, exdir = extract_dir)

  # Accommodate archives whose CSV files live inside one nested directory.
  located <- list.files(
    extract_dir,
    pattern = "[.]csv$",
    recursive = TRUE,
    full.names = TRUE
  )
  located_by_name <- setNames(located, basename(located))
  flat_dir <- file.path(extract_dir, "selected_csv")
  dir.create(flat_dir, showWarnings = FALSE)
  for (file_name in REQUIRED_FILES) {
    file.copy(located_by_name[[file_name]], file.path(flat_dir, file_name), overwrite = TRUE)
  }
  message("Using temporary extraction from: ", zip_path)
  flat_dir
}

DATA_DIR <- find_data_source()

EXPECTED_COLUMNS <- list(
  MRegularSeasonDetailedResults.csv = c(
    "Season", "DayNum", "WTeamID", "WScore", "LTeamID", "LScore", "WLoc", "NumOT",
    "WFGM", "WFGA", "WFGM3", "WFGA3", "WFTM", "WFTA", "WOR", "WDR",
    "WAst", "WTO", "WStl", "WBlk", "WPF", "LFGM", "LFGA", "LFGM3",
    "LFGA3", "LFTM", "LFTA", "LOR", "LDR", "LAst", "LTO", "LStl", "LBlk", "LPF"
  ),
  WRegularSeasonDetailedResults.csv = c(
    "Season", "DayNum", "WTeamID", "WScore", "LTeamID", "LScore", "WLoc", "NumOT",
    "WFGM", "WFGA", "WFGM3", "WFGA3", "WFTM", "WFTA", "WOR", "WDR",
    "WAst", "WTO", "WStl", "WBlk", "WPF", "LFGM", "LFGA", "LFGM3",
    "LFGA3", "LFTM", "LFTA", "LOR", "LDR", "LAst", "LTO", "LStl", "LBlk", "LPF"
  ),
  MRegularSeasonCompactResults.csv = c(
    "Season", "DayNum", "WTeamID", "WScore", "LTeamID", "LScore", "WLoc", "NumOT"
  ),
  WRegularSeasonCompactResults.csv = c(
    "Season", "DayNum", "WTeamID", "WScore", "LTeamID", "LScore", "WLoc", "NumOT"
  ),
  MNCAATourneyCompactResults.csv = c(
    "Season", "DayNum", "WTeamID", "WScore", "LTeamID", "LScore", "WLoc", "NumOT"
  ),
  WNCAATourneyCompactResults.csv = c(
    "Season", "DayNum", "WTeamID", "WScore", "LTeamID", "LScore", "WLoc", "NumOT"
  ),
  MTeamConferences.csv = c("Season", "TeamID", "ConfAbbrev"),
  WTeamConferences.csv = c("Season", "TeamID", "ConfAbbrev"),
  MMasseyOrdinals.csv = c(
    "Season", "RankingDayNum", "SystemName", "TeamID", "OrdinalRank"
  ),
  MNCAATourneySeeds.csv = c("Season", "Seed", "TeamID")
)

inspect_and_validate_schema <- function(data_dir) {
  message("Original CSV schema check:")
  for (file_name in names(EXPECTED_COLUMNS)) {
    file_path <- file.path(data_dir, file_name)
    actual <- names(data.table::fread(file_path, nrows = 0L, showProgress = FALSE))
    missing <- setdiff(EXPECTED_COLUMNS[[file_name]], actual)
    message("  ", file_name, ": ", paste(actual, collapse = ", "))
    if (length(missing) > 0L) {
      stop(
        file_name, " is missing required columns: ",
        paste(missing, collapse = ", "),
        call. = FALSE
      )
    }
  }
  invisible(TRUE)
}

inspect_and_validate_schema(DATA_DIR)

read_required <- function(file_name, select = NULL) {
  data.table::fread(
    file.path(DATA_DIR, file_name),
    select = select,
    showProgress = TRUE
  )
}

safe_ratio <- function(numerator, denominator) {
  ifelse(is.finite(denominator) & denominator > 0, numerator / denominator, NA_real_)
}

make_team_game_rows <- function(detailed) {
  winners <- detailed[, .(
    Season, DayNum,
    TeamID = WTeamID, OppTeamID = LTeamID, Win = 1L,
    Pts = WScore, OppPts = LScore,
    FGM = WFGM, FGA = WFGA, FGM3 = WFGM3, FGA3 = WFGA3,
    FTM = WFTM, FTA = WFTA, OR = WOR, DR = WDR,
    Ast = WAst, TO = WTO, Stl = WStl, Blk = WBlk,
    OppFGA = LFGA, OppFTA = LFTA, OppOR = LOR,
    OppTO = LTO, OppDR = LDR
  )]
  losers <- detailed[, .(
    Season, DayNum,
    TeamID = LTeamID, OppTeamID = WTeamID, Win = 0L,
    Pts = LScore, OppPts = WScore,
    FGM = LFGM, FGA = LFGA, FGM3 = LFGM3, FGA3 = LFGA3,
    FTM = LFTM, FTA = LFTA, OR = LOR, DR = LDR,
    Ast = LAst, TO = LTO, Stl = LStl, Blk = LBlk,
    OppFGA = WFGA, OppFTA = WFTA, OppOR = WOR,
    OppTO = WTO, OppDR = WDR
  )]

  games <- rbindlist(list(winners, losers), use.names = TRUE)
  games[, Possessions := 0.5 * (
    (FGA - OR + TO + 0.475 * FTA) +
      (OppFGA - OppOR + OppTO + 0.475 * OppFTA)
  )]
  games[]
}

calculate_final_elo <- function(compact, initial_elo = 1500, k = 20, home_advantage = 100) {
  compact <- copy(compact)
  setorder(compact, Season, DayNum)
  seasons <- sort(unique(compact$Season))
  output <- vector("list", length(seasons))

  for (season_index in seq_along(seasons)) {
    season <- seasons[season_index]
    games <- compact[Season == season]
    teams <- sort(unique(c(games$WTeamID, games$LTeamID)))
    lookup <- setNames(seq_along(teams), as.character(teams))
    rating <- rep(initial_elo, length(teams))

    for (game_index in seq_len(nrow(games))) {
      winner_index <- unname(lookup[as.character(games$WTeamID[game_index])])
      loser_index <- unname(lookup[as.character(games$LTeamID[game_index])])
      location_adjustment <- if (games$WLoc[game_index] == "H") {
        home_advantage
      } else if (games$WLoc[game_index] == "A") {
        -home_advantage
      } else {
        0
      }
      expected_winner <- 1 / (
        1 + 10^(-((rating[winner_index] + location_adjustment - rating[loser_index]) / 400))
      )
      change <- k * (1 - expected_winner)
      rating[winner_index] <- rating[winner_index] + change
      rating[loser_index] <- rating[loser_index] - change
    }

    output[[season_index]] <- data.table(
      Season = season,
      TeamID = teams,
      Elo = rating
    )
  }

  rbindlist(output)
}

build_team_season_features <- function(detailed_file, compact_file, conference_file) {
  message("Building team-season features from ", detailed_file)
  detailed <- read_required(detailed_file)
  compact <- read_required(
    compact_file,
    select = c("Season", "DayNum", "WTeamID", "LTeamID", "WLoc")
  )
  conferences <- read_required(
    conference_file,
    select = c("Season", "TeamID", "ConfAbbrev")
  )

  team_games <- make_team_game_rows(detailed)
  setorder(team_games, Season, TeamID, DayNum)

  features <- team_games[, {
    games_played <- .N
    total_possessions <- sum(Possessions)
    list(
      Games = games_played,
      WinPct = mean(Win),
      PointDiff = mean(Pts - OppPts),
      AvgPts = mean(Pts),
      AvgOppPts = mean(OppPts),
      OffEff = 100 * safe_ratio(sum(Pts), total_possessions),
      DefEff = 100 * safe_ratio(sum(OppPts), total_possessions),
      NetEff = 100 * safe_ratio(sum(Pts - OppPts), total_possessions),
      eFGPct = safe_ratio(sum(FGM) + 0.5 * sum(FGM3), sum(FGA)),
      FGPct = safe_ratio(sum(FGM), sum(FGA)),
      ThreePPct = safe_ratio(sum(FGM3), sum(FGA3)),
      FTPct = safe_ratio(sum(FTM), sum(FTA)),
      TORate = safe_ratio(sum(TO), total_possessions),
      ORPct = safe_ratio(sum(OR), sum(OR) + sum(OppDR)),
      DRPct = safe_ratio(sum(DR), sum(DR) + sum(OppOR)),
      FTRate = safe_ratio(sum(FTA), sum(FGA)),
      AvgAst = mean(Ast),
      AvgStl = mean(Stl),
      AvgBlk = mean(Blk),
      AvgReb = mean(OR + DR),
      Tempo = mean(Possessions)
    )
  }, by = .(Season, TeamID)]

  recent <- team_games[, .(
    RecentForm = mean(tail(Win, min(10L, .N)))
  ), by = .(Season, TeamID)]
  features <- merge(features, recent, by = c("Season", "TeamID"), all.x = TRUE)

  elo <- calculate_final_elo(compact)
  opponent_rows <- rbindlist(list(
    compact[, .(Season, TeamID = WTeamID, OppTeamID = LTeamID)],
    compact[, .(Season, TeamID = LTeamID, OppTeamID = WTeamID)]
  ))
  opponent_elo <- copy(elo)
  setnames(opponent_elo, c("TeamID", "Elo"), c("OppTeamID", "OppElo"))
  opponent_rows <- merge(
    opponent_rows,
    opponent_elo,
    by = c("Season", "OppTeamID"),
    all.x = TRUE
  )
  sos <- opponent_rows[, .(SOS = mean(OppElo, na.rm = TRUE)), by = .(Season, TeamID)]
  sos[!is.finite(SOS), SOS := NA_real_]

  features <- merge(features, elo, by = c("Season", "TeamID"), all.x = TRUE)
  features <- merge(features, sos, by = c("Season", "TeamID"), all.x = TRUE)
  features <- merge(
    features,
    unique(conferences),
    by = c("Season", "TeamID"),
    all.x = TRUE
  )

  # Leave-one-team-out conference mean NetEff prevents a team's own NetEff from
  # mechanically entering its conference-strength feature.
  features[, ConferenceStrength := {
    valid_count <- sum(is.finite(NetEff))
    valid_sum <- sum(NetEff, na.rm = TRUE)
    if (is.na(ConfAbbrev) || valid_count <= 1L) {
      rep(NA_real_, .N)
    } else {
      (valid_sum - NetEff) / (valid_count - 1L)
    }
  }, by = .(Season, ConfAbbrev)]

  if (features[, anyDuplicated(paste(Season, TeamID))] != 0L) {
    stop("Team-season features are not unique by Season and TeamID.", call. = FALSE)
  }

  features[, ConfAbbrev := NULL]
  features[]
}

build_massey_features <- function(tournament_results) {
  message("Building pre-tournament Massey consensus features")
  massey <- read_required(
    "MMasseyOrdinals.csv",
    select = c("Season", "RankingDayNum", "SystemName", "TeamID", "OrdinalRank")
  )
  cutoff <- tournament_results[, .(
    FirstTourneyDay = min(DayNum)
  ), by = Season]
  massey <- merge(massey, cutoff, by = "Season", all.x = TRUE)
  massey <- massey[is.na(FirstTourneyDay) | RankingDayNum < FirstTourneyDay]
  setorder(massey, Season, TeamID, SystemName, RankingDayNum)

  latest_by_system <- massey[, .(
    OrdinalRank = OrdinalRank[.N],
    RankingDayNum = RankingDayNum[.N]
  ), by = .(Season, TeamID, SystemName)]

  # Direct audit: for every season with tournament results, all used rankings
  # must precede the first NCAA tournament game.
  latest_audit <- merge(latest_by_system, cutoff, by = "Season", all.x = TRUE)
  if (latest_audit[
    !is.na(FirstTourneyDay),
    any(RankingDayNum >= FirstTourneyDay)
  ]) {
    stop("Massey cutoff audit failed: a tournament/post-tournament rank was used.", call. = FALSE)
  }

  latest_by_system[, .(
    MasseyMean = as.numeric(mean(OrdinalRank)),
    MasseyMedian = as.numeric(stats::median(OrdinalRank)),
    MasseyMin = as.numeric(min(OrdinalRank)),
    MasseyStd = if (.N > 1L) as.numeric(stats::sd(OrdinalRank)) else NA_real_
  ), by = .(Season, TeamID)]
}

build_seed_features <- function() {
  seeds <- read_required(
    "MNCAATourneySeeds.csv",
    select = c("Season", "Seed", "TeamID")
  )
  seeds[, Seed := as.integer(gsub("[^0-9]", "", Seed))]
  if (anyNA(seeds$Seed)) {
    stop("Could not parse one or more men's tournament seeds.", call. = FALSE)
  }
  unique(seeds[, .(Season, TeamID, Seed)])
}

make_tournament_matchups <- function(tournament_results, team_features, feature_names) {
  matchups <- tournament_results[, .(
    Season,
    DayNum,
    Team1 = pmin(WTeamID, LTeamID),
    Team2 = pmax(WTeamID, LTeamID),
    Outcome = as.integer(WTeamID == pmin(WTeamID, LTeamID))
  )]

  if (matchups[, any(Team1 >= Team2)]) {
    stop("Team orientation audit failed: Team1 must be the smaller TeamID.", call. = FALSE)
  }
  if (!all(matchups$Outcome %in% c(0L, 1L))) {
    stop("Outcome audit failed: values must be 0 or 1.", call. = FALSE)
  }

  missing_features <- setdiff(feature_names, names(team_features))
  if (length(missing_features) > 0L) {
    stop(
      "Missing requested team-season features: ",
      paste(missing_features, collapse = ", "),
      call. = FALSE
    )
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
    diff_name <- paste0(feature, "Diff")
    team1_name <- paste0(feature, "_Team1")
    team2_name <- paste0(feature, "_Team2")
    set(matchups, j = diff_name, value = matchups[[team1_name]] - matchups[[team2_name]])
  }

  keep <- c("Season", "DayNum", "Team1", "Team2", "Outcome", paste0(feature_names, "Diff"))
  matchups[, ..keep]
}

calculate_correlations <- function(matchups, feature_names) {
  result <- rbindlist(lapply(feature_names, function(feature) {
    diff_name <- paste0(feature, "Diff")
    x <- matchups[[diff_name]]
    y <- matchups$Outcome
    usable <- is.finite(x) & !is.na(y)
    n <- sum(usable)

    if (n < 3L || stats::sd(x[usable]) == 0 || stats::sd(y[usable]) == 0) {
      pearson <- NA_real_
      spearman <- NA_real_
    } else {
      pearson <- stats::cor(x[usable], y[usable], method = "pearson")
      spearman <- suppressWarnings(stats::cor(
        x[usable], y[usable], method = "spearman"
      ))
    }

    data.table(
      FeatureDiff = diff_name,
      Pearson = pearson,
      Spearman = spearman,
      CorrValue = (abs(pearson) + abs(spearman)) / 2,
      N = n
    )
  }))

  result[, c("Pearson", "Spearman", "CorrValue") := lapply(
    .SD, round, digits = 10L
  ), .SDcols = c("Pearson", "Spearman", "CorrValue")]
  setorderv(result, c("CorrValue", "FeatureDiff"), c(-1L, 1L), na.last = TRUE)
  result[, Rank := seq_len(.N)]
  setcolorder(result, c("Rank", "FeatureDiff", "Pearson", "Spearman", "CorrValue", "N"))
  result[]
}

make_model_ready_data <- function(matchups, correlations) {
  # Outcome is the only non-predictor column. Predictor columns follow the
  # CorrValue ranking exactly, from highest to lowest. Identifiers such as
  # Season and TeamID are deliberately excluded to prevent accidental leakage.
  ordered_predictors <- correlations$FeatureDiff
  model_columns <- c("Outcome", ordered_predictors)
  model_data <- matchups[, ..model_columns]
  model_data <- model_data[stats::complete.cases(model_data)]

  if (!identical(names(model_data), model_columns)) {
    stop("Model-data column-order audit failed.", call. = FALSE)
  }
  if (model_data[, anyNA(.SD)]) {
    stop("Model data contain missing values after complete-case filtering.", call. = FALSE)
  }
  if (!all(model_data$Outcome %in% c(0L, 1L))) {
    stop("Model-data Outcome must contain only 0 and 1.", call. = FALSE)
  }

  model_data[]
}

audit_regular_season_timing <- function(regular_compact, tournament_compact, label) {
  regular_last <- regular_compact[, .(LastRegularDay = max(DayNum)), by = Season]
  tournament_first <- tournament_compact[, .(FirstTourneyDay = min(DayNum)), by = Season]
  timing <- merge(regular_last, tournament_first, by = "Season")
  if (timing[, any(LastRegularDay >= FirstTourneyDay)]) {
    stop(label, " timing audit failed: regular-season data overlap NCAA tournament days.", call. = FALSE)
  }
  invisible(timing)
}

SHARED_FEATURES <- c(
  "WinPct", "PointDiff", "AvgPts", "AvgOppPts",
  "OffEff", "DefEff", "NetEff",
  "eFGPct", "FGPct", "ThreePPct", "FTPct",
  "TORate", "ORPct", "DRPct", "FTRate",
  "AvgAst", "AvgStl", "AvgBlk", "AvgReb",
  "Tempo", "Elo", "SOS", "ConferenceStrength", "RecentForm"
)
MEN_ONLY_FEATURES <- c("MasseyMean", "MasseyMedian", "MasseyMin", "MasseyStd", "Seed")
MEN_FEATURES <- c(SHARED_FEATURES, MEN_ONLY_FEATURES)

message("Reading compact tournament labels without tournament scores")
men_tournament <- read_required(
  "MNCAATourneyCompactResults.csv",
  select = c("Season", "DayNum", "WTeamID", "LTeamID")
)
women_tournament <- read_required(
  "WNCAATourneyCompactResults.csv",
  select = c("Season", "DayNum", "WTeamID", "LTeamID")
)

men_regular_compact_audit <- read_required(
  "MRegularSeasonCompactResults.csv",
  select = c("Season", "DayNum")
)
women_regular_compact_audit <- read_required(
  "WRegularSeasonCompactResults.csv",
  select = c("Season", "DayNum")
)
audit_regular_season_timing(men_regular_compact_audit, men_tournament, "Men")
audit_regular_season_timing(women_regular_compact_audit, women_tournament, "Women")
rm(men_regular_compact_audit, women_regular_compact_audit)

men_team_features <- build_team_season_features(
  "MRegularSeasonDetailedResults.csv",
  "MRegularSeasonCompactResults.csv",
  "MTeamConferences.csv"
)
women_team_features <- build_team_season_features(
  "WRegularSeasonDetailedResults.csv",
  "WRegularSeasonCompactResults.csv",
  "WTeamConferences.csv"
)

men_massey <- build_massey_features(men_tournament)
men_seeds <- build_seed_features()
men_team_features <- merge(
  men_team_features,
  men_massey,
  by = c("Season", "TeamID"),
  all.x = TRUE
)
men_team_features <- merge(
  men_team_features,
  men_seeds,
  by = c("Season", "TeamID"),
  all.x = TRUE
)

men_matchups <- make_tournament_matchups(
  men_tournament, men_team_features, MEN_FEATURES
)
women_matchups <- make_tournament_matchups(
  women_tournament, women_team_features, SHARED_FEATURES
)

men_correlations <- calculate_correlations(men_matchups, MEN_FEATURES)
women_correlations <- calculate_correlations(women_matchups, SHARED_FEATURES)

overall_shared_matchups <- rbindlist(list(
  men_matchups[, c("Outcome", paste0(SHARED_FEATURES, "Diff")), with = FALSE],
  women_matchups[, c("Outcome", paste0(SHARED_FEATURES, "Diff")), with = FALSE]
), use.names = TRUE)
overall_correlations <- calculate_correlations(overall_shared_matchups, SHARED_FEATURES)

men_model_data <- make_model_ready_data(men_matchups, men_correlations)
women_model_data <- make_model_ready_data(women_matchups, women_correlations)
overall_model_data <- make_model_ready_data(
  overall_shared_matchups, overall_correlations
)

output_paths <- file.path(
  OUTPUT_DIR,
  c(
    "correlation_men.csv",
    "correlation_women.csv",
    "correlation_overall_shared_features.csv"
  )
)
fwrite(men_correlations, output_paths[1L], na = "")
fwrite(women_correlations, output_paths[2L], na = "")
fwrite(overall_correlations, output_paths[3L], na = "")

model_output_paths <- file.path(
  OUTPUT_DIR,
  c(
    "model_data_men.csv",
    "model_data_women.csv",
    "model_data_overall_shared_features.csv"
  )
)
fwrite(men_model_data, model_output_paths[1L], na = "")
fwrite(women_model_data, model_output_paths[2L], na = "")
fwrite(overall_model_data, model_output_paths[3L], na = "")

message("Analysis complete.")
message("  Men tournament games in source: ", nrow(men_tournament))
message("  Women tournament games in source: ", nrow(women_tournament))
message("  Men games with all requested features: ", men_matchups[
  stats::complete.cases(men_matchups[, paste0(MEN_FEATURES, "Diff"), with = FALSE]), .N
])
message("  Women games with all shared features: ", women_matchups[
  stats::complete.cases(women_matchups[, paste0(SHARED_FEATURES, "Diff"), with = FALSE]), .N
])
message("Wrote:")
message(paste0("  ", c(output_paths, model_output_paths), collapse = "\n"))
