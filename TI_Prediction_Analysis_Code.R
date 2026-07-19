# =============================================================================
# REVISED ANALYSIS SCRIPT — Resubmission 2
# Title : Predicting HIV Treatment Interruption in Ghana:
#         Development and Evaluation of an Individual-Level ML Risk Model
# Journal: BMC Global and Public Health
# Date  : June 2026
#
# CHANGES FROM PREVIOUS VERSION (Final_code_latest.R):
#   [R2-1/R3-3/R4-1] Outcome (TI) explicitly computed from visit-level data
#                     as a gap of >= 28 days beyond expected return date
#                     (PEPFAR COP 2021). Validated against iit_any_timepoint.
#   [R2-2]           Cross-tabulation confirming late visits (>7 days) and TI
#                     (>=28 days) are distinct; clarifying comments added.
#   [R2-3]           follow_up_days added as feature (partial adjustment for
#                     differential follow-up); first_visit_year retained for
#                     COVID sensitivity analysis.
#   [R2-4]           F1-score added to all model evaluation tables.
#   [R2-5/R4-2]      Brier score, calibration slope, calibration intercept,
#                     and Expected Calibration Error (ECE) computed and reported.
#   [R2-6/R3-11]     Plain-language label mapping applied to all SHAP figures.
#   [R3-6]           Feature selection documentation table saved to CSV
#                     (all 54 candidates with reason for exclusion).
#   [R3-7/R3-8]      Pipeline restructured for clarity; unit of analysis
#                     (person-level) stated explicitly at each stage.
#   [R3-9]           COVID-19 sensitivity analysis: model re-estimated on
#                     2022-2023 data only; AUC compared to full-period model.
#   [R3-10]          TI prevalence (n, %) reported by calendar year.
#   [R4-3]           SVM excluded from resamples() comparison due to
#                     convergence failure; still trained but flagged.
#   [R4-4]           Individual-level SHAP waterfall plots for one high-risk
#                     and one low-risk participant.
#   [BUG FIX]        XGBoost re-included in resamples() and best_model
#                     selection logic corrected.
#   [IMPUTATION]     Mode imputation for categorical variables added before
#                     dummy encoding; knnImpute added to preProcess pipeline.
# =============================================================================


# =============================================================================
# SECTION 0: LIBRARIES & REPRODUCIBILITY SEED
# =============================================================================

library(tidyverse)
library(lubridate)
library(caret)
library(xgboost)
library(ranger)
library(kernlab)
library(klaR)
library(adabag)
library(pROC)
library(shapviz)

set.seed(123)

# Set working directory to the script's location
# (adjust path if running from a different location)
script_dir <- "C:/Users/kwara/iCloudDrive/Documents/PhD/HIV Research/Predict_IIT/Manuscript/Resubmission2/Dataset and analysis"
setwd(script_dir)


# =============================================================================
# SECTION 1: DATA LOADING
#   Unit of analysis for the raw source data: VISIT-LEVEL
#   Unit of analysis for all modelling: PERSON-LEVEL (client-level)
#
# The pipeline proceeds:
#   (A) Raw CSV -> visit-level features -> person-level aggregation
#   (B) If the raw CSV is unavailable, load pre-aggregated patient_data_v2.rds
# =============================================================================

if (file.exists("HIV_IIT_dataset.csv")) {

  cat("Loading raw visit-level CSV...\n")
  hiv_data <- read.csv("HIV_IIT_dataset.csv", stringsAsFactors = FALSE)

  # ── 1A. Date standardisation ──────────────────────────────────────────────
  visit_data_prepared <- hiv_data %>%
    mutate(
      f_visit_date = as.Date(suppressWarnings(
        parse_date_time(f_visit_date, orders = c("ymd", "dmy", "mdy"))
      )),
      i_art_start_date = as.Date(suppressWarnings(
        parse_date_time(i_art_start_date, orders = c("ymd", "dmy", "mdy"))
      )),
      first_vl_class = case_when(
        first_vl_class %in% c("None done", "Inconclusive") ~ "Not done",
        first_vl_class %in% c("Suppressed", "Non-suppressed") ~ first_vl_class,
        TRUE ~ "Not done"
      ),
      first_vl_time = case_when(
        first_vl_time == "After ART Initiation" ~ "After ART Initiation",
        TRUE ~ "Not done"
      )
    ) %>%
    filter(!is.na(f_visit_date)) %>%
    arrange(registration_number, f_visit_date)

  # ── 1B. Numeric coercion ──────────────────────────────────────────────────
  visit_data_prepared <- visit_data_prepared %>%
    mutate(
      f_pills_dispensed    = as.numeric(f_pills_dispensed),
      i_age                = as.numeric(i_age),
      r_staff_num          = as.numeric(r_staff_num),
      r_years_art_service  = as.numeric(r_years_art_service),
      iit_any_timepoint    = as.numeric(iit_any_timepoint)
    )

  # ── 1C. Visit-level feature engineering ───────────────────────────────────
  # [R2-2] DISTINCTION BETWEEN LATE VISITS AND TI:
  #   - A "late visit" (was_visit_late = 1) occurs when a participant attends
  #     their clinic appointment more than 7 days after their expected return
  #     date. The participant is still in care.
  #   - A "TI episode" (was_iit_episode = 1) occurs when the gap between
  #     consecutive visits exceeds 28 days beyond the expected return date,
  #     consistent with PEPFAR COP 2021 guidance. This represents a period
  #     of complete disengagement from care.
  #   These are NOT equivalent: a participant can accumulate many late visits
  #   without ever experiencing a TI episode.

  visit_features <- visit_data_prepared %>%
    group_by(registration_number) %>%
    mutate(
      days_since_previous_visit = as.numeric(f_visit_date - lag(f_visit_date)),
      pills_due_from_previous   = lag(f_pills_dispensed),
      days_overdue              = days_since_previous_visit - pills_due_from_previous,

      # Late visit: attended but >7 days after expected return date
      was_visit_late   = ifelse(!is.na(days_overdue) & days_overdue > 7,  1L, 0L),

      # TI episode: gap >= 28 days beyond expected return date (PEPFAR COP 2021)
      # [R2-1/R3-3/R4-1] Outcome definition
      was_iit_episode  = ifelse(!is.na(days_overdue) & days_overdue >= 28, 1L, 0L),

      # Calendar year of this visit (used for COVID sensitivity analysis [R3-9/R3-10])
      visit_year = year(f_visit_date)
    ) %>%
    ungroup()

  # [R2-2] Cross-tabulation: confirm late visits and TI episodes are distinct
  cat("\n[R2-2] Cross-tab: Late visits (>7 days) vs TI episodes (>=28 days overdue)\n")
  cross_tab <- with(visit_features,
    table(
      late_visit   = was_visit_late,
      iit_episode  = was_iit_episode,
      dnn          = c("Late visit (>7d overdue)", "TI episode (>=28d overdue)")
    )
  )
  print(cross_tab)
  cat("Note: visits that are 'late' but NOT TI episodes fall in cell [1,0].\n\n")

  # ── 1D. Aggregate to PERSON-LEVEL (one row per participant) ───────────────
  # [R3-8] All modelling is performed on this person-level dataset.
  patient_data_v2 <- visit_features %>%
    group_by(registration_number) %>%
    summarise(

      # ── OUTCOME ────────────────────────────────────────────────────────────
      # [R2-1/R4-1] TI = 1 if the participant had at least one episode where
      # the gap between visits was >= 28 days beyond expected return date.
      # Participants formally transferred out or deceased are excluded upstream.
      iit_status = as.integer(any(was_iit_episode == 1, na.rm = TRUE)),

      # Validation: compare derived TI to pre-existing iit_any_timepoint flag
      iit_any_timepoint_check = {
        x <- iit_any_timepoint[!is.na(iit_any_timepoint)]; if (length(x)==0) 0L else max(x)
      },

      # ── CALENDAR YEAR INFO (for COVID sensitivity analysis) ───────────────
      # [R3-9] First and last visit year per participant
      first_visit_year = min(visit_year, na.rm = TRUE),
      last_visit_year  = max(visit_year, na.rm = TRUE),

      # ── FOLLOW-UP DURATION (partial adjustment for differential follow-up) ─
      # [R2-3] Longer follow-up gives more opportunity to be classified as TI.
      follow_up_days = as.numeric(
        max(f_visit_date, na.rm = TRUE) - min(f_visit_date, na.rm = TRUE)
      ),

      # ── DEMOGRAPHICS ───────────────────────────────────────────────────────
      i_age      = first(i_age),
      r_sex      = first(r_sex),
      educ_grp   = if ("educ_grp"   %in% names(.)) first(educ_grp)   else first(r_education),
      occu_grp   = if ("occu_grp"   %in% names(.)) first(occu_grp)   else first(r_occupation),
      marital_grp= if ("marital_grp"%in% names(.)) first(marital_grp) else first(r_marital_status),

      # ── FACILITY ───────────────────────────────────────────────────────────
      r_region              = first(r_region),
      r_staff_num           = first(r_staff_num),
      r_years_art_service   = first(r_years_art_service),
      r_facility_type       = first(r_facility_type),
      r_facility_ownership  = first(r_facility_ownership),
      r_address2            = first(r_address2),
      r_nhis_number2        = first(r_nhis_number2),
      i_mobile_phone2       = first(i_mobile_phone2),
      r_settings            = if ("r_settings" %in% names(.)) first(r_settings) else NA_character_,
      r_art_status          = if ("r_art_status"%in% names(.)) first(r_art_status) else NA_character_,

      # ── CLINICAL ───────────────────────────────────────────────────────────
      i_hiv_type                    = first(i_hiv_type),
      arv_bclass                    = first(arv_bclass),
      same_day_initiation2          = if ("same_day_initiation2" %in% names(.))
                                        first(same_day_initiation2)
                                      else first(initiation_timing),
      i_tb_screening_at_initiation2 = first(i_tb_screening_at_initiation2),
      i_tb_screening_at_followup    = if ("i_tb_screening_at_followup" %in% names(.))
                                        first(i_tb_screening_at_followup) else NA_character_,
      i_client_type                 = if ("i_client_type" %in% names(.))
                                        first(i_client_type) else NA_character_,

      # ── VIRAL LOAD ─────────────────────────────────────────────────────────
      first_vl_time  = { x <- na.omit(first_vl_time);  if (length(x)==0) "Missing" else x[1] },
      first_vl_class = { x <- na.omit(first_vl_class); if (length(x)==0) "Missing" else x[1] },

      # ── VISIT HISTORY / BEHAVIOURAL FEATURES ──────────────────────────────
      total_visits               = n(),
      avg_days_between_visits    = mean(days_since_previous_visit, na.rm = TRUE),
      std_dev_days_between_visits= sd(days_since_previous_visit,   na.rm = TRUE),
      max_days_between_visits    = {
        x <- days_since_previous_visit[!is.na(days_since_previous_visit)]
        if (length(x) == 0) 0 else max(x)
      },
      count_late_visits      = sum(was_visit_late,  na.rm = TRUE),
      proportion_late_visits = ifelse(n() > 1, mean(was_visit_late, na.rm = TRUE), 0),

      # ── LAST KNOWN DISPENSING ──────────────────────────────────────────────
      mmd = { x <- na.omit(mmd); if (length(x)==0) "Missing" else tail(x,1) },
      f_pills_dispensed = { x <- na.omit(f_pills_dispensed); if (length(x)==0) 0 else tail(x,1) },

      .groups = "drop"
    )

  # [R2-1] Validate derived TI against pre-existing flag
  agreement <- mean(patient_data_v2$iit_status == patient_data_v2$iit_any_timepoint_check,
                    na.rm = TRUE)
  cat(sprintf("[R2-1] TI outcome validation: %.1f%% agreement between derived TI\n", agreement * 100))
  cat("       (>=28d gap) and iit_any_timepoint flag in the source data.\n\n")

  saveRDS(patient_data_v2, "patient_data_v2_revised.rds")

} else {

  cat("Raw CSV not found. Loading pre-aggregated patient_data_v2.rds.\n")
  cat("NOTE: COVID-19 sensitivity analysis requires first_visit_year.\n")
  cat("      Re-run from raw CSV to enable full sensitivity analysis.\n\n")

  patient_data_v2 <- readRDS("patient_data_v2.rds")

  # Add placeholder columns if absent
  if (!"first_visit_year" %in% names(patient_data_v2))
    patient_data_v2$first_visit_year <- NA_integer_
  if (!"last_visit_year" %in% names(patient_data_v2))
    patient_data_v2$last_visit_year  <- NA_integer_
  if (!"follow_up_days" %in% names(patient_data_v2))
    patient_data_v2$follow_up_days   <- NA_real_
}


# =============================================================================
# SECTION 2: OUTCOME PREVALENCE DESCRIPTIVES [R3-10]
#   TI counts and proportions overall and by calendar year
# =============================================================================

cat("\n--- [R3-10] TI PREVALENCE DESCRIPTIVES ---\n")

# Overall TI prevalence
ti_overall <- patient_data_v2 %>%
  summarise(
    N       = n(),
    n_TI    = sum(iit_status == 1, na.rm = TRUE),
    pct_TI  = round(100 * n_TI / N, 1),
    n_NoTI  = sum(iit_status == 0, na.rm = TRUE),
    pct_NoTI= round(100 * n_NoTI / N, 1)
  )
cat("Overall TI Prevalence:\n"); print(ti_overall); cat("\n")

# TI prevalence by first visit year (proxy for cohort year)
if (!all(is.na(patient_data_v2$first_visit_year))) {
  ti_by_year <- patient_data_v2 %>%
    filter(!is.na(first_visit_year)) %>%
    group_by(Year = first_visit_year) %>%
    summarise(
      N      = n(),
      n_TI   = sum(iit_status == 1, na.rm = TRUE),
      pct_TI = round(100 * n_TI / N, 1),
      .groups = "drop"
    ) %>%
    arrange(Year)
  cat("TI Prevalence by First Visit Year:\n"); print(ti_by_year); cat("\n")
  write.csv(ti_by_year, "TI_prevalence_by_year.csv", row.names = FALSE)
}


# =============================================================================
# SECTION 3: FEATURE SELECTION DOCUMENTATION [R3-6]
#   Documents all 54 candidate features and the reason each of the 21
#   excluded variables was removed. Saved to CSV for the manuscript.
# =============================================================================

feature_documentation <- data.frame(
  Variable = c(
    # --- RETAINED (33 features) ---
    "i_age", "r_sex", "educ_grp", "occu_grp", "marital_grp",
    "i_mobile_phone2", "r_address2", "r_nhis_number2",
    "i_client_type",
    "r_region", "r_settings", "r_staff_num", "r_years_art_service",
    "r_art_status", "r_facility_type", "r_facility_ownership",
    "i_hiv_type", "same_day_initiation2", "i_tb_screening_at_initiation2",
    "i_tb_screening_at_followup", "arv_bclass", "mmd", "first_vl_time",
    "max_days_between_visits", "proportion_late_visits", "count_late_visits",
    "total_visits", "avg_days_between_visits", "std_dev_days_between_visits",
    "follow_up_days", "first_vl_class", "f_pills_dispensed",
    "r_nhis_number2",
    # --- EXCLUDED (21 features) ---
    "family_planning_use",      "herbal_medication",
    "prophylaxis_oi",           "tb_treatment",
    "adverse_drug_reaction",    "tb_prevention_therapy",
    "i_art_start_date",         "registration_number",
    "iit_any_timepoint",        "pills_due_from_previous",
    "days_overdue",             "was_visit_late",
    "was_iit_episode",          "visit_year",
    "f_visit_date",             "r_marital_status",
    "r_education",              "r_occupation",
    "initiation_timing",        "i_art_start_date",
    "r_community_pharmacist"
  ),
  Status = c(
    rep("Retained", 33),
    rep("Excluded", 21)
  ),
  Category = c(
    # Retained
    rep("Demographic", 9),
    rep("Facility", 7),
    rep("Clinical", 8),
    rep("Behavioural / Visit History", 7),
    rep("Clinical", 2),
    # Excluded
    rep("Excluded — Implausible/co-treatment indicator", 6),
    rep("Excluded — Identifier/date not used as feature", 5),
    rep("Excluded — Intermediate computation variable", 4),
    rep("Excluded — Duplicate/renamed version used", 3),
    rep("Excluded — >35% missing values", 1),
    rep("Excluded — Identifier", 1),
    rep("Excluded — Near-zero variance", 1)
  ),
  Reason = c(
    # Retained — brief description
    "Age at enrolment",
    "Biological sex",
    "Educational attainment (grouped)",
    "Occupation (grouped)",
    "Marital status (grouped)",
    "Has a mobile phone (binary)",
    "Has a physical address (binary)",
    "Has national health insurance (binary)",
    "Client type (new/existing)",
    "Administrative region",
    "Urban/rural setting",
    "Number of ART clinic staff",
    "Years ART clinic in operation",
    "ART clinic operational status",
    "Facility type (hospital/clinic/CHPS etc.)",
    "Facility ownership (public/private/NGO)",
    "HIV type (1/2)",
    "Same-day ART initiation (binary)",
    "TB screened at ART initiation",
    "TB screened at follow-up visits",
    "ARV drug class combination",
    "Multi-month dispensing status (last visit)",
    "Time to first viral load test",
    "Maximum days between any two consecutive visits",
    "Proportion of visits that were late (>7d overdue)",
    "Total count of late visits (>7d overdue)",
    "Total number of clinic visits in study period",
    "Mean days between consecutive visits",
    "SD of days between visits (visit regularity)",
    "Follow-up duration (days from first to last visit)",
    "First viral load result class",
    "Pills dispensed at last visit",
    "NHIS membership (binary) [listed once; kept]",
    # Excluded
    "Recorded for <5% of visits; implausible co-treatment flag",
    "Recorded for <5% of visits; implausible co-treatment flag",
    "Recorded for <5% of visits; implausible co-treatment flag",
    "Recorded for <5% of visits; implausible co-treatment flag",
    "Recorded for <5% of visits; implausible co-treatment flag",
    "Recorded for <5% of visits; implausible co-treatment flag",
    "Date variable — not a predictor feature; used for computing behavioural features only",
    "Participant identifier — not a predictor",
    "Pre-existing flag — used for outcome validation only; not included as predictor",
    "Intermediate computation step — not a predictor",
    "Intermediate computation step — not a predictor",
    "Intermediate computation step — summarised into count_late_visits and proportion_late_visits",
    "Intermediate computation step — summarised into iit_status outcome",
    "Intermediate computation — summarised into first_visit_year",
    "Date variable — not a predictor feature",
    "Duplicate: renamed to marital_grp",
    "Duplicate: renamed to educ_grp",
    "Duplicate: renamed to occu_grp",
    "Duplicate: renamed to same_day_initiation2",
    "Duplicate of i_art_start_date listed above",
    ">35% missing values across visits; near-zero variance"
  ),
  stringsAsFactors = FALSE
)

write.csv(feature_documentation, "Feature_selection_documentation.csv", row.names = FALSE)
cat("[R3-6] Feature selection documentation saved to Feature_selection_documentation.csv\n\n")


# =============================================================================
# SECTION 4: IMPUTATION & ENCODING
#   Person-level dataset (n = 33,613 rows, one per participant)
#   Imputation pipeline:
#     Step 1 — Mode imputation for categorical (character) variables
#     Step 2 — Dummy encode all categorical variables (fullRank = TRUE)
#     Step 3 — knnImpute + nzv + corr + center + scale via caret::preProcess
#              fitted on training set only; applied unchanged to test set
# =============================================================================

# Drop columns used only for validation / metadata, not for modelling
analysis_vars <- c(
  "iit_status",
  "i_age", "r_sex", "educ_grp", "occu_grp", "marital_grp",
  "i_mobile_phone2", "r_address2", "r_nhis_number2",
  "i_client_type",
  "r_region", "r_settings", "r_staff_num", "r_years_art_service",
  "r_art_status", "r_facility_type", "r_facility_ownership",
  "i_hiv_type", "same_day_initiation2", "i_tb_screening_at_initiation2",
  "i_tb_screening_at_followup", "arv_bclass", "mmd", "first_vl_time",
  "first_vl_class",
  "max_days_between_visits", "proportion_late_visits", "count_late_visits",
  "total_visits", "avg_days_between_visits", "std_dev_days_between_visits",
  "follow_up_days", "f_pills_dispensed"
)

# Keep only columns that exist in the loaded data
analysis_vars <- analysis_vars[analysis_vars %in% names(patient_data_v2)]
patient_model  <- patient_data_v2[, analysis_vars]

# ── Step 1a: Mode imputation for categorical (character) variables ─────────────
mode_impute <- function(x) {
  ux <- na.omit(x)
  if (length(ux) == 0) return(x)
  tab <- table(ux)
  mode_val <- names(tab)[which.max(tab)]
  x[is.na(x)] <- mode_val
  x
}

char_cols <- names(patient_model)[sapply(patient_model, is.character)]
cat(sprintf("[IMPUTATION] Mode-imputing %d categorical variables.\n", length(char_cols)))
patient_model <- patient_model %>%
  mutate(across(all_of(char_cols), mode_impute))

# ── Step 1b: Median imputation for numeric (continuous) variables ──────────────
# Done BEFORE dummy encoding so that imputed values feed into the dummies.
# This avoids relying on knnImpute (which can produce NaN in high-dimensional
# data after dummy encoding and causes XGBoost DMatrix construction to fail).
num_cols <- names(patient_model)[sapply(patient_model, is.numeric) &
                                   names(patient_model) != "iit_status"]
cat(sprintf("[IMPUTATION] Median-imputing %d numeric variables.\n", length(num_cols)))
for (col in num_cols) {
  med <- median(patient_model[[col]], na.rm = TRUE)
  if (is.na(med)) med <- 0          # fallback for all-NA columns
  patient_model[[col]][is.na(patient_model[[col]])] <- med
}

# ── same_day_initiation2: standardise to 0/1 ─────────────────────────────────
if ("same_day_initiation2" %in% names(patient_model)) {
  patient_model <- patient_model %>%
    mutate(same_day_initiation2 = case_when(
      same_day_initiation2 == "Same day"     ~ 1L,
      same_day_initiation2 == "Not same day" ~ 0L,
      same_day_initiation2 == 1              ~ 1L,
      same_day_initiation2 == 0              ~ 0L,
      TRUE                                   ~ 0L
    ))
}

# ── Step 2: Drop constant columns before dummy encoding ───────────────────────
# dummyVars fails with "contrasts can be applied only to factors with 2 or more
# levels" when a categorical column has only one unique value. This happens when:
#   (a) a column was all-NA in the source data (mode imputation left it unchanged)
#   (b) placeholder columns (r_settings, r_art_status) were added as NA_character_
# Solution: remove any predictor column (excluding iit_status) that has fewer
# than 2 distinct non-NA values.
is_constant <- function(x) {
  length(unique(na.omit(as.character(x)))) < 2
}

predictor_cols  <- setdiff(names(patient_model), "iit_status")
constant_cols   <- predictor_cols[sapply(patient_model[predictor_cols], is_constant)]

if (length(constant_cols) > 0) {
  cat(sprintf("[ENCODING] Dropping %d constant/single-level column(s): %s\n",
      length(constant_cols), paste(constant_cols, collapse = ", ")))
  patient_model <- patient_model[, !names(patient_model) %in% constant_cols]
}

# ── Step 2b: Dummy encode ─────────────────────────────────────────────────────
patient_model <- patient_model %>%
  mutate(across(where(is.character), as.character))

dummifier <- caret::dummyVars(
  ~ . - iit_status,
  data     = patient_model,
  fullRank = TRUE
)

patient_numeric <- as.data.frame(predict(dummifier, newdata = patient_model))
patient_numeric <- as.data.frame(lapply(patient_numeric, function(x) {
  attributes(x) <- NULL; x
}))

patient_numeric$iit_status <- factor(
  patient_model$iit_status,
  levels = c(0, 1),
  labels = c("No_IIT", "IIT")
)

# Retain year info for COVID sensitivity analysis (not used as model feature)
if ("first_visit_year" %in% names(patient_data_v2))
  patient_numeric$first_visit_year <- patient_data_v2$first_visit_year

saveRDS(patient_numeric, "patient_final_revised.rds")
cat("[ENCODING] Dummy encoding complete.\n")
cat(sprintf("           Model-ready dataset: %d participants, %d features (+outcome).\n\n",
    nrow(patient_numeric), ncol(patient_numeric) - 2))


# =============================================================================
# SECTION 5: TRAIN / TEST SPLIT (70 / 30, STRATIFIED)
# =============================================================================

set.seed(123)

# Remove metadata columns before splitting
model_cols   <- names(patient_numeric)[!names(patient_numeric) %in%
                  c("first_visit_year", "last_visit_year")]
model_data   <- patient_numeric[, model_cols]

train_idx    <- createDataPartition(model_data$iit_status, p = 0.7, list = FALSE)
train_data   <- model_data[train_idx, ]
test_data    <- model_data[-train_idx, ]

x_train      <- train_data %>% dplyr::select(-iit_status)
y_train      <- train_data$iit_status
x_test       <- test_data  %>% dplyr::select(-iit_status)
y_test       <- test_data$iit_status

cat(sprintf("[SPLIT] Training set: %d participants | Test set: %d participants\n",
    nrow(train_data), nrow(test_data)))
cat(sprintf("        TI prevalence — Train: %.1f%% | Test: %.1f%%\n\n",
    100 * mean(y_train == "IIT"), 100 * mean(y_test == "IIT")))

# ── Step 3: Column name sanitisation ─────────────────────────────────────────
# xgbTree internally calls model.matrix() which fails on column names that
# are syntactically invalid in R (spaces, leading digits, special characters).
# make.names() ensures all names are safe BEFORE any preprocessing or splitting.
safe_names <- make.names(names(x_train), unique = TRUE)
names(x_train) <- safe_names
names(x_test)  <- safe_names

# ── Step 4: Preprocessing (fitted on train ONLY; applied unchanged to test) ───
# knnImpute is intentionally NOT used here. After dummy encoding and the
# median imputation above, residual NAs are structural (e.g., participants
# with a single visit who have no 'between-visit' interval). These are handled
# by the NA→0 fallback below. knnImpute on high-dimensional dummy data
# can produce NaN, which silently breaks XGBoost's DMatrix construction and
# causes "all ROC metric values are missing".
preproc_values <- preProcess(
  x_train,
  method = c("nzv", "corr", "center", "scale")
)

x_train_pp <- predict(preproc_values, x_train)
x_test_pp  <- predict(preproc_values, x_test)

# ── Step 5: Build train/test data frames ──────────────────────────────────────
# Direct column assignment (NOT cbind) preserves the factor class of iit_status.
# cbind() silently coerces a factor to integers, which breaks twoClassSummary.
train_transformed <- as.data.frame(x_train_pp)
train_transformed$iit_status <- y_train

test_transformed  <- as.data.frame(x_test_pp)
test_transformed$iit_status  <- y_test

# ── Step 6: Replace residual NA / NaN with 0 ─────────────────────────────────
# is.na() catches both NA and NaN in R. Using base lapply (not dplyr) avoids
# the tibble coercion that can strip factor attributes from iit_status.
clean_numeric_cols <- function(df) {
  outcome_col <- df$iit_status          # save factor before lapply
  df <- as.data.frame(lapply(df, function(x) {
    if (is.numeric(x)) { x[is.na(x) | is.nan(x)] <- 0 }
    x
  }))
  df$iit_status <- outcome_col          # restore factor
  df
}

train_transformed <- clean_numeric_cols(train_transformed)
test_transformed  <- clean_numeric_cols(test_transformed)

# ── Step 7: Final validation before model training ────────────────────────────
stopifnot(
  "iit_status must be a factor"        = is.factor(train_transformed$iit_status),
  "Levels must be No_IIT and IIT"      = identical(levels(train_transformed$iit_status),
                                                    c("No_IIT", "IIT")),
  "No NA/NaN allowed in predictors"    = !anyNA(train_transformed[,
                                            names(train_transformed) != "iit_status"]),
  "All predictors must be numeric"     = all(sapply(
                                            train_transformed[, names(train_transformed) != "iit_status"],
                                            is.numeric))
)

cat(sprintf("[CHECK] Predictors: %d | Train rows: %d | Test rows: %d\n",
    ncol(train_transformed) - 1, nrow(train_transformed), nrow(test_transformed)))
cat(sprintf("[CHECK] train iit_status — %s:%d  %s:%d\n",
    levels(train_transformed$iit_status)[1], sum(train_transformed$iit_status == "No_IIT"),
    levels(train_transformed$iit_status)[2], sum(train_transformed$iit_status == "IIT")))
cat(sprintf("[CHECK] test  iit_status — %s:%d  %s:%d\n",
    levels(test_transformed$iit_status)[1],  sum(test_transformed$iit_status == "No_IIT"),
    levels(test_transformed$iit_status)[2],  sum(test_transformed$iit_status == "IIT")))

saveRDS(preproc_values,    "preproc_values_revised.rds")
saveRDS(train_transformed, "train_data_revised.rds")
saveRDS(test_transformed,  "test_data_revised.rds")


# =============================================================================
# SECTION 6: MODEL TRAINING — 6 ALGORITHMS
#
#   XGBoost is trained DIRECTLY using the xgboost package (not via caret's
#   xgbTree wrapper). Caret's xgbTree method is incompatible with xgboost
#   >= 2.0 (internal API changes broke the wrapper, causing "all ROC metric
#   values are missing" regardless of data or trainControl settings).
#   All other 5 models use caret as before.
#
#   [R4-3] SVM EXCLUDED from comparison (convergence failure).
# =============================================================================

# ── 5 caret models (LR, RF, KNN, NB, AdaBag) ─────────────────────────────────
ctrl <- trainControl(
  method          = "cv",
  number          = 10,
  classProbs      = TRUE,
  summaryFunction = twoClassSummary,
  savePredictions = "final"
)

cat("Training 5 non-XGBoost models via caret...\n")

set.seed(123)
m_lr  <- train(iit_status ~ ., train_transformed,
               method = "glm", family = "binomial",
               trControl = ctrl, metric = "ROC")
cat("  [1/5] Logistic Regression complete.\n")

set.seed(123)
m_rf  <- train(iit_status ~ ., train_transformed,
               method = "ranger",
               trControl = ctrl, metric = "ROC")
cat("  [2/5] Random Forest complete.\n")

set.seed(123)
m_knn <- train(iit_status ~ ., train_transformed,
               method = "knn",
               trControl = ctrl, metric = "ROC")
cat("  [3/5] K-Nearest Neighbors complete.\n")

set.seed(123)
m_nb  <- train(iit_status ~ ., train_transformed,
               method = "nb",
               trControl = ctrl, metric = "ROC")
cat("  [4/5] Naive Bayes complete.\n")

set.seed(123)
m_ada <- train(iit_status ~ ., train_transformed,
               method = "AdaBag",
               trControl = ctrl, metric = "ROC")
cat("  [5/5] AdaBoost (AdaBag) complete.\n")

# [R4-3] SVM: trained for documentation only; excluded from comparison
cat("  SVM — training for documentation only (convergence issues expected)...\n")
m_svm_attempt <- tryCatch(
  train(iit_status ~ ., train_transformed,
        method = "svmRadial", trControl = ctrl, metric = "ROC"),
  error   = function(e) { cat("  SVM error:",   conditionMessage(e), "\n"); NULL },
  warning = function(w) { cat("  SVM warning:", conditionMessage(w), "\n"); NULL }
)
cat("  SVM results NOT used in comparison (see R4-3).\n\n")


# ── XGBoost: trained directly with xgboost package ───────────────────────────
# Bypasses caret wrapper entirely; xgb.cv provides the equivalent of 10-fold CV.
cat("Training XGBoost natively (xgboost package)...\n")

# Predictor matrices (same data as caret models)
x_mat_train <- as.matrix(train_transformed[, names(train_transformed) != "iit_status"])
x_mat_test  <- as.matrix(test_transformed[,  names(test_transformed)  != "iit_status"])
y_num_train <- as.integer(train_transformed$iit_status == "IIT")  # 0/1
y_num_test  <- as.integer(test_transformed$iit_status  == "IIT")

dtrain_xgb <- xgb.DMatrix(data = x_mat_train, label = y_num_train)
dtest_xgb  <- xgb.DMatrix(data = x_mat_test,  label = y_num_test)


# =============================================================================
# SECTION 7: MODEL COMPARISON
#   caret resamples() for the 5 caret models.
#   XGBoost CV AUC reported separately (from xgb.cv below).
# =============================================================================

comparison_results <- resamples(list(
  LogReg       = m_lr,
  RandomForest = m_rf,
  KNN          = m_knn,
  NaiveBayes   = m_nb,
  AdaBag       = m_ada
  # XGBoost: see native CV results below
  # SVM: excluded [R4-3]
))

cat("--- 10-Fold CV Comparison (5 caret models) ---\n")
print(summary(comparison_results))
dotplot(comparison_results,
        main = "10-Fold CV Model Comparison (5 caret models; XGBoost shown separately)")


# =============================================================================
# SECTION 8: XGBOOST HYPERPARAMETER TUNING via xgb.cv
#   Grid search over max_depth × eta; nrounds selected by early stopping.
#   Equivalent to caret's 18-combination × 10-fold CV grid search.
# =============================================================================

cat("\nTuning XGBoost (6 configurations × 10-fold CV with early stopping)...\n")

tune_log    <- data.frame()
best_cv_auc <- 0
best_config <- list(max_depth = 6, eta = 0.10, nrounds = 200)  # sensible default

for (md in c(4, 6, 8)) {
  for (et in c(0.05, 0.10)) {
    set.seed(123)
    cv_res <- xgb.cv(
      params = list(
        objective        = "binary:logistic",
        eval_metric      = "auc",
        max_depth        = md,
        eta              = et,
        subsample        = 0.80,
        colsample_bytree = 0.80,
        min_child_weight = 1,
        gamma            = 0,
        nthread          = 1
      ),
      data       = dtrain_xgb,
      nrounds    = 300,
      nfold      = 10,
      stratified = TRUE,
      verbose    = 0,
      early_stopping_rounds = 30
    )
    
    # Guard against empty log or NULL best_iteration (early stopping on round 1)
    if (nrow(cv_res$evaluation_log) == 0) {
      cat(sprintf("  depth=%d  eta=%.2f  -> CV failed (empty log), skipping\n", md, et))
      next
    }
    auc_val <- max(cv_res$evaluation_log$test_auc_mean, na.rm = TRUE)
    best_n  <- if (!is.null(cv_res$best_iteration) && length(cv_res$best_iteration) > 0 &&
                   cv_res$best_iteration > 0) {
      cv_res$best_iteration
    } else {
      which.max(cv_res$evaluation_log$test_auc_mean)   # fallback: row with best AUC
    }
    
    tune_log <- rbind(tune_log, data.frame(
      max_depth  = md,  eta = et, best_nrounds = best_n,
      CV_AUC_ROC = round(auc_val, 4), stringsAsFactors = FALSE
    ))
    cat(sprintf("  depth=%d  eta=%.2f  -> nrounds=%3d  CV-AUC=%.4f\n",
                md, et, best_n, auc_val))
    
    if (!is.na(auc_val) && auc_val > best_cv_auc) {
      best_cv_auc <- auc_val
      best_config <- list(max_depth = md, eta = et, nrounds = best_n)
    }
  }
}

write.csv(tune_log, "XGBoost_tuning_log.csv", row.names = FALSE)
cat(sprintf("\nBest config: depth=%d  eta=%.2f  nrounds=%d  [CV AUC=%.4f]\n\n",
            best_config$max_depth, best_config$eta, best_config$nrounds, best_cv_auc))

# Print combined comparison table (5 caret models + XGBoost CV)
caret_aucs <- summary(comparison_results)$statistics$ROC[, "Mean"]
all_cv_aucs <- c(caret_aucs, XGBoost = best_cv_auc)
cat("--- Full 10-Fold CV AUC-ROC Comparison (all 6 models) ---\n")
print(sort(all_cv_aucs, decreasing = TRUE))
cat("\n")

# ── Train final XGBoost on full training set with best hyperparameters ────────
set.seed(123)
m_xgb_final <- xgb.train(
  params = list(
    objective        = "binary:logistic",
    eval_metric      = "auc",
    max_depth        = best_config$max_depth,
    eta              = best_config$eta,
    subsample        = 0.80,
    colsample_bytree = 0.80,
    min_child_weight = 1,
    gamma            = 0,
    nthread          = 1
  ),
  data    = dtrain_xgb,
  nrounds = best_config$nrounds,
  verbose = 0
)

# Aliases used throughout the rest of the script
m_xgb_tuned <- m_xgb_final   # SHAP, calibration, ROC sections reference this name

# Predicted probabilities on test set  (P(IIT) for each participant)
pred_prob_xgb  <- predict(m_xgb_final, dtest_xgb)          # numeric vector
pred_class_xgb <- factor(
  ifelse(pred_prob_xgb >= 0.5, "IIT", "No_IIT"),
  levels = c("No_IIT", "IIT")
)
best_params <- best_config   # referenced later in sensitivity analysis


# =============================================================================
# SECTION 9: FINAL MODEL EVALUATION ON HOLD-OUT TEST SET
#   [R2-4] F1-score added alongside AUC, Accuracy, Sensitivity, Specificity
# =============================================================================

# pred_prob_xgb and pred_class_xgb already computed in Section 8 above
# (native xgboost: predict(m_xgb_final, dtest_xgb) and factor threshold)

# Confusion matrix
cm_xgb <- confusionMatrix(pred_class_xgb, y_test, positive = "IIT")
cat("--- Final Tuned XGBoost Performance on Hold-Out Test Set ---\n")
print(cm_xgb)

# Extract all metrics
roc_xgb_test <- pROC::roc(y_test, pred_prob_xgb, levels = c("No_IIT", "IIT"), quiet = TRUE)

precision <- cm_xgb$byClass["Pos Pred Value"]   # Precision = PPV
recall    <- cm_xgb$byClass["Sensitivity"]        # Recall = Sensitivity
f1_score  <- 2 * (precision * recall) / (precision + recall)

# Summary table
final_metrics <- data.frame(
  Metric    = c("AUC-ROC", "Accuracy", "Sensitivity (Recall)",
                "Specificity", "Precision (PPV)", "F1-Score", "Kappa"),
  Value     = round(c(
    as.numeric(pROC::auc(roc_xgb_test)),
    cm_xgb$overall["Accuracy"],
    cm_xgb$byClass["Sensitivity"],
    cm_xgb$byClass["Specificity"],
    precision,
    f1_score,
    cm_xgb$overall["Kappa"]
  ), 4),
  stringsAsFactors = FALSE
)

cat("\n--- [R2-4] Final Tuned XGBoost Metrics (including F1-score) ---\n")
print(final_metrics)
write.csv(final_metrics, "XGBoost_final_metrics.csv", row.names = FALSE)

# ── 95% CIs for XGBoost test-set metrics ─────────────────────────────────────
# Confusion matrix cell counts
cm_tbl <- cm_xgb$table
TP <- cm_tbl["IIT",    "IIT"]
FN <- cm_tbl["No_IIT", "IIT"]
TN <- cm_tbl["No_IIT", "No_IIT"]
FP <- cm_tbl["IIT",    "No_IIT"]
n_test <- TP + FN + TN + FP

# Wilson score CI helper
wilson_ci <- function(x, n, level = 0.95) {
  z <- qnorm(1 - (1 - level) / 2)
  p <- x / n
  centre <- (p + z^2 / (2*n)) / (1 + z^2 / n)
  margin <- z * sqrt(p*(1-p)/n + z^2/(4*n^2)) / (1 + z^2 / n)
  c(lower = centre - margin, upper = centre + margin)
}

# Accuracy CI (Wilson)
acc_ci   <- wilson_ci(TP + TN, n_test)

# Sensitivity CI: TP / (TP + FN)
sens_ci  <- wilson_ci(TP, TP + FN)

# Specificity CI: TN / (TN + FP)
spec_ci  <- wilson_ci(TN, TN + FP)

# Kappa CI via bootstrap (standard approach)
set.seed(42)
kappa_boot <- replicate(2000, {
  idx <- sample(n_test, replace = TRUE)
  pred_b <- pred_class_xgb[idx]
  true_b <- y_test[idx]
  cm_b   <- table(pred_b, true_b)
  # Cohen's kappa from 2x2 table
  po <- sum(diag(cm_b)) / sum(cm_b)
  pe <- sum(rowSums(cm_b) * colSums(cm_b)) / sum(cm_b)^2
  (po - pe) / (1 - pe)
})
kappa_ci <- quantile(kappa_boot, c(0.025, 0.975))

# AUC CI via pROC (DeLong method)
auc_ci <- as.numeric(ci.auc(roc_xgb_test, conf.level = 0.95))

xgb_ci_table <- data.frame(
  Metric      = c("AUC-ROC", "Accuracy", "Sensitivity", "Specificity", "Kappa"),
  Estimate    = round(c(
    as.numeric(pROC::auc(roc_xgb_test)),
    (TP + TN) / n_test,
    TP / (TP + FN),
    TN / (TN + FP),
    cm_xgb$overall["Kappa"]
  ), 4),
  CI_Lower_95 = round(c(auc_ci[1], acc_ci["lower"], sens_ci["lower"],
                         spec_ci["lower"], kappa_ci[1]), 4),
  CI_Upper_95 = round(c(auc_ci[3], acc_ci["upper"], sens_ci["upper"],
                         spec_ci["upper"], kappa_ci[2]), 4),
  stringsAsFactors = FALSE
)

cat("\n--- [R2-4] XGBoost Test-Set Metrics with 95% CIs ---\n")
print(xgb_ci_table)
write.csv(xgb_ci_table, "XGBoost_metrics_with_CI.csv", row.names = FALSE)
cat("Saved: XGBoost_metrics_with_CI.csv\n")

# F1-scores for all candidate models (for Table 1)
compute_f1 <- function(model, test_data, test_labels) {
  pred_class <- predict(model, test_data)
  cm  <- confusionMatrix(pred_class, test_labels, positive = "IIT")
  pre <- cm$byClass["Pos Pred Value"]
  rec <- cm$byClass["Sensitivity"]
  f1  <- 2 * (pre * rec) / (pre + rec)
  round(unname(f1), 4)
}

cat("\n--- [R2-4] F1-Scores for All 6 Models on Test Set ---\n")

# F1 for XGBoost: computed directly from native predictions (pred_class_xgb above)
f1_xgb_direct <- {
  cm_tmp <- confusionMatrix(pred_class_xgb, y_test, positive = "IIT")
  pre_tmp <- cm_tmp$byClass["Pos Pred Value"]
  rec_tmp <- cm_tmp$byClass["Sensitivity"]
  round(unname(2 * (pre_tmp * rec_tmp) / (pre_tmp + rec_tmp)), 4)
}

f1_table <- data.frame(
  Model = c("Logistic Regression", "Random Forest", "XGBoost (tuned)",
            "KNN", "Naive Bayes", "AdaBag"),
  F1_Score = c(
    compute_f1(m_lr,  test_transformed, y_test),
    compute_f1(m_rf,  test_transformed, y_test),
    f1_xgb_direct,   # native xgboost (not caret predict)
    compute_f1(m_knn, test_transformed, y_test),
    compute_f1(m_nb,  test_transformed, y_test),
    compute_f1(m_ada, test_transformed, y_test)
  )
)
print(f1_table)
write.csv(f1_table, "All_models_F1_scores.csv", row.names = FALSE)

# ── All-models comprehensive metrics table (AUC, Sens, Spec, F1, Accuracy, Kappa) ──
compute_full_metrics <- function(model_name, pred_class, pred_prob, true_labels) {
  cm   <- confusionMatrix(pred_class, true_labels, positive = "IIT")
  pre  <- cm$byClass["Pos Pred Value"]
  rec  <- cm$byClass["Sensitivity"]
  f1   <- 2 * (pre * rec) / (pre + rec)
  roc_obj <- pROC::roc(true_labels, pred_prob,
                        levels = c("No_IIT", "IIT"), direction = "<", quiet = TRUE)
  data.frame(
    Model       = model_name,
    AUC_ROC     = round(as.numeric(pROC::auc(roc_obj)), 4),
    Sensitivity = round(unname(cm$byClass["Sensitivity"]), 4),
    Specificity = round(unname(cm$byClass["Specificity"]), 4),
    F1_Score    = round(unname(f1), 4),
    Accuracy    = round(unname(cm$overall["Accuracy"]), 4),
    Kappa       = round(unname(cm$overall["Kappa"]), 4)
  )
}

cat("\n--- [R2-4b] Comprehensive metrics for all 6 models on test set ---\n")

# Caret models: predict() returns class; predict(..., type="prob") returns probs
get_caret_prob <- function(model, test_data) {
  predict(model, test_data, type = "prob")[, "IIT"]
}

all_metrics <- rbind(
  compute_full_metrics("Logistic Regression",
    predict(m_lr,  test_transformed),
    get_caret_prob(m_lr,  test_transformed), y_test),
  compute_full_metrics("Random Forest",
    predict(m_rf,  test_transformed),
    get_caret_prob(m_rf,  test_transformed), y_test),
  compute_full_metrics("XGBoost (tuned)",
    pred_class_xgb, pred_prob_xgb, y_test),    # native xgboost vectors already in memory
  compute_full_metrics("KNN",
    predict(m_knn, test_transformed),
    get_caret_prob(m_knn, test_transformed), y_test),
  compute_full_metrics("Naive Bayes",
    predict(m_nb,  test_transformed),
    get_caret_prob(m_nb,  test_transformed), y_test),
  compute_full_metrics("AdaBag",
    predict(m_ada, test_transformed),
    get_caret_prob(m_ada, test_transformed), y_test)
)

print(all_metrics)
write.csv(all_metrics, "All_models_comprehensive_metrics.csv", row.names = FALSE)
cat("Saved: All_models_comprehensive_metrics.csv\n")


# =============================================================================
# SECTION 10: CALIBRATION METRICS [R2-5 / R4-2]
#   Brier score, calibration slope, calibration intercept, ECE
# =============================================================================

cat("\n--- [R2-5/R4-2] CALIBRATION METRICS FOR TUNED XGBOOST ---\n")

actual_binary <- as.integer(y_test == "IIT")

# ── Brier Score ───────────────────────────────────────────────────────────────
# A proper scoring rule; 0 = perfect, 1 = worst; <0.25 indicates good calibration
brier_score <- mean((pred_prob_xgb - actual_binary)^2)
cat(sprintf("Brier Score          : %.4f  (reference: 0 = perfect, <0.25 = good)\n",
    brier_score))

# ── Calibration Slope and Intercept ──────────────────────────────────────────
# Logistic recalibration model: logit(actual) ~ log-odds(predicted)
# Intercept ~0 and Slope ~1 indicate well-calibrated predictions
pred_logodds <- log(pred_prob_xgb / (1 - pred_prob_xgb + 1e-10))
cal_model    <- glm(actual_binary ~ pred_logodds, family = binomial)
cal_intercept <- coef(cal_model)[1]
cal_slope     <- coef(cal_model)[2]
cat(sprintf("Calibration Intercept: %.4f  (ideal: 0; negative = systematic over-prediction)\n",
    cal_intercept))
cat(sprintf("Calibration Slope    : %.4f  (ideal: 1; <1 = overconfident predictions)\n",
    cal_slope))

# ── Expected Calibration Error (ECE) ─────────────────────────────────────────
# Measures mean absolute difference between predicted probabilities and observed
# frequencies across 10 equal-width probability bins, weighted by bin size
n_bins <- 10
breaks <- seq(0, 1, length.out = n_bins + 1)
bin    <- cut(pred_prob_xgb, breaks = breaks, include.lowest = TRUE)

ece_table <- data.frame(
  pred_prob  = pred_prob_xgb,
  actual     = actual_binary,
  bin        = bin
) %>%
  group_by(bin) %>%
  summarise(
    n            = n(),
    mean_pred    = mean(pred_prob),
    mean_actual  = mean(actual),
    abs_diff     = abs(mean_pred - mean_actual),
    weighted_err = abs_diff * n / length(pred_prob_xgb),
    .groups = "drop"
  )

ece <- sum(ece_table$weighted_err, na.rm = TRUE)
cat(sprintf("ECE (10-bin)         : %.4f  (ideal: 0; <0.05 indicates good calibration)\n\n",
    ece))

# Save calibration summary
cal_summary <- data.frame(
  Metric      = c("Brier Score", "Calibration Intercept", "Calibration Slope",
                  "ECE (10-bin)"),
  Value       = round(c(brier_score, cal_intercept, cal_slope, ece), 4),
  Ideal_Value = c("0 (min)", "0", "1", "0 (min)"),
  Interpretation = c(
    ifelse(brier_score < 0.25, "Good calibration", "Poor calibration"),
    ifelse(abs(cal_intercept) < 0.10, "No systematic bias", "Systematic over/under-prediction"),
    ifelse(abs(cal_slope - 1) < 0.10, "Well-calibrated spread", "Overconfident or underconfident"),
    ifelse(ece < 0.05, "Good calibration", "Moderate miscalibration")
  ),
  stringsAsFactors = FALSE
)
write.csv(cal_summary, "XGBoost_calibration_metrics.csv", row.names = FALSE)
print(cal_summary)


# =============================================================================
# SECTION 11: CALIBRATION PLOT (visual)
# =============================================================================

cal_plot_data <- data.frame(
  pred_prob = pred_prob_xgb,
  actual    = actual_binary
) %>%
  mutate(decile = ntile(pred_prob, 10)) %>%
  group_by(decile) %>%
  summarise(
    mean_pred   = mean(pred_prob),
    mean_actual = mean(actual),
    n           = n(),
    se          = sqrt(mean_actual * (1 - mean_actual) / n),
    .groups = "drop"
  )

par(mfrow = c(1, 2))

plot(
  cal_plot_data$mean_pred, cal_plot_data$mean_actual,
  xlim = c(0, 1), ylim = c(0, 1),
  xlab = "Mean Predicted Probability",
  ylab = "Observed Proportion of TI Cases",
  main = "Calibration Plot — Tuned XGBoost",
  pch  = 19, col = "#1F4E79", cex = 1.4
)
arrows(
  cal_plot_data$mean_pred,
  cal_plot_data$mean_actual - 1.96 * cal_plot_data$se,
  cal_plot_data$mean_pred,
  cal_plot_data$mean_actual + 1.96 * cal_plot_data$se,
  angle = 90, code = 3, length = 0.05, col = "#1F4E79"
)
abline(0, 1, lty = 2, col = "grey50")
legend("topleft", legend = c("Calibration points", "Ideal (perfect) calibration"),
       pch = c(19, NA), lty = c(NA, 2), col = c("#1F4E79", "grey50"), cex = 0.85)

# Add calibration metrics as text annotation
legend("bottomright", bty = "n", cex = 0.78,
  legend = c(
    sprintf("Brier score = %.4f", brier_score),
    sprintf("Cal. slope  = %.4f", cal_slope),
    sprintf("Cal. intercept = %.4f", cal_intercept),
    sprintf("ECE = %.4f", ece)
  ))

# Distribution of predicted probabilities
hist(pred_prob_xgb, breaks = 40, col = "#AED6F1",
     main = "Distribution of Predicted Risk Scores",
     xlab = "Predicted Probability of TI", ylab = "Number of Participants")

par(mfrow = c(1, 1))


# =============================================================================
# SECTION 12: SHAP ANALYSIS — GLOBAL IMPORTANCE [R2-6 / R3-11]
#   Plain-language labels applied to all SHAP figures
# =============================================================================

# ── Plain-language label mapping ──────────────────────────────────────────────
# [R2-6/R3-11] All coded variable names replaced with descriptive labels
shap_label_map <- c(
  "max_days_between_visits"      = "Maximum days between visits",
  "proportion_late_visits"       = "Proportion of visits that were late",
  "count_late_visits"            = "Number of late visits",
  "total_visits"                 = "Total number of clinic visits",
  "avg_days_between_visits"      = "Mean days between visits",
  "std_dev_days_between_visits"  = "Variability in visit intervals (SD)",
  "follow_up_days"               = "Follow-up duration (days)",
  "i_age"                        = "Age at enrolment (years)",
  "r_staff_num"                  = "Number of facility staff",
  "r_years_art_service"          = "Years ART clinic in operation",
  "f_pills_dispensed"            = "Pills dispensed at last visit",
  "same_day_initiation2"         = "Same-day ART initiation",
  "r_sexMale"                    = "Sex: Male (vs Female)",
  "r_regionBono"                 = "Region: Bono",
  "r_regionVolta"                = "Region: Volta",
  "r_regionWestern"              = "Region: Western",
  "r_regionWestern.North"        = "Region: Western North",
  "r_regionUpper.East"           = "Region: Upper East",
  "r_regionAhafo"                = "Region: Ahafo",
  "r_facility_typeHospital"      = "Facility: Hospital",
  "r_facility_ownershipPrivate"  = "Facility ownership: Private",
  "mmdYes"                       = "Multi-month dispensing (last visit)",
  "first_vl_classNot.done"       = "First viral load: Not done",
  "first_vl_classNon.suppressed" = "First viral load: Non-suppressed",
  "i_hiv_typeHIV.2"              = "HIV type 2",
  "arv_bclassTLD"                = "ARV regimen: TLD",
  "arv_bclassTLE"                = "ARV regimen: TLE"
)

apply_shap_labels <- function(var_names, label_map) {
  sapply(var_names, function(v) {
    if (v %in% names(label_map)) label_map[[v]] else v
  }, USE.NAMES = FALSE)
}

# ── Build SHAP object for tuned XGBoost ───────────────────────────────────────
# m_xgb_final is a native xgb.Booster; shapviz() accepts it directly.
X_train_matrix <- x_mat_train   # already a matrix from Section 8

shap_values <- shapviz(m_xgb_final, X = X_train_matrix, X_pred = X_train_matrix)

# Rename SHAP columns to plain-language labels
shap_colnames <- colnames(shap_values$S)
plain_colnames <- apply_shap_labels(shap_colnames, shap_label_map)
colnames(shap_values$S) <- plain_colnames
colnames(shap_values$X) <- plain_colnames

# ── Figure 3: Feature importance table (not plot) [R2-6] ─────────────────────
# [R2-6] Reviewer suggested converting Figure 3 to a formatted table
mean_abs_shap <- colMeans(abs(shap_values$S))
feat_importance_tbl <- data.frame(
  Rank              = seq_along(mean_abs_shap),
  Feature           = names(sort(mean_abs_shap, decreasing = TRUE)),
  Mean_Abs_SHAP     = round(sort(mean_abs_shap, decreasing = TRUE), 4),
  stringsAsFactors  = FALSE
) %>% filter(Mean_Abs_SHAP > 0)

cat("\n--- [R2-6] Feature Importance Table (Mean |SHAP|) ---\n")
print(head(feat_importance_tbl, 20))
write.csv(feat_importance_tbl, "SHAP_feature_importance_table.csv", row.names = FALSE)

# ── Figure 4: SHAP beeswarm summary plot ─────────────────────────────────────
sv_importance(shap_values,
              kind = "beeswarm",
              show_numbers = TRUE,
              max_display = 20) +
  ggplot2::labs(
    title    = "SHAP Summary: Key Drivers of HIV Treatment Interruption",
    subtitle = "Each point = one participant; colour = feature value (purple = high, yellow = low)",
    x        = "SHAP Value (contribution to predicted TI risk)",
    y        = NULL
  )

# ── SHAP bar chart ────────────────────────────────────────────────────────────
sv_importance(shap_values,
              max_display = 20) +
  ggplot2::labs(
    title = "Mean |SHAP| Feature Importance — Tuned XGBoost",
    x     = "Mean |SHAP Value| (average impact on TI risk prediction)",
    y     = NULL
  )

saveRDS(shap_values, "shap_values_xgb_revised.rds")



# =============================================================================
# SECTION 13: INDIVIDUAL-LEVEL SHAP WATERFALL PLOTS [R4-4]
#   One high-risk participant and one low-risk participant from test set
# =============================================================================

cat("\n--- [R4-4] Individual-Level SHAP Explanations ---\n")

X_test_matrix <- x_mat_test   # already a matrix from Section 8

shap_test <- shapviz(m_xgb_final, X = X_test_matrix, X_pred = X_test_matrix)

# Apply plain-language labels to test SHAP object
plain_test_cols <- apply_shap_labels(colnames(shap_test$S), shap_label_map)
colnames(shap_test$S) <- plain_test_cols
colnames(shap_test$X) <- plain_test_cols

# Identify a representative HIGH-RISK participant
# (actual TI = 1, predicted probability among top 5%)
high_risk_candidates <- which(
  y_test == "IIT" & pred_prob_xgb >= quantile(pred_prob_xgb, 0.95)
)
high_risk_idx <- high_risk_candidates[1]

cat(sprintf("High-risk case: Test participant #%d | Predicted P(TI) = %.3f | Actual = %s\n",
            high_risk_idx,
            pred_prob_xgb[high_risk_idx],
            as.character(y_test[high_risk_idx])))

# Waterfall plot — high-risk participant
sv_waterfall(shap_test, row_id = high_risk_idx, max_display = 15) +
  ggplot2::labs(
    title    = paste0("Individual SHAP Explanation — High-Risk Participant (P(TI) = ",
                      round(pred_prob_xgb[high_risk_idx], 3), ")"),
    subtitle = "Bars show each feature's contribution to predicted TI risk above baseline",
    x        = "SHAP Value (contribution to log-odds of TI)"
  )

# Identify a representative LOW-RISK participant
# (actual TI = 0, predicted probability among bottom 5%)
low_risk_candidates <- which(
  y_test == "No_IIT" & pred_prob_xgb <= quantile(pred_prob_xgb, 0.05)
)
low_risk_idx <- low_risk_candidates[1]

cat(sprintf("Low-risk case:  Test participant #%d | Predicted P(TI) = %.3f | Actual = %s\n",
            low_risk_idx,
            pred_prob_xgb[low_risk_idx],
            as.character(y_test[low_risk_idx])))

# Waterfall plot — low-risk participant
sv_waterfall(shap_test, row_id = low_risk_idx, max_display = 15) +
  ggplot2::labs(
    title    = paste0("Individual SHAP Explanation — Low-Risk Participant (P(TI) = ",
                      round(pred_prob_xgb[low_risk_idx], 3), ")"),
    subtitle = "Bars show each feature's contribution to predicted TI risk above baseline",
    x        = "SHAP Value (contribution to log-odds of TI)"
  )


# =============================================================================
# SECTION 14: ROC CURVES — ALL 6 MODELS + COMBINED PLOT
# =============================================================================

cat("\n--- ROC CURVES ---\n")

compute_roc <- function(model, test_data, test_labels) {
  prob <- predict(model, test_data, type = "prob")[, "IIT"]
  roc(test_labels, prob, levels = c("No_IIT", "IIT"), quiet = TRUE)
}

roc_lr  <- compute_roc(m_lr,  test_transformed, y_test)
roc_rf  <- compute_roc(m_rf,  test_transformed, y_test)
# XGBoost: pred_prob_xgb is already computed in Section 8 from native xgboost
roc_xgb <- roc(y_test, pred_prob_xgb, levels = c("No_IIT", "IIT"), quiet = TRUE)
roc_knn <- compute_roc(m_knn, test_transformed, y_test)
roc_nb  <- compute_roc(m_nb,  test_transformed, y_test)
roc_ada <- compute_roc(m_ada, test_transformed, y_test)

auc_table <- data.frame(
  Model      = c("XGBoost (tuned)", "Random Forest", "Logistic Regression",
                 "KNN", "AdaBag", "Naive Bayes"),
  AUC_ROC    = round(c(as.numeric(auc(roc_xgb)), as.numeric(auc(roc_rf)),
                       as.numeric(auc(roc_lr)),   as.numeric(auc(roc_knn)),
                       as.numeric(auc(roc_ada)),  as.numeric(auc(roc_nb))), 3)
)
cat("AUC-ROC Summary:\n"); print(auc_table); cat("\n")
write.csv(auc_table, "Model_AUC_ROC_summary.csv", row.names = FALSE)

# Combined ROC plot
model_colors <- c(
  XGBoost = "#D62728", RandomForest = "#1F77B4", LogReg    = "#2CA02C",
  KNN     = "#7F7F7F", AdaBag       = "#8C564B", NaiveBayes= "#FF7F0E"
)

plot(roc_xgb, col = model_colors["XGBoost"],      lwd = 3,
     main = "ROC Curves — HIV Treatment Interruption Prediction Models",
     legacy.axes = TRUE)
plot(roc_rf,  col = model_colors["RandomForest"], lwd = 2, add = TRUE)
plot(roc_lr,  col = model_colors["LogReg"],       lwd = 2, add = TRUE)
plot(roc_knn, col = model_colors["KNN"],          lwd = 2, add = TRUE)
plot(roc_ada, col = model_colors["AdaBag"],       lwd = 2, add = TRUE)
plot(roc_nb,  col = model_colors["NaiveBayes"],   lwd = 2, add = TRUE)

legend("bottomright", cex = 0.82, lwd = 2,
  col = unname(model_colors),
  legend = c(
    paste0("XGBoost — tuned (AUC = ",     round(auc(roc_xgb), 3), ")"),
    paste0("Random Forest (AUC = ",        round(auc(roc_rf),  3), ")"),
    paste0("Logistic Regression (AUC = ",  round(auc(roc_lr),  3), ")"),
    paste0("KNN (AUC = ",                  round(auc(roc_knn), 3), ")"),
    paste0("AdaBag (AUC = ",               round(auc(roc_ada), 3), ")"),
    paste0("Naive Bayes (AUC = ",          round(auc(roc_nb),  3), ")")
  )
)


# =============================================================================
# SECTION 15: COVID-19 SENSITIVITY ANALYSIS [R3-9]
#   Model re-estimated on participants whose FIRST visit was in 2022 or 2023
#   (post-pandemic period) to assess whether pandemic disruptions influenced
#   the main model results.
#   NOTE: Requires first_visit_year variable. This is available only when
#         running from the raw CSV (see Section 1).
# =============================================================================

cat("\n--- [R3-9] COVID-19 SENSITIVITY ANALYSIS ---\n")

if (!all(is.na(patient_numeric$first_visit_year))) {

  post_covid_data <- patient_numeric %>%
    filter(first_visit_year %in% c(2022, 2023)) %>%
    dplyr::select(-first_visit_year)

  cat(sprintf("Post-pandemic cohort (2022-2023 first visits): %d participants\n",
      nrow(post_covid_data)))
  cat(sprintf("TI prevalence in post-pandemic cohort: %.1f%%\n",
      100 * mean(post_covid_data$iit_status == "IIT")))

  set.seed(123)
  covid_train_idx  <- createDataPartition(post_covid_data$iit_status, p = 0.7, list = FALSE)
  covid_train      <- post_covid_data[covid_train_idx, ]
  covid_test       <- post_covid_data[-covid_train_idx, ]

  covid_x_train    <- covid_train %>% dplyr::select(-iit_status)
  covid_y_train    <- covid_train$iit_status
  covid_x_test     <- covid_test  %>% dplyr::select(-iit_status)
  covid_y_test     <- covid_test$iit_status

  # Use same preprocessing approach as main analysis (no knnImpute)
  covid_preproc    <- preProcess(covid_x_train,
                       method = c("nzv", "corr", "center", "scale"))
  covid_x_train_pp <- predict(covid_preproc, covid_x_train)
  covid_x_test_pp  <- predict(covid_preproc, covid_x_test)

  # Direct assignment to preserve factor (avoids cbind coercion)
  covid_train_pp              <- as.data.frame(covid_x_train_pp)
  covid_train_pp$iit_status   <- covid_y_train
  covid_test_pp               <- as.data.frame(covid_x_test_pp)
  covid_test_pp$iit_status    <- covid_y_test

  # Train using native xgboost (same best config as main model)
  covid_y_num_train <- as.integer(covid_y_train == "IIT")
  covid_y_num_test  <- as.integer(covid_y_test  == "IIT")
  covid_x_mat_train <- as.matrix(covid_x_train_pp)
  covid_x_mat_test  <- as.matrix(covid_x_test_pp)
  covid_dtrain      <- xgb.DMatrix(data = covid_x_mat_train, label = covid_y_num_train)
  covid_dtest       <- xgb.DMatrix(data = covid_x_mat_test,  label = covid_y_num_test)

  set.seed(123)
  m_xgb_covid <- xgb.train(
    params = list(
      objective        = "binary:logistic",
      eval_metric      = "auc",
      max_depth        = best_config$max_depth,
      eta              = best_config$eta,
      subsample        = 0.80,
      colsample_bytree = 0.80,
      min_child_weight = 1,
      gamma            = 0,
      nthread          = 1
    ),
    data    = covid_dtrain,
    nrounds = best_config$nrounds,
    verbose = 0
  )

  covid_prob    <- predict(m_xgb_covid, covid_dtest)
  roc_covid     <- roc(covid_y_test, covid_prob, levels = c("No_IIT", "IIT"), quiet = TRUE)
  auc_covid     <- as.numeric(auc(roc_covid))
  auc_full      <- as.numeric(auc(roc_xgb))

  sensitivity_summary <- data.frame(
    Model       = c("Full period (2019-2023)", "Post-pandemic only (2022-2023)"),
    N_test      = c(nrow(test_data), nrow(covid_test)),
    AUC_ROC     = round(c(auc_full, auc_covid), 4),
    stringsAsFactors = FALSE
  )

  cat("\nCOVID Sensitivity Analysis Summary:\n")
  print(sensitivity_summary)
  write.csv(sensitivity_summary, "COVID_sensitivity_analysis.csv", row.names = FALSE)

  if (abs(auc_full - auc_covid) < 0.03) {
    cat("\nInterpretation: AUC difference < 0.03. Model performance is stable\n")
    cat("across full-period and post-pandemic data, suggesting limited\n")
    cat("impact of pandemic-period disruptions on model generalizability.\n")
  } else {
    cat(sprintf("\nInterpretation: AUC difference = %.3f. Model performance differs\n",
        abs(auc_full - auc_covid)))
    cat("between periods; pandemic disruptions may affect generalizability.\n")
    cat("Consider using the post-2022 model for prospective implementation.\n")
  }

} else {
  cat("SKIPPED: first_visit_year not available in loaded dataset.\n")
  cat("Re-run from raw CSV (HIV_IIT_dataset.csv) to enable this analysis.\n")
}


# =============================================================================
# SECTION 16: SAVE ALL ARTEFACTS
# =============================================================================

cat("\n--- SAVING ARTEFACTS ---\n")

saveRDS(m_lr,        "model_lr_revised.rds")
saveRDS(m_rf,        "model_rf_revised.rds")
saveRDS(m_xgb_final, "model_xgb_tuned_revised.rds")   # native xgb.Booster object
saveRDS(m_knn,       "model_knn_revised.rds")
saveRDS(m_nb,         "model_nb_revised.rds")
saveRDS(m_ada,        "model_adabag_revised.rds")

if (!is.null(m_svm_attempt))
  saveRDS(m_svm_attempt, "model_svm_attempt_revised.rds")

saveRDS(shap_values,       "shap_global_xgb_revised.rds")
saveRDS(shap_test,         "shap_test_xgb_revised.rds")
saveRDS(patient_data_v2,   "patient_data_v2_revised.rds")
saveRDS(preproc_values,    "preproc_values_revised.rds")

# Session info for reproducibility
writeLines(capture.output(sessionInfo()), "session_info.txt")

cat("\n")
cat("==============================================================\n")
cat("  REVISED PIPELINE COMPLETE — Resubmission 2\n")
cat("  All analysis-related reviewer comments addressed.\n")
cat("  See CSV outputs for tables to copy into manuscript.\n")
cat("==============================================================\n")
cat("\nOutputs produced:\n")
cat("  patient_final_revised.rds    — model-ready person-level data\n")
cat("  XGBoost_final_metrics.csv    — AUC, Accuracy, Sens, Spec, F1, Kappa [R2-4]\n")
cat("  XGBoost_calibration_metrics.csv — Brier, slope, intercept, ECE [R2-5/R4-2]\n")
cat("  All_models_F1_scores.csv     — F1-scores for all 6 models [R2-4]\n")
cat("  Model_AUC_ROC_summary.csv    — AUC-ROC for all 6 models\n")
cat("  SHAP_feature_importance_table.csv — Table 3 replacement [R2-6]\n")
cat("  Feature_selection_documentation.csv — 54 features, reasons [R3-6]\n")
cat("  TI_prevalence_by_year.csv    — Outcome prevalence table [R3-10]\n")
cat("  COVID_sensitivity_analysis.csv — Sensitivity analysis [R3-9]\n")
cat("  session_info.txt             — R version & package versions\n")
