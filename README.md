Predict_IIT — Predicting HIV Treatment Interruption in Ghana

[![License: CC BY 4.0](https://img.shields.io/badge/License-CC%20BY%204.0-lightgrey.svg)](https://creativecommons.org/licenses/by/4.0/)
[![R version](https://img.shields.io/badge/R-%3E%3D4.3-blue)](https://cran.r-project.org/)

This repository contains all analysis code for the study:

> Kwarah W, da-Costa Vroom FB, Dwomoh D, Bosomprah S.** *Predicting HIV treatment interruption in Ghana: development and evaluation of an individual-level Machine Learning risk model.* BMC Global and Public Health (under review, 2026).

---

## Overview

This project develops and validates a machine learning model to predict Treatment Interruption (TI) — defined as a visit gap of ≥28 days beyond the expected return date (PEPFAR COP 2021) — among people living with HIV (PLHIV) in Ghana. Using routine visit-level data from 33,613 PLHIV across 245 health facilities (2019–2023), an XGBoost model achieved an AUC-ROC of 0.978 on the hold-out test set.

The best model is deployed as an interactive Shiny risk calculator: Predict_TI.

---

Repository Structure

```
HIV_Preatment_Prediction_Ghana/
├──
   └── Analysis/
       ├── TI_Prediction_Analysis_Code.R   ← PRIMARY analysis script
       
```

---

Analysis Script

The script runs end-to-end from raw data to final outputs in 16 sequential sections:

| Section | Description |
|---|---|
| 0 | Libraries and reproducibility seed |
| 1 | Data loading and outcome (TI) derivation from visit-level records |
| 2 | TI prevalence descriptives by calendar year |
| 3 | Feature selection documentation (54 candidates → 33 retained) |
| 4 | Imputation and encoding (KNN imputation, dummy variables, scaling) |
| 5 | Stratified 70/30 train/test split |
| 6 | Model training — 6 algorithms (XGBoost, Random Forest, Logistic Regression, KNN, Naive Bayes, AdaBag) |
| 7 | Cross-validation model comparison |
| 8 | XGBoost hyperparameter tuning via `xgb.cv` |
| 9 | Final model evaluation on hold-out test set (AUC, Sensitivity, Specificity, F1, Kappa with 95% CIs) |
| 10 | Calibration metrics (Brier score, calibration slope/intercept, ECE) |
| 11 | Calibration plot |
| 12 | SHAP global feature importance |
| 13 | Individual-level SHAP waterfall plots (high-risk and low-risk examples) |
| 14 | ROC curves — all 6 models |
| 15 | COVID-19 sensitivity analysis |
| 16 | Save all model artefacts and results CSVs |

### Running the script

```r
# 1. Install required packages (first time only)
pkgs <- c("tidyverse", "lubridate", "caret", "xgboost", "ranger",
          "kernlab", "klaR", "adabag", "pROC", "shapviz")
install.packages(pkgs[!pkgs %in% installed.packages()[,"Package"]])

# 2. Set working directory to the Dataset and analysis/ folder
setwd("Manuscript/Resubmission2/Dataset and analysis/")

# 3. Place the raw data file in the same folder
#    HIV_IIT_dataset.csv  (not tracked — see Data Availability)

# 4. Source the script
source("Analysis_Revised_Resubmission2.R")
```

> **Note:** The full script takes approximately 60–90 minutes to run on a standard laptop due to 10-fold cross-validation and XGBoost hyperparameter tuning. Individual sections can be run independently after loading the saved `.rds` artefacts.

---

## Key Results

| Metric | Value | 95% CI |
|---|---|---|
| AUC-ROC | 0.978 | 0.975 – 0.981 |
| Accuracy | 91.5% | 90.9% – 92.0% |
| Sensitivity | 94.2% | 93.5% – 94.7% |
| Specificity | 88.0% | 87.0% – 89.0% |
| F1-Score | 92.6% | 92.1% – 93.1% |
| Kappa | 0.826 | 0.815 – 0.837 |

*Test set: n = 10,083 (30% stratified hold-out). CIs: Wilson score for Accuracy/Sensitivity/Specificity/F1; DeLong method for AUC-ROC; Fleiss analytic for Kappa.*

**Top 3 predictors (mean |SHAP|):**

1. Proportion of visits that were late — 2.513
2. Maximum days between visits — 2.141
3. Number of late visits — 0.697

---

## Outputs (CSVs)

All results tables are saved to the `Dataset and analysis/` folder:

| File | Contents |
|---|---|
| `XGBoost_final_metrics.csv` | Point estimates for all XGBoost test-set metrics |
| `XGBoost_metrics_with_CI.csv` | Metrics with 95% CIs (generated on re-run) |
| `All_models_F1_scores.csv` | F1-scores for all 6 candidate models |
| `All_models_comprehensive_metrics.csv` | AUC, Sensitivity, Specificity, F1, Kappa — all 6 models |
| `Model_AUC_ROC_summary.csv` | AUC-ROC for all 6 models |
| `SHAP_feature_importance_table.csv` | Global SHAP values for all 33 features |
| `Feature_selection_documentation.csv` | All 54 candidate features with inclusion/exclusion reasons |
| `XGBoost_calibration_metrics.csv` | Brier score, calibration slope, intercept, ECE |
| `XGBoost_tuning_log.csv` | Hyperparameter tuning grid results |
| `TI_prevalence_by_year.csv` | Annual TI prevalence 2019–2023 |
| `COVID_sensitivity_analysis.csv` | COVID-19 sensitivity analysis results |

---


Important Coding Notes

- **XGBoost must use the native `xgboost` package** (`xgb.DMatrix` + `xgb.cv` + `xgb.train`). Do **not** use caret's `xgbTree` wrapper — it is incompatible with xgboost ≥ 2.0.
- **SHAP values** are computed via `predict(model, dmat, predcontrib = TRUE)` — no background dataset is required.
- **Preprocessing pipeline:** mode/median imputation → `dummyVars(fullRank = TRUE)` → `make.names()` → `preProcess(method = c("nzv", "corr", "center", "scale"))`. The fitted `preproc_values_revised.rds` object must be applied to any new data before prediction.
- The `preproc_values_revised.rds` object handles near-zero variance removal internally; all 44 encoded columns can be passed safely.

---

Data Availability

The raw dataset is not tracked in this repository. It contains confidential patient data extracted from Ghana's national HIV eTracker database under ethics approval and subject to a data sharing agreement with the National AIDS Control Programme (NACP), Ghana Health Service.

Researchers wishing to access the data should contact the NACP directly. Requests are subject to ethics approval and a formal data sharing agreement.

---

Ethics

This study was approved by the **Ghana Health Service Ethics Review Committee (GHS-ERC:003/08/24)**. All data were collected as part of routine HIV programme monitoring and are subject to the NACP data sharing agreement. Individual patient consent was waived given the retrospective, anonymised nature of the data.

---

Citation

If you use this code or the Predict_TI tool, please cite:

```
Kwarah W, da-Costa Vroom FB, Dwomoh D, Bosomprah S. Predicting HIV treatment 
interruption in Ghana: development and evaluation of an individual-level Machine 
Learning risk model. BMC Global and Public Health (2026). [DOI pending]
```

---

## Contact

Williams Kwarah  
Department of Biostatistics, School of Public Health, University of Ghana  
Email: kwarah@gmail.com
