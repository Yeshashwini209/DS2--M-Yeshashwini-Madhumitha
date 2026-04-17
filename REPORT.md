## Microcredit Repayment Prediction (Telecom + MFI)

### 1) Business understanding
- **Goal**: Predict, for each microcredit transaction, the **probability of repayment within 5 days**.
- **Label**: `label = 1` means repaid within 5 days (non-defaulter), `label = 0` means default.
- **Why probability**: The client can rank customers/transactions and pick cutoffs by risk appetite.
- **Key cost trade-off**:
  - False positive (predict repay but defaults) → direct credit loss + churn risk.
  - False negative (predict default but would repay) → missed revenue + customer dissatisfaction.

### 2) Data understanding
Files:
- `Micro-credit-Data-file (1).csv`: modeling dataset
- `Micro-credit-card-Data-Description (1).xlsx`: variable dictionary

From the dictionary, core variable groups are:
- **Customer tenure**: `aon` (age on network, days)
- **Spend / balance**: `daily_decr30`, `daily_decr90`, `rental30`, `rental90`
- **Recharge behavior** (main/data accounts): `cnt_*`, `sumamnt_*`, `median*`
- **Loan behavior**: `cnt_loans*`, `amnt_loans*`, `maxamnt_loans*`, `medianamnt_loans*`
- **Repayment history**: `payback30`, `payback90`
- **Geography/circle**: `pcircle`
- **Date**: `pdate`

### 3) Data cleaning
Implemented in `microcredit_project/run_experiment.py`:
- Dropped index-like column (often `Unnamed: 0`).
- Dropped `msisdn` (phone number) to avoid leakage/high-cardinality ID effects.
- Parsed `pdate` into calendar features (year/month/day/dayofweek and month start/end flags).
- Treated extreme invalid values in `last_rech_date_ma` and `last_rech_date_da` as missing if:
  - `< 0` or `> 3650` days.
- Missing values:
  - Numeric: median imputation
  - Categorical: most-frequent imputation

### 4) Exploratory analysis (recommended)
Run EDA in a notebook or script to include plots in your submission:
- **Target imbalance**: check `label` distribution.
- **Univariate**: histograms/boxplots for `daily_decr*`, `rental*`, `cnt_loans*`, `payback*`.
- **Bivariate**: relationship of `payback90 / amnt_loans90` to `label`.
- **Correlation**: heatmap for numeric features (after imputation).

### 5) Feature engineering
Added derived features (examples):
- **Recency/acceleration**: (30-day − 90-day) and (30-day ÷ 90-day) versions for:
  - `daily_decr`, `rental`, recharges, loan counts/amounts, and payback.
- **Repayment rates**:
  - `repay_rate30 = payback30 / amnt_loans30`
  - `repay_rate90 = payback90 / amnt_loans90`
- **Calendar features** from `pdate`
- **Loan size flags** using `maxamnt_loans30/90` values (observed as `6`/`12` in aggregates).

### 6) Modeling approach
We trained many candidate classifiers and selected the best by:
- **Primary metric**: **Log Loss** (proper for probability quality)
- **Secondary metrics**: **Precision**, **Recall**, **F1**, plus **ROC-AUC / PR-AUC**

Split strategy (stratified):
- Train: 60%
- Validation: 20% (model selection)
- Test: 20% (final unbiased evaluation)

Preprocessing:
- Robust scaling for numeric features
- One-hot encoding for categorical (`pcircle`, plus any other object columns)

### 7) “45 models” training + hyperparameter tuning
The experiment script intentionally generates **45 tuned candidate models** as follows:
- 9 model families, each with **5 hyperparameter samples** (random search) → \(9 \times 5 = 45\)
- Additional baselines are also logged (not counted in the 45 tuned set).

Model families tuned:
- Logistic Regression
- SGD (log loss)
- Random Forest
- Extra Trees
- HistGradientBoosting
- GradientBoosting
- AdaBoost
- RBF SVM (`SVC(probability=True)`)
- MLP (neural net)

After validation selection:
- Top 5 by validation log loss are **re-evaluated with 3-fold CV**
- Best by CV log loss is refit on Train+Validation and evaluated once on Test

### 8) How to run
From the workspace root:

```bash
python -m pip install -r requirements.txt
python microcredit_project/run_experiment.py
```

Outputs (saved to `microcredit_project/artifacts/`):
- `leaderboard_valid.csv`: all candidates scored on validation
- `cv_top5.csv`: CV log loss for the top 5 candidates
- `best_model.joblib`: final trained pipeline
- `run_metadata.json`: test metrics + run info

### 9) Evaluation metrics (what to report)
From `run_metadata.json` / console:
- **Log loss**: probability calibration/quality
- **Precision**: how many predicted “repay” actually repay
- **Recall**: how many actual repayers we capture (or flip threshold if focusing on defaults)
- **F1**: balance of precision/recall
- Optional: ROC-AUC, PR-AUC, Brier score

Thresholding note:
- Default threshold is 0.5 in the script for Precision/Recall/F1.
- For deployment, pick threshold based on:
  - expected default cost
  - desired approval rate
  - minimum acceptable precision (loss control) or minimum recall (growth)

### 10) Key next improvements (optional but strong)
- Add **time-aware validation** (if `pdate` indicates chronological drift).
- Calibrate probabilities with isotonic regression for best model (if needed).
- Add cost-sensitive optimization: pick threshold maximizing expected profit.
- Monitor for data quality issues (e.g., extreme `last_rech_date_*`).

