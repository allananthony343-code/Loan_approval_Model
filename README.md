# FinTech Innovations — Loan Approval Model

> A machine learning pipeline for automating loan application decisions using historical data, interpretable feature analysis, and asymmetric cost-aware evaluation.

---

## Overview

FinTech Innovations currently processes loan applications manually — a slow, inconsistent, and unscalable process. This notebook builds an end-to-end ML classification pipeline trained on **20,000 historical loan applications** to predict whether an applicant should be approved or denied.

The final optimised **Random Forest** model achieves:

| Metric | Result |
|---|---|
| ROC-AUC (Test) | ~0.90 |
| Precision (Approved class) | ~0.77 |
| Recall (Approved class) | ~0.81 |
| F1 (Approved class) | ~0.79 |

The model significantly outperforms the deny-all baseline in net profit, correctly capturing creditworthy applicants while minimising costly defaults.

---

## Business Context

### Problem

Manual loan reviews suffer from:

- **Slow turnaround** — limiting application throughput and frustrating modern borrowers
- **Inconsistency** — different officers make different decisions on identical risk profiles
- **Missed opportunities** — unconventional but creditworthy applicants (e.g. thin credit files, strong cash flows) are frequently overlooked

### Stakeholders

| Stakeholder | Need |
|---|---|
| Risk Analytics Team | Robust, interpretable model that reduces manual workload |
| Loan Officers | A trustworthy decision-support tool, not a black box |
| Applicants | Fast, fair, and consistent decisions |
| Executive / Compliance | Regulatory alignment and protected profit margins |

### Error Asymmetry

The business problem is not symmetric. Getting it wrong in either direction carries a different cost:

| Error Type | Description | Cost |
|---|---|---|
| **False Negative** | Deny a creditworthy applicant | $8,000 lost profit |
| **False Positive** | Approve an applicant who defaults | $50,000 loss |

False positives are **~6.25× more costly** than false negatives. This shapes the model's objective: optimise for **high precision on approvals**, while monitoring recall to avoid leaving too much revenue on the table.

**Primary tuning objective:** ROC-AUC (threshold-agnostic, robust to class imbalance)  
**Baseline target:** ROC-AUC ≥ 0.85, Precision ≥ 0.70 on the positive class

---

## Dataset

- **Source file:** `financial_loan_data.csv`
- **Original size:** 20,000 rows
- **After cleaning:** 17,326 rows (2,674 rows dropped due to null values)
- **Target variable:** `LoanApproved` (0 = Denied, 1 = Approved)
- **Class distribution:** Denials outnumber approvals in the dataset

### Features

The dataset includes a mix of numerical and categorical applicant attributes:

**Numerical:** `Age`, `AnnualIncome`, `CreditScore`, `LoanAmount`, `DebtToIncomeRatio`, `CreditCardUtilizationRate`, `PaymentHistory`, `NetWorth`, `SavingsAccountBalance`, `TotalDebtToIncomeRatio`

**Categorical (Ordinal):** `EducationLevel` *(High School → Associate → Bachelor → Master → Doctorate)*

**Categorical (Nominal):** `EmploymentStatus`, `MaritalStatus`, `HomeOwnershipStatus`, `BankruptcyHistory`, `LoanPurpose`

> **Note:** `RiskScore`, `InterestRate`, `BaseInterestRate`, and `MonthlyLoanPayment` were **dropped as leakage columns** — they are outputs of the loan decision process and would artificially inflate model performance.

---

## Notebook Structure

```
1. Business Context & Strategic Analysis
2. Library Imports
3. Data Loading
4. Data Cleaning
   ├── Null value handling (drop rows)
   ├── Duplicate check
   ├── Data type correction
   └── Column-level fixes (AnnualIncome string parsing, RiskScore rounding)
5. Exploratory Data Analysis (EDA)
   ├── Loan approval distribution
   ├── Risk score KDE by approval status
   ├── Numerical feature distributions (KDE, denied vs. approved)
   └── Categorical feature approval rates (bar charts)
   └── Correlation heatmap
6. Data Preparation
   ├── Leakage column removal
   ├── Train/test split (80/20, stratified)
   └── Feature categorisation (numeric / ordinal / nominal)
7. Preprocessing Pipelines
   ├── Numeric: median imputation + StandardScaler
   ├── Ordinal: constant imputation + OrdinalEncoder
   └── Nominal: mode imputation + OneHotEncoder
8. Modeling
   ├── Custom business scorer (net profit function)
   ├── 5-fold stratified cross-validation
   ├── Baseline comparison: Logistic Regression, Decision Tree, Random Forest
   └── Hyperparameter tuning: RandomizedSearchCV on Random Forest
9. Evaluation & Conclusions
   ├── Test set predictions and classification report
   ├── Confusion matrix + ROC curve
   ├── Precision-Recall curve
   ├── Business cost analysis (TP/FP/FN financial impact)
   ├── Feature importance (top 20)
   └── Segment performance by Employment Status
10. Conclusions & Recommendations
```

---

## Methodology

### Model Selection

Three candidate models were evaluated in a 5-fold cross-validation baseline comparison:

| Model | Pros | Cons |
|---|---|---|
| Logistic Regression | Interpretable, fast | Assumes linearity, needs scaling |
| Decision Tree | Highly interpretable, no scaling needed | Prone to overfitting |
| **Random Forest** ✅ | High accuracy, robust, provides feature importance | Less interpretable than a single tree |

Random Forest was selected as the primary model based on its superior ROC-AUC, F1, and net profit scores across all folds.

### Hyperparameter Tuning

`RandomizedSearchCV` (20 iterations, 5-fold CV, scoring = `roc_auc`) was used to efficiently explore the Random Forest hyperparameter space, covering:

- `n_estimators`: 100–400
- `max_depth`: None, 10, 15, 20, 25
- `min_samples_split` / `min_samples_leaf`: wide integer ranges
- `max_features`: `sqrt`, `log2`, `0.5`
- `class_weight`: `balanced`, `balanced_subsample`

---

## Key Findings

### Top Predictive Features

1. **CreditScore** — Strongest single predictor; applicants above ~620 are substantially more likely to be approved
2. **DebtToIncomeRatio / TotalDebtToIncomeRatio** — High debt burden reliably signals default risk
3. **PaymentHistory** — Behavioural signals outweigh static financial snapshots
4. **NetWorth / SavingsAccountBalance** — Asset buffers reduce default probability
5. **BankruptcyHistory (Yes)** — Strong negative signal even after controlling for current income

### Business Impact

The model generates a measurable net profit versus the deny-all baseline by correctly identifying creditworthy applicants (`TP × $8,000`) while limiting approved defaults (`FP × $50,000`).

---

## Recommendations

**Deployment**
- Phase 1: Deploy as a **decision-support tool** (not full automation), allowing officers to override with documented rationale — satisfying regulatory requirements
- Consider raising the approval probability threshold from `0.50` to `~0.55–0.60` to further reduce costly false positives

**Monitoring**
- Run quarterly **drift checks** — applicant populations and economic conditions change over time
- Conduct a **fairness audit** across demographic subgroups (age, marital status) to ensure the model does not proxy for protected characteristics

**Future Improvements**
- Incorporate richer features: employment sector, geographic risk, open banking transaction data
- Benchmark **XGBoost / LightGBM** for marginal AUC gains
- Add **SHAP values** for per-applicant explainability (regulatory compliance)
- Build an **automated retraining pipeline** triggered by performance degradation signals

---

## Requirements

```
pandas
numpy
matplotlib
seaborn
scipy
scikit-learn
```

Install with:

```bash
pip install pandas numpy matplotlib seaborn scipy scikit-learn
```

---

## Usage

1. Place `financial_loan_data.csv` in the same directory as the notebook
2. Run all cells in order from top to bottom
3. The tuned Random Forest pipeline (`best_rf`) will be available as a fitted sklearn `Pipeline` object for inference or further analysis

---

## Project Structure

```
├── financial_loan_app_model.ipynb   # Main notebook
├── financial_loan_data.csv          # Source dataset (required)
└── README.md                        # This file
```

---

*Built as part of a data science practicum. Model is intended for decision-support use within a regulated lending environment and should be subject to fairness review and compliance sign-off before production deployment.*
