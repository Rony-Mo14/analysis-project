# Bank Marketing - Probability & Hypothesis Testing

## Overview

This notebook performs **Conditional Probability Analysis** and **Hypothesis Testing** (`Chi-Square` & `Welch's t-test`) on the engineered Bank Marketing dataset and statistically validates the final features selected for PCA.

## Files

- **Notebook:** `Statistics/Bank_Marketing_Probability_Hypothesis_Testing.ipynb`
- **Inputs:**
  - `DATA/bank_marketing_features.csv`
  - `DATA/final_features.csv`

## What the Notebook Covers

1. **Baseline & Conditional Probabilities:** `P(response = 1 | job)` (with plot) plus `poutcome`, `euribor_group`, `contact`, `default`, `age_group`, and `campaign_group`.
2. **Chi-Square Tests + Cramér's V:** Tests independence between categorical features and `response`.
3. **Welch's t-tests:** Compares numerical feature means between subscribers (`response = 1`) and non-subscribers (`response = 0`), with boxplots for the 3 selected numerical features (`euribor3m`, `cons.price.idx`, `cons.conf.idx`).

## Key Findings

- **Baseline conversion rate:** `11.27%` (4,639 / 41,176).
- **Strongest categorical drivers (Chi-Square & Cramér's V):** `poutcome` ($V = 0.321$; `success` = `65.11%`), `euribor_group` ($V = 0.291$; `low` = `24.46%` vs `high` = `4.84%`), `previous_group` ($V = 0.234$), `age_group` ($V = 0.172$), `job` ($V = 0.153$; `student` = `31.43%`, `retired` = `25.26%`, `blue-collar` = `6.90%`), and `contact` ($V = 0.145$; `cellular` = `14.74%` vs `telephone` = `5.23%`).
- **Strongest numerical drivers (Welch's t-test):** `euribor3m` ($t = -62.56, p < 10^{-300}$), `cons.price.idx` ($t = -24.07, p < 10^{-121}$), `cons.conf.idx` ($t = +8.62, p < 10^{-17}$), and `campaign` ($t = -20.25$).

## Notes for the Next Stage (PCA & Visualization — Ganna)

- All 9 features in `DATA/final_features.csv` are statistically validated ($p < 10^{-17}$).
- Apply `StandardScaler` before PCA so `cons.price.idx` and `cons.conf.idx` do not dominate `euribor3m` and the 0/1 binary columns.
- Expect `euribor3m`, `cons.price.idx`, and `cons.conf.idx` to load together as an **Economic Regime** component, and `poutcome_success` / `poutcome_nonexistent` to capture **Prior Campaign Engagement**.
- Do not include `duration`, `y`, or `response` in the PCA input matrix `X` (use `response` only for coloring the scatter plots).

## Technologies Used

Python, Pandas, NumPy, SciPy, Matplotlib, Seaborn

## Author

Jowiria
