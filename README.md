# 🏦 Customer Credit Risk – Data Preprocessing & Feature Engineering

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![Pandas](https://img.shields.io/badge/Pandas-data%20cleaning-150458)
![scikit-learn](https://img.shields.io/badge/scikit--learn-preprocessing-orange)
![Status](https://img.shields.io/badge/Status-Completed-brightgreen)

An end-to-end data preprocessing and feature engineering project. Raw customer data from four different sources is cleaned, encoded, scaled and transformed into a dataset that is ready for a Machine Learning model that predicts **whether a customer will default on a loan**.

---

## 📑 Table of Contents
1. [Problem Statement](#-problem-statement)
2. [Dataset](#-dataset)
3. [Project Structure](#-project-structure)
4. [How to Run](#-how-to-run)
5. [Pipeline Overview](#-pipeline-overview)
6. [What Was Done in Each Part](#-what-was-done-in-each-part)
7. [Results](#-results)
8. [Charts](#-charts)
9. [Key Learnings](#-key-learnings)
10. [Limitations](#-limitations)
11. [Author](#-author)

---

## 🎯 Problem Statement

A fintech company has customer data in several formats (CSV, JSON, SQL and an external API). The goal is to **combine, clean and prepare** this data so that it is consistent and suitable for building a model that predicts loan default.

| Item | Description |
|---|---|
| **Target** | `default_flag` (0 = No default, 1 = Default) |
| **Problem type** | Binary classification |
| **Focus of this project** | Data preprocessing and feature engineering (not model building) |

---

## 📊 Dataset

> The dataset is **generated with Python** (NumPy + Pandas), not taken from a real bank. Missing values, outliers and duplicate rows were added **on purpose** so that there is something to clean.

2000 customers, spread over 4 sources (16 columns after joining):

| Source | File | Content |
|---|---|---|
| CSV | `customer_credit_risk_dataset.csv` | age, annual income, loan amount, loan purpose, credit score, transaction count, spending ratio, join date, target |
| JSON | `sample_customers.json` | gender, region, education level, employment type |
| SQL (SQLite) | `loan_repayment.db` | repayment history |
| API (dummy) | `economic_api_response.json` | regional unemployment rate |

### Column description

| Column | Type | Description |
|---|---|---|
| `customer_id` | text | unique customer id (e.g. `CUST00001`) |
| `age` | numeric | age in years (has missing values) |
| `gender` | categorical | Male / Female / Other (has missing values) |
| `region` | categorical | North / South / East / West |
| `education_level` | ordinal | Primary < Secondary < Graduate < Post-Graduate |
| `employment_type` | categorical | Salaried / Self-Employed / Unemployed (has missing values) |
| `annual_income` | numeric (₹) | has missing values and outliers |
| `loan_amount` | numeric (₹) | has outliers, skewed |
| `loan_purpose` | categorical | Home / Car / Business / Other |
| `credit_score` | numeric | 300–850 (has missing values and invalid values) |
| `repayment_history` | numeric | payments made in the last 12 months (has outliers) |
| `transaction_count` | numeric | transactions in the last 6 months (has outliers) |
| `spending_ratio` | numeric (%) | spending to income ratio, right-skewed |
| `join_date` | date | date the customer joined the bank |
| `regional_unemployment_rate` | numeric | from the economic API |
| `default_flag` | binary | **target** |

**Problems added on purpose:** missing values (age, gender, employment type, income, credit score), outliers in 6 columns, and 20 duplicate rows.

---

## 📁 Project Structure

```
credit-risk-project/
├── README.md
├── requirements.txt
├── .gitignore
│
├── notebooks/
│   ├── 00_generate_dataset.ipynb                    create the raw data files
│   ├── 01_part_a_concepts.ipynb                     Part A  – concepts + NumPy tensors
│   ├── 02_part_b_data_acquisition.ipynb             Part B  – CSV, JSON, SQL, API
│   ├── 03_part_c_understanding_cleaning.ipynb       Part C  – exploration, quality report, missing values
│   ├── 04_part_d_outliers.ipynb                     Part D  – outlier detection and treatment
│   ├── 05_part_e_feature_engineering.ipynb          Part E  – dates, encoding, binning
│   ├── 06_part_f_scaling.ipynb                      Part F  – feature scaling
│   ├── 07_part_g_construction_transformation.ipynb  Part G  – new features, transformations
│   └── 08_part_h_final_dataset.ipynb                Part H  – final dataset + readiness check
│
├── data/
│   ├── raw/                  the 4 source files
│   └── processed/            output of every step (final_dataset.csv is the final result)
│
├── docs/
│   ├── theory_concepts.pdf   theory concepts with definitions
│   └── theory_concepts.md
│
├── reports/
│   ├── final_report.pdf      summary report (Part H)
│   ├── final_report.md
│   └── figures/              all charts (PNG)
│
└── screenshots/              screenshots of the notebook outputs
```

---

## ▶️ How to Run

**1. Clone the repository**
```bash
git clone <https://github.com/ashutosrami1317/Final-Project-DEPF.git>
cd credit-risk-project
```

**2. Install the packages** (Python 3.10 or newer)
```bash
pip install -r requirements.txt
```

**3. Start Jupyter from the project folder**
```bash
jupyter notebook
```

**4. Open the `notebooks` folder and run the notebooks in this order:**
`00` (optional) → `02` → `03` → `04` → `05` → `06` → `07` → `08`

Notebook `01` (concepts) can be run at any time.

> ℹ️ The raw data is already included in `data/raw/`, so notebook `00` is only needed if you want to generate the data again. Every notebook reads the file saved by the previous notebook in `data/processed/`, so keep the order.

---

## 🔄 Pipeline Overview

```
 CSV ─┐
 JSON ┼─► merge ─► clean & impute ─► treat outliers ─► encode & bin ─┐
 SQL ─┤    (B)          (C)               (D)               (E)      │
 API ─┘                                                              ▼
                      final dataset ◄─ scale ◄─ transform & new features
                          (H)           (H)              (G)
```

| Step | Notebook | Reads | Saves |
|---|---|---|---|
| Load and join 4 sources | 02 | `data/raw/*` | `merged_raw.csv` |
| Clean, impute missing values | 03 | `merged_raw.csv` | `cleaned.csv` |
| Treat outliers | 04 | `cleaned.csv` | `outliers_treated.csv` |
| Encode and bin | 05 | `outliers_treated.csv` | `encoded.csv` |
| Compare scalers | 06 | `encoded.csv` | – |
| New features and transformations | 07 | `encoded.csv` | `features.csv` |
| Remove repeated columns, scale, check | 08 | `features.csv` | `final_dataset.csv` |

Scaling is **compared** in Part F and **applied** in Part H, after the new features are created in Part G, so the new columns are scaled as well.

---

## 🛠️ What Was Done in Each Part

### Part A – Conceptual Foundation
Short notes on data analysis, planning a data science project and framing an ML problem. NumPy tensors explained with examples (scalar, vector, matrix, 3-D, 4-D, indexing, reshaping, broadcasting).

### Part B – Data Acquisition
CSV loaded with Pandas, JSON parsed with the `json` module, SQL records fetched from SQLite, and a dummy API response. All four are joined on `customer_id` / `region`.

### Part C – Understanding & Cleaning
`info()`, `describe()`, a data quality report (Pandas Profiling if installed), duplicate removal, and **all** missing value methods:

| Method | Used on |
|---|---|
| Mean / Median (Simple Imputer) | age, income, credit score |
| Most frequent | gender, employment type |
| Missing indicator + random sample | annual income |
| KNN Imputer | numeric columns |
| MICE (Iterative Imputer) | numeric columns |
| Complete case analysis | compared only (loses 25% of the rows) |

The methods were **compared by hiding known income values** and measuring the error. KNN was the best for `annual_income`, so it is used for income and credit score; age uses the median and the categorical columns use the most frequent value.

### Part D – Outlier Handling
Z-score, IQR, percentile and winsorization were compared. Invalid values were capped with domain rules (credit score 300–850, repayment history 0–12) and extreme values were winsorized at the 1st and 99th percentile. No rows were deleted.

### Part E – Feature Engineering
Mixed variable handling, date features (year, month, day, weekday, tenure), ordinal / label / one-hot encoding, binning, binarization (`credit_score > 700`), quantile binning and K-Means binning.

### Part F – Feature Scaling
Standardization, Min-Max, MaxAbs and Robust scaling were compared on all numeric columns. Standardization is used for the final dataset.

### Part G – Construction & Transformation
New features: `debt_to_income_ratio`, `avg_monthly_transactions`, `spending_to_income_ratio`. Transformations: log, reciprocal, square root (`FunctionTransformer`), Box-Cox and Yeo-Johnson (`PowerTransformer`), and a `ColumnTransformer` pipeline.

### Part H – Final Deliverable
Repeated columns removed using correlation, continuous columns standardized, final checks done, and a simple Logistic Regression used only to check that the data is ready for ML.

---

## ✅ Results

| Check | Result |
|---|---|
| Final shape | **2000 rows × 30 columns** (29 features + target) |
| Missing values | 0 |
| Duplicate rows | 0 |
| Column types | all numeric |
| Target distribution | 1571 no default (78.5%), 429 default (21.5%) |
| Baseline Logistic Regression | ROC-AUC **0.767**, accuracy 0.792 |

**Highlights**

* Missing values: KNN gave the lowest error for `annual_income` (about ₹2.7 lakh average error, against about ₹4.5 lakh for random sampling).
* Outliers: skewness of `annual_income` went from 9.75 to 1.67 and of `transaction_count` from 10.76 to 0.28.
* Transformations: log transform brought the skewness of `spending_ratio` from 0.92 to about 0; Box-Cox and Yeo-Johnson brought income and loan amount to about 0.
* Features: the constructed `debt_to_income_ratio` is the strongest positive feature (+0.135 correlation with default). `credit_score` (−0.28) and `repayment_history` (−0.275) are the strongest negative ones.
* The accuracy is only slightly above "always predict no default" (0.785) because the classes are imbalanced, so ROC-AUC is the better measure.

Full summary: [`reports/final_report.pdf`](reports/final_report.pdf)  
Theory with definitions: [`docs/theory_concepts.pdf`](docs/theory_concepts.pdf)

---

## 🖼️ Charts

| Missing values | Imputation comparison |
|---|---|
| ![missing](reports/figures/c_missing_values.png) | ![imputation](reports/figures/c_imputation_comparison.png) |

| Outliers (before) | Outliers (after) |
|---|---|
| ![before](reports/figures/d_boxplots_before.png) | ![after](reports/figures/d_boxplots_after.png) |

| Scaling comparison | Power transformations |
|---|---|
| ![scaling](reports/figures/f_scaling_comparison.png) | ![power](reports/figures/g_power_transformations.png) |

| Correlation heatmap | Feature usefulness |
|---|---|
| ![corr](reports/figures/h_correlation_heatmap.png) | ![usefulness](reports/figures/h_feature_target_correlation.png) |

---

## 💡 Key Learnings

* Clean data matters more than a complex model: most of the work is preparation.
* Simple imputation (mean / median) shrinks the spread of the data; KNN uses other columns and did better in our test.
* Different outlier methods flag different rows; domain rules (like credit score 300–850) are the safest for clearly wrong values.
* Scaling changes the range but not the shape of a distribution; transformations are needed to fix skewness.
* Combining columns (loan ÷ income) can create a stronger feature than the original columns.
* Always check for repeated information before modelling.

---

## ⚠️ Limitations

* The data is generated, so the relations in the data come from how it was created.
* The "API" in Part B is a saved JSON response, so the project also works offline. A real API would be called with `requests.get(url).json()`.
* In a real model, imputers, scalers and transformers must be fitted **only on the training data**. Here they are fitted on the full data to keep the learning steps simple.
* Label encoding of `gender` (3 values) suggests an order that does not exist; one-hot encoding is safer for linear models.
* `ydata-profiling` is used in notebook 03 only if it is installed; otherwise a basic Pandas quality report is shown.

---

## 👤 Author

**Rami Ashutosh**
