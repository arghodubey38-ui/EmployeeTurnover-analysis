# Employee Turnover Prediction

A binary classification project that predicts whether an employee is likely to leave a company, using Logistic Regression with and without explicit regularization settings.

## Table of Contents

- [Problem Statement](#problem-statement)
- [Dataset](#dataset)
- [Approach](#approach)
- [Results](#results)
- [Key Observations](#key-observations)
- [Getting Started](#getting-started)
- [Project Structure](#project-structure)
- [Future Improvements](#future-improvements)

## Problem Statement

Rising employee resignations increase recruitment costs, delay projects and lead to a loss of skilled talent. The goal is to help an HR team identify employees who are likely to leave, based on factors such as job satisfaction, income, age, work-life balance, training hours and bonuses.

The objectives are to:

1. Build a baseline Logistic Regression model.
2. Apply L1 (Lasso) and L2 (Ridge) regularization.
3. Compare the models and recommend the best one.

## Dataset

File: `employee_turnover.csv`

| Property | Value |
|---|---|
| Rows | 1,350 |
| Columns | 16 (15 features and 1 target) |
| Missing values | None |
| Duplicate rows | None |
| Class balance | 678 stayed, 672 left |
| Feature range | All features lie between 0 and 1 |

### Features

| Feature | Description |
|---|---|
| `Job_Satisfaction` | Level of satisfaction with the job |
| `Performance_Rating` | Employee performance score |
| `Years_At_Company` | Number of years worked in the company |
| `Work_Life_Balance` | Balance between work and personal life |
| `Distance_From_Home` | Distance from home to the workplace |
| `Monthly_Income` | Monthly salary |
| `Education_Level` | Education qualification level |
| `Age` | Age of the employee |
| `Num_Companies_Worked` | Number of companies worked at previously |
| `Employee_Role` | Encoded job role |
| `Annual_Bonus` | Bonus received annually |
| `Training_Hours` | Training hours attended |
| `Department` | Encoded department |
| `Annual_Bonus_Squared` | Engineered feature: square of the annual bonus |
| `Annual_Bonus_Training_Hours_Interaction` | Engineered feature: annual bonus multiplied by training hours |

**Target:** `Employee_Turnover` (1 = employee left, 0 = employee stayed)

## Approach

1. **Load and inspect** the data using pandas.
2. **Split** it into 80% training (1,080 rows) and 20% test (270 rows) sets, with `random_state=42`.
3. **Train** three models:

| Model | Configuration |
|---|---|
| Baseline | `LogisticRegression(max_iter=200)` |
| Lasso (L1) | `LogisticRegression(penalty="l1", solver="liblinear", C=0.5)` |
| Ridge (L2) | `LogisticRegression(penalty="l2", C=1, max_iter=200)` |

4. **Evaluate** each model on the test set using accuracy, precision, recall and F1-score.

## Results

Precision, recall and F1-score are for the positive class (employees who left).

| Model | Accuracy | Precision | Recall | F1-score |
|---|---|---|---|---|
| Baseline | 85.93% | 0.87 | 0.82 | 0.84 |
| **Lasso (L1)** | **87.04%** | **0.88** | **0.83** | **0.86** |
| Ridge (L2) | 85.93% | 0.87 | 0.82 | 0.84 |

### Recommended Model

**Lasso (L1) Logistic Regression** is recommended. It scores highest on the test set and uses fewer features, which makes it simpler to interpret.

## Key Observations

- **Baseline and Ridge are identical.** scikit-learn applies L2 regularization with `C=1` by default, so both configurations describe the same model.
- **The improvement from Lasso is small.** It classifies 235 of 270 test rows correctly, against 232 for the other two. In 5-fold stratified cross-validation on the full dataset, mean accuracy was 86.5% for Lasso and 85.6% for the others.
- **Lasso removed six features** by setting their coefficients to zero: `Age`, `Employee_Role`, `Annual_Bonus`, `Training_Hours`, `Annual_Bonus_Squared` and `Annual_Bonus_Training_Hours_Interaction`.
- **Five features have the largest influence:** `Distance_From_Home`, `Job_Satisfaction`, `Performance_Rating`, `Work_Life_Balance` and `Years_At_Company`. All have positive coefficients, meaning higher values are associated with a higher predicted chance of leaving.
- **Some directions are counterintuitive.** Higher job satisfaction and better work-life balance would usually be expected to reduce turnover. The encoding and source of the data should be checked before drawing business conclusions.

## Getting Started

### Prerequisites

- Python 3
- Jupyter Notebook

### Installation

```bash
pip install numpy pandas scikit-learn notebook
```

### Run

Keep the notebook and the CSV file in the same folder, then run:

```bash
jupyter notebook Employee_turnover.ipynb
```

Recent versions of scikit-learn may show a deprecation warning for the `penalty` parameter.

## Project Structure

```
.
├── Employee_turnover.ipynb   # Data loading, model training and evaluation
├── employee_turnover.csv     # Dataset
└── README.md                 # Project documentation
```

## Future Improvements

- Tune `C` for both L1 and L2 using cross-validation, so the two are compared fairly.
- Add ROC-AUC and a confusion matrix to the evaluation.
- Try tree-based models such as Random Forest or Gradient Boosting.
- Adjust the decision threshold to catch more of the employees who are likely to leave.

---

This is a minor project done in the learning process.
