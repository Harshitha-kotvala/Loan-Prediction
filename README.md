# Loan Default Prediction

A binary classification project to predict whether a borrower will default on a loan, built using a complete ML pipeline  from raw data exploration to model evaluation.

## Problem Statement

Credit default is a major risk in lending. This project uses historical borrower data to predict the likelihood of default (`Credit Default` = 1), helping identify high-risk applicants before loan approval.

## Dataset

- **Target:** `Credit Default` (binary: 0 = No Default, 1 = Default)
- **Features:** 15 borrower attributes including Annual Income, Credit Score, Monthly Debt, Number of Credit Problems, Bankruptcies, Loan Purpose, Home Ownership, and more
- **Challenge:** Significant class imbalance between defaulters and non-defaulters

## Project Workflow

### 1. Exploratory Data Analysis (EDA)
- Programmatically classified all features into **categorical**, **discrete**, and **continuous** types
- Visualized distributions using count plots, histograms, KDE plots, box plots, violin plots, and pie charts (Seaborn + Plotly)
- Analyzed feature relationships via correlation heatmap and multi-level pivot tables (e.g., Credit Default vs Purpose, Annual Income vs Home Ownership)

### 2. Data Preprocessing
- Dropped high-null column (`Months since last delinquent`) and irrelevant ID column
- Imputed missing values in `Years in current job` using `SimpleImputer` with mode strategy
- Dropped remaining rows with null values using `dropna()`

### 3. Feature Engineering
- **Categorical encoding:** `OneHotEncoder` (drop='first') on features like Home Ownership, Purpose, Term, Years in current job
- **Numerical scaling:** `StandardScaler` on continuous features like Annual Income, Credit Score, Monthly Debt
- Combined encoded and scaled features into a single processed dataframe

### 4. Handling Class Imbalance
- Applied **SMOTE (Synthetic Minority Oversampling Technique)** on the training set only to prevent data leakage, balancing the minority class (defaulters) before model training

### 5. Model Training & Evaluation
Trained and evaluated two classifiers on the SMOTE-resampled training data:

| Model | Evaluation |
|---|---|
| Logistic Regression | Accuracy, Classification Report, Confusion Matrix |
| Decision Tree Classifier | Accuracy, Classification Report, Confusion Matrix |

Both models evaluated on the original (non-resampled) test set for unbiased performance measurement.

## Tech Stack

| Category | Tools |
|---|---|
| Language | Python |
| Data Handling | Pandas, NumPy |
| Visualization | Matplotlib, Seaborn, Plotly |
| ML & Preprocessing | scikit-learn (LogisticRegression, DecisionTreeClassifier, OneHotEncoder, StandardScaler, SimpleImputer, train_test_split) |
| Imbalance Handling | imbalanced-learn (SMOTE) |

## Key Concepts Demonstrated

- Full supervised ML pipeline from raw CSV to evaluated model
- Feature type classification and type-specific preprocessing strategy
- Correct application of SMOTE (fit only on train split, not full dataset)
- Model comparison using classification report and confusion matrix
- Multivariate EDA with pivot tables and cross-feature visualizations

## Files

```
├── Loan_Data_Prediction.ipynb   # Complete notebook with EDA, preprocessing, and modeling
└── README.md
```

## How to Run

```bash
# Install dependencies
pip install pandas numpy matplotlib seaborn plotly scikit-learn imbalanced-learn

# Open the notebook
jupyter notebook Loan_Data_Prediction.ipynb
```

> **Note:** Update the dataset path in Cell 2 to point to your local `loan_data.csv` file.
