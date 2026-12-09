"""Helper functions for the Bank Churn project (Kaggle Playground Series S4E1).

Every notebook imports this file, so the same column lists and the same
cleaning steps are used everywhere.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier

# ----------------------------------------------------------------------------
# Column groups
# ----------------------------------------------------------------------------
DATA_DIR = "data"          # where train.csv, test.csv and sample_submission.csv live
TARGET = "Exited"          # 1 = customer left the bank, 0 = customer stayed

# Columns that only identify a row or a person. They carry no general
# information about churn, so the model must not see them.
ID_COLUMNS = ["id", "CustomerId", "Surname"]

# Measurements (numbers where "bigger" means something).
NUMERIC_COLUMNS = ["CreditScore", "Age", "Tenure", "Balance", "EstimatedSalary"]

# Categories. NumOfProducts is stored as a number but only takes 4 values,
# and churn does not grow steadily with it (see the FirstLookAndVisualization notebook), so I treat it as a category.
CATEGORICAL_COLUMNS = ["Geography", "Gender", "NumOfProducts", "HasCrCard", "IsActiveMember"]

# Of the categorical columns, these have more than two values, so they need
# one-hot encoding. (Geography has no order; NumOfProducts has an order, but
# churn rate goes down from 1 to 2 products and then way up for 3 and 4,
# so a single number would mislead the logistic regression.)
ONE_HOT_COLUMNS = ["Geography", "NumOfProducts"]

# Columns I rescale for the logistic regression (trees do not need it).
SCALE_COLUMNS = ["CreditScore", "Age", "Tenure", "Balance", "EstimatedSalary"]


# ----------------------------------------------------------------------------
# Loading
# ----------------------------------------------------------------------------
def load_data(data_dir=DATA_DIR):
    """Read the Kaggle train and test files and return them as two DataFrames."""
    train = pd.read_csv(f"{data_dir}/train.csv")
    test = pd.read_csv(f"{data_dir}/test.csv")
    return train, test


# ----------------------------------------------------------------------------
# First look
# ----------------------------------------------------------------------------
def count_outliers_iqr(series):
    """Count values far outside the bulk of the data.

    I use the "1.5 x IQR" rule only to FLAG values worth a second look:
    a value is flagged if it is more than 1.5 interquartile ranges below
    the 25th percentile or above the 75th percentile. Flagged values are
    not removed automatically; I decide feature by feature in the notebook.
    """
    q1, q3 = series.quantile(0.25), series.quantile(0.75)
    iqr = q3 - q1
    low, high = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    return int(((series < low) | (series > high)).sum())


def feature_table(df):
    """One row per column: its kind, its values or range, missing values, flagged outliers."""
    rows = []
    for col in df.columns:
        values = df[col]
        if col in ID_COLUMNS:
            kind = "identifier"
        elif col == TARGET:
            kind = "target"
        elif col in CATEGORICAL_COLUMNS:
            kind = "categorical"
        else:
            kind = "numerical"

        n_unique = values.nunique()
        if kind in ("categorical", "target"):
            # List the categories, e.g. "France, Germany, Spain"
            shown = ", ".join(str(v) for v in sorted(values.dropna().unique()))
        elif kind == "identifier":
            shown = f"{n_unique} distinct values"
        else:
            shown = f"{values.min()} to {values.max()}"

        outliers = count_outliers_iqr(values) if kind == "numerical" else "-"
        rows.append({
            "feature": col,
            "type": kind,
            "values / range": shown,
            "n unique": n_unique,
            "missing": int(values.isna().sum()),
            "flagged outliers (1.5 IQR)": outliers,
        })
    return pd.DataFrame(rows).set_index("feature")


# ----------------------------------------------------------------------------
# Visualization
# ----------------------------------------------------------------------------
def compare_histograms(df, col, ax=None, bins=50):
    """Overlay the normalized histograms of one feature for the two classes.

    density=True makes each histogram have area 1, so the shapes can be
    compared even though there are many more stayers than leavers.
    Both histograms use the SAME bin edges.
    """
    if ax is None:
        ax = plt.gca()
    stayed = df.loc[df[TARGET] == 0, col]
    left = df.loc[df[TARGET] == 1, col]
    # First histogram decides the bin edges...
    _, edges, _ = ax.hist(stayed, bins=bins, density=True, histtype="step",
                          linewidth=1.5, label="stayed (0)")
    # ...and the second one reuses exactly those edges.
    ax.hist(left, bins=edges, density=True, histtype="step",
            linewidth=1.5, label="exited (1)")
    ax.set_xlabel(col)
    ax.set_ylabel("density")
    ax.legend()
    return ax


def category_percent_table(df, col):
    """Percentage of each category within each class, plus the churn rate per category.

    Each class column adds up to 100%, so the two classes can be compared
    directly even though their sizes are very different.
    """
    table = pd.crosstab(df[col], df[TARGET], normalize="columns") * 100
    table.columns = ["% of stayed (0)", "% of exited (1)"]
    # Churn rate: of the customers in this category, what fraction left?
    table["churn rate in category (%)"] = df.groupby(col)[TARGET].mean() * 100
    table["n customers"] = df[col].value_counts()
    return table.round(1)


# ----------------------------------------------------------------------------
# Cleaning and preparation
# ----------------------------------------------------------------------------
def encode_features(df):
    """Turn the raw columns into numbers a model can use.

    - drop the identifier columns (and the target, if present)
    - Gender becomes 1 for Female, 0 for Male (two values, so one column is enough)
    - Geography and NumOfProducts are one-hot encoded
      (Geography_France / _Germany / _Spain, NumOfProducts_1 ... _4)
    - add ZeroBalance: 1 if the account balance is exactly 0 (see the CleaningAndPreparation notebook)
    """
    X = df.drop(columns=ID_COLUMNS + [TARGET], errors="ignore").copy()
    X["Gender"] = (X["Gender"] == "Female").astype(int)
    X["ZeroBalance"] = (X["Balance"] == 0).astype(int)
    X = pd.get_dummies(X, columns=ONE_HOT_COLUMNS, dtype=int)
    return X


def fit_scaler(X_train):
    """Learn mean and standard deviation of the scaled columns on the TRAINING data only."""
    scaler = StandardScaler()
    scaler.fit(X_train[SCALE_COLUMNS])
    return scaler


def apply_scaler(scaler, X):
    """Return a copy of X where the SCALE_COLUMNS have mean 0 and std 1 (using the training statistics)."""
    X = X.copy()
    X[SCALE_COLUMNS] = scaler.transform(X[SCALE_COLUMNS])
    return X


def compare_before_after(before, after, col, ax_before, ax_after, bins=50):
    """Plot one feature before and after scaling, side by side (normalized, per class)."""
    compare_histograms(before, col, ax=ax_before, bins=bins)
    ax_before.set_title(f"{col}: before scaling")
    compare_histograms(after, col, ax=ax_after, bins=bins)
    ax_after.set_title(f"{col}: after scaling")


# ----------------------------------------------------------------------------
# Models (defined here so the Models and Submission notebooks use identical settings)
# ----------------------------------------------------------------------------
def make_logistic_regression(class_weight=None):
    """Baseline model: a straight-line (linear) boundary on the scaled features."""
    return LogisticRegression(max_iter=1000, class_weight=class_weight)


def make_boosted_trees(class_weight=None, random_state=42):
    """Gradient boosted decision trees (scikit-learn's fast histogram version).

    - learning_rate: how much each new tree corrects the previous ones
    - max_iter: the maximum number of trees
    - early_stopping: 10% of the training data is held aside inside the model,
      and training stops when the loss on it has not improved for 20 trees
    """
    return HistGradientBoostingClassifier(
        learning_rate=0.05,
        max_iter=1000,
        early_stopping=True,
        validation_fraction=0.1,
        n_iter_no_change=20,
        class_weight=class_weight,
        random_state=random_state,
    )
