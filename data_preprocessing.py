"""
AI & ML Internship - Task 1
Data Cleaning & Preprocessing using the Titanic dataset

Run:
    pip install -r requirements.txt
    python data_preprocessing.py

The script downloads the Titanic CSV from the seaborn-data GitHub repository.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler

DATA_URL = "https://raw.githubusercontent.com/mwaskom/seaborn-data/master/titanic.csv"
DATA_DIR = "data"
OUTPUT_DIR = "outputs"


def load_dataset():
    """Download/load the raw Titanic dataset."""
    os.makedirs(DATA_DIR, exist_ok=True)
    file_path = os.path.join(DATA_DIR, "titanic.csv")

    if not os.path.exists(file_path):
        print("Downloading Titanic dataset...")
        df = pd.read_csv(DATA_URL)
        df.to_csv(file_path, index=False)
    else:
        df = pd.read_csv(file_path)

    return df


def explore_data(df):
    """Display the basic structure and missing-value information."""
    print("\\n--- First 5 rows ---")
    print(df.head())

    print("\\n--- Dataset shape ---")
    print(df.shape)

    print("\\n--- Data types and non-null counts ---")
    df.info()

    print("\\n--- Missing values ---")
    print(df.isnull().sum())

    print("\\n--- Summary statistics ---")
    print(df.describe(include="all").T)


def clean_and_preprocess(df):
    """
    Keep relevant prediction features, impute missing values,
    remove IQR outliers from age/fare, encode categories and scale numbers.
    """
    # Keep useful columns and the target. Drop columns with high missingness,
    # identifiers, and columns that reveal the target or duplicate information.
    selected_columns = [
        "survived", "pclass", "sex", "age", "sibsp",
        "parch", "fare", "embarked", "alone"
    ]
    data = df[selected_columns].copy()

    # Convert boolean feature to readable category values.
    data["alone"] = data["alone"].map({True: "yes", False: "no"})

    # Handle missing numerical values with the median.
    for column in ["age", "fare"]:
        data[column] = data[column].fillna(data[column].median())

    # Handle missing categorical values with the mode.
    for column in ["embarked", "alone", "sex"]:
        data[column] = data[column].fillna(data[column].mode()[0])

    print("\\nMissing values after imputation:")
    print(data.isnull().sum())

    # Detect outliers with the IQR method and remove rows outside the bounds
    # for age and fare. This is a demonstration; extreme values can be valid.
    rows_before = len(data)
    for column in ["age", "fare"]:
        q1 = data[column].quantile(0.25)
        q3 = data[column].quantile(0.75)
        iqr = q3 - q1
        lower_bound = q1 - 1.5 * iqr
        upper_bound = q3 + 1.5 * iqr
        data = data[
            (data[column] >= lower_bound) &
            (data[column] <= upper_bound)
        ]

    print(f"\\nRows before outlier removal: {rows_before}")
    print(f"Rows after outlier removal:  {len(data)}")
    print(f"Rows removed:                {rows_before - len(data)}")

    # Separate target from input features.
    y = data["survived"].astype(int)
    X = data.drop(columns=["survived"])

    # One-hot encode categorical features. drop_first avoids redundant
    # dummy columns for binary/category reference levels.
    categorical_columns = ["sex", "embarked", "alone"]
    X = pd.get_dummies(
        X,
        columns=categorical_columns,
        drop_first=True,
        dtype=int
    )

    # Standardize numerical columns (mean 0 and standard deviation 1).
    numerical_columns = ["pclass", "age", "sibsp", "parch", "fare"]
    scaler = StandardScaler()
    X[numerical_columns] = scaler.fit_transform(X[numerical_columns])

    processed = X.copy()
    processed["survived"] = y.values

    return processed, X, y, numerical_columns


def create_visualizations(df, processed, numerical_columns):
    """Save boxplots before and after outlier removal for age and fare."""
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    for column in ["age", "fare"]:
        plt.figure(figsize=(7, 4))
        sns.boxplot(x=df[column])
        plt.title(f"Boxplot of {column.title()} (Before Cleaning)")
        plt.tight_layout()
        plt.savefig(os.path.join(OUTPUT_DIR, f"{column}_boxplot_before.png"))
        plt.close()

    # The processed numerical values are standardized, so these plots
    # show their distributions after cleaning and scaling.
    for column in numerical_columns:
        plt.figure(figsize=(7, 4))
        sns.boxplot(x=processed[column])
        plt.title(f"Boxplot of {column.title()} (After Cleaning and Scaling)")
        plt.tight_layout()
        plt.savefig(os.path.join(OUTPUT_DIR, f"{column}_boxplot_after.png"))
        plt.close()

    print(f"\\nBoxplots saved in the '{OUTPUT_DIR}' folder.")


def main():
    df = load_dataset()
    explore_data(df)

    processed, X, y, numerical_columns = clean_and_preprocess(df)

    create_visualizations(df, processed, numerical_columns)

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    processed.to_csv(
        os.path.join(OUTPUT_DIR, "titanic_cleaned.csv"),
        index=False
    )

    print("\\n--- Processed data preview ---")
    print(processed.head())
    print("\\n--- Final dataset shape ---")
    print(processed.shape)
    print("\\nSaved cleaned dataset to outputs/titanic_cleaned.csv")


if __name__ == "__main__":
    main()
