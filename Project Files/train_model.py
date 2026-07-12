"""Train and persist the credit card approval prediction model."""

import os

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

MODEL_DIR = os.path.join(os.path.dirname(__file__), "models")
MODEL_PATH = os.path.join(MODEL_DIR, "credit_model.pkl")

CATEGORICAL_FEATURES = [
    "gender",
    "education",
    "marital_status",
    "employment_type",
    "property_area",
]
NUMERIC_FEATURES = [
    "age",
    "income",
    "credit_score",
    "existing_loans",
    "loan_amount",
    "loan_term_months",
    "dependents",
]


def generate_training_data(n_samples: int = 5000, random_state: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(random_state)

    gender = rng.choice(["Male", "Female"], n_samples)
    education = rng.choice(
        ["Graduate", "Undergraduate", "High School", "Post Graduate"], n_samples
    )
    marital_status = rng.choice(["Single", "Married", "Divorced"], n_samples)
    employment_type = rng.choice(
        ["Salaried", "Self Employed", "Business", "Unemployed"], n_samples
    )
    property_area = rng.choice(["Urban", "Semi-Urban", "Rural"], n_samples)

    age = rng.integers(21, 65, n_samples)
    income = rng.integers(15000, 250000, n_samples)
    credit_score = rng.integers(300, 850, n_samples)
    existing_loans = rng.integers(0, 5, n_samples)
    loan_amount = rng.integers(5000, 500000, n_samples)
    loan_term_months = rng.choice([12, 24, 36, 48, 60], n_samples)
    dependents = rng.integers(0, 4, n_samples)

    df = pd.DataFrame(
        {
            "gender": gender,
            "education": education,
            "marital_status": marital_status,
            "employment_type": employment_type,
            "property_area": property_area,
            "age": age,
            "income": income,
            "credit_score": credit_score,
            "existing_loans": existing_loans,
            "loan_amount": loan_amount,
            "loan_term_months": loan_term_months,
            "dependents": dependents,
        }
    )

    debt_ratio = df["loan_amount"] / df["income"].clip(lower=1)
    score = (
        (df["credit_score"] - 300) / 550 * 40
        + np.clip(df["income"] / 5000, 0, 30)
        - debt_ratio * 15
        - df["existing_loans"] * 5
        + (df["employment_type"] != "Unemployed") * 10
        + (df["age"] >= 25) * 5
        + (df["education"].isin(["Graduate", "Post Graduate"])) * 5
    )
    approval_prob = 1 / (1 + np.exp(-(score - 35) / 8))
    df["approved"] = (rng.random(n_samples) < approval_prob).astype(int)

    return df


def build_pipeline() -> Pipeline:
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_FEATURES),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
        ]
    )
    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", RandomForestClassifier(n_estimators=100, random_state=42)),
        ]
    )


def train_and_save() -> str:
    os.makedirs(MODEL_DIR, exist_ok=True)
    data = generate_training_data()
    features = CATEGORICAL_FEATURES + NUMERIC_FEATURES
    x_train, x_test, y_train, y_test = train_test_split(
        data[features], data["approved"], test_size=0.2, random_state=42
    )

    pipeline = build_pipeline()
    pipeline.fit(x_train, y_train)
    accuracy = pipeline.score(x_test, y_test)

    joblib.dump(
        {
            "pipeline": pipeline,
            "categorical_features": CATEGORICAL_FEATURES,
            "numeric_features": NUMERIC_FEATURES,
            "feature_order": features,
        },
        MODEL_PATH,
    )

    print(f"Model saved to {MODEL_PATH}")
    print(f"Test accuracy: {accuracy:.2%}")
    return MODEL_PATH


if __name__ == "__main__":
    train_and_save()
