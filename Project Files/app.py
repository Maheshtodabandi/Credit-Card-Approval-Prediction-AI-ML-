import os

import joblib
import pandas as pd
from flask import Flask, flash, redirect, render_template, request, url_for

app = Flask(__name__)
app.secret_key = os.environ.get("SECRET_KEY", "credit-card-predictor-dev-key")

MODEL_PATH = os.path.join(os.path.dirname(__file__), "models", "credit_model.pkl")

FORM_OPTIONS = {
    "gender": ["Male", "Female"],
    "education": ["Graduate", "Undergraduate", "High School", "Post Graduate"],
    "marital_status": ["Single", "Married", "Divorced"],
    "employment_type": ["Salaried", "Self Employed", "Business", "Unemployed"],
    "property_area": ["Urban", "Semi-Urban", "Rural"],
    "loan_term_months": [12, 24, 36, 48, 60],
}

NUMERIC_FIELDS = {
    "age": {"label": "Age", "min": 18, "max": 80, "placeholder": "e.g. 35"},
    "income": {"label": "Annual Income ($)", "min": 0, "max": 1000000, "placeholder": "e.g. 75000"},
    "credit_score": {"label": "Credit Score", "min": 300, "max": 850, "placeholder": "e.g. 720"},
    "existing_loans": {"label": "Existing Loans", "min": 0, "max": 10, "placeholder": "e.g. 1"},
    "loan_amount": {"label": "Requested Loan Amount ($)", "min": 1000, "max": 1000000, "placeholder": "e.g. 50000"},
    "dependents": {"label": "Number of Dependents", "min": 0, "max": 10, "placeholder": "e.g. 2"},
}


def load_model():
    if not os.path.exists(MODEL_PATH):
        from train_model import train_and_save

        train_and_save()
    return joblib.load(MODEL_PATH)


def validate_form(form_data):
    errors = []
    cleaned = {}

    for field, config in NUMERIC_FIELDS.items():
        raw = form_data.get(field, "").strip()
        if not raw:
            errors.append(f"{config['label']} is required.")
            continue
        try:
            value = int(raw)
        except ValueError:
            errors.append(f"{config['label']} must be a whole number.")
            continue
        if value < config["min"] or value > config["max"]:
            errors.append(
                f"{config['label']} must be between {config['min']} and {config['max']}."
            )
            continue
        cleaned[field] = value

    for field, options in FORM_OPTIONS.items():
        if field == "loan_term_months":
            raw = form_data.get(field, "").strip()
            if not raw:
                errors.append("Loan term is required.")
                continue
            try:
                value = int(raw)
            except ValueError:
                errors.append("Loan term must be a valid number of months.")
                continue
            if value not in options:
                errors.append("Please select a valid loan term.")
                continue
            cleaned[field] = value
        else:
            value = form_data.get(field, "").strip()
            if not value:
                label = field.replace("_", " ").title()
                errors.append(f"{label} is required.")
            elif value not in options:
                label = field.replace("_", " ").title()
                errors.append(f"Please select a valid {label.lower()}.")
            else:
                cleaned[field] = value

    return cleaned, errors


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["GET", "POST"])
def predict():
    if request.method == "GET":
        return render_template(
            "predict.html",
            form_options=FORM_OPTIONS,
            numeric_fields=NUMERIC_FIELDS,
            form_data={},
        )

    cleaned, errors = validate_form(request.form)
    if errors:
        for error in errors:
            flash(error, "error")
        return render_template(
            "predict.html",
            form_options=FORM_OPTIONS,
            numeric_fields=NUMERIC_FIELDS,
            form_data=request.form,
        )

    model_bundle = load_model()
    pipeline = model_bundle["pipeline"]
    feature_order = model_bundle["feature_order"]

    input_df = pd.DataFrame([{key: cleaned[key] for key in feature_order}])
    prediction = int(pipeline.predict(input_df)[0])
    probabilities = pipeline.predict_proba(input_df)[0]
    confidence = round(float(max(probabilities)) * 100, 1)

    result = {
        "approved": prediction == 1,
        "confidence": confidence,
        "applicant": cleaned,
    }
    return render_template("result.html", result=result)


@app.route("/about")
def about():
    return render_template("about.html")


if __name__ == "__main__":
    load_model()
    app.run(debug=True, host="0.0.0.0", port=5001)
