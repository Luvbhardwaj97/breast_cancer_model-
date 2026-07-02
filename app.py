from flask import Flask, render_template, request, redirect, url_for
import pandas as pd
import numpy as np
import joblib
import os
from datetime import datetime

app = Flask(__name__)

# ===========================
# Load Model & Scaler
# ===========================

model = joblib.load("breast_cancer_model.pkl")
scaler = joblib.load("scaler.pkl")

# ===========================
# Medical Features
# ===========================

FEATURES = [
    'radius_mean',
    'texture_mean',
    'perimeter_mean',
    'area_mean',
    'smoothness_mean',
    'compactness_mean',
    'concavity_mean',
    'concave points_mean',
    'symmetry_mean',
    'fractal_dimension_mean',
    'radius_se',
    'texture_se',
    'perimeter_se',
    'area_se',
    'smoothness_se',
    'compactness_se',
    'concavity_se',
    'concave points_se',
    'symmetry_se',
    'fractal_dimension_se',
    'radius_worst',
    'texture_worst',
    'perimeter_worst',
    'area_worst',
    'smoothness_worst',
    'compactness_worst',
    'concavity_worst',
    'concave points_worst',
    'symmetry_worst',
    'fractal_dimension_worst'
]

# ===========================
# Home Page
# ===========================

@app.route('/')
def home():
    return render_template(
        "index.html",
        features=FEATURES
    )
# ===========================
# Prediction
# ===========================

@app.route('/predict', methods=['POST'])
def predict():

    try:
        # --------------------------
        # Patient Details
        # --------------------------

        name = request.form["name"]
        age = request.form["age"]
        gender = request.form["gender"]
        side = request.form["side"]

        # --------------------------
        # Medical Features
        # --------------------------

        values = []

        for feature in FEATURES:
            value = float(request.form[feature])
            values.append(value)

        data = pd.DataFrame([values], columns=FEATURES)

        data_scaled = scaler.transform(data)

        prediction = model.predict(data_scaled)[0]

        probability = model.predict_proba(data_scaled)[0][1] * 100

        if prediction == 1:
            result = "Malignant (Cancer Detected)"
        else:
            result = "Benign (No Cancer)"

        # --------------------------
        # Risk Level
        # --------------------------

        if probability >= 80:
            risk = "High"
        elif probability >= 50:
            risk = "Medium"
        else:
            risk = "Low"

        # --------------------------
        # Save Summary (History)
        # --------------------------

        history = pd.DataFrame({

            "Patient Name":[name],
            "Age":[age],
            "Gender":[gender],
            "Breast Side":[side],
            "Prediction":[result],
            "Probability (%)":[round(probability,2)],
            "Risk Level":[risk],
            "Date":[datetime.now().strftime("%d-%m-%Y %H:%M")]

        })

        if os.path.exists("prediction_history.csv"):

            history.to_csv(
                "prediction_history.csv",
                mode="a",
                header=False,
                index=False
            )

        else:

            history.to_csv(
                "prediction_history.csv",
                index=False
            )

        return render_template(

            "result.html",

            name=name,
            age=age,
            gender=gender,
            side=side,

            result=result,
            probability=round(probability,2),
            risk=risk

        )

    except Exception as e:

        return f"<h2>Error : {e}</h2>"
    # ===========================
# History Page
# ===========================

@app.route("/history")
def history():

    if os.path.exists("prediction_history.csv"):

        df = pd.read_csv("prediction_history.csv")

    else:

        df = pd.DataFrame(columns=[
            "Patient Name",
            "Age",
            "Gender",
            "Breast Side",
            "Prediction",
            "Probability (%)",
            "Risk Level",
            "Date"
        ])

    records = df.to_dict(orient="records")

    return render_template(
        "history.html",
        records=records
    )


# ===========================
# Delete Record
# ===========================

@app.route("/delete/<int:index>")
def delete(index):

    if os.path.exists("prediction_history.csv"):

        df = pd.read_csv("prediction_history.csv")

        if 0 <= index < len(df):

            df.drop(index, inplace=True)

            df.reset_index(drop=True, inplace=True)

            df.to_csv(
                "prediction_history.csv",
                index=False
            )

    return redirect(url_for("history"))


# ===========================
# Run Flask
# ===========================

if __name__ == "__main__":
    app.run(debug=True)