"""
app.py — Flask backend for the Student Performance Predictor
Updated for Kaggle dataset with 19 features.

Run with:
    python app.py
Make sure model.pkl exists (run prepare_kaggle_data.py then train_model.py first).
"""

from flask import Flask, render_template, request, jsonify
import joblib
import numpy as np
import pandas as pd
from fuzzy_logic import fuzzy_classification

app = Flask(__name__)

# ── Encoding maps — must match prepare_kaggle_data.py ────────
# Text columns encoded the same way as during training
ENCODINGS = {
    "Parental_Involvement":       {"Low": 0, "Medium": 1, "High": 2},
    "Access_to_Resources":        {"Low": 0, "Medium": 1, "High": 2},
    "Extracurricular_Activities": {"No": 0,  "Yes": 1},
    "Motivation_Level":           {"Low": 0, "Medium": 1, "High": 2},
    "Internet_Access":            {"No": 0,  "Yes": 1},
    "Family_Income":              {"Low": 0, "Medium": 1, "High": 2},
    "Teacher_Quality":            {"Low": 0, "Medium": 1, "High": 2},
    "School_Type":                {"Public": 0, "Private": 1},
    "Peer_Influence":             {"Negative": 0, "Neutral": 1, "Positive": 2},
    "Learning_Disabilities":      {"No": 0,  "Yes": 1},
    "Parental_Education_Level":   {"High School": 0, "College": 1, "Postgraduate": 2},
    "Distance_from_Home":         {"Near": 0, "Moderate": 1, "Far": 2},
    "Gender":                     {"Female": 0, "Male": 1},
}

# ── Load model ────────────────────────────────────────────────
MODEL_PATH = "model.pkl"
try:
    saved = joblib.load(MODEL_PATH)

    # Support 3-tuple (model, scaler, features) and old 2-tuple (model, scaler)
    if isinstance(saved, tuple) and len(saved) == 3:
        model, scaler, FEATURE_COLUMNS = saved
    elif isinstance(saved, tuple) and len(saved) == 2:
        model, scaler = saved
        FEATURE_COLUMNS = None
    else:
        model  = saved
        scaler = None
        FEATURE_COLUMNS = None

    print("✅ model.pkl loaded successfully.")
    if FEATURE_COLUMNS:
        print(f"   Features: {len(FEATURE_COLUMNS)} columns")

except FileNotFoundError:
    print(f"❌ {MODEL_PATH} not found — run prepare_kaggle_data.py then train_model.py first!")
    model = scaler = FEATURE_COLUMNS = None

except Exception as exc:
    print(f"❌ Error loading model: {exc}")
    model = scaler = FEATURE_COLUMNS = None


# ── Routes ────────────────────────────────────────────────────
@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    if model is None:
        return jsonify({"error": "Model not loaded. Run train_model.py first."}), 500

    try:
        data = request.get_json(force=True)

        # ── Read all 19 input features ──────────────────────
        hours_studied              = float(data.get("hours_studied",              0))
        attendance                 = float(data.get("attendance",                 0))
        parental_involvement       = data.get("parental_involvement",       "Medium")
        access_to_resources        = data.get("access_to_resources",        "Medium")
        extracurricular_activities = data.get("extracurricular_activities",  "No")
        sleep_hours                = float(data.get("sleep_hours",                7))
        previous_scores            = float(data.get("previous_scores",            0))
        motivation_level           = data.get("motivation_level",           "Medium")
        internet_access            = data.get("internet_access",            "Yes")
        tutoring_sessions          = float(data.get("tutoring_sessions",          0))
        family_income              = data.get("family_income",              "Medium")
        teacher_quality            = data.get("teacher_quality",            "Medium")
        school_type                = data.get("school_type",                "Public")
        peer_influence             = data.get("peer_influence",             "Neutral")
        physical_activity          = float(data.get("physical_activity",          3))
        learning_disabilities      = data.get("learning_disabilities",      "No")
        parental_education_level   = data.get("parental_education_level",   "High School")
        distance_from_home         = data.get("distance_from_home",         "Near")
        gender                     = data.get("gender",                     "Male")

        # ── Encode text fields — same mapping as training ────
        raw_input = {
            "Hours_Studied":              hours_studied,
            "Attendance":                 attendance,
            "Parental_Involvement":       ENCODINGS["Parental_Involvement"][parental_involvement],
            "Access_to_Resources":        ENCODINGS["Access_to_Resources"][access_to_resources],
            "Extracurricular_Activities": ENCODINGS["Extracurricular_Activities"][extracurricular_activities],
            "Sleep_Hours":                sleep_hours,
            "Previous_Scores":            previous_scores,
            "Motivation_Level":           ENCODINGS["Motivation_Level"][motivation_level],
            "Internet_Access":            ENCODINGS["Internet_Access"][internet_access],
            "Tutoring_Sessions":          tutoring_sessions,
            "Family_Income":              ENCODINGS["Family_Income"][family_income],
            "Teacher_Quality":            ENCODINGS["Teacher_Quality"][teacher_quality],
            "School_Type":                ENCODINGS["School_Type"][school_type],
            "Peer_Influence":             ENCODINGS["Peer_Influence"][peer_influence],
            "Physical_Activity":          physical_activity,
            "Learning_Disabilities":      ENCODINGS["Learning_Disabilities"][learning_disabilities],
            "Parental_Education_Level":   ENCODINGS["Parental_Education_Level"][parental_education_level],
            "Distance_from_Home":         ENCODINGS["Distance_from_Home"][distance_from_home],
            "Gender":                     ENCODINGS["Gender"][gender],
        }

        # ── Build DataFrame in correct feature order ─────────
        features = FEATURE_COLUMNS if FEATURE_COLUMNS else list(raw_input.keys())
        raw_df   = pd.DataFrame([raw_input])[features]

        # ── Scale and predict ─────────────────────────────────
        values_scaled = scaler.transform(raw_df)
        prediction    = float(model.predict(values_scaled)[0])
        prediction    = round(max(0.0, min(100.0, prediction)), 2)
        category      = fuzzy_classification(prediction)

        return jsonify({
            "score":    prediction,
            "category": category,
            "inputs":   raw_input,
        })

    except KeyError as e:
        return jsonify({"error": f"Invalid value for field: {e}"}), 400
    except Exception as exc:
        return jsonify({"error": str(exc)}), 400


if __name__ == "__main__":
    app.run(debug=True)