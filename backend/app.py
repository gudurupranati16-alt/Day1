"""
app.py  –  Flask backend for the Student Performance Predictor
Run with:
    python app.py
Make sure model.pkl exists (run train_model.py first).
"""

from flask import Flask, render_template, request, jsonify
import pickle
import numpy as np
import pandas as pd
from fuzzy_logic import fuzzy_classification

app = Flask(__name__)

# ── Load model + scaler ──────────────────────────────────────
MODEL_PATH = "model.pkl"
try:
    with open(MODEL_PATH, "rb") as f:
        saved = pickle.load(f)

    # Support both old format (model only) and new format (model, scaler)
    if isinstance(saved, tuple):
        model, scaler = saved
    else:
        model  = saved
        scaler = None

    print("✅ model.pkl loaded successfully.")

except FileNotFoundError:
    print(f"❌ {MODEL_PATH} not found – run train_model.py first!")
    model  = None
    scaler = None

except Exception as exc:
    print(f"❌ Error loading model: {exc}")
    model  = None
    scaler = None


# ── Routes ───────────────────────────────────────────────────
@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    if model is None:
        return jsonify({"error": "Model not loaded. Run train_model.py first."}), 500

    try:
        data = request.get_json(force=True)

        attendance  = float(data.get("attendance",  0))
        assignment  = float(data.get("assignment",  0))
        internal    = float(data.get("internal",    0))
        study_hours = float(data.get("study",       0))

        FEATURES = ["Attendance", "Assignment", "Internal", "Study_Hours"]
        raw_df = pd.DataFrame(
            [[attendance, assignment, internal, study_hours]],
            columns=FEATURES
        )

        # Normalise if scaler is available
        if scaler is not None:
            values_scaled = scaler.transform(raw_df)
            norm_values   = values_scaled[0].tolist()
        else:
            values_scaled = raw_df.values
            norm_values   = raw_df.values[0].tolist()

        prediction = float(model.predict(values_scaled)[0])
        prediction = round(max(0.0, min(100.0, prediction)), 2)   # clamp to [0,100]
        category   = fuzzy_classification(prediction)

        return jsonify({
            "score":    prediction,
            "category": category,
            "inputs": {
                "attendance":  attendance,
                "assignment":  assignment,
                "internal":    internal,
                "study_hours": study_hours,
            },
            "normalized": {
                "attendance":  round(norm_values[0], 4),
                "assignment":  round(norm_values[1], 4),
                "internal":    round(norm_values[2], 4),
                "study_hours": round(norm_values[3], 4),
            }
        })

    except Exception as exc:
        return jsonify({"error": str(exc)}), 400


if __name__ == "__main__":
    app.run(debug=True)