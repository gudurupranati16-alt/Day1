"""
prepare_kaggle_data.py
Cleans the Kaggle Student Performance dataset and saves it
as students.csv ready for train_model.py.

Run order:
    1. python prepare_kaggle_data.py
    2. python train_model.py
    3. python app.py
"""

import pandas as pd
import numpy as np

# ── 1. Load ──────────────────────────────────────────────────
data = pd.read_csv("StudentPerformance_csv.csv")
print(f"✅ Loaded: {data.shape[0]} rows, {data.shape[1]} columns")

# ── 2. Fix missing values ────────────────────────────────────
# Teacher_Quality       → 78 missing  → fill with 'Medium'
# Parental_Education_Level → 90 missing → fill with 'High School'
# Distance_from_Home    → 67 missing  → fill with 'Near'
data["Teacher_Quality"]          = data["Teacher_Quality"].fillna("Medium")
data["Parental_Education_Level"] = data["Parental_Education_Level"].fillna("High School")
data["Distance_from_Home"]       = data["Distance_from_Home"].fillna("Near")
print(f"✅ Missing values fixed: {data.isnull().sum().sum()} remaining")

# ── 3. Cap Exam_Score at 100 ─────────────────────────────────
data["Exam_Score"] = data["Exam_Score"].clip(0, 100)
print(f"✅ Score range: {data['Exam_Score'].min()} to {data['Exam_Score'].max()}")

# ── 4. Encode text columns ───────────────────────────────────
# Using manual mapping — consistent and explainable
# Same mapping used in app.py for prediction inputs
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

for col, mapping in ENCODINGS.items():
    data[col] = data[col].map(mapping)
    print(f"   {col}: {mapping}")

# ── 5. Rename target column ──────────────────────────────────
data = data.rename(columns={"Exam_Score": "Final_Score"})

# ── 6. Verify ────────────────────────────────────────────────
print(f"\n✅ Final shape  : {data.shape}")
print(f"✅ Missing values: {data.isnull().sum().sum()}")
print(f"✅ All numeric  : {all(data.dtypes != 'object')}")
print(data.head(3))

# ── 7. Save ──────────────────────────────────────────────────
data.to_csv("StudentPerformance.csv", index=False)
print(f"\n💾 StudentPerformance.csv saved — {len(data)} rows ready for training")