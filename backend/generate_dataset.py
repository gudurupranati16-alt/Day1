
import pandas as pd
import numpy as np

np.random.seed(42)
n = 5000  # Increased from 1500 → 5000 for better GA training signal

attendance     = np.random.randint(40, 101, n)
assignment     = np.random.randint(30, 101, n)
internal       = np.random.randint(20, 101, n)
study_hours    = np.random.randint(1,  11,  n)

# Realistic weighted formula with noise
final_score = (
    0.30 * attendance +
    0.25 * assignment +
    0.25 * internal   +
    0.20 * (study_hours * 10)
) + np.random.normal(0, 3, n)

final_score = np.clip(final_score, 0, 100)

df = pd.DataFrame({
    "Attendance":    attendance,
    "Assignment":    assignment,
    "Internal":      internal,
    "Study_Hours":   study_hours,
    "Final_Score":   np.round(final_score, 2)
})

df.to_csv("students.csv", index=False)
print(f"✅ Dataset created: {len(df)} records")
print(df.describe())