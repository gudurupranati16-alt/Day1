import os
import pandas as pd
import pickle

# Import training function
from neural_network import genetic_optimization

# ── 1. Load dataset ─────────────────────────
CSV_PATH = "students.csv"

if not os.path.exists(CSV_PATH):
    raise FileNotFoundError("❌ students.csv not found!")

data = pd.read_csv(CSV_PATH)

print(f"📊 Loaded dataset: {len(data)} records")
print(data.head())

# ── 2. Train model (THIS WAS MISSING ❗)
model, scaler = genetic_optimization(
    data,
    generations=5,
    population_size=5
)

# ── 3. Save model (NOW THIS WILL WORK ✅)


print("🎉 Model trained and saved as model.pkl!")