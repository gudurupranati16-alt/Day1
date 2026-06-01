

import os
import pandas as pd
from neural_network import genetic_optimization

# ── 1. Load cleaned dataset ──────────────────────────────────
CSV_PATH = "StudentPerformance.csv"

if not os.path.exists(CSV_PATH):
    raise FileNotFoundError(
        "❌ StudentPerformance.csv not found!\n"
        "   Run prepare_kaggle_data.py first."
    )

data = pd.read_csv(CSV_PATH)
print(f"📊 Loaded: {len(data)} rows, {len(data.columns)} columns")
print(data.head(3))

# ── 2. Train ─────────────────────────────────────────────────
# genetic_optimization handles scaling, splitting, training and saving
model, scaler = genetic_optimization(
    data,
    generations=5,
    population_size=5
)

print("\n🎉 Done! model.pkl saved — run app.py to start the server.")