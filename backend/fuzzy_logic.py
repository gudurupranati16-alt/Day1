
def fuzzy_classification(score):
    """
    Fuzzy Logic classifier:
      0  – 40  → Poor
      40 – 70  → Average
      70 – 100 → Excellent
    """
    score = float(score)
    if score < 40:
        return "Poor"
    elif score < 70:
        return "Average"
    else:
        return "Excellent" 