"""
FlowState Dataset Pipeline
==========================
1. Merges all your raw session CSVs
2. Cleans and validates the data
3. Generates synthetic data to balance classes
4. Outputs combined_dataset.csv ready for ML training

Usage:
    python build_dataset.py
    
Place all your flowstate-raw-*.csv files in the same folder as this script.
"""

import pandas as pd
import numpy as np
import glob
import os

# ============================================================
# STEP 1 — MERGE ALL YOUR RAW SESSION CSVs
# ============================================================

print("\n=== STEP 1: Loading your session CSVs ===")

csv_files = glob.glob("flowstate-raw-*.csv")

if not csv_files:
    print("ERROR: No flowstate-raw-*.csv files found in this folder.")
    print("Place your exported CSVs in the same folder as this script.")
    exit()

dfs = []
for f in csv_files:
    df = pd.read_csv(f)
    df["source"] = "real"
    dfs.append(df)
    print(f"  Loaded: {f} ({len(df)} rows)")

real_data = pd.concat(dfs, ignore_index=True)
print(f"\n  Total real rows: {len(real_data)}")
print(f"  Class distribution:\n{real_data['focusState'].value_counts().to_string()}")

# ============================================================
# STEP 2 — CLEAN & VALIDATE
# ============================================================

print("\n=== STEP 2: Cleaning data ===")

# Drop rows with missing values
before = len(real_data)
real_data.dropna(inplace=True)
print(f"  Dropped {before - len(real_data)} rows with nulls")

# Clip EAR values to realistic range (0.05 - 0.6)
# Occasional spikes like 1.3 are MediaPipe glitches
for col in ["leftEAR", "rightEAR", "avgEAR"]:
    outliers = ((real_data[col] < 0.05) | (real_data[col] > 0.6)).sum()
    real_data[col] = real_data[col].clip(0.05, 0.6)
    if outliers > 0:
        print(f"  Clipped {outliers} outlier values in {col}")

# Validate focusState labels match focusScore
def fix_label(row):
    score = row["focusScore"]
    if score >= 80:
        return "Focused"
    elif score >= 50:
        return "Neutral"
    else:
        return "Distracted"

real_data["focusState"] = real_data.apply(fix_label, axis=1)
print(f"  Labels validated and corrected")

# Encode headPose as numeric for ML
pose_map = {"Neutral": 0, "Left": 1, "Right": 2}
real_data["headPoseEncoded"] = real_data["headPose"].map(pose_map).fillna(0).astype(int)

print(f"\n  Clean real data: {len(real_data)} rows")
print(f"  Class distribution after cleaning:\n{real_data['focusState'].value_counts().to_string()}")

# ============================================================
# STEP 3 — COMPUTE STATISTICS PER CLASS (for synthetic gen)
# ============================================================

print("\n=== STEP 3: Computing class statistics ===")

# Stats per class from your real data
class_stats = {}
for state in ["Focused", "Neutral", "Distracted"]:
    subset = real_data[real_data["focusState"] == state]
    if len(subset) == 0:
        # Use fallback values if class not present in your data
        if state == "Focused":
            class_stats[state] = {
                "leftEAR": (0.35, 0.05), "rightEAR": (0.34, 0.05),
                "avgEAR": (0.345, 0.04), "blinkRate": (14, 4),
                "headPoseProbs": [0.80, 0.10, 0.10], "focusScore": (90, 8)
            }
        elif state == "Neutral":
            class_stats[state] = {
                "leftEAR": (0.28, 0.06), "rightEAR": (0.27, 0.06),
                "avgEAR": (0.275, 0.05), "blinkRate": (20, 5),
                "headPoseProbs": [0.60, 0.20, 0.20], "focusScore": (65, 10)
            }
        else:  # Distracted
            class_stats[state] = {
                "leftEAR": (0.18, 0.07), "rightEAR": (0.17, 0.07),
                "avgEAR": (0.175, 0.06), "blinkRate": (28, 6),
                "headPoseProbs": [0.30, 0.35, 0.35], "focusScore": (25, 15)
            }
        print(f"  {state}: no real data — using domain knowledge fallback")
    else:
        pose_counts = subset["headPose"].value_counts(normalize=True)
        class_stats[state] = {
            "leftEAR": (subset["leftEAR"].mean(), subset["leftEAR"].std() + 0.01),
            "rightEAR": (subset["rightEAR"].mean(), subset["rightEAR"].std() + 0.01),
            "avgEAR": (subset["avgEAR"].mean(), subset["avgEAR"].std() + 0.01),
            "blinkRate": (subset["blinkRate"].mean(), max(subset["blinkRate"].std(), 1)),
            "headPoseProbs": np.array([
                pose_counts.get("Neutral", 0.6),
                pose_counts.get("Left", 0.2),
                pose_counts.get("Right", 0.2),
            ], dtype=float),
            "focusScore": (subset["focusScore"].mean(), max(subset["focusScore"].std(), 3)),
        }
        probs = class_stats[state]["headPoseProbs"]
        class_stats[state]["headPoseProbs"] = probs / probs.sum()

# ============================================================
# STEP 4 — GENERATE SYNTHETIC DATA
# ============================================================

print("\n=== STEP 4: Generating synthetic data ===")

# Target: 500 rows per class (1500 total synthetic)
TARGET_PER_CLASS = 500
np.random.seed(42)

synthetic_rows = []

for state, stats in class_stats.items():
    for _ in range(TARGET_PER_CLASS):
        leftEAR = np.clip(np.random.normal(*stats["leftEAR"]), 0.05, 0.6)
        rightEAR = np.clip(np.random.normal(*stats["rightEAR"]), 0.05, 0.6)
        avgEAR = np.clip((leftEAR + rightEAR) / 2 + np.random.normal(0, 0.01), 0.05, 0.6)
        blinkRate = max(0, int(np.random.normal(*stats["blinkRate"])))
        headPose = np.random.choice(["Neutral", "Left", "Right"], p=stats["headPoseProbs"])
        headPoseEncoded = pose_map[headPose]

        # focusScore consistent with state range
        if state == "Focused":
            focusScore = int(np.clip(np.random.normal(*stats["focusScore"]), 80, 100))
        elif state == "Neutral":
            focusScore = int(np.clip(np.random.normal(*stats["focusScore"]), 50, 79))
        else:
            focusScore = int(np.clip(np.random.normal(*stats["focusScore"]), 0, 49))

        synthetic_rows.append({
            "timestamp": 0,
            "leftEAR": round(leftEAR, 3),
            "rightEAR": round(rightEAR, 3),
            "avgEAR": round(avgEAR, 3),
            "blinkRate": blinkRate,
            "headPose": headPose,
            "headPoseEncoded": headPoseEncoded,
            "focusScore": focusScore,
            "focusState": state,
            "source": "synthetic",
        })

synthetic_data = pd.DataFrame(synthetic_rows)
print(f"  Generated {len(synthetic_data)} synthetic rows")
print(f"  Synthetic class distribution:\n{synthetic_data['focusState'].value_counts().to_string()}")

# ============================================================
# STEP 5 — MERGE REAL + SYNTHETIC
# ============================================================

print("\n=== STEP 5: Merging real + synthetic ===")

real_data["headPoseEncoded"] = real_data["headPose"].map(pose_map).fillna(0).astype(int)

combined = pd.concat([real_data, synthetic_data], ignore_index=True)
combined = combined.sample(frac=1, random_state=42).reset_index(drop=True)  # shuffle

print(f"  Total combined rows: {len(combined)}")
print(f"  Final class distribution:\n{combined['focusState'].value_counts().to_string()}")
print(f"  Real rows: {(combined['source'] == 'real').sum()}")
print(f"  Synthetic rows: {(combined['source'] == 'synthetic').sum()}")

# ============================================================
# STEP 6 — SAVE OUTPUTS
# ============================================================

print("\n=== STEP 6: Saving outputs ===")

# Full combined dataset
combined.to_csv("combined_dataset.csv", index=False)
print(f"  Saved: combined_dataset.csv ({len(combined)} rows)")

# ML-ready version (only features + label, no metadata)
ml_features = ["leftEAR", "rightEAR", "avgEAR", "blinkRate", "headPoseEncoded", "focusScore", "focusState"]
ml_data = combined[ml_features].copy()
ml_data.to_csv("ml_ready_dataset.csv", index=False)
print(f"  Saved: ml_ready_dataset.csv ({len(ml_data)} rows) ← use this for training")

# Summary stats
print("\n=== FINAL SUMMARY ===")
print(f"  Features: leftEAR, rightEAR, avgEAR, blinkRate, headPoseEncoded, focusScore")
print(f"  Target:   focusState (Focused / Neutral / Distracted)")
print(f"  Total samples: {len(ml_data)}")
print(f"\n  Class balance:")
for state, count in ml_data["focusState"].value_counts().items():
    pct = count / len(ml_data) * 100
    bar = "█" * int(pct / 2)
    print(f"    {state:12} {bar:25} {count} rows ({pct:.1f}%)")

print("\n  Dataset pipeline complete! Ready for ML training.")
