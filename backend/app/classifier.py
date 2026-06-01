"""
FlowState Classifier
====================
Trains a Random Forest on ml_ready_dataset.csv
Saves model to model.pkl for use by FastAPI

Usage:
    python classifier.py
"""

import pandas as pd
import numpy as np
import pickle
import os
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

# ============================================================
# STEP 1 — LOAD DATASET
# ============================================================

print("\n=== STEP 1: Loading dataset ===")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "ml_ready_dataset.csv")

df = pd.read_csv(DATA_PATH)
print(f"  Loaded {len(df)} rows")
print(f"  Class distribution:\n{df['focusState'].value_counts().to_string()}")

# ============================================================
# STEP 2 — PREPARE FEATURES & LABELS
# ============================================================

print("\n=== STEP 2: Preparing features ===")

FEATURES = ["leftEAR", "rightEAR", "avgEAR", "blinkRate", "headPoseEncoded", "focusScore"]
TARGET = "focusState"

X = df[FEATURES].values
y = df[TARGET].values

# Encode labels: Distracted=0, Focused=1, Neutral=2
le = LabelEncoder()
y_encoded = le.fit_transform(y)

print(f"  Features: {FEATURES}")
print(f"  Label classes: {list(le.classes_)}")

# ============================================================
# STEP 3 — TRAIN / TEST SPLIT
# ============================================================

print("\n=== STEP 3: Splitting data ===")

X_train, X_test, y_train, y_test = train_test_split(
    X, y_encoded,
    test_size=0.2,
    random_state=42,
    stratify=y_encoded  # keeps class balance in both splits
)

print(f"  Train: {len(X_train)} rows")
print(f"  Test:  {len(X_test)} rows")

# ============================================================
# STEP 4 — TRAIN RANDOM FOREST
# ============================================================

print("\n=== STEP 4: Training Random Forest ===")

model = RandomForestClassifier(
    n_estimators=100,
    max_depth=10,
    min_samples_split=5,
    random_state=42,
    n_jobs=-1,
)

model.fit(X_train, y_train)
print("  Training complete!")

# ============================================================
# STEP 5 — EVALUATE
# ============================================================

print("\n=== STEP 5: Evaluation ===")

y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)

print(f"\n  Accuracy: {accuracy * 100:.2f}%")
print(f"\n  Classification Report:")
print(classification_report(y_test, y_pred, target_names=le.classes_))

print("  Confusion Matrix:")
cm = confusion_matrix(y_test, y_pred)
print(f"  Labels: {list(le.classes_)}")
for i, row in enumerate(cm):
    bar = " | ".join([f"{v:4d}" for v in row])
    print(f"  {le.classes_[i]:12} [ {bar} ]")

# Feature importance
print("\n  Feature Importance:")
for feat, imp in sorted(zip(FEATURES, model.feature_importances_), key=lambda x: -x[1]):
    bar = "█" * int(imp * 50)
    print(f"  {feat:20} {bar} {imp:.3f}")

# ============================================================
# STEP 6 — SAVE MODEL
# ============================================================

print("\n=== STEP 6: Saving model ===")

MODEL_PATH = os.path.join(BASE_DIR, "model.pkl")

with open(MODEL_PATH, "wb") as f:
    pickle.dump({"model": model, "label_encoder": le, "features": FEATURES}, f)

print(f"  Saved: model.pkl")
print(f"\n  Model is ready to serve predictions via FastAPI!")
print(f"  Run your FastAPI server and hit POST /predict with frame data.")