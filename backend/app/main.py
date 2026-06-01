from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import json
import os
import pickle
import numpy as np
from datetime import datetime

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ============================================================
# SESSIONS FILE
# ============================================================

SESSIONS_FILE = os.path.join(os.path.dirname(__file__), "..", "sessions.json")

def load_sessions():
    if not os.path.exists(SESSIONS_FILE):
        return []
    with open(SESSIONS_FILE, "r") as f:
        return json.load(f)

def save_sessions(sessions):
    with open(SESSIONS_FILE, "w") as f:
        json.dump(sessions, f, indent=2)

# ============================================================
# LOAD ML MODEL ON STARTUP
# ============================================================

MODEL_PATH = os.path.join(os.path.dirname(__file__), "model.pkl")
ml_model = None
label_encoder = None

try:
    with open(MODEL_PATH, "rb") as f:
        payload = pickle.load(f)
        ml_model = payload["model"]
        label_encoder = payload["label_encoder"]
    print("ML model loaded successfully")
except Exception as e:
    print(f"Warning: Could not load ML model: {e}")

# ============================================================
# SCHEMAS
# ============================================================

class SessionData(BaseModel):
    date: str
    duration: str
    avgFocus: int
    maxFocus: int
    minFocus: int
    totalBlinks: int
    distractionWindows: int

class FrameData(BaseModel):
    leftEAR: float
    rightEAR: float
    avgEAR: float
    blinkRate: int
    headPose: str
    focusScore: int

# ============================================================
# ROUTES
# ============================================================

@app.get("/")
def home():
    return {
        "message": "FlowState Backend Running",
        "ml_model": "loaded" if ml_model else "not loaded"
    }


@app.post("/predict")
def predict(frame: FrameData):
    if ml_model is None:
        return {"error": "Model not loaded", "fallback": frame.focusScore}

    pose_map = {"Neutral": 0, "Left": 1, "Right": 2}
    head_encoded = pose_map.get(frame.headPose, 0)

    features = np.array([[
        frame.leftEAR,
        frame.rightEAR,
        frame.avgEAR,
        frame.blinkRate,
        head_encoded,
        frame.focusScore,
    ]])

    prediction = ml_model.predict(features)[0]
    probabilities = ml_model.predict_proba(features)[0]
    predicted_label = label_encoder.inverse_transform([prediction])[0]

    classes = label_encoder.classes_
    confidence = {
        str(classes[i]): round(float(probabilities[i]), 3)
        for i in range(len(classes))
    }

    return {
        "focusState": predicted_label,
        "confidence": confidence,
        "topConfidence": round(float(max(probabilities)) * 100, 1),
    }


@app.post("/session")
def save_session(session: SessionData):
    sessions = load_sessions()

    new_session = session.dict()
    new_session["id"] = len(sessions) + 1
    new_session["savedAt"] = datetime.now().isoformat()

    sessions.append(new_session)
    save_sessions(sessions)

    return {"message": "Session saved", "id": new_session["id"]}


@app.get("/sessions")
def get_sessions():
    sessions = load_sessions()
    return {"sessions": sessions, "total": len(sessions)}


@app.get("/sessions/{session_id}")
def get_session(session_id: int):
    sessions = load_sessions()
    match = next((s for s in sessions if s["id"] == session_id), None)
    if not match:
        return {"error": "Session not found"}
    return match


@app.delete("/sessions")
def clear_sessions():
    save_sessions([])
    return {"message": "All sessions cleared"}