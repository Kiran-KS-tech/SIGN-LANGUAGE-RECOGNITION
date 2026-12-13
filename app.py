"""
Sign Language Recognition System - FastAPI Web Application
MCA Final Year Project (IGNOU MCSP-232)

Provides:
- Real-time gesture prediction REST API with 63-D landmark feature processing
- Interactive web interface for live camera sign recognition & speech synthesis
- Database integration for 10-table relational schema (SQLite)
- Interactive dataset collector & in-browser model trainer
- Prediction history, analytics, and user authentication
"""

import os
import json
import csv
import pandas as pd
from datetime import datetime
from typing import List, Optional, Dict, Any

from fastapi import FastAPI, Request, HTTPException, status
from fastapi.responses import HTMLResponse, FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

import database
import ml_pipeline

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
STATIC_DIR = os.path.join(BASE_DIR, "static")
DATA_DIR = os.path.join(BASE_DIR, "data")
DATASET_CSV = os.path.join(DATA_DIR, "dataset.csv")

app = FastAPI(
    title="Sign Language Recognition System",
    description="Web-based assistive application for real-time sign language recognition, text conversion, and speech output.",
    version="1.0.0"
)

# CORS middleware for cross-origin or local requests
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount static files
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


# Pydantic Schemas
class LandmarkPoint(BaseModel):
    x: float
    y: float
    z: float


class PredictRequest(BaseModel):
    landmarks: Optional[List[Any]] = None  # Can be 21 LandmarkPoint dicts or 63 float values
    handedness: Optional[str] = "Right"
    hands: Optional[List[Dict[str, Any]]] = None  # Supports multiple simultaneous hands
    user_id: Optional[int] = 2  # Default demo student user
    text_spoken: Optional[bool] = True
    confidence_threshold: Optional[float] = 0.20


class CollectSampleRequest(BaseModel):
    label: str
    samples: List[List[float]]  # List of 63-element normalized float arrays


class TrainRequest(BaseModel):
    algorithm: Optional[str] = "Random Forest"  # "Random Forest", "SVM", "KNN"


class LoginRequest(BaseModel):
    username: str
    password: str


class RegisterRequest(BaseModel):
    username: str
    email: str
    password: str


# Initialize Database on Startup
@app.on_event("startup")
async def startup_event():
    database.init_db()
    # Ensure model is ready or cache loaded
    ml_pipeline.load_model()


# Frontend Web Routes
@app.get("/", response_class=FileResponse)
async def serve_index():
    return FileResponse(os.path.join(STATIC_DIR, "index.html"))


@app.get("/dictionary", response_class=FileResponse)
async def serve_dictionary():
    return FileResponse(os.path.join(STATIC_DIR, "dictionary.html"))


@app.get("/trainer", response_class=FileResponse)
async def serve_trainer():
    return FileResponse(os.path.join(STATIC_DIR, "trainer.html"))


@app.get("/history", response_class=FileResponse)
async def serve_history():
    return FileResponse(os.path.join(STATIC_DIR, "history.html"))


@app.get("/analytics", response_class=FileResponse)
async def serve_analytics():
    return FileResponse(os.path.join(STATIC_DIR, "analytics.html"))


@app.get("/login", response_class=FileResponse)
async def serve_login():
    return FileResponse(os.path.join(STATIC_DIR, "login.html"))


@app.get("/register", response_class=FileResponse)
async def serve_register():
    return FileResponse(os.path.join(STATIC_DIR, "register.html"))


# API Endpoints
@app.post("/api/predict")
async def predict_api(payload: PredictRequest):
    """
    Receives single or multi-hand landmarks, normalizes them, runs inference via scikit-learn
    and bimanual geometric heuristics, and logs the transaction to the 10-table database.
    """
    try:
        if payload.hands and len(payload.hands) >= 2:
            result = ml_pipeline.predict_multi_hands(payload.hands, confidence_threshold=payload.confidence_threshold)
            handedness_str = "Both Hands"
        elif payload.hands and len(payload.hands) == 1:
            result = ml_pipeline.predict_multi_hands(payload.hands, confidence_threshold=payload.confidence_threshold)
            handedness_str = payload.hands[0].get("handedness", "Right")
        elif payload.landmarks:
            result = ml_pipeline.predict_gesture(payload.landmarks, confidence_threshold=payload.confidence_threshold)
            handedness_str = payload.handedness or "Right"
        else:
            return JSONResponse({"predicted_label": "Unknown gesture", "confidence": 0.0, "is_known": False})

        # Log to DB if gesture was recognized or valid hand detected
        pred_id = None
        if result.get("normalized_features"):
            pred_id = database.log_prediction_transaction(
                user_id=payload.user_id,
                handedness=handedness_str,
                landmarks_63=result["normalized_features"],
                model_id=result.get("model_id"),
                predicted_label=result["predicted_label"],
                confidence=result["confidence"],
                text_spoken=payload.text_spoken
            )

        result["prediction_id"] = pred_id
        return JSONResponse(result)
    except Exception as e:
        return JSONResponse(
            status_code=500,
            content={"error": str(e), "predicted_label": "Unknown gesture", "confidence": 0.0, "is_known": False}
        )


@app.get("/api/gestures")
async def get_gestures():
    """Returns vocabulary catalogue from Gesture table."""
    conn = database.get_db_connection()
    cur = conn.cursor()
    cur.execute("SELECT gesture_id, label, description, category, example_image_path FROM Gesture ORDER BY category, label;")
    rows = cur.fetchall()
    conn.close()
    return JSONResponse([dict(r) for r in rows])


@app.post("/api/collect")
async def collect_samples_api(payload: CollectSampleRequest):
    """
    Appends recorded landmark samples to the dataset CSV file for custom gesture training.
    """
    label = payload.label.strip().upper()
    samples = payload.samples
    if not label or not samples:
        raise HTTPException(status_code=400, detail="Label and samples are required.")

    # Check or create CSV file
    file_exists = os.path.exists(DATASET_CSV)
    fieldnames = ["label"] + [f"f_{i}" for i in range(63)]

    with open(DATASET_CSV, mode="a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if not file_exists:
            writer.writeheader()

        for s in samples:
            if len(s) == 63:
                row = {"label": label}
                for i, v in enumerate(s):
                    row[f"f_{i}"] = v
                writer.writerow(row)

    # Also register label into Gesture table if not already present
    conn = database.get_db_connection()
    cur = conn.cursor()
    cur.execute("""
        INSERT OR IGNORE INTO Gesture (label, description, category)
        VALUES (?, ?, 'Custom')
    """, (label, f"Custom user-collected sign for {label}"))
    conn.commit()
    conn.close()

    return JSONResponse({"status": "success", "label": label, "count_added": len(samples)})


@app.post("/api/train")
async def train_model_api(payload: TrainRequest):
    """
    Triggers model training using the latest dataset and selected algorithm.
    """
    try:
        metrics = ml_pipeline.train_and_evaluate(algorithm=payload.algorithm)
        return JSONResponse({"status": "success", "metrics": metrics})
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/model/info")
async def get_model_info_api():
    """Returns current active model performance and confusion matrix."""
    info = ml_pipeline.get_model_info()
    if info is None:
        return JSONResponse({"status": "empty", "message": "No model metrics available yet."})
    return JSONResponse(info)


@app.get("/api/history")
async def get_history_api(limit: int = 50, user_id: Optional[int] = None):
    """Returns recent prediction and speech outputs."""
    rows = database.get_recent_history(limit=limit, user_id=user_id)
    return JSONResponse(rows)


@app.get("/api/stats")
async def get_stats_api():
    """Returns dashboard summary numbers."""
    conn = database.get_db_connection()
    cur = conn.cursor()
    cur.execute("SELECT COUNT(*) FROM Gesture;")
    total_gestures = cur.fetchone()[0]

    cur.execute("SELECT COUNT(*) FROM Prediction;")
    total_predictions = cur.fetchone()[0]

    cur.execute("SELECT COUNT(*) FROM User;")
    total_users = cur.fetchone()[0]

    cur.execute("SELECT accuracy, algorithm FROM ML_Model ORDER BY model_id DESC LIMIT 1;")
    last_model = cur.fetchone()
    accuracy = round(last_model["accuracy"] * 100, 2) if last_model else 0.0
    algo = last_model["algorithm"] if last_model else "None"

    conn.close()

    return JSONResponse({
        "total_gestures": total_gestures,
        "total_predictions": total_predictions,
        "total_users": total_users,
        "model_accuracy": accuracy,
        "active_algorithm": algo
    })


@app.post("/api/auth/login")
async def login_api(payload: LoginRequest):
    """Authenticates user against User table by username or email."""
    identifier = payload.username.strip()
    if not identifier or not payload.password:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Username and password are required.")

    conn = database.get_db_connection()
    cur = conn.cursor()
    cur.execute(
        "SELECT user_id, username, email, password_hash, role, status FROM User WHERE username = ? OR email = ?;",
        (identifier, identifier)
    )
    user = cur.fetchone()
    conn.close()

    if not user or not database.verify_password(payload.password, user["password_hash"]):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid username/email or password.")

    if user["status"] != "Active":
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Account is inactive.")

    return JSONResponse({
        "status": "success",
        "user": {
            "user_id": user["user_id"],
            "username": user["username"],
            "email": user["email"],
            "role": user["role"]
        }
    })


@app.post("/api/auth/register")
async def register_api(payload: RegisterRequest):
    """Registers a new user in the User table with input validation."""
    username = payload.username.strip()
    email = payload.email.strip().lower()
    password = payload.password

    if len(username) < 3:
        raise HTTPException(status_code=400, detail="Username must be at least 3 characters long.")
    if "@" not in email or "." not in email.split("@")[-1]:
        raise HTTPException(status_code=400, detail="Please enter a valid email address.")
    if len(password) < 6:
        raise HTTPException(status_code=400, detail="Password must be at least 6 characters long.")

    conn = database.get_db_connection()
    cur = conn.cursor()
    try:
        cur.execute("SELECT user_id FROM User WHERE username = ? OR email = ?;", (username, email))
        if cur.fetchone():
            raise HTTPException(status_code=400, detail="Username or email already exists.")

        cur.execute("""
            INSERT INTO User (username, email, password_hash, role, status)
            VALUES (?, ?, ?, 'User', 'Active')
        """, (username, email, database.hash_password(password)))
        new_id = cur.lastrowid
        conn.commit()
        return JSONResponse({
            "status": "success",
            "user_id": new_id,
            "username": username,
            "user": {
                "user_id": new_id,
                "username": username,
                "email": email,
                "role": "User"
            }
        })
    except HTTPException:
        raise
    except Exception:
        conn.rollback()
        raise HTTPException(status_code=400, detail="Could not register user.")
    finally:
        conn.close()


@app.get("/api/auth/user/{user_id}")
async def get_auth_user(user_id: int):
    """Returns public profile details for an existing active user."""
    conn = database.get_db_connection()
    cur = conn.cursor()
    cur.execute("SELECT user_id, username, email, role, status FROM User WHERE user_id = ?;", (user_id,))
    user = cur.fetchone()
    conn.close()
    if not user or user["status"] != "Active":
        raise HTTPException(status_code=404, detail="User not found.")
    return JSONResponse({
        "user": {
            "user_id": user["user_id"],
            "username": user["username"],
            "email": user["email"],
            "role": user["role"]
        }
    })


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=True)
