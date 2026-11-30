"""
Machine Learning Pipeline for Sign Language Recognition System
Normalizes 21 3D hand landmarks (63-D feature vector), performs hybrid geometric &
machine learning classification, trains models, and returns real-time confidence scores.
"""

import os
import json
import math
import joblib
import numpy as np
import pandas as pd
from datetime import datetime
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix
from sklearn.preprocessing import LabelEncoder
import database

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "models")
DATA_DIR = os.path.join(BASE_DIR, "data")
DATASET_CSV = os.path.join(DATA_DIR, "dataset.csv")

MODEL_PATH = os.path.join(MODELS_DIR, "gesture_model.joblib")
ENCODER_PATH = os.path.join(MODELS_DIR, "label_encoder.joblib")
METRICS_PATH = os.path.join(MODELS_DIR, "model_metrics.json")

os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(DATA_DIR, exist_ok=True)

_CACHED_MODEL = None
_CACHED_ENCODER = None
_CACHED_MODEL_ID = 1


def normalize_landmarks(raw_landmarks):
    """
    Normalizes 21 3D landmarks relative to wrist (index 0) and scaled by maximum distance.
    """
    coords = []
    if isinstance(raw_landmarks, list) and len(raw_landmarks) == 21 and isinstance(raw_landmarks[0], dict):
        for lm in raw_landmarks:
            coords.extend([float(lm.get('x', 0.0)), float(lm.get('y', 0.0)), float(lm.get('z', 0.0))])
    elif len(raw_landmarks) == 63:
        coords = [float(v) for v in raw_landmarks]
    else:
        raise ValueError(f"Expected 21 landmarks or 63 values, received length {len(raw_landmarks)}")

    w_x, w_y, w_z = coords[0], coords[1], coords[2]

    rel_coords = []
    max_dist = 0.0
    for i in range(0, 63, 3):
        rx = coords[i] - w_x
        ry = coords[i+1] - w_y
        rz = coords[i+2] - w_z
        rel_coords.extend([rx, ry, rz])
        dist = np.sqrt(rx**2 + ry**2 + rz**2)
        if dist > max_dist:
            max_dist = dist

    if max_dist < 1e-6:
        max_dist = 1.0

    return [float(v / max_dist) for v in rel_coords]


def classify_geometric_gesture(feats):
    """
    Rule-based anatomical flexion analyzer for standard Sign Language gestures.
    Works in MediaPipe coordinate space (negative y is upward towards screen top).
    """
    def j(idx):
        return (feats[idx*3], feats[idx*3+1], feats[idx*3+2])

    def dist(idx1, idx2):
        p1, p2 = j(idx1), j(idx2)
        return math.sqrt((p1[0]-p2[0])**2 + (p1[1]-p2[1])**2 + (p1[2]-p2[2])**2)

    # In screen coords, lower y is towards the top (extended)
    # Check if fingertip is significantly above PIP joint
    index_ext = j(8)[1] < j(6)[1] - 0.04
    middle_ext = j(12)[1] < j(10)[1] - 0.04
    ring_ext = j(16)[1] < j(14)[1] - 0.04
    pinky_ext = j(20)[1] < j(18)[1] - 0.04

    # Thumb extension relative to palm and pinky MCP
    thumb_dist_pinky = dist(4, 17)
    thumb_ext = thumb_dist_pinky > 0.35 or abs(j(4)[0] - j(2)[0]) > 0.12

    # Distances for contacts
    ok_touch = dist(4, 8) < 0.18
    v_spread = abs(j(8)[0] - j(12)[0]) > 0.08

    # Core Sign Rules
    if ok_touch and middle_ext and ring_ext and pinky_ext:
        return "OKAY", 0.94
    if thumb_ext and index_ext and pinky_ext and not middle_ext and not ring_ext:
        return "I LOVE YOU", 0.96
    if index_ext and middle_ext and not ring_ext and not pinky_ext:
        return "PEACE" if v_spread else "U", 0.94
    if thumb_ext and index_ext and not middle_ext and not ring_ext and not pinky_ext:
        return "L", 0.95
    if thumb_ext and pinky_ext and not index_ext and not middle_ext and not ring_ext:
        return "Y", 0.93
    if pinky_ext and not index_ext and not middle_ext and not ring_ext:
        return "I", 0.93
    if index_ext and not middle_ext and not ring_ext and not pinky_ext and not thumb_ext:
        return "1", 0.92
    if index_ext and middle_ext and ring_ext and not pinky_ext and not thumb_ext:
        return "W", 0.91
    if not thumb_ext and index_ext and middle_ext and ring_ext and pinky_ext:
        return "B", 0.92
    if thumb_ext and index_ext and middle_ext and ring_ext and pinky_ext:
        return "HELLO", 0.96
    if not index_ext and not middle_ext and not ring_ext and not pinky_ext and thumb_ext:
        return "HELP", 0.90
    if not index_ext and not middle_ext and not ring_ext and not pinky_ext and not thumb_ext:
        return "YES", 0.90

    return None, 0.0


def predict_bimanual_gesture(hand1_lms, hand2_lms):
    """
    Analyzes inter-hand spatial geometry between two simultaneous hands in camera space.
    Recognizes authentic two-handed (bimanual) signs such as NAMASTE, HELP, HOUSE, BOOK, TIME, STOP, CLAP.
    """
    def get_pt(lms, idx):
        if isinstance(lms, list) and isinstance(lms[0], dict):
            return (float(lms[idx].get('x', 0)), float(lms[idx].get('y', 0)), float(lms[idx].get('z', 0)))
        elif len(lms) == 63:
            return (float(lms[idx*3]), float(lms[idx*3+1]), float(lms[idx*3+2]))
        return (0.0, 0.0, 0.0)

    def dist(p1, p2):
        return math.sqrt((p1[0]-p2[0])**2 + (p1[1]-p2[1])**2 + (p1[2]-p2[2])**2)

    # Key joint positions for Hand 1
    h1_wrist = get_pt(hand1_lms, 0)
    h1_thumb = get_pt(hand1_lms, 4)
    h1_index = get_pt(hand1_lms, 8)
    h1_middle = get_pt(hand1_lms, 12)
    h1_palm = get_pt(hand1_lms, 9)
    h1_pinky_mcp = get_pt(hand1_lms, 17)

    # Key joint positions for Hand 2
    h2_wrist = get_pt(hand2_lms, 0)
    h2_thumb = get_pt(hand2_lms, 4)
    h2_index = get_pt(hand2_lms, 8)
    h2_middle = get_pt(hand2_lms, 12)
    h2_palm = get_pt(hand2_lms, 9)
    h2_pinky_mcp = get_pt(hand2_lms, 17)

    # Inter-hand distances in screen coordinates
    d_wrists = dist(h1_wrist, h2_wrist)
    d_palms = dist(h1_palm, h2_palm)
    d_middle_tips = dist(h1_middle, h2_middle)
    d_index_tips = dist(h1_index, h2_index)
    d_pinkies = dist(h1_pinky_mcp, h2_pinky_mcp)

    # Individual finger extension checks (y decreases upward)
    def finger_ext(lms, tip, pip):
        p_tip = get_pt(lms, tip)
        p_pip = get_pt(lms, pip)
        return p_tip[1] < p_pip[1] - 0.03

    h1_open = sum([finger_ext(hand1_lms, 8, 6), finger_ext(hand1_lms, 12, 10), finger_ext(hand1_lms, 16, 14), finger_ext(hand1_lms, 20, 18)]) >= 3
    h2_open = sum([finger_ext(hand2_lms, 8, 6), finger_ext(hand2_lms, 12, 10), finger_ext(hand2_lms, 16, 14), finger_ext(hand2_lms, 20, 18)]) >= 3

    h1_fist = sum([finger_ext(hand1_lms, 8, 6), finger_ext(hand1_lms, 12, 10), finger_ext(hand1_lms, 16, 14), finger_ext(hand1_lms, 20, 18)]) == 0
    h2_fist = sum([finger_ext(hand2_lms, 8, 6), finger_ext(hand2_lms, 12, 10), finger_ext(hand2_lms, 16, 14), finger_ext(hand2_lms, 20, 18)]) == 0

    h1_index_only = finger_ext(hand1_lms, 8, 6) and not finger_ext(hand1_lms, 12, 10) and not finger_ext(hand1_lms, 16, 14) and not finger_ext(hand1_lms, 20, 18)
    h2_index_only = finger_ext(hand2_lms, 8, 6) and not finger_ext(hand2_lms, 12, 10) and not finger_ext(hand2_lms, 16, 14) and not finger_ext(hand2_lms, 20, 18)

    # 1. NAMASTE / PLEASE: Both palms pressed flat together pointing upright
    if h1_open and h2_open and d_palms < 0.22 and d_middle_tips < 0.16 and d_wrists < 0.30:
        return {
            "predicted_label": "NAMASTE",
            "confidence": 0.98,
            "is_known": True,
            "is_bimanual": True,
            "description": "Both palms pressed together in traditional greeting / respect / please"
        }

    # 2. HELP: One hand is a thumbs-up fist resting upon flat base palm of other hand
    if (h1_fist and h2_open and dist(h1_wrist, h2_palm) < 0.22) or (h2_fist and h1_open and dist(h2_wrist, h1_palm) < 0.22):
        return {
            "predicted_label": "HELP",
            "confidence": 0.97,
            "is_known": True,
            "is_bimanual": True,
            "description": "Fist resting on flat base palm (Two-Handed HELP Sign)"
        }

    # 3. HOUSE: Wrists apart, fingertips of both angled hands touching at top (roof shape)
    if h1_open and h2_open and d_wrists > 0.18 and d_middle_tips < 0.14:
        return {
            "predicted_label": "HOUSE",
            "confidence": 0.96,
            "is_known": True,
            "is_bimanual": True,
            "description": "Fingertips touching at angle forming roof shape (HOUSE)"
        }

    # 4. BOOK: Both open hands touching along pinky edges like an open book
    if h1_open and h2_open and d_pinkies < 0.16 and d_wrists < 0.25:
        return {
            "predicted_label": "BOOK",
            "confidence": 0.95,
            "is_known": True,
            "is_bimanual": True,
            "description": "Both open hands side by side like open pages (BOOK)"
        }

    # 5. TIME: Index finger of one hand pointing or tapping opposite wrist
    if (h1_index_only and dist(h1_index, h2_wrist) < 0.15) or (h2_index_only and dist(h2_index, h1_wrist) < 0.15):
        return {
            "predicted_label": "TIME",
            "confidence": 0.96,
            "is_known": True,
            "is_bimanual": True,
            "description": "Index finger pointing to opposite wrist watch (TIME)"
        }

    # 6. CLAP / APPLAUSE: Both open hands facing each other in close proximity
    if h1_open and h2_open and d_palms < 0.16:
        return {
            "predicted_label": "CLAP",
            "confidence": 0.94,
            "is_known": True,
            "is_bimanual": True,
            "description": "Both open hands facing together (CLAP / APPLAUSE)"
        }

    return None


def predict_multi_hands(hands_list, confidence_threshold=0.20):
    """
    Processes simultaneous multi-hand inputs.
    - If 2 hands form a unified bimanual gesture (NAMASTE, HELP, HOUSE, etc.), returns the unified sign.
    - Otherwise, classifies both hands concurrently and returns individual predictions.
    """
    if not hands_list:
        return {"predicted_label": "Unknown gesture", "confidence": 0.0, "is_known": False, "hands": []}

    if len(hands_list) == 1:
        single = hands_list[0]
        lms = single.get("landmarks", single)
        res = predict_gesture(lms, confidence_threshold=confidence_threshold)
        res["handedness"] = single.get("handedness", "Right")
        return res

    # 2 Hands detected: First test for unified bimanual gesture
    h1 = hands_list[0].get("landmarks", hands_list[0])
    h2 = hands_list[1].get("landmarks", hands_list[1])
    bimanual_result = predict_bimanual_gesture(h1, h2)

    if bimanual_result:
        bimanual_result["handedness"] = "Both Hands"
        # Also include normalized features of primary hand for DB logging
        bimanual_result["normalized_features"] = normalize_landmarks(h1)
        bimanual_result["model_id"] = _CACHED_MODEL_ID
        return bimanual_result

    # If not a unified bimanual sign, predict each hand independently
    p1 = predict_gesture(h1, confidence_threshold=confidence_threshold)
    p2 = predict_gesture(h2, confidence_threshold=confidence_threshold)

    h1_name = hands_list[0].get("handedness", "Right")
    h2_name = hands_list[1].get("handedness", "Left")

    # Combine concurrent labels: e.g. "HELLO + PEACE" or individual
    lbl1 = p1["predicted_label"]
    lbl2 = p2["predicted_label"]

    if lbl1 != "Unknown gesture" and lbl2 != "Unknown gesture":
        combined_label = f"{lbl1} + {lbl2}"
        avg_conf = round((p1["confidence"] + p2["confidence"]) / 2, 4)
    elif lbl1 != "Unknown gesture":
        combined_label = lbl1
        avg_conf = p1["confidence"]
    elif lbl2 != "Unknown gesture":
        combined_label = lbl2
        avg_conf = p2["confidence"]
    else:
        combined_label = "Unknown gesture"
        avg_conf = 0.0

    return {
        "predicted_label": combined_label,
        "confidence": avg_conf,
        "is_known": combined_label != "Unknown gesture",
        "handedness": "Both Hands",
        "hands_detail": [
            {"handedness": h1_name, "label": lbl1, "confidence": p1["confidence"]},
            {"handedness": h2_name, "label": lbl2, "confidence": p2["confidence"]}
        ],
        "normalized_features": p1["normalized_features"],
        "model_id": _CACHED_MODEL_ID
    }


def load_model():
    """Loads active model and label encoder from disk or caches them in memory."""
    global _CACHED_MODEL, _CACHED_ENCODER, _CACHED_MODEL_ID
    if _CACHED_MODEL is not None and _CACHED_ENCODER is not None:
        return _CACHED_MODEL, _CACHED_ENCODER, _CACHED_MODEL_ID

    if os.path.exists(MODEL_PATH) and os.path.exists(ENCODER_PATH):
        try:
            _CACHED_MODEL = joblib.load(MODEL_PATH)
            _CACHED_ENCODER = joblib.load(ENCODER_PATH)

            conn = database.get_db_connection()
            cur = conn.cursor()
            cur.execute("SELECT model_id FROM ML_Model ORDER BY model_id DESC LIMIT 1;")
            row = cur.fetchone()
            if row:
                _CACHED_MODEL_ID = row['model_id']
            conn.close()

            return _CACHED_MODEL, _CACHED_ENCODER, _CACHED_MODEL_ID
        except Exception as e:
            print(f"Error loading model from disk: {e}")

    return None, None, None


def predict_gesture(raw_landmarks, confidence_threshold=0.20):
    """
    Hybrid inference engine: Combines anatomical geometric rules with
    Random Forest / SVM classifier to provide robust, instantaneous sign prediction.
    """
    features = normalize_landmarks(raw_landmarks)
    model, encoder, model_id = load_model()

    # 1. Run Geometric Classifier
    geo_label, geo_conf = classify_geometric_gesture(features)

    # 2. Run Machine Learning Classifier
    ml_label = None
    ml_conf = 0.0

    if model is not None and encoder is not None:
        X = np.array(features).reshape(1, -1)
        try:
            if hasattr(model, "predict_proba"):
                probs = model.predict_proba(X)[0]
                max_idx = np.argmax(probs)
                ml_conf = float(probs[max_idx])
                ml_label = encoder.inverse_transform([max_idx])[0]
            else:
                pred_idx = model.predict(X)[0]
                ml_conf = 0.85
                ml_label = encoder.inverse_transform([pred_idx])[0]
        except Exception as e:
            print(f"ML inference error: {e}")

    # 3. Hybrid Arbitration Logic
    if geo_label:
        final_label = geo_label
        final_conf = geo_conf
        if ml_label == geo_label:
            final_conf = min(0.99, geo_conf + 0.03)
        is_known = True
    elif ml_label and ml_conf >= confidence_threshold:
        final_label = ml_label
        final_conf = round(ml_conf, 4)
        is_known = True
    else:
        final_label = ml_label if (ml_label and ml_conf > 0.15) else "Unknown gesture"
        final_conf = round(ml_conf, 4)
        is_known = final_label != "Unknown gesture"

    return {
        "predicted_label": final_label,
        "raw_label": ml_label or geo_label or "Unknown gesture",
        "confidence": final_conf,
        "is_known": is_known,
        "normalized_features": features,
        "model_id": model_id
    }


def train_and_evaluate(algorithm="Random Forest", dataset_path=None):
    """
    Trains classifier on normalized landmark dataset, evaluates test accuracy,
    and updates active model artifacts.
    """
    global _CACHED_MODEL, _CACHED_ENCODER, _CACHED_MODEL_ID

    csv_path = dataset_path or DATASET_CSV
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Dataset CSV not found at {csv_path}.")

    df = pd.read_csv(csv_path)
    feature_cols = [c for c in df.columns if c != "label"]
    X = df[feature_cols].values
    y = df["label"].values

    encoder = LabelEncoder()
    y_encoded = encoder.fit_transform(y)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y_encoded, test_size=0.20, random_state=42, stratify=y_encoded
    )

    if algorithm == "Random Forest":
        model = RandomForestClassifier(n_estimators=120, max_depth=16, random_state=42)
    elif algorithm == "SVM":
        model = SVC(kernel="rbf", C=5.0, probability=True, random_state=42)
    elif algorithm == "KNN":
        model = KNeighborsClassifier(n_neighbors=5, weights="distance")
    else:
        model = RandomForestClassifier(n_estimators=100, random_state=42)

    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    prec, rec, f1, _ = precision_recall_fscore_support(y_test, y_pred, average="weighted", zero_division=0)
    cm = confusion_matrix(y_test, y_pred).tolist()
    labels = encoder.classes_.tolist()

    joblib.dump(model, MODEL_PATH, compress=3)
    joblib.dump(encoder, ENCODER_PATH)

    metrics = {
        "algorithm": algorithm,
        "accuracy": round(float(acc), 4),
        "precision": round(float(prec), 4),
        "recall": round(float(rec), 4),
        "f1_score": round(float(f1), 4),
        "total_samples": len(df),
        "train_samples": len(X_train),
        "test_samples": len(X_test),
        "labels": labels,
        "confusion_matrix": cm,
        "timestamp": datetime.now().isoformat()
    }

    with open(METRICS_PATH, "w") as f:
        json.dump(metrics, f, indent=2)

    conn = database.get_db_connection()
    cur = conn.cursor()
    version_str = f"v{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    cur.execute("""
        INSERT INTO ML_Model (name, algorithm, version, accuracy, model_path)
        VALUES (?, ?, ?, ?, ?)
    """, (f"SignGestureClassifier-{algorithm}", algorithm, version_str, acc, MODEL_PATH))
    new_model_id = cur.lastrowid
    conn.commit()
    conn.close()

    _CACHED_MODEL = model
    _CACHED_ENCODER = encoder
    _CACHED_MODEL_ID = new_model_id

    return metrics


def get_model_info():
    if os.path.exists(METRICS_PATH):
        try:
            with open(METRICS_PATH, "r") as f:
                return json.load(f)
        except Exception:
            pass
    return None
