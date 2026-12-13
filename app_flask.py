"""
Sign Language Recognition System - Flask Web Application Alternative
MCA Final Year Project (IGNOU MCSP-232)

Compatible with the same database, ML pipeline, and static frontend.
Run using: python app_flask.py
"""

import os
import json
import csv
from datetime import datetime
from flask import Flask, request, jsonify, send_from_directory, redirect
import database
import ml_pipeline

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
STATIC_DIR = os.path.join(BASE_DIR, "static")
DATA_DIR = os.path.join(BASE_DIR, "data")
DATASET_CSV = os.path.join(DATA_DIR, "dataset.csv")

app = Flask(__name__, static_folder=STATIC_DIR, static_url_path="/static")
app.secret_key = "sign_lang_mcsp232_flask_secret_key"


@app.before_request
def setup():
    if not hasattr(app, "_db_initialized"):
        database.init_db()
        ml_pipeline.load_model()
        app._db_initialized = True


# Frontend Pages
@app.route("/")
def index():
    return send_from_directory(STATIC_DIR, "index.html")


@app.route("/dictionary")
def dictionary():
    return send_from_directory(STATIC_DIR, "dictionary.html")


@app.route("/trainer")
def trainer():
    return send_from_directory(STATIC_DIR, "trainer.html")


@app.route("/history")
def history():
    return send_from_directory(STATIC_DIR, "history.html")


@app.route("/analytics")
def analytics():
    return send_from_directory(STATIC_DIR, "analytics.html")


@app.route("/login")
def login():
    return send_from_directory(STATIC_DIR, "login.html")


@app.route("/register")
def register():
    return send_from_directory(STATIC_DIR, "register.html")


# API Endpoints
@app.route("/api/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json(force=True)
        raw_lms = data.get("landmarks", [])
        handedness = data.get("handedness", "Right")
        user_id = data.get("user_id", 2)
        text_spoken = data.get("text_spoken", True)
        conf_thresh = data.get("confidence_threshold", 0.40)

        result = ml_pipeline.predict_gesture(raw_lms, confidence_threshold=conf_thresh)

        pred_id = None
        if result.get("normalized_features"):
            pred_id = database.log_prediction_transaction(
                user_id=user_id,
                handedness=handedness,
                landmarks_63=result["normalized_features"],
                model_id=result.get("model_id"),
                predicted_label=result["predicted_label"],
                confidence=result["confidence"],
                text_spoken=text_spoken
            )
        result["prediction_id"] = pred_id
        return jsonify(result)
    except Exception as e:
        return jsonify({"error": str(e), "predicted_label": "Unknown gesture", "confidence": 0.0}), 500


@app.route("/api/gestures", methods=["GET"])
def get_gestures():
    conn = database.get_db_connection()
    cur = conn.cursor()
    cur.execute("SELECT gesture_id, label, description, category, example_image_path FROM Gesture ORDER BY category, label;")
    rows = cur.fetchall()
    conn.close()
    return jsonify([dict(r) for r in rows])


@app.route("/api/collect", methods=["POST"])
def collect_samples():
    data = request.get_json(force=True)
    label = data.get("label", "").strip().upper()
    samples = data.get("samples", [])
    if not label or not samples:
        return jsonify({"error": "Label and samples required"}), 400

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

    conn = database.get_db_connection()
    cur = conn.cursor()
    cur.execute("INSERT OR IGNORE INTO Gesture (label, description, category) VALUES (?, ?, 'Custom')",
                (label, f"Custom user-collected sign for {label}"))
    conn.commit()
    conn.close()

    return jsonify({"status": "success", "label": label, "count_added": len(samples)})


@app.route("/api/train", methods=["POST"])
def train():
    data = request.get_json(force=True) or {}
    algo = data.get("algorithm", "Random Forest")
    try:
        metrics = ml_pipeline.train_and_evaluate(algorithm=algo)
        return jsonify({"status": "success", "metrics": metrics})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/model/info", methods=["GET"])
def model_info():
    info = ml_pipeline.get_model_info()
    return jsonify(info or {"status": "empty"})


@app.route("/api/history", methods=["GET"])
def history_api():
    limit = int(request.args.get("limit", 50))
    user_id = request.args.get("user_id", type=int)
    rows = database.get_recent_history(limit=limit, user_id=user_id)
    return jsonify(rows)


@app.route("/api/stats", methods=["GET"])
def stats_api():
    conn = database.get_db_connection()
    cur = conn.cursor()
    cur.execute("SELECT COUNT(*) FROM Gesture;")
    tot_g = cur.fetchone()[0]
    cur.execute("SELECT COUNT(*) FROM Prediction;")
    tot_p = cur.fetchone()[0]
    cur.execute("SELECT COUNT(*) FROM User;")
    tot_u = cur.fetchone()[0]
    cur.execute("SELECT accuracy, algorithm FROM ML_Model ORDER BY model_id DESC LIMIT 1;")
    last_m = cur.fetchone()
    conn.close()

    return jsonify({
        "total_gestures": tot_g,
        "total_predictions": tot_p,
        "total_users": tot_u,
        "model_accuracy": round(last_m["accuracy"] * 100, 2) if last_m else 0.0,
        "active_algorithm": last_m["algorithm"] if last_m else "None"
    })


@app.route("/api/auth/login", methods=["POST"])
def login_api():
    data = request.get_json(force=True) or {}
    identifier = (data.get("username") or "").strip()
    password = data.get("password") or ""

    if not identifier or not password:
        return jsonify({"detail": "Username and password are required.", "error": "Username and password are required."}), 400

    conn = database.get_db_connection()
    cur = conn.cursor()
    cur.execute(
        "SELECT user_id, username, email, password_hash, role, status FROM User WHERE username = ? OR email = ?;",
        (identifier, identifier)
    )
    user = cur.fetchone()
    conn.close()

    if not user or not database.verify_password(password, user["password_hash"]):
        return jsonify({"detail": "Invalid username/email or password.", "error": "Invalid credentials"}), 401

    if user["status"] != "Active":
        return jsonify({"detail": "Account is inactive.", "error": "Account is inactive."}), 403

    return jsonify({
        "status": "success",
        "user": {
            "user_id": user["user_id"],
            "username": user["username"],
            "email": user["email"],
            "role": user["role"]
        }
    })


@app.route("/api/auth/register", methods=["POST"])
def register_api():
    data = request.get_json(force=True) or {}
    username = (data.get("username") or "").strip()
    email = (data.get("email") or "").strip().lower()
    password = data.get("password") or ""

    if len(username) < 3:
        return jsonify({"detail": "Username must be at least 3 characters long."}), 400
    if "@" not in email or "." not in email.split("@")[-1]:
        return jsonify({"detail": "Please enter a valid email address."}), 400
    if len(password) < 6:
        return jsonify({"detail": "Password must be at least 6 characters long."}), 400

    conn = database.get_db_connection()
    cur = conn.cursor()
    try:
        cur.execute("SELECT user_id FROM User WHERE username = ? OR email = ?;", (username, email))
        if cur.fetchone():
            return jsonify({"detail": "Username or email already exists."}), 400

        cur.execute("""
            INSERT INTO User (username, email, password_hash, role, status)
            VALUES (?, ?, ?, 'User', 'Active')
        """, (username, email, database.hash_password(password)))
        new_id = cur.lastrowid
        conn.commit()
        return jsonify({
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
    except Exception:
        conn.rollback()
        return jsonify({"detail": "Could not register user."}), 400
    finally:
        conn.close()


@app.route("/api/auth/user/<int:user_id>", methods=["GET"])
def get_auth_user(user_id):
    conn = database.get_db_connection()
    cur = conn.cursor()
    cur.execute("SELECT user_id, username, email, role, status FROM User WHERE user_id = ?;", (user_id,))
    user = cur.fetchone()
    conn.close()
    if not user or user["status"] != "Active":
        return jsonify({"detail": "User not found."}), 404
    return jsonify({
        "user": {
            "user_id": user["user_id"],
            "username": user["username"],
            "email": user["email"],
            "role": user["role"]
        }
    })


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8000, debug=True)
