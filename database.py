"""
Database Management Module for Sign Language Recognition System
MCA Final Year Project (IGNOU MCSP-232)
Database Name: db_sign_lang_recog_sys.db

Implements 10 tables:
1. User
2. Gesture_Record
3. Detection
4. Landmark
5. Feature_Vector
6. ML_Model
7. Prediction
8. Gesture
9. Text_Output
10. Speech_Output
"""

import sqlite3
import hashlib
import os
import shutil
import json
from datetime import datetime

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ORIGINAL_DB_PATH = os.path.join(BASE_DIR, "db_sign_lang_recog_sys.db")

# Vercel Serverless read-only filesystem handling
if os.environ.get("VERCEL"):
    DB_PATH = "/tmp/db_sign_lang_recog_sys.db"
    if not os.path.exists(DB_PATH) and os.path.exists(ORIGINAL_DB_PATH):
        try:
            shutil.copy2(ORIGINAL_DB_PATH, DB_PATH)
        except Exception as e:
            print(f"Warning: Could not copy initial DB to /tmp: {e}")
else:
    DB_PATH = ORIGINAL_DB_PATH


def get_db_connection():
    """Returns a SQLite connection with foreign key support enabled."""
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


def hash_password(password: str) -> str:
    """Hashes a password using PBKDF2 HMAC SHA-256 with a fixed salt."""
    salt = b"sign_lang_sys_mcsp232_salt"
    pwd_hash = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, 100000)
    return pwd_hash.hex()


def verify_password(plain_password: str, hashed_password: str) -> bool:
    """Verifies a plain password against the stored hash."""
    return hash_password(plain_password) == hashed_password


def init_db():
    """Initializes the database schema and seeds initial data."""
    conn = get_db_connection()
    cursor = conn.cursor()

    # 1. User table
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS User (
        user_id INTEGER PRIMARY KEY AUTOINCREMENT,
        username TEXT UNIQUE NOT NULL,
        email TEXT UNIQUE NOT NULL,
        password_hash TEXT NOT NULL,
        role TEXT NOT NULL DEFAULT 'User', -- 'Admin' or 'User'
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
        status TEXT NOT NULL DEFAULT 'Active'
    );
    """)

    # 2. Gesture_Record table
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS Gesture_Record (
        record_id INTEGER PRIMARY KEY AUTOINCREMENT,
        user_id INTEGER,
        timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
        source_type TEXT NOT NULL DEFAULT 'Webcam', -- 'Webcam', 'Upload', 'Synthetic'
        image_path TEXT,
        FOREIGN KEY (user_id) REFERENCES User (user_id) ON DELETE SET NULL
    );
    """)

    # 3. Detection table
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS Detection (
        detection_id INTEGER PRIMARY KEY AUTOINCREMENT,
        record_id INTEGER NOT NULL,
        hand_detected INTEGER NOT NULL DEFAULT 1,
        detection_time REAL NOT NULL,
        handedness TEXT DEFAULT 'Right', -- 'Right', 'Left'
        FOREIGN KEY (record_id) REFERENCES Gesture_Record (record_id) ON DELETE CASCADE
    );
    """)

    # 4. Landmark table
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS Landmark (
        landmark_id INTEGER PRIMARY KEY AUTOINCREMENT,
        detection_id INTEGER NOT NULL,
        landmark_index INTEGER NOT NULL,
        x REAL NOT NULL,
        y REAL NOT NULL,
        z REAL NOT NULL,
        visibility REAL DEFAULT 1.0,
        FOREIGN KEY (detection_id) REFERENCES Detection (detection_id) ON DELETE CASCADE
    );
    """)

    # 5. Feature_Vector table
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS Feature_Vector (
        feature_id INTEGER PRIMARY KEY AUTOINCREMENT,
        detection_id INTEGER NOT NULL,
        feature_data TEXT NOT NULL, -- JSON array of 63 normalized coordinates
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
        FOREIGN KEY (detection_id) REFERENCES Detection (detection_id) ON DELETE CASCADE
    );
    """)

    # 6. ML_Model table
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS ML_Model (
        model_id INTEGER PRIMARY KEY AUTOINCREMENT,
        name TEXT NOT NULL,
        algorithm TEXT NOT NULL, -- 'Random Forest', 'SVM', 'KNN'
        version TEXT NOT NULL,
        trained_on TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
        accuracy REAL NOT NULL,
        model_path TEXT NOT NULL
    );
    """)

    # 7. Prediction table
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS Prediction (
        prediction_id INTEGER PRIMARY KEY AUTOINCREMENT,
        feature_id INTEGER NOT NULL,
        model_id INTEGER,
        predicted_label TEXT NOT NULL,
        confidence_score REAL NOT NULL,
        prediction_time REAL NOT NULL,
        FOREIGN KEY (feature_id) REFERENCES Feature_Vector (feature_id) ON DELETE CASCADE,
        FOREIGN KEY (model_id) REFERENCES ML_Model (model_id) ON DELETE SET NULL
    );
    """)

    # 8. Gesture table (Vocabulary catalog)
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS Gesture (
        gesture_id INTEGER PRIMARY KEY AUTOINCREMENT,
        label TEXT UNIQUE NOT NULL,
        description TEXT,
        category TEXT NOT NULL, -- 'Alphabet', 'Number', 'Word', 'Common'
        example_image_path TEXT
    );
    """)

    # 9. Text_Output table
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS Text_Output (
        text_output_id INTEGER PRIMARY KEY AUTOINCREMENT,
        prediction_id INTEGER NOT NULL,
        text TEXT NOT NULL,
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
        FOREIGN KEY (prediction_id) REFERENCES Prediction (prediction_id) ON DELETE CASCADE
    );
    """)

    # 10. Speech_Output table
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS Speech_Output (
        speech_output_id INTEGER PRIMARY KEY AUTOINCREMENT,
        text_output_id INTEGER NOT NULL,
        audio_path TEXT, -- Optional stored audio path or 'Browser-TTS'
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
        FOREIGN KEY (text_output_id) REFERENCES Text_Output (text_output_id) ON DELETE CASCADE
    );
    """)

    conn.commit()

    # Seed Default Users if not present
    cursor.execute("SELECT COUNT(*) FROM User;")
    if cursor.fetchone()[0] == 0:
        cursor.execute("""
            INSERT INTO User (username, email, password_hash, role, status)
            VALUES (?, ?, ?, ?, ?)
        """, ("admin", "admin@signassist.org", hash_password("admin123"), "Admin", "Active"))

        cursor.execute("""
            INSERT INTO User (username, email, password_hash, role, status)
            VALUES (?, ?, ?, ?, ?)
        """, ("student", "student@ignou.ac.in", hash_password("student123"), "User", "Active"))
        conn.commit()
        print("Default users seeded: admin/admin123, student/student123")

    # Seed Default Gestures catalog
    seed_gestures(conn)

    conn.close()
    print("Database db_sign_lang_recog_sys.db initialized successfully.")


def seed_gestures(conn):
    """Populates the Gesture catalog table with alphabets, numbers, and common words."""
    gestures_data = [
        # Alphabets
        ("A", "Closed fist with thumb upright against index finger side", "Alphabet"),
        ("B", "Flat open hand, 4 fingers straight up, thumb crossed over palm", "Alphabet"),
        ("C", "Curved fingers and thumb forming the letter 'C' shape", "Alphabet"),
        ("D", "Index finger pointing up, thumb touching middle finger tip to form loop", "Alphabet"),
        ("E", "All fingertips curled down touching thumb tip tightly", "Alphabet"),
        ("F", "Index and thumb tips touching in circle, middle, ring, pinky upright", "Alphabet"),
        ("G", "Index finger pointing horizontally, thumb parallel to it", "Alphabet"),
        ("H", "Index and middle fingers extended horizontally together", "Alphabet"),
        ("I", "Pinky finger standing straight up, all other fingers closed", "Alphabet"),
        ("K", "Index pointing up, middle finger angled forward, thumb between them", "Alphabet"),
        ("L", "Index finger pointing up, thumb extended sideways forming 'L'", "Alphabet"),
        ("M", "Three fingers folded over the tucked thumb", "Alphabet"),
        ("N", "Two fingers folded over the tucked thumb", "Alphabet"),
        ("O", "All fingers and thumb curved to form an 'O' circle", "Alphabet"),
        ("P", "Downward pointing 'K' handshape", "Alphabet"),
        ("Q", "Downward pointing 'G' handshape", "Alphabet"),
        ("R", "Index and middle fingers crossed tightly", "Alphabet"),
        ("S", "Fist with thumb wrapped across the front of all fingers", "Alphabet"),
        ("T", "Fist with thumb inserted between index and middle fingers", "Alphabet"),
        ("U", "Index and middle fingers held together straight up", "Alphabet"),
        ("V", "Index and middle fingers spread in a 'V' peace shape", "Alphabet"),
        ("W", "Index, middle, and ring fingers spread upwards", "Alphabet"),
        ("X", "Index finger hooked/bent like a question mark", "Alphabet"),
        ("Y", "Thumb and pinky extended, middle three fingers folded", "Alphabet"),

        # Numbers
        ("0", "Fingers forming an oval shape like zero", "Number"),
        ("1", "Index finger upright, other fingers closed", "Number"),
        ("2", "Index and middle fingers upright in a V shape", "Number"),
        ("3", "Thumb, index, and middle fingers extended upright", "Number"),
        ("4", "Four fingers extended upright, thumb tucked in palm", "Number"),
        ("5", "All five fingers fully spread and extended", "Number"),
        ("6", "Pinky touching thumb, index, middle, ring upright", "Number"),
        ("7", "Ring finger touching thumb, other three upright", "Number"),
        ("8", "Middle finger touching thumb, index, ring, pinky upright", "Number"),
        ("9", "Index finger touching thumb, middle, ring, pinky upright", "Number"),

        # Common Words / Phrases
        ("HELLO", "Open palm facing forward, fingers upright and relaxed", "Word"),
        ("THANK YOU", "Flat hand with fingers touching chin/chest moving outward", "Word"),
        ("YES", "Fist bobbing slightly up and down or 'S' handshape", "Word"),
        ("NO", "Index and middle finger snap down onto the thumb", "Word"),
        ("HELP", "Thumbs up resting on flat base palm", "Word"),
        ("PLEASE", "Flat open hand rotated in circular motion over chest", "Word"),
        ("I LOVE YOU", "Pinky, index finger, and thumb extended simultaneously", "Word"),
        ("PEACE", "Index and middle fingers forming a wide V victory sign", "Word"),
        ("OKAY", "Thumb and index finger form circle, other 3 fingers extended", "Word"),
        ("STOP", "Vertical open hand chopping down onto flat horizontal palm", "Word"),

        # Two-Handed (Bimanual) Signs
        ("NAMASTE", "Both palms pressed flat together pointing upright (Greeting / Please)", "Two-Handed"),
        ("HOUSE", "Fingertips of both angled hands touching at top forming a triangular roof", "Two-Handed"),
        ("BOOK", "Both palms open side by side touching at pinky edges like an open book", "Two-Handed"),
        ("TIME", "Index finger of dominant hand pointing or tapping opposite wrist watch area", "Two-Handed"),
        ("CLAP", "Both open hands clapping together facing each other (Applause / Praise)", "Two-Handed"),
    ]

    cursor = conn.cursor()
    for label, desc, category in gestures_data:
        cursor.execute("""
            INSERT OR IGNORE INTO Gesture (label, description, category, example_image_path)
            VALUES (?, ?, ?, ?)
        """, (label, desc, category, f"/static/images/gestures/{label}.svg"))
    conn.commit()


def log_prediction_transaction(user_id, handedness, landmarks_63, model_id, predicted_label, confidence, text_spoken=True):
    """
    Atomically logs a complete prediction cycle across tables:
    Gesture_Record -> Detection -> Feature_Vector -> Prediction -> Text_Output -> Speech_Output
    """
    conn = get_db_connection()
    cursor = conn.cursor()
    try:
        # 1. Gesture_Record
        cursor.execute("""
            INSERT INTO Gesture_Record (user_id, source_type)
            VALUES (?, 'Webcam')
        """, (user_id,))
        record_id = cursor.lastrowid

        # 2. Detection
        cursor.execute("""
            INSERT INTO Detection (record_id, hand_detected, detection_time, handedness)
            VALUES (?, 1, ?, ?)
        """, (record_id, datetime.now().timestamp(), handedness))
        detection_id = cursor.lastrowid

        # 3. Feature_Vector
        feature_json = json.dumps(landmarks_63)
        cursor.execute("""
            INSERT INTO Feature_Vector (detection_id, feature_data)
            VALUES (?, ?)
        """, (detection_id, feature_json))
        feature_id = cursor.lastrowid

        # 4. Prediction
        cursor.execute("""
            INSERT INTO Prediction (feature_id, model_id, predicted_label, confidence_score, prediction_time)
            VALUES (?, ?, ?, ?, ?)
        """, (feature_id, model_id, predicted_label, confidence, datetime.now().timestamp()))
        prediction_id = cursor.lastrowid

        # 5. Text_Output
        cursor.execute("""
            INSERT INTO Text_Output (prediction_id, text)
            VALUES (?, ?)
        """, (prediction_id, predicted_label))
        text_output_id = cursor.lastrowid

        # 6. Speech_Output
        speech_tag = "Browser-WebSpeechAPI" if text_spoken else "Muted"
        cursor.execute("""
            INSERT INTO Speech_Output (text_output_id, audio_path)
            VALUES (?, ?)
        """, (text_output_id, speech_tag))

        conn.commit()
        return prediction_id
    except Exception as e:
        conn.rollback()
        print(f"Error logging prediction transaction: {e}")
        return None
    finally:
        conn.close()


def get_recent_history(limit=50, user_id=None):
    """Fetches recent recognized gestures with timestamps and confidence."""
    conn = get_db_connection()
    cursor = conn.cursor()
    query = """
        SELECT 
            p.prediction_id,
            p.predicted_label,
            p.confidence_score,
            t.created_at,
            d.handedness,
            u.username,
            s.audio_path
        FROM Prediction p
        JOIN Feature_Vector f ON p.feature_id = f.feature_id
        JOIN Detection d ON f.detection_id = d.detection_id
        JOIN Gesture_Record gr ON d.record_id = gr.record_id
        LEFT JOIN User u ON gr.user_id = u.user_id
        JOIN Text_Output t ON t.prediction_id = p.prediction_id
        LEFT JOIN Speech_Output s ON s.text_output_id = t.text_output_id
    """
    params = []
    if user_id is not None:
        query += " WHERE gr.user_id = ?"
        params.append(user_id)
    query += " ORDER BY t.created_at DESC LIMIT ?"
    params.append(limit)
    cursor.execute(query, tuple(params))
    rows = cursor.fetchall()
    conn.close()
    return [dict(row) for row in rows]


if __name__ == "__main__":
    init_db()
