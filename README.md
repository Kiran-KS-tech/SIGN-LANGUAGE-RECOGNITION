# Sign Language Recognition System

**MCA Final-Year Project (IGNOU MCSP-232)**  
*Domain:* Artificial Intelligence, Computer Vision, Assistive Technology & Human-Computer Interaction (HCI)

---

## 1. Overview & Problem Statement

The **Sign Language Recognition System** is a real-time assistive web application designed to bridge communication gaps for individuals with hearing and speech impairments. By utilizing computer vision and machine learning, the system captures hand gestures directly through an ordinary web camera, detects 21 key anatomical landmarks, extracts scale- and translation-invariant spatial features, and translates them instantaneously into text and natural spoken audio—without requiring expensive specialized hardware or human interpreters.

### Key Capabilities
- **Webcam-Only & Low-Cost**: Runs directly in modern web browsers (Chrome, Edge, Firefox) without hardware sensor gloves.
- **21 3D Landmarks**: Captures 63 coordinate values per frame ($x, y, z$) using MediaPipe Hands.
- **Invariant Feature Normalization**: Translates coordinates relative to the wrist ($L_0$) and scales by hand geometry to ensure consistent recognition regardless of camera distance or hand size.
- **Real-Time Speech Synthesis**: Converts recognized signs and multi-sign phrases into speech via the Web Speech API and backend audit loggers.
- **Interactive Dataset Collection Studio**: Record custom sign gestures directly through your webcam and retrain scikit-learn models (Random Forest, SVM, KNN) on the fly.
- **Relational Auditing Database**: Complete 10-table SQLite schema tracking users, detections, landmarks, feature vectors, predictions, and speech outputs.

---

## 2. System Architecture & Pipeline

```mermaid
flowchart LR
    A[Webcam Feed] --> B[MediaPipe Hands 21 Landmarks]
    B --> C[Wrist Translation & Scale Normalization]
    C --> D[63-D Feature Vector]
    D --> E[Scikit-Learn Classifier Random Forest / SVM]
    E --> F[Temporal Smoothing Window]
    F --> G[Text Display & Sentence Builder]
    G --> H[Speech Synthesis Web Speech API]
    E -.-> I[(10-Table SQLite DB)]
```

---

## 3. Database Schema (`db_sign_lang_recog_sys.db`)

The system implements the 10 relational tables specified in Section 8 of the project requirements:

1. **`User`**: `user_id`, `username`, `email`, `password_hash`, `role` (Admin/User), `created_at`, `status`.
2. **`Gesture_Record`**: `record_id`, `user_id`, `timestamp`, `source_type` (Webcam/Synthetic), `image_path`.
3. **`Detection`**: `detection_id`, `record_id`, `hand_detected`, `detection_time`, `handedness` (Right/Left).
4. **`Landmark`**: `landmark_id`, `detection_id`, `landmark_index` (0–20), `x`, `y`, `z`, `visibility`.
5. **`Feature_Vector`**: `feature_id`, `detection_id`, `feature_data` (JSON array of 63 values), `created_at`.
6. **`ML_Model`**: `model_id`, `name`, `algorithm`, `version`, `trained_on`, `accuracy`, `model_path`.
7. **`Prediction`**: `prediction_id`, `feature_id`, `model_id`, `predicted_label`, `confidence_score`, `prediction_time`.
8. **`Gesture`**: `gesture_id`, `label`, `description`, `category` (Alphabet, Number, Word), `example_image_path`.
9. **`Text_Output`**: `text_output_id`, `prediction_id`, `text`, `created_at`.
10. **`Speech_Output`**: `speech_output_id`, `text_output_id`, `audio_path`, `created_at`.

---

## 4. Project Directory Structure

```text
c:\Users\Netcom\Desktop\Bismitha\
│
├── app.py                     # Main FastAPI server & REST API endpoints
├── app_flask.py               # Alternative Flask server implementation
├── database.py                # Database connection, 10-table schema & CRUD logging
├── ml_pipeline.py             # Feature normalization, inference & model evaluation
├── seed_dataset.py            # Generates baseline dataset & trains initial classifiers
├── run.py                     # Master execution runner script
│
├── data/
│   └── dataset.csv            # 63-D normalized landmark dataset
├── models/
│   ├── gesture_model.joblib   # Trained Scikit-Learn classifier
│   ├── label_encoder.joblib   # Class label encoder
│   └── model_metrics.json     # Accuracy, precision, recall & confusion matrix
│
├── static/
│   ├── css/
│   │   └── style.css          # Modern accessible dark/light stylesheet
│   ├── js/
│   │   ├── camera.js          # Webcam capture & MediaPipe hand tracker
│   │   ├── recognition.js     # Live prediction loop, smoothing & TTS
│   │   └── trainer.js         # In-browser sample recording & model trainer
│   ├── index.html             # Live recognition & sentence builder page
│   ├── dictionary.html        # Gesture reference library
│   ├── trainer.html           # In-browser dataset collection & trainer studio
│   ├── history.html           # Prediction & speech audit log with CSV export
│   ├── analytics.html         # Confusion matrix & classification metrics
│   ├── login.html             # User login
│   └── register.html          # User registration
│
├── requirements.txt           # Python dependencies
├── render.yaml                # Render cloud deployment config
├── Procfile                   # Cloud process definition
└── README.md                  # Project documentation
```

---

## 5. Quick Start (Running Locally)

### Step 1: Run the Application
Open a terminal in the project directory and execute:
```bash
python run.py
```
This script will automatically:
1. Verify and initialize the SQLite database (`db_sign_lang_recog_sys.db`).
2. Verify or train the initial machine learning model (`models/gesture_model.joblib`).
3. Start the high-performance web server on `http://localhost:8000`.

### Step 2: Open in Your Browser
- **Live Recognition & Speech Assistant**: [http://localhost:8000](http://localhost:8000)
- **Gesture Dictionary**: [http://localhost:8000/dictionary](http://localhost:8000/dictionary)
- **Data Collection & Model Trainer**: [http://localhost:8000/trainer](http://localhost:8000/trainer)
- **Prediction History**: [http://localhost:8000/history](http://localhost:8000/history)
- **Model Analytics & Confusion Matrix**: [http://localhost:8000/analytics](http://localhost:8000/analytics)
- **Interactive OpenAPI / Swagger Documentation**: [http://localhost:8000/docs](http://localhost:8000/docs)

---

## 6. Default Demo Credentials

| Role | Username | Password | Privileges |
| :--- | :--- | :--- | :--- |
| **Admin** | `admin` | `admin123` | Full access to dataset retraining, model deployment, and logs |
| **Student** | `student` | `student123` | Real-time recognition, sentence builder, personal history |

---

## 7. Cloud Deployment (Render)

The project includes pre-configured deployment files (`render.yaml` and `Procfile`):
1. Push this repository to GitHub or GitLab.
2. In [Render Dashboard](https://dashboard.render.com), click **New +** &rarr; **Web Service**.
3. Select your repository.
4. Set Build Command: `pip install -r requirements.txt && python seed_dataset.py`
5. Set Start Command: `uvicorn app:app --host 0.0.0.0 --port $PORT`
6. Deploy!
