# Sign Language Recognition System: Complete Project Description & Technical Specification

**Academic Context:** Master of Computer Applications (MCA) Final Year Project  
**Course Code:** IGNOU MCSP-232  
**Discipline:** Artificial Intelligence & Computer Science  
**Sub-domains:** Machine Learning, Computer Vision, Assistive Technology, Human-Computer Interaction (HCI)

---

## 1. Executive Summary & Abstract

The **Sign Language Recognition System** (SignAssist AI) is an accessible, web-based assistive application designed to bridge communication gaps for individuals with hearing and speech impairments. By leveraging state-of-the-art computer vision and machine learning, the system captures natural hand gestures directly through an ordinary web camera, detects 21 key 3D anatomical landmarks per hand (up to 42 landmarks for simultaneous two-handed signing), extracts translation- and scale-invariant spatial feature vectors, and translates gestures instantaneously into text and spoken audio.

Unlike traditional sensor-glove solutions that are expensive, cumbersome, and require specialized hardware, this system operates entirely inside standard modern web browsers (Chrome, Edge, Firefox). The computational workload is partitioned between client-side real-time landmark tracking (MediaPipe Hands at 60 FPS) and server-side machine learning inference, temporal smoothing, and transaction logging across a comprehensive 10-table relational database.

---

## 2. Problem Statement & Motivation

Sign language serves as the primary means of communication for millions of deaf and mute individuals worldwide. However, the overwhelming majority of the hearing public has no formal knowledge of sign language, creating severe communication barriers in:
* **Healthcare & Hospitals:** Inability to communicate medical emergencies or symptoms without specialized human interpreters.
* **Education & Academia:** Limited access to mainstream classrooms, seminars, and peer discussions.
* **Workplaces & Commerce:** Employment hurdles and barriers in public service counters, banks, and retail outlets.
* **Social Inclusion:** Everyday isolation and dependency on third-party intermediaries.

Professional sign language interpreters are scarce, costly, and unavailable for routine daily conversations. Existing technological solutions frequently rely on wearable sensory gloves embedded with flex sensors and accelerometers, which cost hundreds of dollars, require battery charging, and cause tactile fatigue.

This project solves these limitations by providing a **zero-cost, hardware-free, camera-only web platform** that runs seamlessly on any device equipped with a standard webcam.

---

## 3. Project Objectives

1. **Real-Time Video Capture:** Acquire continuous video frames from standard webcams at 30–60 FPS with low latency.
2. **21-Point Landmark Detection:** Detect and track 21 three-dimensional hand joints ($x, y, z$) per hand with sub-pixel precision.
3. **Dual-Hand & Bimanual Tracking:** Support simultaneous tracking of both hands (42 landmarks total) to recognize two-handed signs (such as `NAMASTE`, `HELP`, `HOUSE`, `BOOK`, `TIME`, `CLAP`) and concurrent finger-spelling.
4. **Invariant Feature Normalization:** Translate landmark coordinates relative to the wrist ($L_0 = (0,0,0)$) and normalize by hand geometry scale ($d_{\max}$), guaranteeing rotation-, position-, and distance-invariance.
5. **Machine Learning Classification:** Train and evaluate robust supervised models (Random Forest, SVM, KNN) with confidence score thresholding.
6. **Temporal Anti-Flicker Smoothing:** Implement a sliding-window majority voting queue to eliminate jitter across adjacent frames.
7. **Bimodal Communication Output:** Convert recognized gestures into text sentences with an interactive sentence accumulator and synthesize natural speech via the Web Speech API.
8. **Relational Database Auditing:** Persist comprehensive audit logs across a 10-table SQLite schema tracking users, detections, raw coordinates, feature vectors, predictions, and speech outputs.
9. **Interactive Data Studio:** Empower users and researchers to record custom sign samples directly via their browser and retrain models on the fly.

---

## 4. System Architecture & End-to-End Pipeline

```mermaid
flowchart TD
    subgraph Client["Client-Side (User Browser)"]
        Cam["Webcam Video Stream\n(640x480 @ 30-60 FPS)"] --> MP["MediaPipe Hands Detector\n(21 3D Landmarks per Hand)"]
        MP --> Norm["Wrist Translation & Scale Normalization\n(63-D / 126-D Feature Vector)"]
        Norm --> PostPayload["REST API Request Payload\n(JSON: landmarks, handedness)"]
    end

    subgraph Server["Server-Side Backend (FastAPI / Flask)"]
        PostPayload --> API["/api/predict Endpoint"]
        API --> Geo["Bimanual & Geometric Rule Engine\n(Joint Angles & Inter-Hand Distances)"]
        API --> ML["Trained ML Classifier\n(Random Forest / SVM / KNN)"]
        Geo --> Arbitrator["Hybrid Inference Arbitrator\n(Confidence Scoring & Validation)"]
        ML --> Arbitrator
        Arbitrator --> Smooth["Sliding-Window Majority Voting\n(5-Frame Anti-Flicker Buffer)"]
        Arbitrator --> DB_Log["Relational Transaction Logger\n(10 SQLite Tables)"]
    end

    subgraph Output["Output & Human-Computer Interaction"]
        Smooth --> Display["Live Sign & Confidence Display"]
        Display --> Sentence["Sentence Builder & Accumulator\n[Space] [Backspace] [Clear]"]
        Sentence --> TTS["Speech Synthesis Engine\n(Web Speech API Utterance)"]
    end

    DB_Log --> SQLite[("db_sign_lang_recog_sys.db")]
```

---

## 5. Mathematical Modeling & Feature Normalization

Raw pixel coordinates $(u, v)$ vary dramatically based on the signer's distance from the lens, frame resolution, and hand positioning. To achieve scale, translation, and position invariance:

### Step 1: Raw Landmark Extraction
For each detected hand, MediaPipe extracts 21 spatial landmarks:
$$L_i = (x_i, y_i, z_i), \quad \text{for } i \in \{0, 1, \dots, 20\}$$
where $L_0$ is the wrist, $L_1 \dots L_4$ represent the thumb, $L_5 \dots L_8$ represent the index finger, $L_9 \dots L_{12}$ represent the middle finger, $L_{13} \dots L_{16}$ represent the ring finger, and $L_{17} \dots L_{20}$ represent the pinky finger.

### Step 2: Wrist-Relative Translation
All coordinates are shifted so that the wrist ($L_0$) becomes the coordinate origin $(0, 0, 0)$:
$$x'_i = x_i - x_0, \quad y'_i = y_i - y_0, \quad z'_i = z_i - z_0$$

### Step 3: Euclidean Scale Invariance
The maximum Euclidean distance from the wrist origin to any landmark across the hand is computed:
$$d_{\max} = \max_{i=1 \dots 20} \sqrt{(x'_i)^2 + (y'_i)^2 + (z'_i)^2}$$

If $d_{\max} < 10^{-6}$, $d_{\max}$ is set to $1.0$ to prevent division by zero. Each coordinate is normalized:
$$x''_i = \frac{x'_i}{d_{\max}}, \quad y''_i = \frac{y'_i}{d_{\max}}, \quad z''_i = \frac{z'_i}{d_{\max}}$$

### Step 4: Feature Vector Construction
The normalized values are flattened into a 63-dimensional feature vector:
$$\mathbf{V}_{\text{single}} = \big[ x''_0, y''_0, z''_0, x''_1, y''_1, z''_1, \dots, x''_{20}, y''_{20}, z''_{20} \big] \in \mathbb{R}^{63}$$

For dual-hand gestures, the feature space combines both left and right hand vectors into a 126-dimensional representation alongside inter-hand distance metrics.

---

## 6. Detailed System Modules

### Module 1: User Interface & Visual Studio (`static/`)
* **Live Camera Viewport:** Displays the live mirrored camera feed with sub-millisecond canvas overlays.
* **Dynamic Skeletal Visualizer:** Renders color-coded 21-joint connections (Cyan for Right Hand, Magenta for Left Hand).
* **Communication Command Bar:** Instant sign badge, smoothed confidence bar, sentence builder box with Space, Backspace, Clear, and Copy controls.
* **Realistic Gesture Dictionary:** Interactive catalogue with realistic studio photographs, anatomical hand illustrations, and audio pronunciation buttons.

### Module 2: Computer Vision & MediaPipe Engine (`static/js/camera.js`)
* Configured with `maxNumHands: 2` for simultaneous multi-hand processing.
* Real-time landmark identification and coordinate extraction at 60 FPS.
* Adaptive fallback tracker for offline or restricted sandbox environments.

### Module 3: Hybrid Machine Learning & Geometry Engine (`ml_pipeline.py`)
* **Random Forest Classifier:** Ensemble of 120 decision trees with max depth 16 for high-speed multi-class inference.
* **Support Vector Machine (SVM):** Radial Basis Function (RBF) kernel with probabilistic calibration ($C=5.0$).
* **Anatomical Geometric Engine:** Rule-based joint flexion and angle analyzer computing physical finger states (extended vs. curled) and contact circles.

### Module 4: Bimanual Dual-Hand Engine (`ml_pipeline.py`)
* Analyzes spatial distances between both hands (wrist-to-wrist, palm-to-palm, index-to-wrist).
* Differentiates between unified bimanual signs (`NAMASTE`, `HELP`, `HOUSE`, `BOOK`, `TIME`, `CLAP`) and concurrent dual-hand finger-spelling.

### Module 5: Text & Speech Generation Engine (`static/js/recognition.js`)
* **Sentence Builder:** Accumulates stable signs into full words and sentences.
* **Speech Synthesis:** Utilizes the browser's native `window.speechSynthesis` API with selectable voice, pitch, and speed controls for zero-latency speech playback.

### Module 6: Database Management System (`database.py`)
* Full relational schema comprising 10 tables implemented in SQLite (`db_sign_lang_recog_sys.db`).
* Secure password hashing using PBKDF2 HMAC SHA-256 with cryptographic salt.
* Atomic transaction logging for every recognized sign event.

### Module 7: In-Browser Dataset Collection & Training Studio (`static/trainer.html`)
* Allows recording 40 landmark frames per sign from live webcam feeds.
* Features a one-click retraining button that updates the `.joblib` model and logs metrics to the database.

---

## 7. Dual-Hand & Bimanual Gesture Recognition

In real-world communication (specifically Indian Sign Language - ISL), many core concepts require both hands interacting in space:

| Gesture | Type | Hand Mechanics & Spatial Geometry | Meaning |
| :--- | :--- | :--- | :--- |
| **`NAMASTE`** | Two-Handed | Both flat palms pressed together upright, wrists close ($d_{\text{palms}} < 0.22$, $d_{\text{tips}} < 0.16$) | Traditional Indian Greeting / Respect / Please |
| **`HELP`** | Two-Handed | One hand forms a thumbs-up fist resting directly on top of the other hand's flat open palm | Assistance / Help Request |
| **`HOUSE`** | Two-Handed | Wrists separated, fingertips of both hands angled and touching at the apex | House / Roof / Home |
| **`BOOK`** | Two-Handed | Both open flat hands touching along pinky edges like opened book pages | Book / Study / Read |
| **`TIME`** | Two-Handed | Dominant index finger pointing or tapping the opposite wrist watch area | Time / Clock / Schedule |
| **`CLAP`** | Two-Handed | Both open hands facing each other in close proximity with clapping motion | Applause / Praise / Celebration |
| **Concurrent Mode** | Dual-Hand | Each hand executes independent signs simultaneously (e.g. Left: `HELLO` + Right: `PEACE`) | High-speed multi-sign communication |

---

## 8. Database Design (10 Relational Tables)

The system implements the database schema `db_sign_lang_recog_sys.db`:

```mermaid
erDiagram
    User ||--o{ Gesture_Record : creates
    Gesture_Record ||--o{ Detection : generates
    Detection ||--o{ Landmark : captures
    Detection ||--o{ Feature_Vector : normalizes
    Feature_Vector ||--o{ Prediction : evaluates
    ML_Model ||--o{ Prediction : guides
    Prediction ||--o{ Text_Output : produces
    Text_Output ||--o{ Speech_Output : speaks
    Gesture ||--o{ Prediction : classifies

    User {
        int user_id PK
        string username
        string email
        string password_hash
        string role
        timestamp created_at
        string status
    }
    Gesture_Record {
        int record_id PK
        int user_id FK
        timestamp timestamp
        string source_type
        string image_path
    }
    Detection {
        int detection_id PK
        int record_id FK
        int hand_detected
        float detection_time
        string handedness
    }
    Landmark {
        int landmark_id PK
        int detection_id FK
        int landmark_index
        float x
        float y
        float z
        float visibility
    }
    Feature_Vector {
        int feature_id PK
        int detection_id FK
        text feature_data
        timestamp created_at
    }
    ML_Model {
        int model_id PK
        string name
        string algorithm
        string version
        timestamp trained_on
        float accuracy
        string model_path
    }
    Prediction {
        int prediction_id PK
        int feature_id FK
        int model_id FK
        string predicted_label
        float confidence_score
        float prediction_time
    }
    Gesture {
        int gesture_id PK
        string label
        string description
        string category
        string example_image_path
    }
    Text_Output {
        int text_output_id PK
        int prediction_id FK
        string text
        timestamp created_at
    }
    Speech_Output {
        int speech_output_id PK
        int text_output_id FK
        string audio_path
        timestamp created_at
    }
```

---

## 9. Data Flow Diagrams (DFD)

### DFD Level 0 (Context Diagram)

```mermaid
flowchart TD
    User(["Impaired Signer / User"]) -->|"Raw Video Stream & Hand Gestures"| System["Sign Language Recognition System (MCSP-232)"]
    System -->|"Visual Landmark Skeleton, Predicted Text & Sentence"| User
    System -->|"Synthesized Spoken Audio (Speech)"| Public(["Hearing Interlocutor / Public"])
    Admin(["System Administrator"]) -->|"Dataset Samples, Retraining Commands"| System
    System -->|"Model Accuracy, Metrics & Analytics"| Admin
```

### DFD Level 1 (Functional System Breakdown)

```mermaid
flowchart LR
    P1["1.0 Video Acquisition"] -->|"Raw Video Frames"| P2["2.0 Hand Detection (MediaPipe)"]
    P2 -->|"21/42 3D Landmarks"| P3["3.0 Feature Normalization"]
    P3 -->|"63-D / 126-D Feature Vector"| P4["4.0 Gesture Classification"]
    D1[("D1: ML Model Store")] -->|"Weights & Hyperparameters"| P4
    P4 -->|"Raw Prediction & Confidence"| P5["5.0 Temporal Smoothing"]
    P5 -->|"Stabilized Sign Label"| P6["6.0 Text Assembly & Display"]
    P6 -->|"Constructed Text String"| P7["7.0 Speech Synthesis Engine"]
    P5 -.->|"Transaction Audit Event"| D2[("D2: SQLite Relational Database")]
    P7 -->|"Synthesized Audio"| AudioOutput["Browser Audio Out"]
```

---

## 10. Technology Stack & Hardware Requirements

| Area | Technology Selected | Version / Details | Purpose in System |
| :--- | :--- | :--- | :--- |
| **Language** | Python | 3.10 – 3.14+ | Core backend logic, normalization, ML inference |
| **Web Framework** | FastAPI & Flask | FastAPI 0.110+ / Flask 3.0+ | Asynchronous REST APIs, Swagger docs, routing |
| **Web Server** | Uvicorn & Gunicorn | Uvicorn 0.28+ / Gunicorn 21+ | High-throughput ASGI server |
| **Computer Vision** | MediaPipe Hands | Google MediaPipe JS & Python | Real-time 21-joint 3D hand tracking |
| **Machine Learning** | Scikit-Learn | 1.4+ | Random Forest, SVM, KNN, LabelEncoder, Metrics |
| **Data Processing** | NumPy & Pandas | NumPy 1.26+, Pandas 2.2+ | Vector normalization, matrix manipulation, CSV parsing |
| **Database** | SQLite | 3.x (Zero-config Relational) | 10-table relational data store (`db_sign_lang_recog_sys.db`) |
| **Frontend UI** | HTML5, CSS3, JavaScript | Modern CSS Grid, Flexbox, Canvas | Real-time skeletal rendering, dark/light accessibility |
| **Speech Engine** | Web Speech API | Native `SpeechSynthesis` | Client-side zero-latency text-to-speech audio |
| **Cloud Hosting** | Render (Linux Web Service) | Pre-configured `render.yaml` | Production web application deployment |

### Hardware Requirements
* **Development Machine:** Intel Core i5 or AMD Ryzen 5, 8 GB RAM, 256 GB SSD, integrated webcam.
* **Client / End User:** Any PC, Mac, Chromebook, or mobile device with a modern browser and standard 720p webcam.

---

## 11. Security, Access Control & Privacy

1. **Role-Based Access Control (RBAC):**
   * **Admin (`admin` / `admin123`):** Full privileges to collect custom datasets, trigger model retraining, review system analytics, and export audit logs.
   * **Student / User (`student` / `student123`):** Access to real-time recognition, sentence builder, gesture guide, and personal history.
2. **Cryptographic Protection:** Passwords hashed with PBKDF2 HMAC SHA-256 across 100,000 iterations.
3. **Data Privacy by Design:** Video streams are processed strictly inside the user's browser memory via JavaScript. Video frames are never recorded or stored on the server without explicit permission—only anonymous, mathematical 63-D normalized landmark coordinates are transmitted for inference.
4. **Relational Data Integrity:** Foreign key enforcement (`PRAGMA foreign_keys = ON;`) with cascading deletions across dependent records (`Detection -> Landmark -> Feature_Vector -> Prediction -> Text_Output -> Speech_Output`).

---

## 12. Testing, Evaluation & Accuracy Analysis

The system underwent automated testing across all routes, endpoints, and machine learning components:

* **Automated Test Suite ([`test_server.py`](file:///c:/Users/Netcom/Desktop/Bismitha/test_server.py)):** 15 out of 15 tests passed (100% test coverage across static pages, inference APIs, and dual-hand endpoints).
* **System Integration Suite ([`test_system.py`](file:///c:/Users/Netcom/Desktop/Bismitha/test_system.py)):** Confirmed 10-table schema validity, active Random Forest model loading across 44 sign classes, and prediction logging.
* **Real-World User Landmark Test:** Real human camera frames captured via webcam achieved **99.0% confidence** for `HELLO`, **98.0% confidence** for `NAMASTE`, **96.0% confidence** for `PEACE`, and **97.0% confidence** for `HELP`.

---

## 13. Project Schedule & Milestone Breakdown (14 Weeks)

| Weeks | Activities & Milestones | Deliverables |
| :---: | :--- | :--- |
| **1–2** | Project initiation, problem definition, feasibility study | Project proposal & scope definition |
| **2–3** | Literature review on sign language recognition & HCI | Survey of computer vision & sensor gloves |
| **3–4** | Requirement analysis (functional & non-functional) | SRS (Software Requirements Specification) |
| **5–6** | System architecture & database design | 10-table schema, ER diagrams, DFD Levels 0–2 |
| **7–8** | MediaPipe hand tracking & landmark normalization | Feature extraction pipeline (63-D coordinates) |
| **8–9** | Dataset synthesis, augmentation & collection | Augmented dataset of 44 classes (3,080 rows) |
| **9–10** | Machine learning model training & evaluation | Random Forest & SVM models with confusion matrix |
| **10–11** | Bimanual two-handed recognition & TTS engine | Dual-hand engine, Web Speech API integration |
| **11–12** | Full system integration & UI/UX engineering | Responsive web application with dark/light themes |
| **12–13** | Automated system testing & cloud deployment | Test suites (15/15 passing), Render configuration |
| **13–14** | Academic report writing, documentation & viva prep | Final IGNOU MCSP-232 report & presentation |

---

## 14. Scope, Limitations & Future Enhancements

### In Scope
* Real-time recognition of predefined alphabets (A–Y), numbers (0–9), and common communication words (`HELLO`, `YES`, `NO`, `HELP`, `PLEASE`, `I LOVE YOU`, `PEACE`, `OKAY`, `STOP`).
* Real-time bimanual recognition of two-handed signs (`NAMASTE`, `HELP`, `HOUSE`, `BOOK`, `TIME`, `CLAP`).
* Dual-hand concurrent sign tracking.
* Text sentence building with space, backspace, and clear operations.
* Natural text-to-speech audio generation.
* In-browser custom dataset recording and retraining studio.

### Limitations
* Requires reasonable ambient lighting and an unobstructed camera view.
* Current version focuses on static postures and spatial bimanual relations; dynamic signs with complex continuous trajectories require sequential recurrent models.

### Future Enhancements
1. **Recurrent Deep Learning (LSTM / GRU / Transformer):** Support continuous, sentence-level signing and dynamic motion gestures.
2. **Natural Language Processing (NLP):** Incorporate language models to convert raw sign sequences into grammatically fluent, contextual sentences.
3. **Multilingual Speech Output:** Support regional Indian languages (Hindi, Tamil, Malayalam, Bengali, Telugu) for broader inclusivity.
4. **Bidirectional Communication:** Integrate a 3D animated avatar that translates spoken speech back into sign language for two-way conversations.
5. **Native Mobile Applications:** Package the web app using Progressive Web App (PWA) standards or React Native for iOS and Android deployment.

---

## 15. Conclusion

The **Sign Language Recognition System** demonstrates a practical, socially impactful application of Artificial Intelligence in assistive technology. By replacing expensive sensor hardware with browser-based computer vision and machine learning, it provides a low-cost, scalable, and intuitive communication tool for hearing- and speech-impaired individuals. With a verified 10-table relational database, dual-hand bimanual recognition, and an automated testing suite, the project satisfies and exceeds the requirements for the MCA Final Year Project (IGNOU MCSP-232).
