"""
Comprehensive HTTP Server & API Integration Test Suite
Starts the Uvicorn server in a background thread and tests every frontend route and REST endpoint.
"""

import time
import threading
import requests
import uvicorn
from app import app

BASE_URL = "http://127.0.0.1:8000"

def run_server():
    config = uvicorn.Config(app, host="127.0.0.1", port=8000, log_level="warning")
    server = uvicorn.Server(config)
    server.run()

def run_tests():
    print("=" * 70)
    print(" STARTING SERVER & API TEST SUITE")
    print("=" * 70)

    # 1. Start server in daemon thread
    thread = threading.Thread(target=run_server, daemon=True)
    thread.start()

    # Wait for server ready
    ready = False
    for _ in range(30):
        try:
            r = requests.get(f"{BASE_URL}/", timeout=1.0)
            if r.status_code == 200:
                ready = True
                break
        except Exception:
            time.sleep(0.3)

    if not ready:
        print("❌ FAILED: Server did not respond within timeout.")
        return False

    print("✅ Server is online at http://127.0.0.1:8000\n")

    test_results = []

    def check(name, condition, details=""):
        status = "PASSED" if condition else "FAILED"
        test_results.append((name, status, details))
        icon = "✅" if condition else "❌"
        print(f"  {icon} [{status}] {name}: {details}")

    # 1. Frontend Route Checks
    routes = [
        ("/", "Live Recognition", "index.html"),
        ("/dictionary", "Gesture Guide", "dictionary.html"),
        ("/trainer", "Data Studio", "trainer.html"),
        ("/history", "History", "history.html"),
        ("/analytics", "Analytics", "analytics.html"),
        ("/login", "Login", "login.html"),
        ("/register", "Register", "register.html"),
    ]

    print("[Phase 1: Testing Frontend Static & HTML Routes]")
    for path, expected_text, desc in routes:
        try:
            res = requests.get(f"{BASE_URL}{path}", timeout=2.0)
            has_text = expected_text.lower() in res.text.lower()
            check(f"Route {path} ({desc})", res.status_code == 200 and has_text, f"HTTP {res.status_code}")
        except Exception as e:
            check(f"Route {path} ({desc})", False, str(e))

    # 2. REST API: GET /api/gestures
    print("\n[Phase 2: Testing REST API Endpoints]")
    try:
        res = requests.get(f"{BASE_URL}/api/gestures", timeout=2.0)
        gestures = res.json()
        check("GET /api/gestures", res.status_code == 200 and len(gestures) >= 30, f"{len(gestures)} gestures retrieved")
    except Exception as e:
        check("GET /api/gestures", False, str(e))

    # 3. REST API: POST /api/predict (Single Hand)
    try:
        # Create a sample 21-landmark array
        dummy_lms = [{"x": 0.02 * i, "y": -0.04 * i, "z": 0.01 * (i % 3)} for i in range(21)]
        payload = {
            "landmarks": dummy_lms,
            "handedness": "Right",
            "user_id": 2,
            "text_spoken": True
        }
        res = requests.post(f"{BASE_URL}/api/predict", json=payload, timeout=2.0)
        data = res.json()
        valid = (res.status_code == 200 and "predicted_label" in data and "confidence" in data and data.get("prediction_id") is not None)
        check("POST /api/predict (Single Hand Inference)", valid, f"Label='{data.get('predicted_label')}', Conf={data.get('confidence')}, PredID=#{data.get('prediction_id')}")
    except Exception as e:
        check("POST /api/predict (Single Hand Inference)", False, str(e))

    # 3b. REST API: POST /api/predict (Two Hands Bimanual)
    try:
        # Two open palms facing each other (NAMASTE gesture)
        h1_lms = [{"x": 0.45, "y": -0.03 * i, "z": 0.0} for i in range(21)]
        h2_lms = [{"x": 0.48, "y": -0.03 * i, "z": 0.0} for i in range(21)]
        bimanual_payload = {
            "hands": [
                {"landmarks": h1_lms, "handedness": "Left"},
                {"landmarks": h2_lms, "handedness": "Right"}
            ],
            "user_id": 2,
            "text_spoken": False
        }
        res = requests.post(f"{BASE_URL}/api/predict", json=bimanual_payload, timeout=2.0)
        data = res.json()
        valid = (res.status_code == 200 and data.get("is_known") and "predicted_label" in data)
        check("POST /api/predict (Two-Handed Bimanual)", valid, f"Label='{data.get('predicted_label')}', Conf={data.get('confidence')}, Handedness='{data.get('handedness')}'")
    except Exception as e:
        check("POST /api/predict (Two-Handed Bimanual)", False, str(e))

    # 4. REST API: GET /api/model/info
    try:
        res = requests.get(f"{BASE_URL}/api/model/info", timeout=2.0)
        data = res.json()
        valid = (res.status_code == 200 and "accuracy" in data and "confusion_matrix" in data)
        check("GET /api/model/info", valid, f"Algorithm='{data.get('algorithm')}', Accuracy={data.get('accuracy') * 100:.1f}%")
    except Exception as e:
        check("GET /api/model/info", False, str(e))

    # 5. REST API: GET /api/stats
    try:
        res = requests.get(f"{BASE_URL}/api/stats", timeout=2.0)
        data = res.json()
        valid = (res.status_code == 200 and "total_gestures" in data and "total_predictions" in data)
        check("GET /api/stats", valid, f"Gestures={data.get('total_gestures')}, Predictions={data.get('total_predictions')}, Users={data.get('total_users')}")
    except Exception as e:
        check("GET /api/stats", False, str(e))

    # 6. REST API: POST /api/auth/login
    try:
        res = requests.post(f"{BASE_URL}/api/auth/login", json={"username": "student", "password": "student123"}, timeout=2.0)
        data = res.json()
        valid = (res.status_code == 200 and data.get("status") == "success" and data["user"]["role"] == "User")
        check("POST /api/auth/login (Student)", valid, f"Username='{data.get('user', {}).get('username')}', Role='{data.get('user', {}).get('role')}'")
    except Exception as e:
        check("POST /api/auth/login (Student)", False, str(e))

    # 7. REST API: POST /api/collect (Record sample)
    try:
        sample_vector = [0.05 * (i % 10) for i in range(63)]
        payload = {
            "label": "TEST_SIGN",
            "samples": [sample_vector, sample_vector]
        }
        res = requests.post(f"{BASE_URL}/api/collect", json=payload, timeout=2.0)
        data = res.json()
        valid = (res.status_code == 200 and data.get("status") == "success" and data.get("count_added") == 2)
        check("POST /api/collect (Data Collection)", valid, f"Added {data.get('count_added')} samples for '{data.get('label')}'")
    except Exception as e:
        check("POST /api/collect (Data Collection)", False, str(e))

    # 8. REST API: GET /api/history
    try:
        res = requests.get(f"{BASE_URL}/api/history?limit=10", timeout=2.0)
        data = res.json()
        valid = (res.status_code == 200 and isinstance(data, list) and len(data) >= 1)
        check("GET /api/history (Transaction Audit)", valid, f"{len(data)} logged transactions verified")
    except Exception as e:
        check("GET /api/history (Transaction Audit)", False, str(e))

    # Summary
    print("\n" + "=" * 70)
    passed_count = sum(1 for _, s, _ in test_results if s == "PASSED")
    total_count = len(test_results)
    print(f" TEST SUMMARY: {passed_count}/{total_count} TESTS PASSED ({passed_count/total_count*100:.1f}%)")
    print("=" * 70)

    return passed_count == total_count

if __name__ == "__main__":
    success = run_tests()
    exit(0 if success else 1)
