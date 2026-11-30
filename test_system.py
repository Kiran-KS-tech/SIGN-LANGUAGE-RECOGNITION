"""
System Integration Test Script
Validates database tables, model loading, and real-time prediction pipeline.
"""

import database
import ml_pipeline

def test_system():
    print("=== Checking Database Connection & Tables ===")
    conn = database.get_db_connection()
    cur = conn.cursor()
    cur.execute("SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%';")
    tables = [row[0] for row in cur.fetchall()]
    print(f"Found {len(tables)} tables: {', '.join(tables)}")

    assert len(tables) == 10, f"Expected 10 tables, found {len(tables)}"

    print("\n=== Checking Active ML Model ===")
    model, encoder, model_id = ml_pipeline.load_model()
    assert model is not None, "Model failed to load!"
    assert encoder is not None, "Label encoder failed to load!"
    print(f"Algorithm: {type(model).__name__}")
    print(f"Model ID: {model_id}")
    print(f"Supported Classes ({len(encoder.classes_)}): {', '.join(encoder.classes_[:15])}...")

    print("\n=== Testing Landmark Normalization & Inference ===")
    # 21 synthetic landmarks
    test_lms = [{"x": 0.05 * i, "y": 0.03 * i, "z": 0.01} for i in range(21)]
    result = ml_pipeline.predict_gesture(test_lms)
    print(f"Predicted Label: {result['predicted_label']}")
    print(f"Confidence: {result['confidence'] * 100:.2f}%")
    print(f"Normalized Feature Vector Length: {len(result['normalized_features'])}")

    print("\n=== Testing Database Transaction Logging ===")
    pred_id = database.log_prediction_transaction(
        user_id=2,
        handedness="Right",
        landmarks_63=result["normalized_features"],
        model_id=result["model_id"],
        predicted_label=result["predicted_label"],
        confidence=result["confidence"],
        text_spoken=True
    )
    print(f"Transaction logged successfully with Prediction ID: #{pred_id}")

    history = database.get_recent_history(limit=5)
    print(f"Fetched {len(history)} recent history records. Latest: {history[0]['predicted_label']} (Score: {history[0]['confidence_score']})")

    print("\nALL SYSTEM INTEGRATION CHECKS PASSED SUCCESSFULLY!")

if __name__ == "__main__":
    test_system()
