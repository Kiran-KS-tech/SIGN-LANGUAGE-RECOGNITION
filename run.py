"""
Sign Language Recognition System - Master Execution Script
MCA Final Year Project (IGNOU MCSP-232)

Usage:
    python run.py
"""

import os
import sys

def main():
    print("=" * 70)
    print(" SIGN LANGUAGE RECOGNITION SYSTEM (IGNOU MCSP-232)")
    print(" Assistive AI & Computer Vision for Hearing/Speech Impaired")
    print("=" * 70)

    # 1. Initialize Database
    import database
    print("\n[1/3] Checking SQLite database (10 tables)...")
    database.init_db()

    # 2. Check/Train Baseline Model
    import ml_pipeline
    model, encoder, model_id = ml_pipeline.load_model()
    if model is None:
        print("\n[2/3] No pre-trained model found. Generating baseline dataset & training...")
        import seed_dataset
        seed_dataset.seed_and_train()
    else:
        print(f"\n[2/3] Active ML model loaded successfully (Model ID: {model_id}).")

    # 3. Launch Web Server
    print("\n[3/3] Launching Web Application Server...")
    print("=" * 70)
    print("  🚀 Web Application:       http://localhost:8000")
    print("  📚 Gesture Guide:          http://localhost:8000/dictionary")
    print("  🎯 Dataset & Trainer:      http://localhost:8000/trainer")
    print("  📜 Prediction History:     http://localhost:8000/history")
    print("  📊 Model Analytics:        http://localhost:8000/analytics")
    print("  📑 Swagger API Docs:       http://localhost:8000/docs")
    print("=" * 70)
    print("  Press Ctrl+C to terminate the server.\n")

    import uvicorn
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=False)

if __name__ == "__main__":
    main()
