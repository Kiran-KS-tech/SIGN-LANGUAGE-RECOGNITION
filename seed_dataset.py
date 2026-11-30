"""
Calibrated Dataset Generator for MediaPipe Hands Coordinate System
MediaPipe coordinates: (0,0) is top-left, y increases downward.
Therefore, fingers pointing up have negative y relative to the wrist (y_tip < y_wrist).
"""

import os
import math
import random
import numpy as np
import pandas as pd
import database
import ml_pipeline

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
DATASET_CSV = os.path.join(DATA_DIR, "dataset.csv")

os.makedirs(DATA_DIR, exist_ok=True)


def rotate_point_3d(x, y, z, roll, pitch, yaw):
    """Rotates a 3D point around X, Y, Z axes."""
    y1 = y * math.cos(roll) - z * math.sin(roll)
    z1 = y * math.sin(roll) + z * math.cos(roll)
    x1 = x

    x2 = x1 * math.cos(pitch) + z1 * math.sin(pitch)
    z2 = -x1 * math.sin(pitch) + z1 * math.cos(pitch)
    y2 = y1

    x3 = x2 * math.cos(yaw) - y2 * math.sin(yaw)
    y3 = x2 * math.sin(yaw) + y2 * math.cos(yaw)
    z3 = z2
    return x3, y3, z3


def build_calibrated_hand(thumb_ext=1.0, index_ext=1.0, middle_ext=1.0, ring_ext=1.0, pinky_ext=1.0,
                          thumb_cross=0.0, spread=0.0, v_spread=False, ok_circle=False, cross_fingers=False, is_left=False):
    """
    Constructs 21 3D landmarks for a hand adhering to MediaPipe coordinate conventions:
    Wrist at (0,0,0). Fingers extend upwards in NEGATIVE y direction.
    """
    lms = []
    # 0: Wrist
    lms.append((0.0, 0.0, 0.0))

    # X-axis multiplier: +1 for right hand in mirrored view (thumb right), -1 for left hand
    x_dir = -1.0 if is_left else 1.0

    # Thumb: landmarks 1..4
    t_cmc = (x_dir * (0.08 + thumb_cross * 0.04), -0.12, 0.02)
    t_mcp = (x_dir * (0.16 + thumb_cross * 0.06), -0.22, 0.04)
    if ok_circle:
        t_ip = (x_dir * 0.09, -0.32, 0.06)
        t_tip = (x_dir * 0.05, -0.38, 0.05)  # Touches index tip
    elif thumb_ext > 0.6:
        t_ip = (x_dir * (0.24 + thumb_cross * 0.04), -0.33, 0.05)
        t_tip = (x_dir * (0.31 + thumb_cross * 0.05), -0.42, 0.06)
    else:
        # Folded across palm
        t_ip = (x_dir * (0.08 - thumb_cross * 0.05), -0.25, 0.06)
        t_tip = (x_dir * (0.02 - thumb_cross * 0.05), -0.27, 0.06)
    lms.extend([t_cmc, t_mcp, t_ip, t_tip])

    # 4 Fingers: Index, Middle, Ring, Pinky
    # In mirrored right hand: Index is right of Middle, or near center
    finger_specs = [
        ("index", x_dir * 0.06, -0.38, index_ext),
        ("middle", x_dir * 0.00, -0.40, middle_ext),
        ("ring", x_dir * -0.06, -0.37, ring_ext),
        ("pinky", x_dir * -0.12, -0.32, pinky_ext)
    ]

    for i, (name, bx, by, ext) in enumerate(finger_specs):
        mcp = (bx, by, 0.0)

        # Spread offset
        spread_factor = 0.0
        if v_spread and name in ["index", "middle"]:
            spread_factor = x_dir * (0.05 if name == "index" else -0.05)
        elif spread != 0.0:
            spread_factor = x_dir * (1.5 - i) * spread * 0.04

        if ok_circle and name == "index":
            pip = (bx + spread_factor + x_dir * 0.01, by - 0.08, 0.04)
            dip = (bx + spread_factor - x_dir * 0.01, by - 0.12, 0.05)
            tip = (x_dir * 0.05, -0.38, 0.05)  # touches thumb tip
        elif cross_fingers and name == "index":
            pip = (bx + spread_factor - x_dir * 0.02, by - 0.12, 0.01)
            dip = (bx + spread_factor - x_dir * 0.04, by - 0.22, 0.02)
            tip = (bx + spread_factor - x_dir * 0.06, by - 0.32, 0.02)
        elif ext > 0.7:  # Extended straight UP (negative y)
            pip = (bx + spread_factor, by - 0.12, 0.01)
            dip = (bx + spread_factor * 1.3, by - 0.23, 0.01)
            tip = (bx + spread_factor * 1.5, by - 0.35, 0.01)
        elif ext > 0.3:  # Half bent / curved (C shape)
            pip = (bx + spread_factor, by - 0.09, 0.05)
            dip = (bx + spread_factor, by - 0.13, 0.09)
            tip = (bx + spread_factor, by - 0.10, 0.10)
        else:  # Fully curled into palm (fist)
            pip = (bx + spread_factor, by - 0.08, 0.04)
            dip = (bx + spread_factor, by - 0.05, 0.08)
            tip = (bx + spread_factor, by - 0.01, 0.07)

        lms.extend([mcp, pip, dip, tip])

    return lms


GESTURE_PRESETS = {
    # Alphabets
    "A": dict(thumb_ext=1.0, index_ext=0.0, middle_ext=0.0, ring_ext=0.0, pinky_ext=0.0, thumb_cross=-0.3),
    "B": dict(thumb_ext=0.0, index_ext=1.0, middle_ext=1.0, ring_ext=1.0, pinky_ext=1.0, thumb_cross=0.8),
    "C": dict(thumb_ext=0.5, index_ext=0.5, middle_ext=0.5, ring_ext=0.5, pinky_ext=0.5),
    "D": dict(thumb_ext=0.0, index_ext=1.0, middle_ext=0.0, ring_ext=0.0, pinky_ext=0.0, thumb_cross=0.5),
    "E": dict(thumb_ext=0.1, index_ext=0.2, middle_ext=0.2, ring_ext=0.2, pinky_ext=0.2, thumb_cross=0.7),
    "F": dict(thumb_ext=0.5, index_ext=0.5, middle_ext=1.0, ring_ext=1.0, pinky_ext=1.0, ok_circle=True),
    "G": dict(thumb_ext=1.0, index_ext=1.0, middle_ext=0.0, ring_ext=0.0, pinky_ext=0.0, spread=0.6),
    "H": dict(thumb_ext=0.0, index_ext=1.0, middle_ext=1.0, ring_ext=0.0, pinky_ext=0.0, spread=0.0),
    "I": dict(thumb_ext=0.0, index_ext=0.0, middle_ext=0.0, ring_ext=0.0, pinky_ext=1.0, thumb_cross=0.5),
    "K": dict(thumb_ext=0.5, index_ext=1.0, middle_ext=0.8, ring_ext=0.0, pinky_ext=0.0, v_spread=True),
    "L": dict(thumb_ext=1.0, index_ext=1.0, middle_ext=0.0, ring_ext=0.0, pinky_ext=0.0, spread=1.2),
    "M": dict(thumb_ext=0.0, index_ext=0.0, middle_ext=0.0, ring_ext=0.0, pinky_ext=0.0, thumb_cross=0.9),
    "N": dict(thumb_ext=0.0, index_ext=0.0, middle_ext=0.0, ring_ext=0.0, pinky_ext=0.0, thumb_cross=0.6),
    "O": dict(thumb_ext=0.4, index_ext=0.4, middle_ext=0.4, ring_ext=0.4, pinky_ext=0.4),
    "P": dict(thumb_ext=0.4, index_ext=0.9, middle_ext=0.5, ring_ext=0.0, pinky_ext=0.0),
    "Q": dict(thumb_ext=0.8, index_ext=0.8, middle_ext=0.0, ring_ext=0.0, pinky_ext=0.0),
    "R": dict(thumb_ext=0.0, index_ext=1.0, middle_ext=1.0, ring_ext=0.0, pinky_ext=0.0, cross_fingers=True),
    "S": dict(thumb_ext=0.0, index_ext=0.0, middle_ext=0.0, ring_ext=0.0, pinky_ext=0.0, thumb_cross=0.7),
    "T": dict(thumb_ext=0.2, index_ext=0.1, middle_ext=0.0, ring_ext=0.0, pinky_ext=0.0, thumb_cross=0.3),
    "U": dict(thumb_ext=0.0, index_ext=1.0, middle_ext=1.0, ring_ext=0.0, pinky_ext=0.0, spread=0.0),
    "V": dict(thumb_ext=0.0, index_ext=1.0, middle_ext=1.0, ring_ext=0.0, pinky_ext=0.0, v_spread=True),
    "W": dict(thumb_ext=0.0, index_ext=1.0, middle_ext=1.0, ring_ext=1.0, pinky_ext=0.0, spread=0.8),
    "X": dict(thumb_ext=0.0, index_ext=0.4, middle_ext=0.0, ring_ext=0.0, pinky_ext=0.0),
    "Y": dict(thumb_ext=1.0, index_ext=0.0, middle_ext=0.0, ring_ext=0.0, pinky_ext=1.0, spread=1.5),

    # Numbers
    "0": dict(thumb_ext=0.4, index_ext=0.4, middle_ext=0.4, ring_ext=0.4, pinky_ext=0.4),
    "1": dict(thumb_ext=0.0, index_ext=1.0, middle_ext=0.0, ring_ext=0.0, pinky_ext=0.0),
    "2": dict(thumb_ext=0.0, index_ext=1.0, middle_ext=1.0, ring_ext=0.0, pinky_ext=0.0, v_spread=True),
    "3": dict(thumb_ext=1.0, index_ext=1.0, middle_ext=1.0, ring_ext=0.0, pinky_ext=0.0, spread=0.5),
    "4": dict(thumb_ext=0.0, index_ext=1.0, middle_ext=1.0, ring_ext=1.0, pinky_ext=1.0, spread=0.2),
    "5": dict(thumb_ext=1.0, index_ext=1.0, middle_ext=1.0, ring_ext=1.0, pinky_ext=1.0, spread=1.0),
    "6": dict(thumb_ext=0.4, index_ext=1.0, middle_ext=1.0, ring_ext=1.0, pinky_ext=0.0),
    "7": dict(thumb_ext=0.4, index_ext=1.0, middle_ext=1.0, ring_ext=0.0, pinky_ext=1.0),
    "8": dict(thumb_ext=0.4, index_ext=1.0, middle_ext=0.0, ring_ext=1.0, pinky_ext=1.0),
    "9": dict(thumb_ext=0.4, index_ext=0.0, middle_ext=1.0, ring_ext=1.0, pinky_ext=1.0),

    # Common Words / Phrases
    "HELLO": dict(thumb_ext=1.0, index_ext=1.0, middle_ext=1.0, ring_ext=1.0, pinky_ext=1.0, spread=0.8),
    "THANK YOU": dict(thumb_ext=0.2, index_ext=1.0, middle_ext=1.0, ring_ext=1.0, pinky_ext=1.0, spread=0.1),
    "YES": dict(thumb_ext=0.0, index_ext=0.0, middle_ext=0.0, ring_ext=0.0, pinky_ext=0.0, thumb_cross=0.5),
    "NO": dict(thumb_ext=0.4, index_ext=0.3, middle_ext=0.3, ring_ext=0.0, pinky_ext=0.0),
    "HELP": dict(thumb_ext=1.0, index_ext=0.0, middle_ext=0.0, ring_ext=0.0, pinky_ext=0.0, thumb_cross=-0.5),
    "PLEASE": dict(thumb_ext=0.1, index_ext=1.0, middle_ext=1.0, ring_ext=1.0, pinky_ext=1.0, spread=0.1),
    "I LOVE YOU": dict(thumb_ext=1.0, index_ext=1.0, middle_ext=0.0, ring_ext=0.0, pinky_ext=1.0, spread=1.2),
    "PEACE": dict(thumb_ext=0.0, index_ext=1.0, middle_ext=1.0, ring_ext=0.0, pinky_ext=0.0, v_spread=True),
    "OKAY": dict(thumb_ext=0.5, index_ext=0.5, middle_ext=1.0, ring_ext=1.0, pinky_ext=1.0, ok_circle=True),
    "STOP": dict(thumb_ext=0.2, index_ext=1.0, middle_ext=1.0, ring_ext=1.0, pinky_ext=1.0, spread=0.0),
}


def generate_augmented_dataset(samples_per_class=70):
    records = []
    print(f"Generating MediaPipe-calibrated dataset ({len(GESTURE_PRESETS)} classes)...")

    for label, params in GESTURE_PRESETS.items():
        for is_left in [False, True]:  # Support both hands
            base_landmarks = build_calibrated_hand(is_left=is_left, **params)
            count = samples_per_class // 2

            for _ in range(count):
                roll = random.uniform(-0.25, 0.25)
                pitch = random.uniform(-0.25, 0.25)
                yaw = random.uniform(-0.25, 0.25)

                scale = random.uniform(0.85, 1.15)
                tx = random.uniform(-0.05, 0.05)
                ty = random.uniform(-0.05, 0.05)
                tz = random.uniform(-0.05, 0.05)

                aug_lms = []
                for (x, y, z) in base_landmarks:
                    jx = x + random.gauss(0, 0.008)
                    jy = y + random.gauss(0, 0.008)
                    jz = z + random.gauss(0, 0.008)

                    rx, ry, rz = rotate_point_3d(jx, jy, jz, roll, pitch, yaw)
                    aug_lms.append({
                        "x": (rx * scale) + tx,
                        "y": (ry * scale) + ty,
                        "z": (rz * scale) + tz
                    })

                norm_vector = ml_pipeline.normalize_landmarks(aug_lms)
                row = {"label": label}
                for idx, val in enumerate(norm_vector):
                    row[f"f_{idx}"] = val
                records.append(row)

    df = pd.DataFrame(records)
    df = df.sample(frac=1.0, random_state=42).reset_index(drop=True)
    df.to_csv(DATASET_CSV, index=False)
    print(f"Dataset generated with {len(df)} rows and saved to {DATASET_CSV}.")
    return df


def seed_and_train():
    database.init_db()
    generate_augmented_dataset(samples_per_class=70)
    print("Training classifier on calibrated coordinates...")
    metrics = ml_pipeline.train_and_evaluate(algorithm="Random Forest")
    print(f"Model calibrated & trained! Accuracy: {metrics['accuracy'] * 100:.2f}% | F1: {metrics['f1_score']:.4f}")
    return metrics


if __name__ == "__main__":
    seed_and_train()
