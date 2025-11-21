# src/utils.py
import os
from pathlib import Path
import mediapipe as mp
import numpy as np
import pandas as pd

mp_hands = mp.solutions.hands

def project_root() -> Path:
    # Resolve project root (parent of src/)
    return Path(__file__).resolve().parent.parent

def landmarks_to_feature_list(landmarks, image_w=None, image_h=None):
    """
    Convert mediapipe landmark list to a feature vector.
    Returns 63-length vector (21 points * 3) flattened: [x1,y1,z1, x2,y2,z2, ...]
    If landmarks is None -> None
    """
    if landmarks is None:
        return None
    coords = []
    for lm in landmarks:
        coords.extend([lm.x, lm.y, lm.z])
    return coords

def save_class_csv(label: str, features: list, out_dir: str):
    """
    Append features (list) to CSV for label in out_dir/raw/<label>.csv
    headerless CSV; each row is one sample (63 columns)
    """
    out_dir = Path(out_dir)
    raw_dir = out_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    path = raw_dir / f"{label}.csv"
    df = pd.DataFrame([features])
    if not path.exists():
        df.to_csv(path, index=False, header=False)
    else:
        df.to_csv(path, mode='a', index=False, header=False)

def build_dataset_csv(out_dir: str = None, labels_file: str = None, out_csv: str = None):
    """
    Combine per-label CSVs into a single CSV with first column label index.
    Default paths are relative to project root.
    """
    root = project_root()
    if out_dir is None:
        out_dir = root / "data"
    else:
        out_dir = Path(out_dir)
    if labels_file is None:
        labels_file = root / "src" / "labels.txt"
    else:
        labels_file = Path(labels_file)
    if out_csv is None:
        out_csv = out_dir / "processed" / "dataset.csv"
    else:
        out_csv = Path(out_csv)

    labels = [l.strip() for l in open(labels_file, "r", encoding="utf-8").read().splitlines() if l.strip()]
    rows = []
    for idx, label in enumerate(labels):
        path = out_dir / "raw" / f"{label}.csv"
        if not path.exists():
            print(f"[warn] no data file for label '{label}' at {path}; skipping.")
            continue
        df = pd.read_csv(path, header=None)
        df.insert(0, 'label', idx)
        rows.append(df)
    if not rows:
        raise RuntimeError("No data files found in data/raw/ - run collect_data.py first.")
    all_df = pd.concat(rows, ignore_index=True)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    all_df.to_csv(out_csv, index=False, header=False)
    print(f"Saved combined dataset to {out_csv} (samples={len(all_df)})")
    return out_csv
