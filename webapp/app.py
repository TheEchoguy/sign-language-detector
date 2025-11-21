# webapp/app.py
import base64
import io
import eventlet
eventlet.monkey_patch()

from pathlib import Path
from flask import Flask, render_template, send_from_directory, jsonify
from flask_socketio import SocketIO, emit
import cv2
import numpy as np
import joblib
import torch
import torch.nn as nn
import mediapipe as mp
import sys
import threading
import subprocess
import shlex
import time
import csv

# ------------------------------
# PATHS
# ------------------------------
ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
MODEL_PATH = ROOT / "models" / "final_model.pt"
SCALER_PATH = ROOT / "models" / "scaler.pkl"
LABELS_PATH = SRC / "labels.txt"
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"

sys.path.append(str(SRC))
from utils import landmarks_to_feature_list, save_class_csv, build_dataset_csv

# ------------------------------
# FLASK + SOCKETIO
# ------------------------------
app = Flask(__name__, template_folder="templates", static_folder="static")
socketio = SocketIO(app, cors_allowed_origins="*", async_mode="eventlet")

# ------------------------------
# Load labels (dynamic)
# ------------------------------
def load_labels():
    return [l.strip() for l in open(LABELS_PATH, "r", encoding="utf-8").read().splitlines() if l.strip()]

# ------------------------------
# MLP architecture (same as training)
# ------------------------------
class MLP(nn.Module):
    def __init__(self, input_dim, n_classes):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, n_classes)
        )
    def forward(self, x):
        return self.net(x)

# ------------------------------
# load model+scaler
# ------------------------------
def load_model_and_scaler():
    if not MODEL_PATH.exists() or not SCALER_PATH.exists():
        raise FileNotFoundError("Model or scaler missing. Train first.")
    scaler = joblib.load(SCALER_PATH)
    input_dim = int(scaler.mean_.shape[0])
    labels = load_labels()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = MLP(input_dim, len(labels)).to(device)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    model.eval()
    return model, scaler, device

# load at startup (can be reloaded after retrain)
try:
    MODEL, SCALER, DEVICE = load_model_and_scaler()
except Exception as e:
    MODEL = None
    SCALER = None
    DEVICE = None
    print("Warning: model/scaler not loaded at startup:", e)

mp_hands = mp.solutions.hands

# ------------------------------
# Helpers
# ------------------------------
def b64_to_img(b64str):
    header, encoded = b64str.split(",", 1) if "," in b64str else ("", b64str)
    img_data = base64.b64decode(encoded)
    arr = np.frombuffer(img_data, np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    return img

def predict_from_frame(img):
    global MODEL, SCALER, DEVICE
    with mp_hands.Hands(static_image_mode=False, max_num_hands=1, min_detection_confidence=0.5) as hands:
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        res = hands.process(rgb)
        if not res.multi_hand_landmarks:
            return {"label":"No hand", "prob":0.0}
        hand = res.multi_hand_landmarks[0]
        feat = landmarks_to_feature_list(hand.landmark)
        if feat is None:
            return {"label":"No hand", "prob":0.0}

    X = np.array(feat, dtype=np.float32).reshape(1,-1)
    X = SCALER.transform(X)
    with torch.no_grad():
        xt = torch.tensor(X, dtype=torch.float32).to(DEVICE)
        out = MODEL(xt)
        probs = torch.softmax(out, dim=1)[0].cpu().numpy()
        idx = int(np.argmax(probs))
        labels = load_labels()
        return {"label": labels[idx], "prob": float(probs[idx])}

# ------------------------------
# ROUTES
# ------------------------------
@app.route("/")
def index():
    return render_template("index.html", labels=load_labels())

# serve confusion image if it exists in static or fallback to known uploaded path
@app.route("/confusion")
def confusion_matrix():
    p_static = Path(__file__).parent / "static" / "confusion.png"
    if p_static.exists():
        return send_from_directory(str(p_static.parent), p_static.name)
    uploaded = Path("/mnt/data/d5875fcc-1fc5-45b0-9f4a-d4eb4a510c75.png")
    if uploaded.exists():
        return send_from_directory(str(uploaded.parent), uploaded.name)
    return "No confusion image", 404

# dataset stats endpoint
@app.route("/api/stats")
def api_stats():
    # Counts of rows per raw CSV label
    stats = {}
    if RAW_DIR.exists():
        for f in sorted(RAW_DIR.glob("*.csv")):
            try:
                with open(f, newline='', encoding='utf-8') as fh:
                    reader = csv.reader(fh)
                    count = sum(1 for _ in reader)
            except Exception:
                count = 0
            stats[f.stem] = count
    return jsonify(stats)

# ------------------------------
# SOCKET.IO events
# ------------------------------
@socketio.on("frame")
def handle_frame(data):
    # Expect {'image': 'data:image/jpeg;base64,...'}
    b64 = data.get("image")
    if not b64:
        emit("prediction", {"error":"no image"})
        return
    img = b64_to_img(b64)
    if img is None:
        emit("prediction", {"error":"decode failed"})
        return

    # predict
    if MODEL is None or SCALER is None:
        emit("prediction", {"label":"Model not available", "prob":0.0})
        return

    pred = predict_from_frame(img)
    emit("prediction", pred)

@socketio.on("collect")
def handle_collect(data):
    label = data.get("label")
    b64 = data.get("image")
    if not label or not b64:
        emit("collect_result", {"ok": False, "msg": "missing fields"})
        return
    img = b64_to_img(b64)
    if img is None:
        emit("collect_result", {"ok": False, "msg": "decode failed"})
        return

    with mp_hands.Hands(static_image_mode=True, max_num_hands=1) as hands:
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        res = hands.process(rgb)
        if not res.multi_hand_landmarks:
            emit("collect_result", {"ok": False, "msg": "no hand"})
            return
        hand = res.multi_hand_landmarks[0]
        feat = landmarks_to_feature_list(hand.landmark)
    save_class_csv(label, feat, DATA_DIR)
    emit("collect_result", {"ok": True, "msg": f"Saved for {label}"})

# get stats via socket (same as /api/stats)
@socketio.on("get_stats")
def handle_get_stats():
    stats = {}
    if RAW_DIR.exists():
        for f in sorted(RAW_DIR.glob("*.csv")):
            try:
                with open(f, newline='', encoding='utf-8') as fh:
                    reader = csv.reader(fh)
                    count = sum(1 for _ in reader)
            except Exception:
                count = 0
            stats[f.stem] = count
    emit("stats", stats)

# retrain: run src/train.py in a background thread and stream logs
TRAIN_LOCK = threading.Lock()
TRAIN_PROC = None

def _run_retrain(epochs=80):
    global MODEL, SCALER, DEVICE, TRAIN_PROC
    # Build dataset first
    try:
        build_dataset_csv(out_dir=DATA_DIR, labels_file=LABELS_PATH)
    except Exception as e:
        socketio.emit("retrain_log", {"line": f"dataset build failed: {e}"})
        return

    cmd = f"{sys.executable} \"{str(SRC / 'train.py')}\" --epochs {epochs}"
    socketio.emit("retrain_log", {"line": f"Starting retrain: {cmd}"})
    # run subprocess and stream stdout
    proc = subprocess.Popen(shlex.split(cmd), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    TRAIN_PROC = proc
    try:
        for line in proc.stdout:
            socketio.emit("retrain_log", {"line": line.rstrip()})
        proc.wait()
    except Exception as e:
        socketio.emit("retrain_log", {"line": f"retrain error: {e}"})
    finally:
        TRAIN_PROC = None
    socketio.emit("retrain_log", {"line": "Retrain finished. Reloading model..."})
    # reload model
    try:
        MODEL, SCALER, DEVICE = load_model_and_scaler()
        socketio.emit("retrain_done", {"ok": True})
    except Exception as e:
        socketio.emit("retrain_done", {"ok": False, "error": str(e)})

@socketio.on("retrain")
def handle_retrain(data):
    epochs = int(data.get("epochs", 80))
    if TRAIN_LOCK.locked():
        emit("retrain_log", {"line": "Retrain already running."})
        return
    # start background thread
    def target():
        with TRAIN_LOCK:
            _run_retrain(epochs=epochs)
    thr = threading.Thread(target=target, daemon=True)
    thr.start()
    emit("retrain_log", {"line": f"Retrain thread started (epochs={epochs})"})

@socketio.on("cancel_retrain")
def handle_cancel_retrain():
    global TRAIN_PROC
    if TRAIN_PROC:
        TRAIN_PROC.terminate()
        socketio.emit("retrain_log", {"line": "Retrain process terminated by user."})
        TRAIN_PROC = None
        return
    socketio.emit("retrain_log", {"line": "No retrain process to cancel."})

# ------------------------------
# MAIN
# ------------------------------
if __name__ == "__main__":
    import webbrowser
    url = "http://127.0.0.1:5000"

    print("\n======================================")
    print("  Sign Detector Web App is running")
    print(f"  Open your browser at: {url}")
    print("======================================\n")

    # Auto-open the browser
    try:
        webbrowser.open(url, new=2)   # new tab
    except:
        pass

    socketio.run(app, host="0.0.0.0", port=5000)
