# src/infer_real_time.py
import cv2
import mediapipe as mp
import numpy as np
from pathlib import Path
import argparse
import joblib
import torch
import torch.nn as nn
from collections import deque
from utils import landmarks_to_feature_list, project_root

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils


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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cam", type=int, default=0)
    parser.add_argument("--smooth", type=int, default=5)
    parser.add_argument("--model", default=None)
    parser.add_argument("--scaler", default=None)
    parser.add_argument("--labels", default=None)
    args = parser.parse_args()

    root = project_root()

    model_path = Path(args.model) if args.model else root / "models" / "final_model.pt"
    scaler_path = Path(args.scaler) if args.scaler else root / "models" / "scaler.pkl"
    labels_path = Path(args.labels) if args.labels else root / "src" / "labels.txt"

    if not model_path.exists():
        print("ERROR: Model file not found:", model_path)
        return

    if not scaler_path.exists():
        print("ERROR: Scaler file not found:", scaler_path)
        return

    labels = [l.strip() for l in open(labels_path, "r") if l.strip()]
    n_classes = len(labels)

    # --- Load scaler first and use it to determine input_dim ---
    scaler = joblib.load(scaler_path)
    try:
        input_dim = int(scaler.mean_.shape[0])
    except Exception:
        # fallback to 63 if scaler doesn't have mean_ for some reason
        input_dim = 63

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = MLP(input_dim, n_classes).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    cap = cv2.VideoCapture(args.cam)
    if not cap.isOpened():
        print("ERROR: Cannot open camera index:", args.cam)
        return

    pred_queue = deque(maxlen=args.smooth)

    print("=== Real-time Sign Detection Started ===")
    print("Press 'q' to quit.")

    with mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=1,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    ) as hands:

        while True:
            ret, frame = cap.read()
            if not ret:
                print("Frame grab failed.")
                break

            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = hands.process(frame_rgb)

            display_text = "No hand"
            display_prob = 0.0

            if results.multi_hand_landmarks:
                hand = results.multi_hand_landmarks[0]
                mp_drawing.draw_landmarks(frame, hand, mp_hands.HAND_CONNECTIONS)

                features = landmarks_to_feature_list(hand.landmark)
                features = np.array(features, dtype=np.float32).reshape(1, -1)
                features = scaler.transform(features)

                with torch.no_grad():
                    x = torch.tensor(features, dtype=torch.float32).to(device)
                    out = model(x)
                    probs = torch.softmax(out, dim=1).cpu().numpy()[0]
                    idx = int(np.argmax(probs))

                pred_queue.append(idx)

                # majority vote smoothing
                counts = {}
                for p in pred_queue:
                    counts[p] = counts.get(p, 0) + 1

                majority = max(counts.items(), key=lambda kv: kv[1])[0]

                display_text = labels[majority]
                display_prob = float(probs[majority])

            cv2.putText(
                frame,
                f"{display_text} ({display_prob:.2f})",
                (10, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 255, 0),
                2
            )

            cv2.imshow("Sign Detection", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
