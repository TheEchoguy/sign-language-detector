# src/collect_data.py
import cv2
import mediapipe as mp
import time
import os
from pathlib import Path
import argparse
from utils import landmarks_to_feature_list, save_class_csv, project_root

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

def main():
    parser = argparse.ArgumentParser(description="Collect hand landmark samples for a given label.")
    parser.add_argument("--label", required=True, help="Label name (must match src/labels.txt)")
    parser.add_argument("--out_dir", default=None, help="Output data directory (default: <project>/data)")
    parser.add_argument("--samples", type=int, default=150, help="Number of samples to collect")
    parser.add_argument("--delay", type=float, default=0.6, help="Seconds to wait after a successful capture")
    parser.add_argument("--cam", type=int, default=0, help="Camera index (default 0)")
    args = parser.parse_args()

    root = project_root()
    out_dir = Path(args.out_dir) if args.out_dir else root / "data"
    out_dir = out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "raw").mkdir(exist_ok=True)

    cap = cv2.VideoCapture(args.cam)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    with mp_hands.Hands(static_image_mode=False,
                        max_num_hands=1,
                        min_detection_confidence=0.5,
                        min_tracking_confidence=0.5) as hands:
        print("Starting data collection.")
        print("Instructions:")
        print(" - Press 'c' to capture one sample (when a hand is visible).")
        print(" - Press 'a' to start automatic capture until samples reached.")
        print(" - Press 'q' to quit.")
        collected = 0
        auto_mode = False
        last_auto_time = 0

        while True:
            ret, frame = cap.read()
            if not ret:
                print("Couldn't read from camera. Exiting.")
                break
            frame = cv2.flip(frame, 1)
            h, w, _ = frame.shape
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            result = hands.process(rgb)

            if result.multi_hand_landmarks:
                for handLms in result.multi_hand_landmarks:
                    mp_drawing.draw_landmarks(frame, handLms, mp_hands.HAND_CONNECTIONS)

            cv2.putText(frame, f"Label: {args.label}", (10,30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)
            cv2.putText(frame, f"Collected: {collected}/{args.samples}", (10,70), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,0), 2)
            cv2.putText(frame, "Press 'c' to capture, 'a' auto, 'q' quit", (10,h-20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200,200,200), 1)
            cv2.imshow("Collect Data", frame)

            k = cv2.waitKey(1) & 0xFF
            if k == ord('q'):
                break
            if k == ord('c'):
                if result.multi_hand_landmarks:
                    lm = result.multi_hand_landmarks[0].landmark
                    feat = landmarks_to_feature_list(lm, w, h)
                    if feat:
                        save_class_csv(args.label, feat, out_dir)
                        collected += 1
                        print(f"Saved sample {collected}/{args.samples}")
                        time.sleep(args.delay)
                else:
                    print("No hand detected; reposition and press 'c' again.")
            if k == ord('a'):
                auto_mode = not auto_mode
                print("Auto mode:", auto_mode)

            # auto capture loop
            if auto_mode and collected < args.samples:
                if result.multi_hand_landmarks and (time.time() - last_auto_time) > args.delay:
                    lm = result.multi_hand_landmarks[0].landmark
                    feat = landmarks_to_feature_list(lm, w, h)
                    if feat:
                        save_class_csv(args.label, feat, out_dir)
                        collected += 1
                        last_auto_time = time.time()
                        print(f"[auto] Saved sample {collected}/{args.samples}")
                if collected >= args.samples:
                    print("Auto collection complete for label:", args.label)
                    auto_mode = False

            if collected >= args.samples:
                print("Requested number of samples collected.")
                break

    cap.release()
    cv2.destroyAllWindows()
    print("Finished.")

if __name__ == "__main__":
    main()
