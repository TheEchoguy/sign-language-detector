# src/eval_confusion.py
import argparse
from pathlib import Path
import pandas as pd
import numpy as np
import joblib
import torch
import torch.nn as nn
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score
import matplotlib.pyplot as plt
import itertools
from utils import project_root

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
    def forward(self, x): return self.net(x)

def plot_confusion_matrix(cm, classes, out_path=None, normalize=False, title='Confusion matrix'):
    """
    Plots and optionally saves confusion matrix.
    """
    if normalize:
        cm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    fig, ax = plt.subplots(figsize=(6,6))
    im = ax.imshow(cm, interpolation='nearest')
    ax.set_title(title)
    tick_marks = np.arange(len(classes))
    ax.set_xticks(tick_marks)
    ax.set_yticks(tick_marks)
    ax.set_xticklabels(classes, rotation=45, ha='right')
    ax.set_yticklabels(classes)
    fmt = '.2f' if normalize else 'd'
    thresh = cm.max() / 2.
    for i, j in itertools.product(range(cm.shape[0]), range(cm.shape[1])):
        ax.text(j, i, format(cm[i, j], fmt),
                horizontalalignment="center",
                verticalalignment="center",
                fontsize=10)
    ax.set_ylabel('True label')
    ax.set_xlabel('Predicted label')
    fig.tight_layout()
    if out_path:
        plt.savefig(out_path, bbox_inches='tight')
    plt.show()
    plt.close(fig)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_csv", default=None, help="Path to dataset CSV")
    parser.add_argument("--scaler", default=None, help="Path to scaler.pkl")
    parser.add_argument("--model", default=None, help="Path to final_model.pt")
    parser.add_argument("--labels", default=None, help="Path to labels.txt")
    parser.add_argument("--test_size", type=float, default=0.15)
    parser.add_argument("--random_state", type=int, default=42)
    parser.add_argument("--out_png", default=None, help="Where to save confusion matrix image")
    args = parser.parse_args()

    root = project_root()
    data_csv = Path(args.data_csv) if args.data_csv else root / "data" / "processed" / "dataset.csv"
    model_path = Path(args.model) if args.model else root / "models" / "final_model.pt"
    scaler_path = Path(args.scaler) if args.scaler else root / "models" / "scaler.pkl"
    labels_path = Path(args.labels) if args.labels else root / "src" / "labels.txt"
    out_png = Path(args.out_png) if args.out_png else root / "data" / "processed" / "confusion_matrix.png"

    if not data_csv.exists():
        raise FileNotFoundError(f"Dataset not found at {data_csv}")
    if not model_path.exists() or not scaler_path.exists():
        raise FileNotFoundError("Model or scaler missing. Train first.")

    labels = [l.strip() for l in open(labels_path, "r", encoding="utf-8").read().splitlines() if l.strip()]

    # load dataset
    df = pd.read_csv(data_csv, header=None)
    y = df.iloc[:,0].values
    X = df.iloc[:,1:].values.astype(np.float32)

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=args.test_size,
                                                        stratify=y, random_state=args.random_state)

    # load scaler and model
    scaler = joblib.load(scaler_path)
    X_test_scaled = scaler.transform(X_test)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    input_dim = X_test_scaled.shape[1]
    model = MLP(input_dim, len(labels)).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    with torch.no_grad():
        Xt = torch.tensor(X_test_scaled, dtype=torch.float32).to(device)
        out = model(Xt)
        preds = torch.softmax(out, dim=1).argmax(dim=1).cpu().numpy()

    acc = accuracy_score(y_test, preds)
    print(f"\nTest accuracy: {acc:.4f}\n")
    print("Classification report:\n")
    print(classification_report(y_test, preds, target_names=labels))

    cm = confusion_matrix(y_test, preds)
    print("Confusion matrix (rows=true, cols=pred):\n")
    print(cm)

    out_png.parent.mkdir(parents=True, exist_ok=True)
    plot_confusion_matrix(cm, classes=labels, out_path=out_png, normalize=False,
                          title=f'Confusion matrix (acc={acc:.3f})')
    print(f"\nSaved confusion matrix image to: {out_png.resolve()}")

if __name__ == "__main__":
    main()
