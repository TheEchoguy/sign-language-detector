# src/train.py
import os
from pathlib import Path
import argparse
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import joblib
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from utils import project_root

class LandmarksDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.long)
    def __len__(self): return len(self.X)
    def __getitem__(self, idx): return self.X[idx], self.y[idx]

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

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_csv", default=None, help="CSV path (default: data/processed/dataset.csv)")
    parser.add_argument("--labels_file", default=None, help="labels.txt path (default src/labels.txt)")
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--out_dir", default=None, help="models output dir (default models/)")
    args = parser.parse_args()

    root = project_root()
    data_csv = Path(args.data_csv) if args.data_csv else root / "data" / "processed" / "dataset.csv"
    labels_file = Path(args.labels_file) if args.labels_file else root / "src" / "labels.txt"
    out_dir = Path(args.out_dir) if args.out_dir else root / "models"
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    if not data_csv.exists():
        raise FileNotFoundError(f"Dataset not found at {data_csv}. Run utils.build_dataset_csv or collect data first.")

    df = pd.read_csv(data_csv, header=None)
    y = df.iloc[:,0].values
    X = df.iloc[:,1:].values.astype(np.float32)
    print("Loaded dataset:", X.shape, "labels:", np.unique(y))

    scaler = StandardScaler()
    X = scaler.fit_transform(X)
    joblib.dump(scaler, out_dir / "scaler.pkl")
    print("Saved scaler to", out_dir / "scaler.pkl")

    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.15, stratify=y, random_state=42)

    train_ds = LandmarksDataset(X_train, y_train)
    val_ds = LandmarksDataset(X_val, y_val)
    train_loader = DataLoader(train_ds, batch_size=args.batch, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch, shuffle=False)

    labels = [l.strip() for l in open(labels_file, "r", encoding="utf-8").read().splitlines() if l.strip()]
    n_classes = len(labels)
    model = MLP(X.shape[1], n_classes).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=args.lr)

    best_val = 0.0
    for epoch in range(1, args.epochs + 1):
        model.train()
        total, correct = 0, 0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            out = model(xb)
            loss = criterion(out, yb)
            loss.backward()
            optimizer.step()
            preds = out.argmax(dim=1)
            total += yb.size(0)
            correct += (preds == yb).sum().item()
        train_acc = correct / total if total>0 else 0.0

        model.eval()
        total, correct = 0, 0
        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(device), yb.to(device)
                out = model(xb)
                preds = out.argmax(dim=1)
                total += yb.size(0)
                correct += (preds == yb).sum().item()
        val_acc = correct / total if total>0 else 0.0

        print(f"Epoch {epoch}/{args.epochs}  TrainAcc: {train_acc:.4f}  ValAcc: {val_acc:.4f}")
        if val_acc > best_val:
            best_val = val_acc
            torch.save(model.state_dict(), out_dir / "final_model.pt")
            print(f"[saved] New best model (val_acc={best_val:.4f}) -> {out_dir/'final_model.pt'}")

    print("Training finished. Best val acc:", best_val)

if __name__ == "__main__":
    main()
