"""Latih classifier huruf SIBI dari CSV fitur titik tangan.

Contoh:
    python train.py
    python train.py --csv data/landmarks.csv data/landmarks_custom.csv
"""
import argparse
import re
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from sibi.common import CLASSIFIER_PATH, CUSTOM_CSV, FEATURES_CSV


SOURCE_RE = re.compile(r"(?:^|_)([A-Za-z])_(\d+)_")


def group_key(source: str, row: int) -> str:
    """Kunci foto asli, contoh 'bg_03__M_46_png...' / 'flip_M_46_jpg...' -> 'M_46'."""
    m = SOURCE_RE.search(source)
    return f"{m.group(1).upper()}_{m.group(2)}" if m else f"row_{row}"


def load(csv_paths):
    frames = []
    for p in csv_paths:
        p = Path(p)
        if p.exists():
            df = pd.read_csv(p)
            print(f"  {p}: {len(df)} sampel")
            frames.append(df)
    if not frames:
        raise SystemExit("Tidak ada CSV fitur. Jalankan extract_landmarks.py dulu.")
    return pd.concat(frames, ignore_index=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", nargs="+", default=[str(FEATURES_CSV), str(CUSTOM_CSV)])
    ap.add_argument("--output", default=str(CLASSIFIER_PATH))
    args = ap.parse_args()

    print("Memuat data:")
    df = load(args.csv)
    feat_cols = [c for c in df.columns if c.startswith("f")]

    # Gambar multi_bg di dataset UM adalah foto yang sama dengan latar ditempel
    # (bg_01__A_5 ... bg_05__A_5 dan A_5 adalah satu foto). Split bawaan dataset
    # mencampur foto yang sama ke train dan test, jadi kita bagi ulang per foto asli.
    df["group"] = [group_key(s, i) for i, s in enumerate(df["source"])]
    groups = df.groupby("group")["label"].first()
    train_groups, test_groups = train_test_split(
        groups.index, test_size=0.2, stratify=groups.values, random_state=42
    )
    is_webcam = df["source"] == "webcam"  # data rekaman sendiri selalu dipakai untuk latih
    train_df = df[df["group"].isin(set(train_groups)) | is_webcam]
    test_df = df[df["group"].isin(set(test_groups)) & ~is_webcam]

    X_train, y_train = train_df[feat_cols].to_numpy(np.float32), train_df["label"].to_numpy()
    X_test, y_test = test_df[feat_cols].to_numpy(np.float32), test_df["label"].to_numpy()

    labels = sorted(set(y_train))
    print(f"\nKelas ({len(labels)}): {' '.join(labels)}")
    print(f"Data latih: {len(X_train)}  Data uji: {len(X_test)}\n")

    candidates = {
        "MLP": make_pipeline(
            StandardScaler(),
            MLPClassifier(hidden_layer_sizes=(256, 128), alpha=1e-3, max_iter=400,
                          early_stopping=True, random_state=42),
        ),
        "RandomForest": RandomForestClassifier(n_estimators=300, n_jobs=-1, random_state=42),
    }

    best_name, best_model, best_acc = None, None, -1.0
    for name, model in candidates.items():
        model.fit(X_train, y_train)
        acc = accuracy_score(y_test, model.predict(X_test))
        print(f"{name:13s} akurasi uji: {acc:.4f}")
        if acc > best_acc:
            best_name, best_model, best_acc = name, model, acc

    print(f"\nModel terbaik: {best_name} ({best_acc:.4f})\n")
    y_pred = best_model.predict(X_test)
    print(classification_report(y_test, y_pred, digits=3, zero_division=0))

    # Tampilkan pasangan huruf yang paling sering tertukar
    cm = confusion_matrix(y_test, y_pred, labels=labels)
    np.fill_diagonal(cm, 0)
    pairs = sorted(((cm[i, j], labels[i], labels[j]) for i in range(len(labels))
                    for j in range(len(labels)) if cm[i, j]), reverse=True)[:8]
    if pairs:
        print("Huruf yang paling sering tertukar (asli -> tebakan):")
        for n, a, b in pairs:
            print(f"  {a} -> {b}: {n}x")

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": best_model, "labels": labels, "name": best_name, "accuracy": best_acc}, out)
    print(f"\nModel disimpan ke {out}")


if __name__ == "__main__":
    main()
