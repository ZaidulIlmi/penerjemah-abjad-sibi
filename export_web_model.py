"""Ekspor model MLP (models/sibi_classifier.joblib) ke JSON untuk website.

Website menjalankan model langsung di browser: StandardScaler -> Dense+ReLU -> ... -> softmax.
Jalankan ulang setiap kali selesai `python train.py`.

    python export_web_model.py
"""
import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline

from sibi.common import CLASSIFIER_PATH, ROOT

OUT = ROOT / "web" / "model" / "sibi_mlp.json"


def r(a, digits=6):
    return np.round(np.asarray(a, dtype=np.float64), digits).tolist()


def main():
    bundle = joblib.load(CLASSIFIER_PATH)
    model = bundle["model"]
    if not (isinstance(model, Pipeline) and isinstance(model[-1], MLPClassifier)):
        raise SystemExit(
            f"Model terbaik saat ini adalah {bundle['name']}, bukan MLP. "
            "Website hanya mendukung MLP; latih ulang atau paksa MLP di train.py."
        )
    scaler, mlp = model[0], model[-1]
    if mlp.activation != "relu" or mlp.out_activation_ != "softmax":
        raise SystemExit(f"Aktivasi tidak didukung: {mlp.activation}/{mlp.out_activation_}")

    data = {
        "classes": [str(c) for c in mlp.classes_],
        "accuracy": round(float(bundle["accuracy"]), 4),
        "mean": r(scaler.mean_),
        "scale": r(scaler.scale_),
        "layers": [{"W": r(W), "b": r(b)} for W, b in zip(mlp.coefs_, mlp.intercepts_)],
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(data, separators=(",", ":")))
    print(f"Model diekspor ke {OUT} ({OUT.stat().st_size / 1024:.0f} KB)")


if __name__ == "__main__":
    main()
