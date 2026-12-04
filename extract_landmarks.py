"""Ekstraksi titik tangan dari dataset gambar SIBI menjadi CSV fitur.

Label huruf diambil dari nama file (contoh: bg_01__A_0_png.rf....jpg -> A)
atau dari nama folder induk kalau foldernya bernama satu huruf (dataset/A/x.jpg).

Contoh:
    python extract_landmarks.py --input data_raw --output data/landmarks.csv
"""
import argparse
import csv
import re
from multiprocessing import Pool
from pathlib import Path

import cv2

from sibi.common import (
    FEATURES_CSV,
    N_FEATURES,
    create_landmarker,
    landmarks_to_array,
    normalize_landmarks,
    to_mp_image,
)

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}
# Cocok untuk "bg_01__A_0_png..." maupun "A_33_jpg..."
LETTER_RE = re.compile(r"(?:^|__)([A-Za-z])_\d")

_landmarker = None


def label_from_path(path: Path):
    m = LETTER_RE.search(path.name)
    if m:
        return m.group(1).upper()
    if len(path.parent.name) == 1 and path.parent.name.isalpha():
        return path.parent.name.upper()
    return None


def split_from_path(path: Path) -> str:
    parts = {p.lower() for p in path.parts}
    for s in ("train", "val", "test"):
        if s in parts:
            return s
    return "train"


def _init_worker():
    global _landmarker
    _landmarker = create_landmarker(video=False, min_conf=0.3)


def _detect(img):
    result = _landmarker.detect(to_mp_image(img))
    if not result.hand_landmarks:
        return None
    h, w = img.shape[:2]
    return normalize_landmarks(landmarks_to_array(result.hand_landmarks[0]), w, h).tolist()


def _process(args):
    """Kembalikan fitur gambar asli dan gambar yang dicerminkan (tangan kiri).

    Gambar dicerminkan sungguhan lalu dideteksi ulang, karena hasil MediaPipe
    untuk tangan kiri tidak persis sama dengan sekadar membalik koordinat x.
    """
    path_str, flip = args
    img = cv2.imread(path_str)
    if img is None:
        return []
    out = [("", _detect(img))]
    if flip:
        out.append(("flip_", _detect(cv2.flip(img, 1))))
    return [(prefix, f) for prefix, f in out if f is not None]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="data_raw", help="folder berisi gambar (dicari rekursif)")
    ap.add_argument("--output", default=str(FEATURES_CSV))
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument(
        "--include-augmented",
        action="store_true",
        help="ikut sertakan folder *with_augmentation* (default: dilewati, "
        "karena isinya salinan gambar asli yang diputar/diberi noise)",
    )
    ap.add_argument("--no-flip", action="store_true", help="jangan tambah versi gambar dicerminkan")
    args = ap.parse_args()

    files = []
    for p in sorted(Path(args.input).rglob("*")):
        if p.suffix.lower() not in IMAGE_EXTS:
            continue
        if not args.include_augmented and "with_augmentation" in str(p).lower():
            continue
        label = label_from_path(p)
        if label:
            files.append((p, label))

    if not files:
        raise SystemExit(f"Tidak ada gambar berlabel di '{args.input}'.")
    print(f"Memproses {len(files)} gambar dengan {args.workers} worker ...")

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    ok = fail = 0
    with open(out, "w", newline="") as f, Pool(args.workers, initializer=_init_worker) as pool:
        writer = csv.writer(f)
        writer.writerow(["label", "split", "source"] + [f"f{i}" for i in range(N_FEATURES)])
        jobs = [(str(p), not args.no_flip) for p, _ in files]
        results = pool.imap(_process, jobs, chunksize=32)
        for i, ((path, label), samples) in enumerate(zip(files, results), 1):
            if not samples:
                fail += 1
            for prefix, feats in samples:
                ok += 1
                writer.writerow([label, split_from_path(path), prefix + path.name]
                                + [f"{v:.5f}" for v in feats])
            if i % 500 == 0 or i == len(files):
                print(f"  {i}/{len(files)}  sampel: {ok}  gambar gagal: {fail}")

    print(f"Selesai. {ok} sampel disimpan ke {out} ({fail} gambar tanpa tangan terdeteksi).")


if __name__ == "__main__":
    main()
