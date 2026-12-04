"""Fungsi bersama: deteksi tangan dengan MediaPipe dan ekstraksi fitur."""
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions, vision

ROOT = Path(__file__).resolve().parent.parent
HAND_MODEL_PATH = ROOT / "models" / "hand_landmarker.task"
CLASSIFIER_PATH = ROOT / "models" / "sibi_classifier.joblib"
FEATURES_CSV = ROOT / "data" / "landmarks.csv"
CUSTOM_CSV = ROOT / "data" / "landmarks_custom.csv"

HAND_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/latest/hand_landmarker.task"
)

# Pasangan titik untuk menggambar kerangka tangan
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (0, 17), (17, 18), (18, 19), (19, 20),
]

N_FEATURES = 21 * 3


def ensure_hand_model():
    """Unduh model MediaPipe kalau belum ada."""
    if HAND_MODEL_PATH.exists():
        return
    import urllib.request

    HAND_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    print(f"Mengunduh model tangan ke {HAND_MODEL_PATH} ...")
    urllib.request.urlretrieve(HAND_MODEL_URL, HAND_MODEL_PATH)


def create_landmarker(video: bool = False, min_conf: float = 0.5):
    """Buat HandLandmarker. video=True untuk webcam (lebih cepat, pakai tracking)."""
    ensure_hand_model()
    options = vision.HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(HAND_MODEL_PATH)),
        running_mode=vision.RunningMode.VIDEO if video else vision.RunningMode.IMAGE,
        num_hands=1,
        min_hand_detection_confidence=min_conf,
        min_hand_presence_confidence=min_conf,
        min_tracking_confidence=min_conf,
    )
    return vision.HandLandmarker.create_from_options(options)


def to_mp_image(bgr: np.ndarray) -> mp.Image:
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    return mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))


def landmarks_to_array(hand_landmarks) -> np.ndarray:
    """List 21 NormalizedLandmark -> array (21, 3)."""
    return np.array([[p.x, p.y, p.z] for p in hand_landmarks], dtype=np.float32)


def normalize_landmarks(points: np.ndarray, image_w: int = 1, image_h: int = 1) -> np.ndarray:
    """Ubah 21 titik tangan menjadi 63 fitur yang tidak bergantung pada
    posisi tangan di layar dan jarak tangan ke kamera.

    - x dan y dikali ukuran gambar supaya rasio aspek benar
    - semua titik dibuat relatif terhadap pergelangan (titik 0)
    - diskalakan dengan jarak terjauh dari pergelangan
    """
    pts = points.copy()
    pts[:, 0] *= image_w
    pts[:, 1] *= image_h
    pts[:, 2] *= image_w  # z MediaPipe berskala sama dengan x
    pts -= pts[0]
    scale = np.max(np.linalg.norm(pts[:, :2], axis=1))
    if scale > 0:
        pts /= scale
    return pts.flatten()


def draw_hand(frame: np.ndarray, points: np.ndarray, color=(0, 255, 0)):
    """Gambar kerangka tangan di atas frame (points dalam koordinat ternormalisasi 0-1)."""
    h, w = frame.shape[:2]
    px = [(int(x * w), int(y * h)) for x, y, _ in points]
    for a, b in HAND_CONNECTIONS:
        cv2.line(frame, px[a], px[b], color, 2)
    for p in px:
        cv2.circle(frame, p, 4, (0, 0, 255), -1)


def hand_bbox(frame_shape, points: np.ndarray, pad: int = 20):
    h, w = frame_shape[:2]
    xs, ys = points[:, 0] * w, points[:, 1] * h
    return (
        max(int(xs.min()) - pad, 0),
        max(int(ys.min()) - pad, 0),
        min(int(xs.max()) + pad, w - 1),
        min(int(ys.max()) + pad, h - 1),
    )
