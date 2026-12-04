"""Deteksi huruf SIBI secara real-time dari webcam dan rangkai menjadi teks.

Tahan satu isyarat beberapa saat sampai bar hijau penuh, lalu hurufnya
ditambahkan ke teks. Untuk mengulang huruf yang sama (misalnya "LL"),
ganti isyarat atau turunkan tangan sebentar, lalu tunjukkan lagi.

J dan Z adalah isyarat bergerak, ditulis lewat mode gambar (lihat sibi/motion.py):
    1. buka telapak, kelima jari direnggangkan (seperti angka 5), tahan 2,5 detik
       sampai bar kuning penuh -> mode gambar aktif
    2. gambar J atau Z di udara dengan UJUNG JEMPOL (garis kuning)
    3. berhenti sebentar -> hurufnya dikenali dan ditambahkan
Selama telapak terbuka dan selama mode gambar, huruf diam tidak ditambahkan.

Tombol:
    SPASI      tambah spasi
    BACKSPACE  hapus huruf terakhir
    W          hapus kata terakhir
    C          hapus semua teks
    Q / ESC    keluar

Contoh:
    python realtime.py
    python realtime.py --camera 1 --hold 20 --threshold 0.7
"""
import argparse
import time
from collections import Counter, deque

import cv2
import joblib
import numpy as np

from sibi.common import (
    CLASSIFIER_PATH,
    create_landmarker,
    draw_hand,
    hand_bbox,
    landmarks_to_array,
    normalize_landmarks,
    to_mp_image,
)
from sibi.motion import ARM_SECONDS, THUMB_TIP, ThumbDrawer


FONT = cv2.FONT_HERSHEY_SIMPLEX

HELP_LINES = [
    ("J / Z", "telapak terbuka 2,5 dtk, gambar pakai jempol"),
    ("SPASI", "tambah spasi"),
    ("BACKSPACE", "hapus huruf"),
    ("W", "hapus kata"),
    ("C", "hapus semua"),
    ("Q", "keluar"),
]


def put_text(img, text, org, scale=0.8, color=(255, 255, 255), thick=2):
    """Teks dengan garis tepi tipis, untuk label di dekat tangan."""
    cv2.putText(img, text, org, FONT, scale, (0, 0, 0), thick + 2, cv2.LINE_AA)
    cv2.putText(img, text, org, FONT, scale, color, thick, cv2.LINE_AA)


def draw_panel(img, x1, y1, x2, y2, alpha=0.65):
    """Kotak gelap semi-transparan sebagai latar teks."""
    x2, y2 = min(x2, img.shape[1]), min(y2, img.shape[0])
    roi = img[y1:y2, x1:x2]
    roi[:] = (roi * (1 - alpha)).astype(roi.dtype)


def draw_help(img, x=10, y=10):
    """Daftar tombol di pojok kiri atas, di atas kotak gelap supaya mudah dibaca."""
    scale, thick, line_h = 0.6, 1, 26
    key_w = max(cv2.getTextSize(k, FONT, scale, 2)[0][0] for k, _ in HELP_LINES)
    desc_w = max(cv2.getTextSize(d, FONT, scale, thick)[0][0] for _, d in HELP_LINES)
    w = key_w + desc_w + 40
    h = line_h * len(HELP_LINES) + 12
    draw_panel(img, x, y, x + w, y + h)
    for i, (key, desc) in enumerate(HELP_LINES):
        ty = y + 26 + i * line_h
        cv2.putText(img, key, (x + 12, ty), FONT, scale, (80, 220, 255), 2, cv2.LINE_AA)
        cv2.putText(img, desc, (x + 24 + key_w, ty), FONT, scale, (255, 255, 255), thick, cv2.LINE_AA)


def delete_last_word(text: str) -> str:
    """Hapus kata terakhir beserta spasi di belakangnya."""
    text = text.rstrip()
    idx = text.rfind(" ")
    return text[: idx + 1] if idx >= 0 else ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--model", default=str(CLASSIFIER_PATH))
    ap.add_argument("--threshold", type=float, default=0.6, help="keyakinan minimal (0-1)")
    ap.add_argument("--hold", type=int, default=15, help="jumlah frame stabil sebelum huruf ditambahkan")
    args = ap.parse_args()

    try:
        bundle = joblib.load(args.model)
    except (ValueError, ModuleNotFoundError, AttributeError) as e:
        raise SystemExit(
            f"Gagal memuat model: {e}\n\n"
            "Penyebab paling umum: program dijalankan dengan Python di luar .venv,\n"
            "yang versi numpy/scikit-learn-nya berbeda. Jalankan dengan:\n"
            "    .venv\\Scripts\\python realtime.py\n"
            "atau klik dua kali jalankan.bat"
        )
    model = bundle["model"]
    print(f"Model: {bundle['name']} (akurasi uji {bundle['accuracy']:.3f})")

    landmarker = create_landmarker(video=True)
    cap = cv2.VideoCapture(args.camera, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise SystemExit(f"Kamera {args.camera} tidak bisa dibuka.")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    history = deque(maxlen=args.hold)
    text = ""
    locked = None  # huruf yang baru saja ditambahkan; harus dilepas dulu sebelum bisa diulang
    drawer = ThumbDrawer()
    static_pause_until = 0.0  # jeda huruf diam sesaat setelah J/Z dikenali
    flash = (None, 0.0)  # huruf bergerak yang baru dikenali, untuk ditampilkan besar
    t0 = time.monotonic()
    last_ts = -1

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.flip(frame, 1)  # tampilan seperti cermin
        h, w = frame.shape[:2]

        now = time.monotonic()
        ts = int((now - t0) * 1000)
        ts = max(ts, last_ts + 1)
        last_ts = ts
        result = landmarker.detect_for_video(to_mp_image(frame), ts)

        letter, conf, pts = None, 0.0, None
        if result.hand_landmarks:
            pts = landmarks_to_array(result.hand_landmarks[0])
            feats = normalize_landmarks(pts, w, h).reshape(1, -1)
            proba = model.predict_proba(feats)[0]
            idx = int(np.argmax(proba))
            letter, conf = model.classes_[idx], float(proba[idx])

            draw_hand(frame, pts)

        # Huruf bergerak (J dan Z): telapak terbuka 2,5 detik, lalu gambar dengan jempol
        gesture = drawer.update(pts, w, h, now)

        if pts is not None and not drawer.drawing:
            x1, y1, x2, y2 = hand_bbox(frame.shape, pts)
            if drawer.palm_open:
                # Pose pemicu, bukan huruf: tampilkan petunjuk alih-alih tebakan huruf
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 255), 2)
                put_text(frame, "Telapak terbuka", (x1, max(y1 - 10, 30)), 1.0, (0, 255, 255))
            else:
                color = (0, 200, 0) if conf >= args.threshold else (0, 165, 255)
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                put_text(frame, f"{letter}  {conf * 100:.0f}%", (x1, max(y1 - 10, 30)), 1.1, color)

        if gesture:
            text += gesture
            history.clear()
            locked = letter  # pose akhir jangan ikut ditambahkan sebagai huruf diam
            static_pause_until = now + 1.0
            flash = (gesture, now)

        if drawer.drawing:
            trail = drawer.trail_pixels()
            if len(trail) > 1:
                cv2.polylines(frame, [np.array(trail, np.int32)], False, (0, 255, 255), 4, cv2.LINE_AA)
            if pts is not None:
                tip = (int(pts[THUMB_TIP, 0] * w), int(pts[THUMB_TIP, 1] * h))
                cv2.circle(frame, tip, 12, (0, 255, 255), 3)
            draw_panel(frame, 0, 0, w, 50, alpha=0.7)
            cv2.putText(frame, "MODE GAMBAR: gambar J atau Z dengan ujung jempol",
                        (20, 34), FONT, 0.8, (0, 255, 255), 2, cv2.LINE_AA)
        elif drawer.palm_open:
            # Bar kuning hitung mundur menuju mode gambar
            remaining = ARM_SECONDS * (1 - drawer.arm_progress)
            cv2.rectangle(frame, (20, h - 150), (20 + int(300 * drawer.arm_progress), h - 135), (0, 255, 255), -1)
            cv2.rectangle(frame, (20, h - 150), (320, h - 135), (255, 255, 255), 1)
            put_text(frame, f"Tahan telapak terbuka {remaining:.1f} dtk untuk mode gambar J/Z",
                     (20, h - 160), 0.6, (0, 255, 255), 1)

        msg = drawer.current_message(now)
        if msg:
            (tw, th), _ = cv2.getTextSize(msg, FONT, 0.8, 2)
            mx, my = (w - tw) // 2, h - 200
            draw_panel(frame, mx - 12, my - th - 12, mx + tw + 12, my + 12)
            cv2.putText(frame, msg, (mx, my), FONT, 0.8, (255, 255, 255), 2, cv2.LINE_AA)

        # Logika merangkai huruf diam
        if drawer.drawing or drawer.palm_open or now < static_pause_until:
            history.clear()
        elif letter is None or conf < args.threshold:
            history.clear()
            if letter is None:
                locked = None
        else:
            if letter != locked:
                locked = None
            history.append(letter)
            top, count = Counter(history).most_common(1)[0]
            if locked is None and count == args.hold and top == letter:
                text += letter
                locked = letter
                history.clear()

        if flash[0] and now - flash[1] < 0.8:
            cv2.putText(frame, flash[0], (w // 2 - 60, h // 2 + 60), FONT, 6, (0, 255, 255), 12, cv2.LINE_AA)

        # Bar kemajuan "tahan isyarat"
        progress = 0.0 if locked else len(history) / args.hold
        cv2.rectangle(frame, (20, h - 110), (20 + int(300 * progress), h - 95), (0, 220, 0), -1)
        cv2.rectangle(frame, (20, h - 110), (320, h - 95), (255, 255, 255), 1)

        # Panel teks
        cv2.rectangle(frame, (0, h - 80), (w, h), (30, 30, 30), -1)
        cv2.putText(frame, text[-50:] + "_", (20, h - 30), FONT, 1.3, (255, 255, 255), 2, cv2.LINE_AA)
        draw_help(frame, y=60 if drawer.drawing else 10)

        cv2.imshow("Deteksi Bahasa Isyarat SIBI", frame)
        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), ord("Q"), 27):
            break
        elif key == ord(" "):
            text += " "
        elif key == 8:
            text = text[:-1]
        elif key in (ord("w"), ord("W")):
            text = delete_last_word(text)
        elif key in (ord("c"), ord("C")):
            text = ""

    cap.release()
    cv2.destroyAllWindows()
    landmarker.close()
    if text.strip():
        print(f"Teks akhir: {text}")


if __name__ == "__main__":
    main()
