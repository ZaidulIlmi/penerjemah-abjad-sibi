"""Rekam data isyarat dari tanganmu sendiri lewat webcam (opsional).

Data tambahan dari kamera dan tanganmu sendiri biasanya menaikkan akurasi
saat dipakai di realtime.py. Hasilnya disimpan ke data/landmarks_custom.csv
dan otomatis ikut dipakai oleh train.py.

Cara pakai:
    python collect_data.py
    - Tekan tombol huruf (A-Z) untuk mulai merekam huruf itu.
    - Gerakkan tangan sedikit (geser, putar, maju-mundur) selama perekaman
      supaya datanya bervariasi.
    - Q / ESC untuk keluar.
"""
import argparse
import csv
import time

import cv2

from sibi.common import (
    CUSTOM_CSV,
    N_FEATURES,
    create_landmarker,
    draw_hand,
    landmarks_to_array,
    normalize_landmarks,
    to_mp_image,
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--samples", type=int, default=150, help="jumlah sampel per sesi rekam")
    args = ap.parse_args()

    CUSTOM_CSV.parent.mkdir(parents=True, exist_ok=True)
    new_file = not CUSTOM_CSV.exists()
    f = open(CUSTOM_CSV, "a", newline="")
    writer = csv.writer(f)
    if new_file:
        writer.writerow(["label", "split", "source"] + [f"f{i}" for i in range(N_FEATURES)])

    landmarker = create_landmarker(video=True)
    cap = cv2.VideoCapture(args.camera, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise SystemExit(f"Kamera {args.camera} tidak bisa dibuka.")

    recording, remaining, counts = None, 0, {}
    t0, last_ts = time.monotonic(), -1

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.flip(frame, 1)
        h, w = frame.shape[:2]
        ts = max(int((time.monotonic() - t0) * 1000), last_ts + 1)
        last_ts = ts
        result = landmarker.detect_for_video(to_mp_image(frame), ts)

        if result.hand_landmarks:
            pts = landmarks_to_array(result.hand_landmarks[0])
            draw_hand(frame, pts)
            if recording and remaining > 0:
                feats = normalize_landmarks(pts, w, h)
                writer.writerow([recording, "train", "webcam"] + [f"{v:.5f}" for v in feats])
                remaining -= 1
                counts[recording] = counts.get(recording, 0) + 1
                if remaining == 0:
                    print(f"Selesai merekam {recording} (total sesi ini: {counts[recording]})")
                    recording = None
                    f.flush()

        status = (f"MEREKAM {recording}: sisa {remaining}" if recording
                  else "Tekan huruf A-Z untuk merekam, Q untuk keluar")
        cv2.putText(frame, status, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9,
                    (0, 0, 255) if recording else (0, 255, 0), 2, cv2.LINE_AA)
        cv2.imshow("Rekam Data SIBI", frame)

        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            break
        if not recording and (ord("a") <= key <= ord("z")):
            recording, remaining = chr(key).upper(), args.samples
            print(f"Merekam huruf {recording} ...")

    cap.release()
    cv2.destroyAllWindows()
    landmarker.close()
    f.close()
    print(f"Data disimpan ke {CUSTOM_CSV}. Jalankan 'python train.py' untuk melatih ulang.")


if __name__ == "__main__":
    main()
