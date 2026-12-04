"""Huruf bergerak SIBI (J dan Z) lewat "mode gambar" dengan ujung jempol.

Dataset gambar tidak punya J dan Z karena keduanya isyarat bergerak. Supaya
tidak ada garis yang muncul tanpa sengaja, J dan Z ditulis lewat mode khusus:

1. Buka telapak dengan kelima jari direnggangkan (seperti angka 5) dan tahan
   selama ARM_SECONDS (2,5 detik) -> mode gambar aktif. Pose ini bukan huruf
   SIBI, jadi tidak bentrok dengan huruf diam (di dataset: 0-1 dari 2.855 foto).
2. Gambar huruf J atau Z di udara dengan UJUNG JEMPOL (jari lain diabaikan).
3. Berhenti sebentar (STROKE_END_SECONDS) -> bentuk garis dikenali sebagai J atau Z.

Semua jarak diukur dalam satuan "panjang telapak" (pergelangan ke pangkal
jari tengah), jadi tidak bergantung pada jarak tangan ke kamera.
"""
import time

import numpy as np

THUMB_TIP = 4

# --- Pengaturan (bisa disetel) ---------------------------------------------
ARM_SECONDS = 2.5         # lama telapak terbuka harus ditahan sebelum mode gambar aktif
PALM_GRACE_FRAMES = 6     # toleransi frame saat pose telapak terbuka sempat tidak terbaca
# Batas pose telapak terbuka (lihat is_open_palm)
PALM_FINGER_STRAIGHT = 1.25  # rasio ujung/sendi-tengah ke pergelangan: semua jari lurus
PALM_THUMB_OUT = 0.65        # jarak ujung jempol ke pangkal telunjuk: jempol keluar
PALM_FINGER_GAP = 0.28       # jarak antar ujung jari: jari-jari direnggangkan
SMOOTHING = 0.5           # 0-1, makin kecil garis makin halus
MIN_STEP = 0.05           # gerakan jempol lebih kecil dari ini diabaikan
STROKE_END_SECONDS = 0.7  # jempol diam selama ini = goresan selesai, lalu dikenali
STOP_RADIUS = 0.15        # jempol dianggap diam kalau tetap dalam radius ini (abaikan getaran)
MIN_STROKE_SPREAD = 0.4   # goresan harus sepanjang ini sebelum dicoba dikenali
IDLE_TIMEOUT = 8.0        # keluar dari mode gambar kalau tidak ada goresan selama ini
LOST_HAND_FRAMES = 15     # keluar dari mode gambar kalau tangan hilang selama ini


# --- Pengenalan bentuk garis -------------------------------------------------

def _rdp(pts: np.ndarray, eps: float) -> np.ndarray:
    """Sederhanakan lintasan (Ramer-Douglas-Peucker) menjadi beberapa garis lurus."""
    if len(pts) < 3:
        return pts
    a, b = pts[0], pts[-1]
    ab = b - a
    n = np.linalg.norm(ab)
    if n < 1e-9:
        d = np.linalg.norm(pts - a, axis=1)
    else:
        d = np.abs(ab[0] * (pts[:, 1] - a[1]) - ab[1] * (pts[:, 0] - a[0])) / n
    i = int(np.argmax(d))
    if d[i] > eps:
        left = _rdp(pts[: i + 1], eps)
        right = _rdp(pts[i:], eps)
        return np.vstack([left[:-1], right])
    return np.vstack([a, b])


def _segments(path: np.ndarray, eps: float = 0.25, min_len: float = 0.2):
    """Ubah lintasan menjadi daftar vektor garis (dx, dy), gabungkan yang searah."""
    simple = _rdp(path, eps)
    segs = [s for s in np.diff(simple, axis=0) if np.linalg.norm(s) >= min_len]
    merged = []
    for s in segs:
        if merged:
            prev = merged[-1]
            cos = np.dot(prev, s) / (np.linalg.norm(prev) * np.linalg.norm(s))
            if cos > 0.85:
                merged[-1] = prev + s
                continue
        merged.append(np.array(s, dtype=np.float32))
    return merged


def total_turn(path: np.ndarray, min_step: float = 0.1) -> float:
    """Total putaran arah lintasan dalam derajat (bertanda). Lingkaran penuh = ±360.
    Titik diambil berjarak min_step supaya getaran kecil tidak menambah putaran palsu."""
    pts = [path[0]]
    for p in path[1:]:
        if np.linalg.norm(p - pts[-1]) >= min_step:
            pts.append(p)
    if len(pts) < 3:
        return 0.0
    d = np.diff(np.array(pts), axis=0)
    ang = np.arctan2(d[:, 1], d[:, 0])
    turn = np.diff(ang)
    turn = (turn + np.pi) % (2 * np.pi) - np.pi
    return float(np.degrees(turn.sum()))


def is_z(path: np.ndarray, min_stroke: float = 0.5) -> bool:
    """Mendatar, serong ke bawah ke arah sebaliknya, mendatar lagi.
    path dalam satuan panjang telapak, sumbu y ke bawah."""
    segs = _segments(path)
    for s1, s2, s3 in zip(segs, segs[1:], segs[2:]):
        horiz1 = abs(s1[0]) >= min_stroke and abs(s1[1]) < 0.6 * abs(s1[0])
        horiz3 = abs(s3[0]) >= min_stroke and abs(s3[1]) < 0.6 * abs(s3[0])
        diag = (
            np.linalg.norm(s2) >= min_stroke
            and np.sign(s2[0]) == -np.sign(s1[0])
            and s2[1] > 0
            and s2[1] >= 0.4 * abs(s2[0])
        )
        if horiz1 and diag and horiz3 and np.sign(s3[0]) == np.sign(s1[0]):
            return True
    return False


def is_j(path: np.ndarray, min_drop: float = 0.3, min_hook: float = 0.15) -> bool:
    """Turun, lalu melengkung ke samping dari titik terendah."""
    if len(path) < 4:
        return False
    i_low = int(np.argmax(path[:, 1]))
    i_top = int(np.argmin(path[: i_low + 1, 1]))
    descent = path[i_top : i_low + 1]
    drop = path[i_low, 1] - path[i_top, 1]
    if drop < min_drop:
        return False
    # Bagian turun boleh sedikit miring, tapi tidak boleh lebih banyak ke samping
    if np.ptp(descent[:, 0]) > 1.0 * drop:
        return False
    after = path[i_top:]
    sideways = np.abs(after[:, 0] - path[i_top, 0]).max()  # seberapa jauh kaitnya ke samping
    rise = path[i_low, 1] - path[i_low:, 1].min()           # seberapa tinggi naik lagi setelah dasar
    if sideways < min_hook or rise > 0.8 * drop:
        return False
    # Harus ada lengkungan (garis lurus = 0 derajat), tapi bukan lingkaran (~360 derajat)
    return 40 <= abs(total_turn(after)) and abs(total_turn(path)) < 250


def classify_stroke(path: np.ndarray):
    """Kembalikan 'Z', 'J', atau None untuk satu goresan utuh.

    Awal goresan sering berisi gerakan transisi (misalnya jempol berpindah saat
    tangan berubah dari telapak terbuka), jadi bagian awal dicoba dipotong.
    """
    if is_z(path):
        return "Z"
    for k in range(0, max(len(path) - 4, 1)):
        if is_j(path[k:]):
            return "J"
    return None


# --- Mode gambar -------------------------------------------------------------

def _palm_px(points, w, h) -> float:
    return max(float(np.linalg.norm((points[9, :2] - points[0, :2]) * [w, h])), 1e-6)


def is_open_palm(points, w: int, h: int) -> bool:
    """Telapak terbuka dengan kelima jari lurus dan direnggangkan (pose angka 5).

    Berbeda dari huruf B (jari rapat, jempol terlipat) dan C (jari melengkung).
    """
    p = points * np.array([w, h, w], dtype=np.float32)
    wrist = p[0]
    palm = max(float(np.linalg.norm(p[9] - wrist)), 1e-6)
    straight = min(
        np.linalg.norm(p[tip] - wrist) / max(np.linalg.norm(p[pip] - wrist), 1e-6)
        for pip, tip in ((6, 8), (10, 12), (14, 16), (18, 20))
    )
    thumb_out = np.linalg.norm(p[4] - p[5]) / palm
    tips = [p[i, :2] for i in (8, 12, 16, 20)]
    gap = min(np.linalg.norm(a - b) for a, b in zip(tips, tips[1:])) / palm
    return straight > PALM_FINGER_STRAIGHT and thumb_out > PALM_THUMB_OUT and gap > PALM_FINGER_GAP


class ThumbDrawer:
    """Mengatur mode gambar: telapak terbuka -> gambar dengan jempol -> kenali J/Z.

    Atribut untuk tampilan:
        drawing       True selama mode gambar aktif
        palm_open     True kalau pose telapak terbuka sedang terlihat
                      (huruf diam jangan ditambahkan selama ini)
        arm_progress  0-1, kemajuan menahan telapak terbuka
        just_started  True tepat pada frame mode gambar baru aktif
        message       pesan singkat untuk ditampilkan (mis. "tidak dikenali")
    """

    def __init__(self):
        self.drawing = False
        self.message, self.message_time = None, 0.0
        self._reset_arming()
        self._reset_stroke()

    # -- bagian "tahan telapak terbuka" --
    def _reset_arming(self):
        self.palm_since = None
        self.palm_misses = 0
        self.palm_open = False
        self.arm_progress = 0.0

    # -- bagian goresan --
    def _reset_stroke(self):
        self.smooth = None
        self.trail = []  # titik (x_px, y_px)
        self.palms = []
        self.stop_anchor = None  # posisi jempol saat mulai diam
        self.stop_since = None

    def _say(self, text, now):
        self.message, self.message_time = text, now

    def cancel(self, now=None):
        self.drawing = False
        self._reset_arming()
        self._reset_stroke()

    def update(self, points, w: int, h: int, now: float = None):
        """Panggil tiap frame. points=None kalau tidak ada tangan.
        Kembalikan 'J' / 'Z' saat goresan dikenali, selain itu None."""
        now = time.monotonic() if now is None else now
        self.just_started = False
        if self.drawing:
            return self._update_drawing(points, w, h, now)
        self._update_arming(points, w, h, now)
        return None

    def _update_arming(self, points, w, h, now):
        if points is not None and is_open_palm(points, w, h):
            self.palm_misses = 0
            if self.palm_since is None:
                self.palm_since = now
        else:
            # Toleransi beberapa frame supaya hitungan tidak ter-reset karena kedipan deteksi
            self.palm_misses += 1
            if self.palm_misses > PALM_GRACE_FRAMES:
                self._reset_arming()
                return
        if self.palm_since is None:
            return
        self.palm_open = True
        self.arm_progress = min((now - self.palm_since) / ARM_SECONDS, 1.0)
        if self.arm_progress >= 1.0:
            self._reset_arming()
            self.drawing = True
            self.just_started = True
            self.lost = 0
            self.mode_activity = now
            self._reset_stroke()
            self._say("Mode gambar aktif: gambar J atau Z dengan ujung jempol", now)

    def _update_drawing(self, points, w, h, now):
        if points is None:
            self.lost += 1
            if self.lost > LOST_HAND_FRAMES:
                self._say("Mode gambar selesai (tangan hilang)", now)
                self.cancel()
            return None
        self.lost = 0

        palm = _palm_px(points, w, h)
        tip = points[THUMB_TIP, :2] * [w, h]
        self.smooth = tip if self.smooth is None else SMOOTHING * tip + (1 - SMOOTHING) * self.smooth

        if not self.trail or np.linalg.norm(self.smooth - self.trail[-1]) >= MIN_STEP * palm:
            self.trail.append(self.smooth.copy())
            self.palms.append(palm)

        # Deteksi "jempol berhenti": tetap dalam radius kecil, getaran diabaikan
        if self.stop_anchor is None or np.linalg.norm(self.smooth - self.stop_anchor) > STOP_RADIUS * palm:
            self.stop_anchor, self.stop_since = self.smooth.copy(), now
            self.mode_activity = now

        if now - self.stop_since >= STROKE_END_SECONDS and len(self.trail) >= 4:
            scale = float(np.median(self.palms))
            path = np.array(self.trail) / scale
            spread = np.linalg.norm(path - path[0], axis=1).max()
            if spread >= MIN_STROKE_SPREAD:
                letter = classify_stroke(path)
                if letter:
                    self.cancel()
                    return letter
                self._say("Bentuk tidak dikenali, coba gambar lagi", now)
                self._reset_stroke()
                self.smooth = tip

        if now - self.mode_activity > IDLE_TIMEOUT:
            self._say("Mode gambar selesai (tidak ada gerakan)", now)
            self.cancel()
        return None

    def trail_pixels(self):
        return [(int(x), int(y)) for x, y in self.trail]

    def current_message(self, now, duration=2.0):
        if self.message and now - self.message_time < duration:
            return self.message
        return None
