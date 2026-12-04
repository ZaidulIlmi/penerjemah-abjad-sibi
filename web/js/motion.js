// Huruf bergerak SIBI (J dan Z) lewat "mode gambar" dengan ujung jempol.
// Port langsung dari sibi/motion.py — kalau mengubah aturan, ubah keduanya.
//
// 1. Buka telapak, kelima jari direnggangkan (seperti angka 5), tahan ARM_SECONDS.
// 2. Gambar J atau Z di udara dengan ujung jempol.
// 3. Berhenti sebentar -> bentuk garis dikenali sebagai J atau Z.
//
// Semua jarak dalam satuan "panjang telapak" (pergelangan ke pangkal jari tengah).

export const THUMB_TIP = 4;

export const SETTINGS = {
  ARM_SECONDS: 2.5,          // lama telapak terbuka ditahan sebelum mode gambar aktif
  PALM_GRACE_FRAMES: 6,      // toleransi frame saat pose telapak terbuka sempat tidak terbaca
  PALM_FINGER_STRAIGHT: 1.25,
  PALM_THUMB_OUT: 0.65,
  PALM_FINGER_GAP: 0.28,
  SMOOTHING: 0.5,            // 0-1, makin kecil garis makin halus
  MIN_STEP: 0.05,            // gerakan jempol lebih kecil dari ini diabaikan
  STROKE_END_SECONDS: 0.7,   // jempol diam selama ini = goresan selesai
  STOP_RADIUS: 0.15,         // radius "diam" untuk jempol (abaikan getaran)
  MIN_STROKE_SPREAD: 0.4,    // goresan harus sepanjang ini sebelum dikenali
  IDLE_TIMEOUT: 8.0,         // keluar dari mode gambar kalau tidak ada goresan
  LOST_HAND_FRAMES: 15,      // keluar dari mode gambar kalau tangan hilang
};

// ---------- geometri kecil ----------
const sub = (a, b) => [a[0] - b[0], a[1] - b[1]];
const norm = (v) => Math.hypot(v[0], v[1]);
const sign = (v) => (v > 0 ? 1 : v < 0 ? -1 : 0);
const ptp = (arr) => Math.max(...arr) - Math.min(...arr);
const median = (arr) => {
  const s = [...arr].sort((a, b) => a - b);
  const m = s.length >> 1;
  return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2;
};
const argmax = (arr) => arr.reduce((bi, v, i) => (v > arr[bi] ? i : bi), 0);
const argmin = (arr) => arr.reduce((bi, v, i) => (v < arr[bi] ? i : bi), 0);

// ---------- pengenalan bentuk garis ----------
function rdp(pts, eps) {
  if (pts.length < 3) return pts;
  const a = pts[0], b = pts[pts.length - 1];
  const ab = sub(b, a);
  const n = norm(ab);
  let iMax = 0, dMax = -1;
  for (let i = 0; i < pts.length; i++) {
    const p = pts[i];
    const d = n < 1e-9 ? norm(sub(p, a)) : Math.abs(ab[0] * (p[1] - a[1]) - ab[1] * (p[0] - a[0])) / n;
    if (d > dMax) { dMax = d; iMax = i; }
  }
  if (dMax > eps) {
    const left = rdp(pts.slice(0, iMax + 1), eps);
    const right = rdp(pts.slice(iMax), eps);
    return left.slice(0, -1).concat(right);
  }
  return [a, b];
}

function segments(path, eps = 0.25, minLen = 0.2) {
  const simple = rdp(path, eps);
  const segs = [];
  for (let i = 1; i < simple.length; i++) {
    const s = sub(simple[i], simple[i - 1]);
    if (norm(s) >= minLen) segs.push(s);
  }
  const merged = [];
  for (const s of segs) {
    if (merged.length) {
      const prev = merged[merged.length - 1];
      const cos = (prev[0] * s[0] + prev[1] * s[1]) / (norm(prev) * norm(s));
      if (cos > 0.85) { merged[merged.length - 1] = [prev[0] + s[0], prev[1] + s[1]]; continue; }
    }
    merged.push(s);
  }
  return merged;
}

/** Total putaran arah lintasan (derajat, bertanda). Lingkaran penuh = ±360. */
export function totalTurn(path, minStep = 0.1) {
  const pts = [path[0]];
  for (const p of path.slice(1)) if (norm(sub(p, pts[pts.length - 1])) >= minStep) pts.push(p);
  if (pts.length < 3) return 0;
  const ang = [];
  for (let i = 1; i < pts.length; i++) ang.push(Math.atan2(pts[i][1] - pts[i - 1][1], pts[i][0] - pts[i - 1][0]));
  let total = 0;
  for (let i = 1; i < ang.length; i++) {
    let t = ang[i] - ang[i - 1];
    t = ((t + Math.PI) % (2 * Math.PI) + 2 * Math.PI) % (2 * Math.PI) - Math.PI;
    total += t;
  }
  return (total * 180) / Math.PI;
}

/** Mendatar, serong ke bawah ke arah sebaliknya, mendatar lagi (y ke bawah). */
export function isZ(path, minStroke = 0.5) {
  const segs = segments(path);
  for (let i = 0; i + 2 < segs.length; i++) {
    const [s1, s2, s3] = [segs[i], segs[i + 1], segs[i + 2]];
    const horiz1 = Math.abs(s1[0]) >= minStroke && Math.abs(s1[1]) < 0.6 * Math.abs(s1[0]);
    const horiz3 = Math.abs(s3[0]) >= minStroke && Math.abs(s3[1]) < 0.6 * Math.abs(s3[0]);
    const diag = norm(s2) >= minStroke && sign(s2[0]) === -sign(s1[0]) && s2[1] > 0 && s2[1] >= 0.4 * Math.abs(s2[0]);
    if (horiz1 && diag && horiz3 && sign(s3[0]) === sign(s1[0])) return true;
  }
  return false;
}

/** Turun, lalu melengkung ke samping dari titik terendah. */
export function isJ(path, minDrop = 0.3, minHook = 0.15) {
  if (path.length < 4) return false;
  const ys = path.map((p) => p[1]);
  const iLow = argmax(ys);
  const iTop = argmin(ys.slice(0, iLow + 1));
  const descent = path.slice(iTop, iLow + 1);
  const drop = ys[iLow] - ys[iTop];
  if (drop < minDrop) return false;
  if (ptp(descent.map((p) => p[0])) > 1.0 * drop) return false;
  const after = path.slice(iTop);
  const sideways = Math.max(...after.map((p) => Math.abs(p[0] - path[iTop][0])));
  const rise = ys[iLow] - Math.min(...ys.slice(iLow));
  if (sideways < minHook || rise > 0.8 * drop) return false;
  return Math.abs(totalTurn(after)) >= 40 && Math.abs(totalTurn(path)) < 250;
}

/** 'Z', 'J', atau null. Awal goresan (gerakan transisi) dicoba dipotong untuk J. */
export function classifyStroke(path) {
  if (isZ(path)) return "Z";
  for (let k = 0; k < Math.max(path.length - 4, 1); k++) if (isJ(path.slice(k))) return "J";
  return null;
}

// ---------- pose ----------
const px = (p, w, h) => [p.x * w, p.y * h, p.z * w];
const dist3 = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);
const dist2 = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1]);

function palmPx(points, w, h) {
  return Math.max(dist2(px(points[9], w, h), px(points[0], w, h)), 1e-6);
}

/** Telapak terbuka, kelima jari lurus dan direnggangkan (pose angka 5). */
export function isOpenPalm(points, w, h) {
  const p = points.map((q) => px(q, w, h));
  const wrist = p[0];
  const palm = Math.max(dist3(p[9], wrist), 1e-6);
  const straight = Math.min(
    ...[[6, 8], [10, 12], [14, 16], [18, 20]].map(([pip, tip]) => dist3(p[tip], wrist) / Math.max(dist3(p[pip], wrist), 1e-6))
  );
  const thumbOut = dist3(p[4], p[5]) / palm;
  const tips = [8, 12, 16, 20].map((i) => p[i]);
  let gap = Infinity;
  for (let i = 1; i < tips.length; i++) gap = Math.min(gap, dist2(tips[i], tips[i - 1]));
  gap /= palm;
  return straight > SETTINGS.PALM_FINGER_STRAIGHT && thumbOut > SETTINGS.PALM_THUMB_OUT && gap > SETTINGS.PALM_FINGER_GAP;
}

// ---------- mode gambar ----------
export class ThumbDrawer {
  constructor() {
    this.drawing = false;
    this.message = null;
    this.messageTime = 0;
    this.justStarted = false;
    this.resetArming();
    this.resetStroke();
  }

  resetArming() {
    this.palmSince = null;
    this.palmMisses = 0;
    this.palmOpen = false;
    this.armProgress = 0;
  }

  resetStroke() {
    this.smooth = null;
    this.trail = [];
    this.palms = [];
    this.stopAnchor = null;
    this.stopSince = null;
  }

  say(text, now) { this.message = text; this.messageTime = now; }

  cancel() {
    this.drawing = false;
    this.resetArming();
    this.resetStroke();
  }

  /** points: 21 titik atau null. now: detik. Kembalikan 'J' / 'Z' saat dikenali. */
  update(points, w, h, now) {
    this.justStarted = false;
    if (this.drawing) return this.updateDrawing(points, w, h, now);
    this.updateArming(points, w, h, now);
    return null;
  }

  updateArming(points, w, h, now) {
    if (points && isOpenPalm(points, w, h)) {
      this.palmMisses = 0;
      if (this.palmSince === null) this.palmSince = now;
    } else {
      this.palmMisses += 1;
      if (this.palmMisses > SETTINGS.PALM_GRACE_FRAMES) { this.resetArming(); return; }
    }
    if (this.palmSince === null) return;
    this.palmOpen = true;
    this.armProgress = Math.min((now - this.palmSince) / SETTINGS.ARM_SECONDS, 1);
    if (this.armProgress >= 1) {
      this.resetArming();
      this.drawing = true;
      this.justStarted = true;
      this.lost = 0;
      this.modeActivity = now;
      this.resetStroke();
      this.say("Mode gambar aktif. Gambar J atau Z dengan ujung jempol.", now);
    }
  }

  updateDrawing(points, w, h, now) {
    const S = SETTINGS;
    if (!points) {
      this.lost += 1;
      if (this.lost > S.LOST_HAND_FRAMES) { this.say("Mode gambar selesai: tangan tidak terlihat.", now); this.cancel(); }
      return null;
    }
    this.lost = 0;

    const palm = palmPx(points, w, h);
    const tip = [points[THUMB_TIP].x * w, points[THUMB_TIP].y * h];
    this.smooth = this.smooth === null ? tip
      : [S.SMOOTHING * tip[0] + (1 - S.SMOOTHING) * this.smooth[0], S.SMOOTHING * tip[1] + (1 - S.SMOOTHING) * this.smooth[1]];

    if (!this.trail.length || norm(sub(this.smooth, this.trail[this.trail.length - 1])) >= S.MIN_STEP * palm) {
      this.trail.push(this.smooth.slice());
      this.palms.push(palm);
    }

    if (this.stopAnchor === null || norm(sub(this.smooth, this.stopAnchor)) > S.STOP_RADIUS * palm) {
      this.stopAnchor = this.smooth.slice();
      this.stopSince = now;
      this.modeActivity = now;
    }

    if (now - this.stopSince >= S.STROKE_END_SECONDS && this.trail.length >= 4) {
      const scale = median(this.palms);
      const path = this.trail.map((p) => [p[0] / scale, p[1] / scale]);
      const spread = Math.max(...path.map((p) => norm(sub(p, path[0]))));
      if (spread >= S.MIN_STROKE_SPREAD) {
        const letter = classifyStroke(path);
        if (letter) { this.cancel(); return letter; }
        this.say("Bentuk belum dikenali. Coba gambar lagi.", now);
        this.resetStroke();
        this.smooth = tip;
      }
    }

    if (now - this.modeActivity > S.IDLE_TIMEOUT) {
      this.say("Mode gambar selesai: tidak ada gerakan.", now);
      this.cancel();
    }
    return null;
  }

  currentMessage(now, duration = 2.5) {
    return this.message && now - this.messageTime < duration ? this.message : null;
  }
}
