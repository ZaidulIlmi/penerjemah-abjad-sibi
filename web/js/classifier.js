// Klasifikasi huruf diam dari 21 titik tangan.
// Harus identik dengan sibi/common.py::normalize_landmarks dan model dari export_web_model.py.

/**
 * 21 titik {x, y, z} (0-1) -> 63 fitur: relatif ke pergelangan,
 * rasio aspek dikoreksi, diskalakan dengan jarak 2D terjauh dari pergelangan.
 */
export function normalizeLandmarks(points, width, height) {
  const out = new Float64Array(63);
  const wx = points[0].x * width, wy = points[0].y * height, wz = points[0].z * width;
  let scale = 0;
  for (let i = 0; i < 21; i++) {
    const x = points[i].x * width - wx;
    const y = points[i].y * height - wy;
    const z = points[i].z * width - wz;
    out[i * 3] = x; out[i * 3 + 1] = y; out[i * 3 + 2] = z;
    scale = Math.max(scale, Math.hypot(x, y));
  }
  if (scale > 0) for (let i = 0; i < 63; i++) out[i] /= scale;
  return out;
}

export class LetterClassifier {
  constructor(data) {
    this.classes = data.classes;
    this.accuracy = data.accuracy;
    this.mean = data.mean;
    this.scale = data.scale;
    this.layers = data.layers;
  }

  static async load(url) {
    const res = await fetch(url);
    if (!res.ok) throw new Error(`Model tidak bisa dimuat (${res.status})`);
    return new LetterClassifier(await res.json());
  }

  /** Kembalikan probabilitas tiap kelas (urutan sama dengan this.classes). */
  predictProba(features) {
    let a = Array.from(features, (v, i) => (v - this.mean[i]) / this.scale[i]);
    this.layers.forEach((layer, li) => {
      const { W, b } = layer;
      const next = b.slice();
      for (let i = 0; i < a.length; i++) {
        const ai = a[i];
        if (ai === 0) continue;
        const row = W[i];
        for (let j = 0; j < next.length; j++) next[j] += ai * row[j];
      }
      const last = li === this.layers.length - 1;
      a = last ? next : next.map((v) => (v > 0 ? v : 0));
    });
    const max = Math.max(...a);
    const exp = a.map((v) => Math.exp(v - max));
    const sum = exp.reduce((s, v) => s + v, 0);
    return exp.map((v) => v / sum);
  }

  predict(features) {
    const proba = this.predictProba(features);
    let best = 0;
    for (let i = 1; i < proba.length; i++) if (proba[i] > proba[best]) best = i;
    return { letter: this.classes[best], confidence: proba[best], proba };
  }
}
