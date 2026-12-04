import { FilesetResolver, HandLandmarker } from "../vendor/mediapipe/vision_bundle.mjs";
import { LetterClassifier, normalizeLandmarks } from "./classifier.js";
import { SETTINGS as MOTION, THUMB_TIP, ThumbDrawer } from "./motion.js";

const HAND_CONNECTIONS = [
  [0, 1], [1, 2], [2, 3], [3, 4],
  [0, 5], [5, 6], [6, 7], [7, 8],
  [5, 9], [9, 10], [10, 11], [11, 12],
  [9, 13], [13, 14], [14, 15], [15, 16],
  [13, 17], [0, 17], [17, 18], [18, 19], [19, 20],
];

const COLORS = {
  bone: "rgba(255, 255, 255, 0.85)",
  joint: "#4fb8e8",
  trail: "#4fb8e8",
  palm: "#9fd9f3",
};

const $ = (id) => document.getElementById(id);
const el = {
  status: $("status"), statusText: $("status-text"),
  stage: $("stage"), video: $("video"), canvas: $("overlay"),
  empty: $("stage-empty"), startBtn: $("start-btn"), error: $("stage-error"),
  banner: $("mode-banner"), caption: $("caption"),
  letter: $("detect-letter"), confValue: $("conf-value"), confBar: $("conf-bar"),
  holdLabel: $("hold-label"), holdBar: $("hold-bar"),
  jzState: $("jz-state"), armBar: $("arm-bar"),
  output: $("output"), copyBtn: $("copy-btn"),
  cameraSelect: $("camera-select"),
  threshold: $("threshold"), thresholdOut: $("threshold-out"),
  hold: $("hold"), holdOut: $("hold-out"),
  modelInfo: $("model-info"),
};
const ctx = el.canvas.getContext("2d");

const state = {
  landmarker: null,
  classifier: null,
  stream: null,
  running: false,
  text: "",
  threshold: 0.6,
  holdSeconds: 0.5,
  candidate: null,
  candidateSince: 0,
  locked: null,
  staticPauseUntil: 0,
  flashUntil: 0,
  flashLetter: null,
  lastVideoTime: -1,
  fps: 0,
  lastFrameAt: 0,
  drawer: new ThumbDrawer(),
};

// ---------------------------------------------------------------- status
function setStatus(kind, text) {
  el.status.dataset.state = kind;
  el.statusText.textContent = text;
}

function showError(message) {
  el.error.textContent = message;
  el.error.hidden = false;
  setStatus("error", "Terjadi masalah");
}

// ---------------------------------------------------------------- text
function renderText() {
  el.output.textContent = state.text;
  const caret = document.createElement("span");
  caret.className = "caret";
  el.output.appendChild(caret);
  el.output.scrollTop = el.output.scrollHeight;
}

const textActions = {
  space: () => { state.text += " "; },
  backspace: () => { state.text = state.text.slice(0, -1); },
  word: () => {
    const t = state.text.trimEnd();
    const i = t.lastIndexOf(" ");
    state.text = i >= 0 ? t.slice(0, i + 1) : "";
  },
  clear: () => { state.text = ""; },
};

function runAction(name) {
  textActions[name]();
  renderText();
}

function addLetter(letter) {
  state.text += letter;
  renderText();
}

// ---------------------------------------------------------------- loading
async function createLandmarker() {
  const fileset = await FilesetResolver.forVisionTasks("vendor/mediapipe/wasm");
  const options = (delegate) => ({
    baseOptions: { modelAssetPath: "models/hand_landmarker.task", delegate },
    runningMode: "VIDEO",
    numHands: 1,
    minHandDetectionConfidence: 0.5,
    minHandPresenceConfidence: 0.5,
    minTrackingConfidence: 0.5,
  });
  try {
    return await HandLandmarker.createFromOptions(fileset, options("GPU"));
  } catch (err) {
    console.warn("GPU tidak tersedia, memakai CPU.", err);
    return HandLandmarker.createFromOptions(fileset, options("CPU"));
  }
}

async function init() {
  setStatus("loading", "Memuat model");
  try {
    const [classifier, landmarker] = await Promise.all([
      LetterClassifier.load("model/sibi_mlp.json"),
      createLandmarker(),
    ]);
    state.classifier = classifier;
    state.landmarker = landmarker;
    el.modelInfo.textContent =
      `Model huruf: ${classifier.classes.length} kelas, akurasi uji ${(classifier.accuracy * 100).toFixed(1).replace(".", ",")}%.`;
    el.startBtn.textContent = "Nyalakan kamera";
    el.startBtn.disabled = false;
    setStatus("ready", "Siap");
  } catch (err) {
    console.error(err);
    el.startBtn.textContent = "Gagal memuat";
    showError(
      location.protocol === "file:"
        ? "Halaman ini harus dibuka lewat server lokal, bukan langsung dari file. Jalankan jalankan_web.bat."
        : `Model gagal dimuat: ${err.message}`
    );
  }
}

// ---------------------------------------------------------------- camera
async function startCamera(deviceId) {
  if (!navigator.mediaDevices?.getUserMedia) {
    showError("Browser ini tidak mendukung akses kamera. Coba Chrome, Edge, atau Firefox versi terbaru.");
    return;
  }
  stopCamera();
  el.startBtn.disabled = true;
  el.error.hidden = true;
  setStatus("loading", "Menyalakan kamera");
  try {
    state.stream = await navigator.mediaDevices.getUserMedia({
      video: deviceId
        ? { deviceId: { exact: deviceId }, width: { ideal: 1280 }, height: { ideal: 720 } }
        : { facingMode: "user", width: { ideal: 1280 }, height: { ideal: 720 } },
      audio: false,
    });
  } catch (err) {
    el.startBtn.disabled = false;
    showError(
      err.name === "NotAllowedError"
        ? "Akses kamera ditolak. Izinkan kamera untuk situs ini di pengaturan browser, lalu coba lagi."
        : err.name === "NotFoundError"
          ? "Kamera tidak ditemukan."
          : `Kamera tidak bisa dinyalakan: ${err.message}`
    );
    return;
  }
  el.video.srcObject = state.stream;
  await el.video.play();
  el.canvas.width = el.video.videoWidth;
  el.canvas.height = el.video.videoHeight;
  el.stage.style.aspectRatio = `${el.video.videoWidth} / ${el.video.videoHeight}`;
  el.empty.hidden = true;
  state.running = true;
  state.lastVideoTime = -1;
  setStatus("live", "Kamera aktif");
  await listCameras();
  scheduleFrame();
}

function stopCamera() {
  state.running = false;
  state.stream?.getTracks().forEach((t) => t.stop());
  state.stream = null;
}

async function listCameras() {
  const devices = (await navigator.mediaDevices.enumerateDevices()).filter((d) => d.kind === "videoinput");
  const current = state.stream?.getVideoTracks()[0]?.getSettings().deviceId;
  el.cameraSelect.replaceChildren(
    ...devices.map((d, i) => {
      const opt = new Option(d.label || `Kamera ${i + 1}`, d.deviceId);
      opt.selected = d.deviceId === current;
      return opt;
    })
  );
  el.cameraSelect.disabled = devices.length < 2;
}

// ---------------------------------------------------------------- frame loop
function scheduleFrame() {
  if (!state.running) return;
  if ("requestVideoFrameCallback" in HTMLVideoElement.prototype) {
    el.video.requestVideoFrameCallback(onFrame);
  } else {
    requestAnimationFrame(onFrame);
  }
}

function onFrame() {
  if (!state.running) return;
  if (el.video.currentTime !== state.lastVideoTime) {
    state.lastVideoTime = el.video.currentTime;
    processFrame(performance.now());
  }
  scheduleFrame();
}

function processFrame(nowMs) {
  const now = nowMs / 1000;
  const w = el.video.videoWidth, h = el.video.videoHeight;
  if (el.canvas.width !== w || el.canvas.height !== h) { el.canvas.width = w; el.canvas.height = h; }

  const result = state.landmarker.detectForVideo(el.video, nowMs);
  const raw = result.landmarks?.[0] ?? null;
  // Tampilan dicerminkan; model huruf tetap memakai titik asli (seperti data latih).
  const mirrored = raw ? raw.map((p) => ({ x: 1 - p.x, y: p.y, z: p.z })) : null;

  let letter = null, confidence = 0;
  if (raw) ({ letter, confidence } = state.classifier.predict(normalizeLandmarks(raw, w, h)));

  const drawer = state.drawer;
  const gesture = drawer.update(mirrored, w, h, now);
  if (gesture) {
    addLetter(gesture);
    state.locked = letter;
    state.candidate = null;
    state.staticPauseUntil = now + 1.0;
    state.flashLetter = gesture;
    state.flashUntil = now + 0.9;
  }

  const hold = updateHold(letter, confidence, now);
  draw(mirrored, w, h);
  updatePanels(letter, confidence, hold, now);
  updateFps(nowMs);
}

function updateHold(letter, confidence, now) {
  const drawer = state.drawer;
  if (drawer.drawing || drawer.palmOpen || now < state.staticPauseUntil) {
    state.candidate = null;
    return 0;
  }
  if (!letter) { state.candidate = null; state.locked = null; return 0; }
  if (confidence < state.threshold) { state.candidate = null; return 0; }
  if (letter !== state.locked) state.locked = null;
  if (state.locked) return 0;
  if (letter !== state.candidate) { state.candidate = letter; state.candidateSince = now; }
  const progress = Math.min((now - state.candidateSince) / state.holdSeconds, 1);
  if (progress >= 1) {
    addLetter(letter);
    state.locked = letter;
    state.candidate = null;
    return 1;
  }
  return progress;
}

// ---------------------------------------------------------------- drawing
function draw(points, w, h) {
  ctx.clearRect(0, 0, w, h);
  const drawer = state.drawer;
  const lineW = Math.max(2, w / 400);

  if (drawer.drawing && drawer.trail.length > 1) {
    ctx.strokeStyle = COLORS.trail;
    ctx.lineWidth = lineW * 3;
    ctx.lineCap = "round";
    ctx.lineJoin = "round";
    ctx.beginPath();
    drawer.trail.forEach(([x, y], i) => (i ? ctx.lineTo(x, y) : ctx.moveTo(x, y)));
    ctx.stroke();
  }

  if (!points) return;
  const px = points.map((p) => [p.x * w, p.y * h]);
  ctx.strokeStyle = drawer.palmOpen ? COLORS.palm : COLORS.bone;
  ctx.lineWidth = lineW;
  ctx.beginPath();
  for (const [a, b] of HAND_CONNECTIONS) { ctx.moveTo(...px[a]); ctx.lineTo(...px[b]); }
  ctx.stroke();
  ctx.fillStyle = COLORS.joint;
  for (const [x, y] of px) { ctx.beginPath(); ctx.arc(x, y, lineW * 1.6, 0, Math.PI * 2); ctx.fill(); }

  if (drawer.drawing) {
    const [tx, ty] = px[THUMB_TIP];
    ctx.strokeStyle = COLORS.trail;
    ctx.lineWidth = lineW * 1.5;
    ctx.beginPath(); ctx.arc(tx, ty, lineW * 7, 0, Math.PI * 2); ctx.stroke();
  }
}

// ---------------------------------------------------------------- panels
function setWidth(node, fraction) { node.style.width = `${Math.round(fraction * 100)}%`; }

function updatePanels(letter, confidence, hold, now) {
  const drawer = state.drawer;
  const flashing = now < state.flashUntil;

  if (flashing) {
    el.letter.textContent = state.flashLetter;
  } else if (drawer.palmOpen || drawer.drawing) {
    el.letter.textContent = "–";
  } else {
    el.letter.textContent = letter ?? "–";
  }
  el.letter.classList.toggle("is-flash", flashing);
  el.letter.classList.toggle("is-low", !flashing && (!letter || confidence < state.threshold));

  const showConf = letter && !drawer.palmOpen && !drawer.drawing;
  el.confValue.textContent = showConf ? `${Math.round(confidence * 100)}%` : "–";
  setWidth(el.confBar, showConf ? confidence : 0);

  el.holdLabel.textContent = state.locked ? "Ditambahkan" : "Tahan isyarat";
  setWidth(el.holdBar, state.locked && showConf ? 1 : hold);

  el.banner.hidden = !drawer.drawing;
  el.jzState.classList.toggle("is-active", drawer.drawing || drawer.palmOpen);
  if (drawer.drawing) {
    el.jzState.textContent = "Mode gambar aktif. Gambar dengan ujung jempol, lalu berhenti sebentar.";
    setWidth(el.armBar, 1);
  } else if (drawer.palmOpen) {
    const left = MOTION.ARM_SECONDS * (1 - drawer.armProgress);
    el.jzState.textContent = `Telapak terbuka terdeteksi. Tahan ${left.toFixed(1).replace(".", ",")} detik lagi.`;
    setWidth(el.armBar, drawer.armProgress);
  } else {
    el.jzState.textContent = "Buka telapak dengan kelima jari direnggangkan, tahan 2,5 detik.";
    setWidth(el.armBar, 0);
  }

  const message = drawer.currentMessage(now);
  el.caption.textContent = message ?? " ";
}

function updateFps(nowMs) {
  if (state.lastFrameAt) {
    const fps = 1000 / (nowMs - state.lastFrameAt);
    state.fps = state.fps ? state.fps * 0.9 + fps * 0.1 : fps;
  }
  state.lastFrameAt = nowMs;
  if (Math.round(nowMs / 500) % 2 === 0) setStatus("live", `Kamera aktif · ${Math.round(state.fps)} fps`);
}

// ---------------------------------------------------------------- events
el.startBtn.addEventListener("click", () => startCamera());

el.cameraSelect.addEventListener("change", () => startCamera(el.cameraSelect.value));

document.querySelectorAll("[data-action]").forEach((btn) => {
  btn.addEventListener("click", () => {
    runAction(btn.dataset.action);
    btn.blur(); // supaya Spasi di keyboard tidak ikut "menekan" tombol ini lagi
  });
});

el.copyBtn.addEventListener("click", async () => {
  try {
    await navigator.clipboard.writeText(state.text);
    el.copyBtn.textContent = "Tersalin";
  } catch {
    el.copyBtn.textContent = "Gagal menyalin";
  }
  setTimeout(() => (el.copyBtn.textContent = "Salin"), 1500);
});

el.threshold.addEventListener("input", () => {
  state.threshold = Number(el.threshold.value) / 100;
  el.thresholdOut.textContent = `${el.threshold.value}%`;
});

el.hold.addEventListener("input", () => {
  state.holdSeconds = Number(el.hold.value) / 1000;
  el.holdOut.textContent = `${state.holdSeconds.toFixed(1).replace(".", ",")} dtk`;
});

document.addEventListener("keydown", (e) => {
  if (e.ctrlKey || e.metaKey || e.altKey) return;
  if (e.target.closest("input, select, textarea")) return;
  const key = e.key.toLowerCase();
  const action = { " ": "space", backspace: "backspace", w: "word", c: "clear" }[key];
  if (!action) return;
  e.preventDefault();
  runAction(action);
});

window.addEventListener("pagehide", stopCamera);

renderText();
init();
