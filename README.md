# Penerjemah Abjad SIBI

Mengenali abjad **SIBI** (Sistem Isyarat Bahasa Indonesia) dari webcam secara real-time dan
merangkainya menjadi teks. Tersedia sebagai **website** yang berjalan sepenuhnya di browser,
dan sebagai **program Python** dengan jendela OpenCV.

- 24 huruf diam (A–Y tanpa J) dikenali oleh model MLP dari 21 titik tangan MediaPipe.
- Huruf bergerak **J** dan **Z** ditulis lewat *mode gambar*: buka telapak 2,5 detik, lalu gambar hurufnya dengan ujung jempol.
- Tangan kanan maupun kiri bisa dipakai.
- Di versi website, video tidak dikirim ke mana pun; semua diproses di perangkat.

## Cara kerja

```
Webcam → MediaPipe Hand Landmarker (21 titik tangan)
       → normalisasi (relatif ke pergelangan, skala tetap) → 63 fitur
       → MLP → huruf
       → huruf ditambahkan ke teks kalau isyaratnya ditahan stabil
```

Model tidak melihat piksel gambar, hanya posisi titik-titik tangan. Karena itu model tidak
terpengaruh latar belakang atau warna kulit, dan cukup ringan untuk CPU dan browser.

## Mulai cepat

```bash
git clone <url-repo-ini>
cd <nama-folder>
python -m venv .venv
.venv\Scripts\activate          # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

**Website:**

```bash
python serve_web.py             # Windows: klik dua kali jalankan_web.bat
```

Buka <http://localhost:8000> (terbuka otomatis), lalu klik **Nyalakan kamera**. Halaman tidak
bisa dibuka dengan klik dua kali `index.html`, karena browser hanya mengizinkan kamera dari
`localhost` atau `https://`. Website hanya butuh file statis di folder `web/`, jadi bisa
di-hosting di GitHub Pages, Netlify, atau sejenisnya.

**Program Python:**

```bash
python realtime.py              # Windows: klik dua kali jalankan.bat
```

Model yang sudah dilatih (`models/sibi_classifier.joblib` dan `web/model/sibi_mlp.json`)
sudah disertakan, jadi keduanya bisa langsung dipakai tanpa melatih ulang.

## Cara pakai

**Huruf diam:** tunjukkan satu tangan, bentuk isyarat huruf, dan tahan sampai bar penuh.
Untuk mengulang huruf yang sama (misalnya "LL"), ganti isyarat atau turunkan tangan sebentar.

**Huruf J dan Z:**

1. Buka telapak dengan kelima jari direnggangkan (seperti angka 5) dan tahan 2,5 detik.
   Pose ini bukan huruf SIBI, jadi tidak ada huruf yang ikut terdeteksi selama menahannya.
2. Saat *mode gambar* aktif, gambar hurufnya di udara dengan **ujung jempol**.
3. Berhenti sebentar (sekitar 0,7 detik). Bentuk garisnya dikenali dan hurufnya ditambahkan.

| Huruf | Garis yang digambar jempol |
|---|---|
| **J** | turun, lalu melengkung ke samping |
| **Z** | mendatar, serong ke bawah ke arah sebaliknya, mendatar lagi (tanpa berhenti di sudut) |

**Pintasan keyboard:**

| Tombol | Aksi |
|---|---|
| Spasi | tambah spasi |
| Backspace | hapus huruf terakhir |
| W | hapus kata terakhir |
| C | hapus semua teks |
| Q / Esc | keluar (khusus program Python) |

Opsi `realtime.py`: `--camera 1` (kamera lain), `--threshold 0.7` (lebih ketat),
`--hold 20` (harus ditahan lebih lama). Di website, pengaturan serupa ada di panel *Pengaturan*.

## Struktur folder

```
.
├── sibi/
│   ├── common.py           # deteksi tangan MediaPipe, normalisasi fitur, menggambar kerangka
│   └── motion.py           # mode gambar J/Z: pemicu telapak terbuka, pengenalan garis
├── extract_landmarks.py    # gambar dataset → data/landmarks.csv
├── train.py                # latih & evaluasi → models/sibi_classifier.joblib
├── export_web_model.py     # model MLP → web/model/sibi_mlp.json
├── collect_data.py         # rekam data tanganmu sendiri → data/landmarks_custom.csv
├── realtime.py             # program webcam (OpenCV)
├── serve_web.py            # server lokal untuk website
├── jalankan.bat            # pintasan Windows untuk realtime.py
├── jalankan_web.bat        # pintasan Windows untuk website
├── data/
│   ├── landmarks.csv       # fitur titik tangan hasil ekstraksi (lihat data/README.md)
│   └── README.md
├── models/
│   └── sibi_classifier.joblib
└── web/
    ├── index.html
    ├── css/style.css
    ├── js/
    │   ├── app.js          # kamera, loop deteksi, tampilan
    │   ├── classifier.js   # normalisasi + MLP (sama persis dengan versi Python)
    │   └── motion.js       # salinan logika sibi/motion.py
    ├── model/sibi_mlp.json
    ├── models/hand_landmarker.task
    └── vendor/mediapipe/   # MediaPipe Tasks Vision 1.2.3 (Apache-2.0)
```

Tidak ikut di repo (lihat `.gitignore`): `.venv/`, dataset gambar `data_raw/`,
`models/hand_landmarker.task` (diunduh otomatis saat pertama dipakai), dan
`data/landmarks_custom.csv` (rekaman webcam pribadi).

## Melatih ulang

`data/landmarks.csv` sudah berisi fitur titik tangan, jadi melatih ulang cukup dengan:

```bash
python train.py
python export_web_model.py      # supaya website memakai model terbaru
```

Untuk mengekstrak ulang dari gambar, unduh dulu datasetnya (1,7 GB):

```bash
curl -L -o data_raw/sibi_um.zip https://data.mendeley.com/public-api/zip/yhsgmynccf/download/1
python -c "import zipfile; zipfile.ZipFile('data_raw/sibi_um.zip').extractall('data_raw')"
python extract_landmarks.py
```

Catatan tentang dataset:

- Hanya ada 24 huruf; J dan Z tidak ada karena keduanya isyarat bergerak.
- Gambar `multi_bg` adalah 1.440 foto latar polos yang sama, ditempel ke 5 latar berbeda.
  Split train/val/test bawaan dataset mencampur foto yang sama ke train dan test, jadi
  `train.py` membagi ulang data **per foto asli** (80% latih, 20% uji).
- Setiap gambar juga dicerminkan lalu dideteksi ulang, supaya model bisa membaca tangan kiri.

**Hasil saat ini:** MLP, akurasi uji **92,5%**. Huruf yang paling sering tertukar: S↔T, C↔D, V↔U, R↔U/X.

### Menambah data sendiri

Kalau ada huruf yang sering salah terbaca di kameramu:

```bash
python collect_data.py   # tekan tombol huruf, lalu peragakan isyaratnya sambil digerakkan sedikit
python train.py          # data rekamanmu ikut dipakai otomatis
python export_web_model.py
```

### Catatan untuk pengembang

- `web/js/motion.js` adalah port dari `sibi/motion.py`, dan `web/js/classifier.js` mengikuti
  `normalize_landmarks` di `sibi/common.py`. Kalau salah satunya diubah, ubah pasangannya juga.
- `models/sibi_classifier.joblib` adalah file pickle; versi numpy/scikit-learn yang berbeda dari
  `requirements.txt` bisa gagal memuatnya (error *"is not a known BitGenerator module"*).
  Pakai Python dari `.venv`, atau latih ulang.

## Keterbatasan

- J dan Z dikenali dengan aturan bentuk garis, bukan model terlatih. Batas-batasnya ada di
  bagian atas `sibi/motion.py` dan `web/js/motion.js`.
- Semua foto dataset berasal dari sumber yang sama, jadi akurasi di tangan orang lain bisa lebih
  rendah dari 92,5%. Merekam data sendiri adalah cara paling efektif untuk menaikkannya.
- Hanya satu tangan yang dibaca, dan baru abjad; isyarat kata belum didukung.

## Kredit

- **Dataset:** Teguh Andriyanto, *Labeled Official Indonesian Sign Language (SIBI) Alphabet*,
  Universitas Negeri Malang (2024), Mendeley Data, V1,
  doi: [10.17632/yhsgmynccf.1](https://doi.org/10.17632/yhsgmynccf.1),
  [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). `data/landmarks.csv` diturunkan dari
  dataset ini; perubahannya dijelaskan di [data/README.md](data/README.md).
- **Deteksi tangan:** [MediaPipe](https://github.com/google-ai-edge/mediapipe) (Apache-2.0).

## Lisensi

Kode di repo ini berlisensi [MIT](LICENSE). Pengecualian:
`data/landmarks.csv` mengikuti lisensi dataset aslinya (CC BY 4.0), dan
`web/vendor/mediapipe/` serta `web/models/hand_landmarker.task` mengikuti lisensi MediaPipe (Apache-2.0).
