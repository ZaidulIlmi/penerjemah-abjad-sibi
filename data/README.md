# data/

## landmarks.csv

Titik tangan (fitur) hasil `extract_landmarks.py` dari dataset gambar SIBI. Dengan file ini,
model bisa dilatih ulang (`python train.py`) tanpa mengunduh 1,7 GB gambar.

| Kolom | Isi |
|---|---|
| `label` | Huruf (24 kelas: A–Y tanpa J; Z juga tidak ada) |
| `split` | Pembagian train/val/test **asli** dari dataset. Tidak dipakai `train.py`, karena split asli mencampur foto yang sama ke train dan test; `train.py` membagi ulang per foto asli. |
| `source` | Nama file gambar asal. Awalan `flip_` = gambar yang dicerminkan lalu dideteksi ulang (untuk tangan kiri). |
| `f0` … `f62` | 21 titik tangan × (x, y, z), relatif ke pergelangan dan diskalakan (lihat `normalize_landmarks` di `sibi/common.py`). |

### Sumber dan lisensi

Diturunkan dari **Labeled Official Indonesian Sign Language (SIBI) Alphabet**,
Teguh Andriyanto, Universitas Negeri Malang (2024), Mendeley Data, V1,
doi: [10.17632/yhsgmynccf.1](https://doi.org/10.17632/yhsgmynccf.1),
berlisensi [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

**Perubahan:** gambar tidak disertakan. Hanya versi `mono_bg_no_augmentation` dan
`multi_bg_no_augmentation` yang dipakai; setiap gambar (dan versi cerminnya) diubah menjadi
21 titik tangan dengan MediaPipe Hand Landmarker, lalu dinormalisasi. Gambar yang tangannya
tidak terdeteksi dibuang.

## landmarks_custom.csv (tidak di-commit)

Hasil rekaman webcam sendiri dari `collect_data.py`. Diabaikan oleh `.gitignore`
karena berisi data tangan pribadi.
