# Datasets Documentation

Dokumen ini merinci seluruh **10 dataset** yang digunakan dalam evaluasi proyek akhir *"An Adaptive Sample Processing Hybrid Framework for Stream Classification Under Severe Concept Drift"* (6 dataset sintetis terkontrol berbasis MOA dan 4 dataset *real-world*).

Berkas data mentah berukuran besar (`.csv`, `.data`, `.arff`) tidak disertakan di dalam repositori GitHub mengikuti aturan `.gitignore` repositori, namun seluruh langkah pembangkitan dan sumber unduhan dijabarkan di bawah ini agar eksperimen dapat direproduksi secara penuh.

---

## 1. Ringkasan 10 Dataset Benchmark

| # | Dataset | Kategori | Sampel | Chunk ($S=500$) | Fitur | Kelas | Karakteristik Drift |
|---:|---|---|---:|---:|---:|---:|---|
| 1 | **Sea** | Sintetis (MOA) | 100.000 | 200 | 3 | 2 | *Gradual drift* di sampel 25k, 50k, 75k ($w = 2.500$) |
| 2 | **RBFBlips** | Sintetis (MOA) | 100.000 | 200 | 20 | 4 | *Abrupt drift* di sampel 25k, 50k, 75k ($w = 1$) |
| 3 | **LED_abrupt** | Sintetis (MOA) | 100.000 | 200 | 24 | 10 | *Abrupt drift* tunggal di sampel 50k ($w = 1$) |
| 4 | **LED_gradual** | Sintetis (MOA) | 100.000 | 200 | 24 | 10 | *Gradual drift* di sampel 25k, 50k, 75k ($w = 2.500$) |
| 5 | **Tree** | Sintetis (MOA) | 100.000 | 200 | 30 | 10 | *Abrupt drift* di sampel 25k, 50k, 75k ($w = 1$) |
| 6 | **Hyperplane** | Sintetis (MOA) | 100.000 | 200 | 10 | 2 | *Incremental drift* kontinu (`-k 2 -t 0.001`) |
| 7 | **Electricity** | *Real-World* | 45.312 | 90 | 7–8 | 2 | Pergeseran alami harga pasar listrik Australia |
| 8 | **Weather** | *Real-World* | 96.453 | 192 | 9 | 3 | Data sensor meteorologi historis (*Precip Type*) |
| 9 | **Kddcup99** | *Real-World* | 494.020 | 988 | 41 | 23 | Deteksi intrusi jaringan (10%), sangat tidak seimbang |
| 10 | **Covertype** | *Real-World* | 581.012 | 1.162 | 54 | 7 | Tutupan lahan hutan (44 fitur biner *one-hot*) |

---

## 2. Dataset Sintetis (MOA Multi-Seed)

Keenam dataset sintetis dibangkitkan menggunakan **MOA (*Massive Online Analysis*)** melalui skrip [src/runners/stream_generator.py](src/runners/stream_generator.py) dengan 3 *stream seeds* ($s \in \{1, 2, 3\}$). Untuk membedakan realisasi stokastik antar *seed*, diterapkan offset deterministik:

$$\text{offset} = (s - 1) \times 10$$
$$i_k = k + \text{offset} \quad (k = 1..4), \qquad r_m = m + \text{offset} \quad (m = 1..3)$$

| Parameter Flag MOA | Seed 1 ($\text{offset}=0$) | Seed 2 ($\text{offset}=10$) | Seed 3 ($\text{offset}=20$) |
|---|---:|---:|---:|
| Instance Seed `-i` (`i1..i4`) | `1, 2, 3, 4` | `11, 12, 13, 14` | `21, 22, 23, 24` |
| Drift Seed `-r` (`r1..r3`) | `1, 2, 3` | `11, 12, 13` | `21, 22, 23` |

### Template CLI Generator MOA

- **Sea:**
  ```text
  ConceptDriftStream -s (ConceptDriftStream -s (ConceptDriftStream -s (generators.SEAGenerator -f 1 -i {i1}) -d (generators.SEAGenerator -f 2 -i {i2}) -p 25000 -w 2500 -r {r1}) -d (generators.SEAGenerator -f 3 -i {i3}) -p 50000 -w 2500 -r {r2}) -d (generators.SEAGenerator -f 4 -i {i4}) -p 75000 -w 2500 -r {r3}
  ```
- **RBFBlips:**
  ```text
  ConceptDriftStream -s (ConceptDriftStream -s (ConceptDriftStream -s (generators.RandomRBFGenerator -r 1 -i {i1} -c 4 -a 20 -n 10) -d (generators.RandomRBFGenerator -r 2 -i {i2} -c 4 -a 20 -n 10) -p 25000 -w 1 -r {r1}) -d (generators.RandomRBFGenerator -r 3 -i {i3} -c 4 -a 20 -n 10) -p 50000 -w 1 -r {r2}) -d (generators.RandomRBFGenerator -r 4 -i {i4} -c 4 -a 20 -n 10) -p 75000 -w 1 -r {r3}
  ```
- **LED_abrupt:**
  ```text
  ConceptDriftStream -s (generators.LEDGeneratorDrift -d 0 -i {i1} -n 10) -d (generators.LEDGeneratorDrift -d 7 -i {i2} -n 10) -p 50000 -w 1 -r {r1}
  ```
- **LED_gradual:**
  ```text
  ConceptDriftStream -s (ConceptDriftStream -s (ConceptDriftStream -s (generators.LEDGeneratorDrift -d 0 -i {i1} -n 10) -d (generators.LEDGeneratorDrift -d 7 -i {i2} -n 10) -p 25000 -w 2500 -r {r1}) -d (generators.LEDGeneratorDrift -d 1 -i {i3} -n 10) -p 50000 -w 2500 -r {r2}) -d (generators.LEDGeneratorDrift -d 7 -i {i4} -n 10) -p 75000 -w 2500 -r {r3}
  ```
- **Tree:**
  ```text
  ConceptDriftStream -s (ConceptDriftStream -s (ConceptDriftStream -s (generators.RandomTreeGenerator -r 1 -i {i1} -c 10 -o 0 -u 30) -d (generators.RandomTreeGenerator -r 2 -i {i2} -c 10 -o 0 -u 30) -p 25000 -w 1 -r {r1}) -d (generators.RandomTreeGenerator -r 3 -i {i3} -c 10 -o 0 -u 30) -p 50000 -w 1 -r {r2}) -d (generators.RandomTreeGenerator -r 4 -i {i4} -c 10 -o 0 -u 30) -p 75000 -w 1 -r {r3}
  ```
- **Hyperplane:**
  ```text
  generators.HyperplaneGenerator -i {i1} -c 2 -a 10 -k 2 -t 0.001
  ```

---

## 3. Dataset *Real-World* & Sumber Unduhan

Keempat dataset *real-world* diproses sesuai urutan baris asli (*deterministik*, tanpa pengacakan urutan temporal):

1. **Electricity (Elec2)** — *Australian New South Wales Electricity Market* (45.312 sampel, 2 kelas `UP`/`DOWN`).
   - Sumber: [OpenML — Electricity (ID 151)](https://www.openml.org/d/151) / [MOA Datasets](https://moa.cms.waikato.ac.nz/datasets/)
   - Berkas yang diharapkan: `electricity/electricity.csv` (kolom target `class`, kolom `date` dihapus saat pelatihan).
2. **Weather (Weather History)** — *Szeged Weather History 2006–2016* (96.453 sampel, 9 fitur, 3 kelas `Precip Type`: `rain`/`snow`/`none`).
   - Sumber: [Kaggle — Weather in Szeged 2006–2016](https://www.kaggle.com/datasets/budincsevity/szeged-weather)
   - Berkas yang diharapkan: `weather/weatherHistory.csv`.
3. **KDD Cup 1999 (10%)** — *Network Intrusion Detection* (494.020 sampel, 41 fitur, 23 kelas serangan).
   - Sumber: [UCI Machine Learning Repository — KDD Cup 1999](https://archive.ics.uci.edu/dataset/130/kdd+cup+1999+data)
   - Berkas yang diharapkan: `kddcup99/kdd_df.csv` (kolom kategorikal `protocol_type`, `service`, `flag` dikodekan secara numerik oleh `data_loader.py`).
4. **Forest Covertype** — *US Forest Service Cartographic Variables* (581.012 sampel, 54 fitur: 10 numerik `Elevation`..`Horizontal_Distance_To_Fire_Points`, 4 biner `Wilderness_Area_1..4`, 40 biner `Soil_Type_1..40`; target `Cover_Type` 7 kelas tutupan hutan).
   - Sumber: [UCI Machine Learning Repository — Covertype](https://archive.ics.uci.edu/dataset/31/covertype)
   - Berkas yang diharapkan: `covertype/covtype.csv` (sudah dilengkapi 55 header nama kolom resmi UCI; `data_loader.py` juga mendukung `covtype.data` tanpa header sebagai cadangan).

---

## 4. Struktur Direktori Data yang Dibaca oleh `src/runners/data_loader.py`

Seluruh 22 berkas data aktif (6 sintetis × 3 *stream seeds* + 4 *real-world*, total ~536 MB) telah ditempatkan secara lokal di dalam `src/dataset/` sebagai prioritas pencarian pertama `data_loader.py`:

```text
src/dataset/
├── datasets_synthetic/
│   ├── Sea_stream_seed_1.csv ... Sea_stream_seed_3.csv
│   ├── RBFBlips_stream_seed_1.csv ... RBFBlips_stream_seed_3.csv
│   ├── LED_abrupt_stream_seed_1.csv ... LED_abrupt_stream_seed_3.csv
│   ├── LED_gradual_stream_seed_1.csv ... LED_gradual_stream_seed_3.csv
│   ├── Tree_stream_seed_1.csv ... Tree_stream_seed_3.csv
│   └── Hyperplane_stream_seed_1.csv ... Hyperplane_stream_seed_3.csv
└── datasets_realworld/
    ├── electricity/electricity.csv
    ├── weather/weatherHistory.csv
    ├── kddcup99/kdd_df.csv
    └── covertype/covtype.csv
```

> **Catatan GitHub (`.gitignore`):** Pada repositori GitHub kelompok (`new/.gitignore`), pola `dataset/`, `datasets_synthetic/`, dan `*.data` diabaikan agar berkas data mentah (~536 MB) tidak membebani repositori Git. Untuk distribusi arsip lokal (*zip* / *drive*), folder `src/dataset/` sudah siap pakai secara *offline*; untuk pengguna yang meng-*clone* dari GitHub, ikuti langkah pembangkitan MOA dan unduhan pada Bagian 2–3 di atas lalu simpan ke `src/dataset/`.
