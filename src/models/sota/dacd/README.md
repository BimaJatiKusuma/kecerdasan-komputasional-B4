# DACD — Dynamic Adaptive Concept Drift

- **Paper:** Qi, H., Liu, C., Qi, X., Shi, Y., & Jiang, G. (2026). *DACD: a dynamic adaptive concept drift learning method for streaming data*. Applied Intelligence, 56:483, Springer. DOI: <https://doi.org/10.1007/s10489-026-07520-7>
- **Status Kode Penulis:** Kode resmi tidak dipublikasikan secara terbuka (*"available upon reasonable request"* pada bagian *Data Availability*, hlm. 21 paper); modul ini merupakan re-implementasi mandiri PyTorch mengikuti Persamaan (1)–(26), Gambar 1–4, dan Algoritma 1.
- **Isi Modul:**
  - `model_nn.py` — Arsitektur PyTorch `DACDNet` (`BatchNorm1d`, *optional embedding layer* `Linear + ReLU` sesuai Pers. 14 & Fig. 3 yang aktif otomatis untuk dataset berfitur biner berdimensi tinggi seperti `LED_abrupt`, `LED_gradual`, dan `Covertype`, 128 unit tersembunyi, `ReLU`, `Dropout(0.2)`, `AdamW`, *ReduceLROnPlateau* konsisten `min_lr=1e-4`, *loss* CBCE/CCE, 50 epoch/chunk), serta pembangun *low-confidence sample filter* $F$ pada distribusi chunk terkini (Bagian 3.4.1 & Fig. 4).
  - `adaptive_sampler.py` — *Confidence filtering* berbasis filter $F$ (Pers. 21) dan augmentasi prioritas kelas minoritas (Pers. 22–23).
  - `cusum_detector.py` — Detektor *Multivariate Window CUSUM* monolitik mandiri bawaan DACD (diimpor langsung oleh `adapter.py`).
  - `preprocessing.py` — Standardisasi fitur dan pembobotan kelas dinamis (Pers. 1–5).
  - `adapter.py` — Antarmuka `DACDModel` dengan inisialisasi pemetaan kelas di awal dari `classes` serta evaluasi akurasi ketat (kelas baru yang belum pernah dilihat tidak pernah dipetakan keliru ke indeks `0`).
