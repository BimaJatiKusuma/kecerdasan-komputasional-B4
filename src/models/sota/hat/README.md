# HAT — Hoeffding Adaptive Tree

- **Paper:** Bifet, A., & Gavaldà, R. (2009). *Adaptive learning from evolving data streams*. In Advances in Intelligent Data Analysis VIII, LNCS 5772, pp. 249–260. Springer.
- **Sumber Implementasi:** Menggunakan implementasi resmi pustaka **River** (`river.tree.HoeffdingAdaptiveTreeClassifier`, varian `HAT-ADWIN`), bukan penulisan ulang dari nol.
  - Dokumentasi resmi: <https://riverml.xyz/latest/api/tree/HoeffdingAdaptiveTreeClassifier/>
  - Repositori resmi River: <https://github.com/online-ml/river>
- **Konfigurasi Benchmark & Catatan Kesesuaian terhadap Paper:**
  - `adapter.py` menyetel `grace_period = 100` dan `delta = 1e-4` (sedikit lebih responsif dibanding *default* pustaka MOA/River `grace_period = 200`, `delta = 1e-7`) agar **setara secara adil** dengan konfigurasi *base classifier* `DT` (*Hoeffding Tree*) pada `models/baselines.py`. Parameter adaptasi internal mengikuti *default* River (`drift_detector = ADWIN(delta=0.002)`, `leaf_prediction = "nba"`, `bootstrap_sampling = True`).
  - Seluruh fitur diproses sebagai numerik (`nominal_attributes = None`).
  - **Protokol evaluasi:** Evaluasi dijalankan secara *chunk-delayed prequential* ($S = 500$ sampel diuji di `test_chunk` sebelum `train_chunk` memanggil `learn_one`), bukan *instance-by-instance* murni seperti pada Bifet & Gavaldà (2009), demi keseragaman protokol dengan seluruh model *chunk-based*.
- **Peran `adapter.py`:** Menyamakan antarmuka `test_chunk` / `train_chunk` / `reset` dengan `StreamingEvaluator`, menyelaraskan parameter split dengan baseline `DT`, tanpa *peeking* label saat `predict_one` mengembalikan `None` pada fase *warm-up*, dan melaporkan ukuran memori dari `_raw_memory_usage` River.
