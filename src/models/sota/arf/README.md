# ARF — Adaptive Random Forest

- **Paper:** Gomes, H. M., Bifet, A., Read, J., Barddal, J. P., Enembreck, F., Pfahringer, B., Holmes, G., & Abdessalem, T. (2017). *Adaptive random forests for evolving data stream classification*. Machine Learning, 106(9–10), 1469–1495.
- **Sumber Implementasi:** Menggunakan implementasi resmi pustaka **River** (`river.forest.ARFClassifier`), bukan penulisan ulang dari nol.
  - Dokumentasi resmi: <https://riverml.xyz/latest/api/forest/ARFClassifier/>
  - Repositori resmi River: <https://github.com/online-ml/river>
- **Konfigurasi Benchmark & Catatan Kesesuaian terhadap Paper:**
  - Menggunakan *default* resmi River (`n_models = 10`, `lambda_value = 6`, `max_features = "sqrt"`, `grace_period = 50`, `delta = 0.01`, `leaf_prediction = "nba"`, `warning_detector = ADWIN(delta=0.01)`, `drift_detector = ADWIN(delta=0.001)`). Konfigurasi detektor ini bersesuaian dengan varian **`ARF_fast`** pada Gomes et al. (2017), namun dengan ukuran ansambel ringan **10 pohon** (bukan konfigurasi penuh 100 pohon `ARF100` / `ARF_moderate` pada eksperimen utama paper) demi efisiensi komputasi lintas 300 run.
  - Seluruh fitur diproses sebagai numerik (`nominal_attributes = None`) sesuai format matriks fitur seragam pada *benchmark runner*.
  - **Protokol evaluasi:** Evaluasi dijalankan secara *chunk-delayed prequential* ($S = 500$ sampel diuji di `test_chunk` sebelum `train_chunk` memanggil `learn_one` satu per satu), bukan *instance-by-instance* murni seperti di paper Gomes et al. (2017), demi keseragaman protokol dengan seluruh model *chunk-based*.
- **Peran `adapter.py`:** Menyamakan antarmuka `test_chunk` / `train_chunk` / `reset` dengan `StreamingEvaluator`, tanpa *peeking* label saat `predict_one` mengembalikan `None` pada fase *warm-up*, dan melaporkan ukuran memori dari `_raw_memory_usage` River.
