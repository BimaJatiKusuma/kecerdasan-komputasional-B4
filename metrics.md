# Evaluation Metrics Documentation

Dokumen ini merinci seluruh **metrik evaluasi** serta **mekanisme penghitungannya** pada proyek akhir *"An Adaptive Sample Processing Hybrid Framework for Stream Classification Under Severe Concept Drift"*. Seluruh definisi dan persamaan diselaraskan langsung dengan implementasi kode evaluasi pada direktori [`src/evaluation/`](src/evaluation/), [`src/framework/cusum_detector.py`](src/framework/cusum_detector.py), dan [`src/runners/run_statistical_tests.py`](src/runners/run_statistical_tests.py).

---

## 1. Protokol Evaluasi: *Prequential Interleaved Test-Then-Train*

Evaluasi seluruh 10 model pada 10 dataset (300 eksekusi independen = 10 model × 10 dataset × 3 *stream seeds* dengan `model_seed = 42`) dijalankan secara seragam oleh `StreamingEvaluator.evaluate_stream()` di [`src/evaluation/evaluator.py`](src/evaluation/evaluator.py).

### 1.1 Pemotongan Aliran Data Menjadi Chunk
Aliran data berisi $N_{\text{sampel}}$ diproses berurutan tanpa pengacakan (*no shuffling*) dan dipotong menjadi $T$ buah chunk berukuran tetap $S = 500$ sampel:

$$T = \left\lfloor \frac{N_{\text{sampel}}}{S} \right\rfloor, \qquad D_t = \{(x_i, y_i)\}_{i=(t-1)S+1}^{tS}, \quad t = 1, 2, \dots, T$$

### 1.2 Siklus Eksekusi per Chunk ($D_t$)
Untuk setiap chunk $t = 1, \dots, T$, evaluator menjalankan empat tahap secara berurutan agar bebas kebocoran data masa depan (*future-data leakage*):

```text
Chunk D_t tiba (S = 500 sampel)
  │
  ├─► [Tahap 1] Interleaved TEST (Prequential)
  │     • model.test_chunk(X_chunk, y_chunk) → prediksi, racc_t, hits_t
  │     • Ukur infer_latency_ms & infer_per_sample_us
  │     • Perbarui cacc_t, fading_acc, chunk_kappa, dan cumulative_kappa
  │
  ├─► [Tahap 2] Rolling Baseline, Degradasi, & Pemantauan Recovery
  │     • Hitung baseline_acc & degradation_threshold (0,95 × baseline_acc)
  │     • Perbarui ActiveRecoveryMonitor yang sedang aktif
  │     • Perbarui state machine episode degradasi (jumlah, durasi, kedalaman)
  │
  ├─► [Tahap 3] Deteksi Drift Level Stream (Multivariate Window CUSUM)
  │     • Jalankan stream_cusum.detect(X_chunk) untuk t ≥ 2
  │     • Jika drift terkonfirmasi, daftarkan ActiveRecoveryMonitor baru
  │     • Perbarui buffer historis stream_cusum (W_h = 10 chunk)
  │
  └─► [Tahap 4] Interleaved TRAIN (Adaptasi)
        • model.train_chunk(X_chunk, y_chunk) (termasuk modul ASP pada hybrid)
        • Ukur train_latency_ms, chunk_total_latency_ms, RAM RSS, & GPU VRAM
```

### 1.3 Peran Chunk *Warm-up* ($t = 1$)
Pada chunk pertama ($t = 1$), model belum pernah menerima data latih sebelum melakukan prediksi. Oleh karena itu, chunk pertama diperlakukan sebagai fase pemanasan (*warm-up*), sehingga metrik agregat evaluasi utama (`avg_racc_eval`, `avg_kappa_eval`, `pde`, dan `ftde`) dihitung mulai chunk kedua hingga chunk terakhir ($t = 2, \dots, T$, sebanyak $T - 1$ chunk evaluasi).

---

## 2. Ringkasan Cepat Seluruh Metrik Pengujian

| Kelompok | Metrik | Field di `*_summary.json` | Arah Optimal | Digunakan di Naskah |
|---|---|---|---|---|
| **A. Prediktif & Kesepakatan** | Evaluation Prequential Accuracy ($racc_{\text{eval}}$) | `avg_racc_eval` | $\uparrow$ Lebih tinggi | Tabel 4.2, 4.3, 4.4, 4.5, 4.6 |
| | Final Cumulative Accuracy ($Fincacc$) | `fin_cacc` | $\uparrow$ Lebih tinggi | Output summary & Fase 2–3 |
| | Fading Factor Accuracy ($acc_{\text{fade}}$) | `fading_acc_final` | $\uparrow$ Lebih tinggi | Output summary & chunk log |
| | Evaluation Cohen's Kappa ($\kappa_{\text{eval}}$) | `avg_kappa_eval` | $\uparrow$ Lebih tinggi | Tabel 4.2, Gambar 4.1 |
| | Cumulative Cohen's Kappa ($\kappa_{\text{fin}}$) | `fin_kappa` | $\uparrow$ Lebih tinggi | Output summary & Fase 2–3 |
| **B. Dinamika Drift & Resiliensi** | Mean Recovery Time ($RT$) | `mean_recovery_time_chunks` | $\downarrow$ Lebih rendah | Tabel 4.2, Gambar 4.1 |
| | Percentage of Degradation Episodes ($PDE$) | `pde` | $\downarrow$ Lebih rendah | Tabel 4.2 |
| | Fraction of Time in Degradation ($FTDE$) | `ftde` | $\downarrow$ Lebih rendah | Tabel 4.2, Gambar 4.1 |
| | Max Degradation Depth | `max_degradation_depth` | $\downarrow$ Lebih rendah | Output summary & Fase 2–3 |
| | Confirmed Drift & Alarm ($\theta$) | `total_drift_confirmed`, `warning_alarms`, `severe_alarms` | Diagnostik | Bagian 4.7 (catatan CUSUM) |
| **C. Efisiensi Komputasi** | Inference Latency per Sample | `avg_infer_per_sample_us` | $\downarrow$ Lebih rendah | Bagian 4.5 |
| | Average Total Chunk Latency | `avg_chunk_latency_ms` | $\downarrow$ Lebih rendah | Tabel 4.2, Gambar 4.1 |
| | P95 Total Chunk Latency | `p95_chunk_latency_ms` | $\downarrow$ Lebih rendah | Output summary |
| | Detection & Training Latency | `avg_detect_latency_ms`, `avg_train_latency_ms` | $\downarrow$ Lebih rendah | Output summary & chunk log |
| **D. Jejak Memori** | Peak RAM (RSS) | `peak_ram_mb` | $\downarrow$ Lebih rendah | Tabel 4.2, Gambar 4.1 |
| | Model & Buffer Memory | `model_memory_mb`, `historical_buffer_memory_mb` | $\downarrow$ Lebih rendah | Bagian 4.5 & output summary |
| | Peak GPU VRAM | `peak_gpu_vram_mb` | $\downarrow$ Lebih rendah | Fase 2–3 (`0,0` MB di CPU Fase 4) |
| **E. Agregasi & Uji Statistik** | Robustness Index ($R_{\text{ALG}}$) | `R_ALG_overall` | $\uparrow$ Lebih tinggi | Tabel 4.2 |
| | Friedman & Iman-Davenport ($\chi_F^2, F_F$) | `friedman_stat`, `friedman_pvalue` | $p < 0{,}05$ | Bagian 4.6, Tabel 4.5 |
| | Bonferroni-Dunn Post-Hoc ($CD_{0{,}05}, p_{\text{BD}}$) | `CD_alpha`, `p_bonferroni_dunn` | $|\Delta R| > CD$ | Bagian 4.6, Tabel 4.6 |

---

## 3. Kelompok A: Metrik Performa Prediktif dan Kesepakatan

Implementasi berada di [`src/evaluation/evaluator.py`](src/evaluation/evaluator.py) dan [`src/evaluation/metrics.py`](src/evaluation/metrics.py).

### 3.1 Real-Time Chunk Accuracy ($racc_t$)
Proporsi prediksi benar pada chunk ke-$t$ sebelum model dilatih oleh chunk tersebut:

$$racc_t = \frac{\text{hits}_t}{|D_t|} = \frac{1}{|D_t|} \sum_{i \in D_t} \mathbb{I}(\hat{y}_i = y_i)$$

### 3.2 Evaluation Prequential Accuracy ($Avgracc_{\text{eval}}$ / $racc_{\text{eval}}$)
Metrik akurasi utama yang dilaporkan pada Tabel 4.2 dan Tabel 4.3, dihitung sebagai rata-rata $racc_t$ mulai chunk ke-2 hingga chunk ke-$T$ (mengabaikan chunk *warm-up* ke-1):

$$Avgracc_{\text{eval}} = \frac{1}{T - 1} \sum_{t=2}^{T} racc_t$$

Selain itu, evaluator juga menyimpan:
- **`avg_racc_all`**: rata-rata $racc_t$ untuk seluruh $t = 1, \dots, T$.
- **`std_racc_eval`**: simpangan baku sampel ($ddof = 1$) dari $racc_2, \dots, racc_T$.
- **`ci95_racc_eval`**: margin interval kepercayaan 95% menggunakan distribusi Student-$t$ (fungsi `calculate_ci95()` di [`src/evaluation/metrics.py`](src/evaluation/metrics.py)):

$$\text{CI}_{95} = t_{0{,}975,\; n-1} \cdot \frac{s}{\sqrt{n}}, \qquad n = T - 1$$

### 3.3 Cumulative Prequential Accuracy ($cacc_t$ dan $Fincacc$)
Akurasi terakumulasi dari seluruh sampel sejak chunk ke-1 hingga chunk ke-$t$:

$$cacc_t = \frac{\sum_{k=1}^{t} \text{hits}_k}{\sum_{k=1}^{t} |D_k|}, \qquad Fincacc = cacc_T$$

### 3.4 Fading Factor Prequential Accuracy ($acc_{\text{fade}}$)
Rata-rata bergerak eksponensial dengan faktor peluruhan $\alpha = 0{,}99$ untuk menangkap performa paling mutakhir tanpa dipengaruhi histori awal secara berlebihan:

$$acc_{\text{fade},1} = racc_1, \qquad acc_{\text{fade},t} = 0{,}99 \cdot acc_{\text{fade},t-1} + 0{,}01 \cdot racc_t \quad (t \ge 2)$$

Nilai pada chunk terakhir ($t = T$) disimpan sebagai `fading_acc_final`.

### 3.5 Cohen's Kappa ($\kappa_{\text{eval}}$ dan $\kappa_{\text{fin}}$)
Mengukur tingkat kesepakatan prediksi terhadap label aktual setelah memperhitungkan peluang kesepakatan secara acak (*chance agreement*). Sangat penting pada dataset tidak seimbang seperti *Kddcup99* dan *Covertype*:

$$\kappa = \frac{p_o - p_e}{1 - p_e}$$

dengan:
- $p_o = \frac{1}{N}\sum_{c} n_{c,c}$ adalah akurasi teramati (proporsi diagonal *confusion matrix*).
- $p_e = \frac{1}{N^2}\sum_{c} n_{c,\text{true}} \cdot n_{c,\text{pred}}$ adalah peluang kesepakatan kebetulan.

Mekanisme penghitungannya meliputi dua level:
1. **Per Chunk (`kappa` dan `avg_kappa_eval`)**: Dihitung tiap chunk melalui `safe_cohen_kappa()` (berbasis `sklearn.metrics.cohen_kappa_score`). Jika semua label prediksi identik dengan label aktual (termasuk kasus 1 kelas tunggal pada 1 chunk), fungsi mengembalikan `1,0`; jika hasil `NaN` atau tidak terdefinisi, dikembalikan `0,0`. Nilai `avg_kappa_eval` adalah rata-rata $\kappa_t$ pada chunk evaluasi $t = 2, \dots, T$.
2. **Kumulatif (`cumulative_kappa` dan `fin_kappa`)**: Dihitung secara inkremental $O(1)$ per sampel dengan memelihara `cm_row_sums`, `cm_col_sums`, `cm_trace`, dan `cm_total` dari chunk 1 hingga $T$. Bila $1 - p_e \le 10^{-12}$, nilainya `1,0` jika $p_o = 1{,}0$ dan `0,0` jika tidak.

---

## 4. Kelompok B: Metrik Dinamika Drift dan Resiliensi

Implementasi berada di [`src/evaluation/evaluator.py`](src/evaluation/evaluator.py) dan [`src/framework/cusum_detector.py`](src/framework/cusum_detector.py).

### 4.1 *Rolling Baseline* dan Status Degradasi
Untuk menentukan kapan sebuah model mengalami penurunan kinerja secara objektif:
1. Evaluator memelihara jendela bergulir `rolling_acc_window` dengan panjang maksimal $W_h = 10$ chunk terakhir.
2. Pada setiap chunk $t \ge 2$, nilai $racc_t$ dimasukkan ke jendela (dan elemen terlama dibuang bila panjang melebihi 10), lalu **`baseline_acc`** dihitung sebagai rata-rata elemen-elemen sebelum chunk saat ini (`rolling_acc_window[:-1]`, yaitu hingga 9 chunk terakhir sebelum $t$). Untuk $t = 1$, `baseline_acc = racc_1`.
3. Ambang degradasi ditetapkan pada **95% dari baseline**:

$$\text{threshold}_t = 0{,}95 \times \text{baseline\_acc}_t$$

4. Chunk $t$ ditandai terdegradasi apabila terjadi penurunan relatif lebih dari 5% di bawah baseline:

$$\text{is\_degraded}_t = \begin{cases} \text{True}, & \text{jika } t \ge 2 \text{ dan } racc_t < 0{,}95 \times \text{baseline\_acc}_t \\ \text{False}, & \text{lainnya} \end{cases}$$

### 4.2 Episode Degradasi: $PDE$, $FTDE$, Durasi, dan Kedalaman
Evaluator menjalankan *state machine* atas barisan `is_degraded`: setiap rangkaian chunk berurutan bernilai `True` membentuk satu **episode degradasi** yang ditutup ketika `is_degraded` kembali `False` (atau saat aliran data berakhir pada chunk $T$).

- **Percentage of Degradation Episodes ($PDE$):** Frekuensi munculnya episode degradasi terhadap total chunk evaluasi ($T - 1$):

$$PDE = \frac{\text{num\_degradation\_episodes}}{T - 1}$$
*(Pada Tabel 4.2 ditampilkan dalam satuan persen, $PDE \times 100\%$).*

- **Fraction of Time in Degradation Episodes ($FTDE$):** Proporsi total chunk evaluasi di mana model berada pada kondisi terdegradasi:

$$FTDE = \frac{\sum_{t=2}^{T} \mathbb{I}(\text{is\_degraded}_t)}{T - 1}$$
*(Pada Tabel 4.2 ditampilkan dalam satuan persen, $FTDE \times 100\%$).*

- **Average Degradation Duration (`avg_degradation_duration_chunks`):** Rata-rata panjang durasi tiap episode degradasi dalam satuan chunk (`0,0` jika tidak ada episode).
- **Max Degradation Depth (`max_degradation_depth`):** Selisih penurunan akurasi terbesar dari baseline di seluruh chunk yang terdegradasi:

$$\text{MaxDepth} = \max_{t:\;\text{is\_degraded}_t=\text{True}} \bigl(\text{baseline\_acc}_t - racc_t\bigr)$$

### 4.3 Deteksi Drift Level Stream (*Multivariate Window CUSUM*)
Agar pengukuran waktu pemulihan ($RT$) adil dan seragam bagi seluruh 10 model (termasuk baseline murni `DT`, `SVM`, `ANN` yang tidak punya detektor drift), `StreamingEvaluator` menjalankan instans eksternal `MultivariateWindowCUSUM` (`omega = 4,5`, `delta_0 = 0,3`, `window_size_wh = 10`, `chunk_size_s = 500`) pada fitur mentah $X_{\text{chunk}}$ untuk $t \ge 2$:

1. **Statistik Referensi:** Gabungkan hingga $W_h = 10$ chunk historis sebelumnya menjadi $X_{\text{ref}}$, lalu hitung rata-rata $\mu_{\text{ref},j}$ dan simpangan baku $\sigma_{\text{ref},j}$ per fitur $j = 1, \dots, D$. Fitur dengan $\sigma_{\text{ref},j} < 10^{-4}$ diamankan menjadi $\sigma_{\text{ref},j} = 1{,}0$.
2. **Standarisasi:**
   $$d_{i,j} = \frac{x_{i,j} - \mu_{\text{ref},j}}{\sigma_{\text{ref},j}}, \qquad i = 1, \dots, S$$
3. **CUSUM Dua Sisi:**
   $$CU^+_{i,j} = \max(0,\; CU^+_{i-1,j} + d_{i,j} - \delta), \qquad CU^-_{i,j} = \min(0,\; CU^-_{i-1,j} + d_{i,j} + \delta)$$
   dengan $CU^+_{0,j} = CU^-_{0,j} = 0$.
4. **Skor Drift per Fitur & Konfirmasi Chunk:**
   $$s_j = \max_{1 \le i \le S} \bigl(|CU^+_{i,j}|,\; |CU^-_{i,j}|\bigr), \qquad s_{\max} = \max_{1 \le j \le D} s_j$$
   Drift terkonfirmasi (`drift_detected = True`) apabila minimal sepertiga fitur melampaui $\omega$:
   $$|J_d| \ge \frac{D}{3}, \qquad J_d = \{j \mid s_j > \omega\}$$
5. **Skor Keparahan ($\theta$) & Dual Alarm:**
   $$\theta = \frac{s_{\max}}{\min(\omega, 6{,}0)} = \frac{s_{\max}}{4{,}5}$$
   - `is_warning` (`warning_alarms`): $\theta \ge 1{,}5$.
   - `is_severe` (`severe_alarms`): $\theta \ge 3{,}0$.
6. **Rentang Transisi ($L$), Klasifikasi Tipe Drift, & Pembaruan $\delta$:**
   Dari fitur signifikan $\{j \in J_d \mid s_j \ge \max(\omega,\; 0{,}1 \cdot s_{\max})\}$, dicari indeks sampel pertama kali masing-masing fitur melewati $\omega$, menghasilkan $x_s$ (minimum) dan $x_e$ (maksimum), sehingga $L = \max(1,\; x_e - x_s + 1)$.
   - **Abrupt** jika $\theta \ge 3{,}0$ **dan** $L < 0{,}1 S$ ($< 50$ sampel); pembaruan batas berikutnya $\delta_{t+1} = 0{,}1$.
   - **Gradual** jika kondisi di atas tidak terpenuhi; pembaruan batas berikutnya $\delta_{t+1} = 0{,}3$.

### 4.4 Concept Drift Recovery Time ($RT$)
Mengukur kecepatan pemulihan performa model setelah drift terkonfirmasi pada chunk $t_{\text{start}}$:
1. Saat `stream_cusum` mengonfirmasi drift pada chunk $t_{\text{start}}$, evaluator menginisialisasi `ActiveRecoveryMonitor` dengan target ambang $\text{threshold} = 0{,}95 \times \text{baseline\_acc}_{t_{\text{start}}}$.
2. **Pemulihan instan (*seamless adaptation*):** Jika pada chunk $t_{\text{start}}$ akurasi model tetap memenuhi $racc_{t_{\text{start}}} \ge \text{threshold}$, maka $RT = 0$ chunk.
3. **Pemulihan bertahap:** Jika jatuh di bawah ambang, monitor mengecek chunk-chunk berikutnya hingga pertama kali $racc_t \ge \text{threshold}$, lalu mencatat $RT = t - t_{\text{start}}$ chunk.
4. **Kasus belum pulih hingga akhir stream:** Monitor yang masih aktif setelah chunk $T$ ditutup dengan nilai batas atas $RT = T - t_{\text{start}}$.
5. Metrik ringkasan yang dicatat:
   - **`mean_recovery_time_chunks` ($RT$):** rata-rata $RT$ dari seluruh kejadian drift terkonfirmasi (`0,0` jika tidak ada drift).
   - **`mean_recovery_time_samples`:** $\text{mean\_recovery\_time\_chunks} \times S$.
   - **`max_recovery_time_chunks`:** nilai $RT$ maksimum sepanjang stream.

---

## 5. Kelompok C: Metrik Efisiensi Komputasi (*Granular Execution Latency*)

Seluruh metrik waktu diukur menggunakan *monotonic timer* beresolusi tinggi (`time.perf_counter()`) pada lingkungan CPU terisolasi tanpa memuat pustaka PyTorch pada model non-PyTorch:

| Metrik | Satuan | Mekanisme Penghitungan |
|---|---|---|
| `avg_infer_latency_ms` | ms/chunk | Rata-rata durasi `model.test_chunk(X_chunk, y_chunk)` di seluruh $T$ chunk. |
| `avg_infer_per_sample_us` | $\mu$s/sampel | Rata-rata dari $(\text{infer\_latency\_ms} \times 1000) / |D_t|$ per chunk. |
| `avg_detect_latency_ms` | ms/chunk | Rata-rata waktu komputasi detektor CUSUM per chunk. Khusus model yang mengembalikan diagnostik (`DecoupledAdaptiveWrapper` pada `+ASP`), nilai diganti dengan `diag["detect_latency_ms"]` dari detektor internal wrapper bila $> 0$. |
| `avg_train_latency_ms` | ms/chunk | Rata-rata durasi `model.train_chunk(X_chunk, y_chunk)` (mencakup *filtering*, augmentasi SMOTE/jitter, pembobotan dinamis, dan pembaruan parameter model). |
| `avg_chunk_latency_ms` | ms/chunk | Rata-rata total waktu 1 siklus penuh chunk (*test + tracking + detect + train*). |
| `p95_chunk_latency_ms` | ms/chunk | Persentil ke-95 dari `chunk_total_latency_ms` lintas seluruh chunk (*tail latency*). |
| `total_runtime_sec` | detik | Total *wall-clock time* eksekusi satu stream penuh (`time.time()`). |

---

## 6. Kelompok D: Metrik Jejak Memori (*Physical Memory Footprint*)

| Metrik | Satuan | Mekanisme Penghitungan |
|---|---|---|
| `model_memory_mb` | MB | Estimasi ukuran memori model pada chunk terakhir melalui `model.get_model_size_mb()`. |
| `historical_buffer_memory_mb` | MB | Ukuran memori RAM buffer jendela historis $W_h$ pada chunk terakhir (`sum(c.nbytes) / 1024^2`). |
| `peak_ram_mb` | MB | Nilai maksimum *Resident Set Size* (RSS) proses Python sepanjang stream yang dipantau setiap akhir chunk via `psutil.Process().memory_info().rss / (1024.0 ** 2)`. |
| `peak_gpu_vram_mb` | MB | Alokasi puncak VRAM GPU via `torch.cuda.max_memory_allocated() / (1024.0 ** 2)` (direset sebelum evaluasi; bernilai `0,0` MB pada benchmark CPU-only Fase 4). |

---

## 7. Kelompok E: Agregasi Multi-Dataset dan Uji Signifikansi Statistik

Implementasi berada di [`src/evaluation/statistical_tests.py`](src/evaluation/statistical_tests.py) dan [`src/runners/run_statistical_tests.py`](src/runners/run_statistical_tests.py).

### 7.1 Agregasi Deskriptif (Mean & SD)
- **Rekapitulasi Lintas 30 Eksekusi (Tabel 4.2):** Dihitung rata-rata dan standar deviasi sampel dari 30 run per model (10 dataset × 3 *stream seeds*) untuk mencerminkan performa umum sekaligus keragaman lintas domain.
- **Standar Deviasi Antar-Seed per Dataset (Tabel 4.4):** Dihitung simpangan baku sampel ($ddof = 1$) dari `avg_racc_eval` lintas 3 *stream seeds* ($s \in \{1, 2, 3\}$) pada masing-masing dari 6 dataset sintetis untuk mengukur ketahanan terhadap variasi stokastik urutan aliran. Pada 4 dataset *real-world*, SD antar-seed bernilai `0,00%` karena urutan aliran data bersifat deterministik dan `model_seed = 42` tetap.
- **Matriks Pivot Evaluasi Statistik:** Sebelum menghitung $R_{\text{ALG}}$, *Friedman Test*, dan *post-hoc*, hasil 3 *stream seeds* dirata-ratakan terlebih dahulu per pasangan *(dataset, model)* menggunakan `pivot_table(index="dataset_name", columns="model_name", values=metric_col, aggfunc="mean")`, menghasilkan matriks berukuran $N = 10$ dataset $\times$ $k = 10$ model.

### 7.2 Robustness Index ($R_{\text{ALG}}$) — Qi et al. (2026, Eq. 29/31)
Mengukur seberapa konsisten unggul suatu model dibandingkan model terburuk di setiap dataset:

$$R_{\text{ALG}}(DS_i) = \frac{racc_{\text{ALG}}(DS_i)}{\min_{M \in \mathcal{M}} racc_M(DS_i)}, \qquad R_{\text{ALG\_overall}} = \sum_{i=1}^{N} R_{\text{ALG}}(DS_i)$$

Semakin besar nilai $R_{\text{ALG\_overall}}$, semakin tinggi ketangguhan model tersebut lintas berbagai skenario tanpa mengalami kejatuhan ekstrem pada dataset tertentu.

### 7.3 Uji Non-Parametrik *Friedman* dan Koreksi *Iman-Davenport* (Demšar, 2006)
Menguji hipotesis nol bahwa seluruh $k$ model memiliki kinerja setara pada $N$ dataset (menggunakan rata-rata `avg_racc_eval`):
1. Pada tiap dataset $i = 1, \dots, N$, beri peringkat $r_{i,j} \in [1, k]$ bagi setiap model $j$ ($1 =$ terbaik, $k =$ terburuk; nilai seri diberi peringkat rata-rata).
2. Hitung *Average Rank* tiap model:
   $$R_j = \frac{1}{N} \sum_{i=1}^{N} r_{i,j}$$
3. Hitung statistik Friedman $\chi_F^2$ ($df = k - 1 = 9$) via `scipy.stats.friedmanchisquare` dan statistik koreksi Iman-Davenport:
   $$F_F = \frac{(N - 1)\,\chi_F^2}{N(k - 1) - \chi_F^2} \sim F_{(k-1),\;(k-1)(N-1)}$$
4. Jika $p < \alpha$ ($\alpha = 0{,}05$), hipotesis nol ditolak (terdapat perbedaan signifikan secara keseluruhan) dan dilanjutkan ke uji *post-hoc*.

### 7.4 Uji *Post-Hoc* Bonferroni-Dunn (Demšar, 2006)
Membandingkan satu model kontrol (misalnya `ANN+ASP` atau `DACD`, dengan peringkat rata-rata $R_c$) terhadap $k - 1$ model pembanding ($R_j$) pada tingkat signifikansi dua arah $\alpha = 0{,}05$:

1. **Standard Error ($SE$):**
   $$SE = \sqrt{\frac{k(k + 1)}{6N}}$$
   Untuk $k = 10$ dan $N = 10$: $SE = \sqrt{110 / 60} = 1{,}3540$.
2. **Nilai Kritis Dua Arah ($q_\alpha$):**
   $$q_\alpha = \Phi^{-1}\!\left(1 - \frac{\alpha}{2(k - 1)}\right)$$
   Untuk $\alpha = 0{,}05$ dan $k - 1 = 9$: $q_{0{,}05} = \Phi^{-1}(1 - 0{,}05/18) = 2{,}7729$.
3. **Critical Difference ($CD_\alpha$):**
   $$CD_\alpha = q_\alpha \times SE \implies CD_{0{,}05} = 2{,}7729 \times 1{,}3540 = 3{,}7546 \approx 3{,}75$$
4. **Statistik $z$ dan Nilai-$p$ Terkoreksi Bonferroni-Dunn:**
   $$z = \frac{R_j - R_c}{SE}, \qquad p_{\text{raw}} = 2\bigl(1 - \Phi(|z|)\bigr), \qquad p_{\text{BD}} = \min\!\bigl(1{,}0,\; p_{\text{raw}} \cdot (k - 1)\bigr)$$
5. **Aturan Keputusan:** Model pembanding $j$ berbeda signifikan dari kontrol apabila $|R_j - R_c| > CD_\alpha$ (setara dengan $p_{\text{BD}} < \alpha$). Nilai $R_j - R_c > 0$ berarti model kontrol lebih unggul (peringkat lebih kecil).

> **Catatan Uji Alternatif:** Modul [`src/evaluation/statistical_tests.py`](src/evaluation/statistical_tests.py) juga menyediakan fungsi `run_wilcoxon_posthoc()` (uji berpasangan *Wilcoxon Signed-Rank* dua arah dengan koreksi *step-down* Holm-Bonferroni) yang dipanggil otomatis pada akhir `run_benchmark.py`, sedangkan pelaporan resmi Bagian 4.6 menggunakan prosedur **Friedman + Bonferroni-Dunn** dari [`src/runners/run_statistical_tests.py`](src/runners/run_statistical_tests.py).

---

## 8. Pemetaan Berkas Kode dan Artefak Output

| Komponen | Lokasi File | Peran |
|---|---|---|
| Evaluator Streaming | [`src/evaluation/evaluator.py`](src/evaluation/evaluator.py) | Siklus *prequential test-then-train*, degradasi, *recovery monitor*, latensi, dan memori. |
| Struktur Data Metrik | [`src/evaluation/metrics.py`](src/evaluation/metrics.py) | Definisi `ChunkMetricRecord`, `RunMetricSummary`, `safe_cohen_kappa()`, dan `calculate_ci95()`. |
| Detektor Drift Stream | [`src/framework/cusum_detector.py`](src/framework/cusum_detector.py) | Perhitungan *Multivariate Window CUSUM*, $\theta$, $L$, klasifikasi *Abrupt/Gradual*, dan $\delta_{t+1}$. |
| Modul Uji Statistik | [`src/evaluation/statistical_tests.py`](src/evaluation/statistical_tests.py) | Implementasi $R_{\text{ALG}}$, *Friedman*, *Bonferroni-Dunn*, dan *Wilcoxon-Holm*. |
| Runner Uji Statistik | [`src/runners/run_statistical_tests.py`](src/runners/run_statistical_tests.py) | CLI penghitung tabel peringkat rata-rata, $\chi_F^2$, $F_F$, dan tabel *post-hoc* Bonferroni-Dunn. |
| Log Metrik per Chunk | `results/chunks/*_chunks.csv` | Rekaman lengkap `ChunkMetricRecord` untuk setiap chunk $t = 1 \dots T$. |
| Ringkasan per Eksekusi | `results/summaries/*_summary.json` & `all_benchmark_runs.csv` | Rekaman `RunMetricSummary` untuk masing-masing dan gabungan seluruh 300 run. |
| Tabel Statistik & Ringkasan | `results/tables/` | Tabel Markdown/CSV rekapitulasi, peringkat Friedman, dan *post-hoc* Bonferroni-Dunn. |
