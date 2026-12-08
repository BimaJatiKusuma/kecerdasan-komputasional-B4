## 4. Hasil dan Pembahasan

### 4.1 Konfigurasi Eksperimen, Pra-Pemrosesan Data, dan Masing-Masing Model

Evaluasi eksperimental dijalankan mengikuti rancangan metodologi pada Bagian 3 menggunakan protokol *prequential interleaved test-then-train* berbasis chunk. Setiap chunk berisi $S = 500$ sampel, dengan chunk pertama digunakan sebagai tahap pemanasan (*warm-up*) sehingga perhitungan akurasi evaluasi ($racc_{eval}$) dan *Cohen's Kappa* ($\kappa_{eval}$) dimulai sejak chunk kedua.

Pengujian mencakup **300 eksekusi independen** yang terdiri atas 10 model, 10 dataset (6 dataset sintetis MOA dan 4 dataset *real-world*), serta 3 *stream seeds* ($s \in \{1, 2, 3\}$) dengan *model seed* tetap (`seed = 42`). Seluruh eksekusi dijalankan pada CPU dalam proses terisolasi menggunakan Python (`river 0.22.0`, `scikit-learn 1.7.2`, `PyTorch 2.14.1+cpu`, `numpy 2.2.6`, dan `pandas 2.3.3`). Model non-PyTorch dijalankan tanpa memuat pustaka PyTorch agar perbandingan latensi dan penggunaan memori (*Peak RAM*) berlangsung setara.

#### Mekanisme Pra-Pemrosesan Data

Pada seluruh dataset, **tidak dilakukan *feature selection* statis** (seperti penyaringan korelasi, RFE, atau PCA) dan **tidak dilakukan pengacakan baris (*shuffling*)** agar urutan aliran data tetap utuh. Penghindaran *feature selection* statis penting dalam skenario *concept drift* karena atribut yang semula kurang berpengaruh dapat berubah menjadi penentu utama setelah drift terjadi (misalnya perpindahan fitur relevan pada *LED* dan perubahan bobot kontinu pada *Hyperplane*). Pra-pemrosesan dijalankan dalam dua tahap yang bebas kebocoran data masa depan (*future-data leakage*):

1. **Pra-pemrosesan bersama saat pemuatan data (`src/runners/data_loader.py`):** Seluruh fitur dikonversi ke matriks numerik `float32` tanpa *global scaling*. Penghapusan kolom hanya berlaku untuk metadata waktu/teks dan label turunan:
   - *Enam dataset sintetis MOA:* seluruh fitur bawaan generator dipakai utuh (termasuk 17 fitur derau bawaan pada *LED*).
   - *Electricity* (45.312 sampel, 7 fitur): membuang kolom penanda waktu `date`, mengonversi nilai ke numerik, dan mengisi nilai kosong dengan `0,0`.
   - *Weather* (96.453 sampel, 9 fitur): membuang kolom `Formatted Date` dan `Daily Summary`, mengisi nilai kosong target `Precip Type` dengan `"none"`, serta mengkodekan `Summary` dan `Precip Type` menjadi kode kategori numerik.
   - *Kddcup99* (494.020 sampel, 41 fitur): membuang kolom label turunan `attack_type` untuk mencegah *target leakage*, serta mengkodekan tiga fitur kategorikal (`protocol_type`, `service`, `flag`) menjadi bilangan bulat kategori.
   - *Covertype* (54 fitur: 10 numerik `Elevation` hingga `Horizontal_Distance_To_Fire_Points`, 4 biner `Wilderness_Area_1..4`, dan 40 biner `Soil_Type_1..40`; target `Cover_Type`): seluruh 54 fitur dipertahankan utuh (berkas distribusi telah dikonversi ke `covtype.csv` ber-header 55 kolom resmi UCI agar mudah dibaca; pengujian 300 run dijalankan atas 581.011 sampel / 1.162 chunk dari berkas `.data` asli).
2. **Pra-pemrosesan *online* internal per kelompok model:** Penskalaan fitur dilakukan secara bertahap di dalam siklus *test-then-train* sesuai karakter algoritma. Keluarga pohon (`DT`, `DT+ASP`, `HAT`, `ARF`) langsung memproses fitur mentah tanpa normalisasi; `SVM`, `ANN`, `SVM+ASP`, dan `ANN+ASP` memakai standardisasi kumulatif `OnlineScaler` (algoritma Welford) berbasis data historis; `BELS` memilih otomatis mode `preprocess` pada 1.000 sampel awal yang telah diamati; sedangkan `DACD` menerapkan standardisasi z-score per chunk (dengan pengaman $\sigma < 10^{-4} \rightarrow 1{,}0$ bagi fitur biner/konstan), diikuti `BatchNorm1d` serta *embedding* `Linear + ReLU` otomatis pada dataset berfitur biner dominan (`LED_abrupt`, `LED_gradual`, `Covertype`).

#### Konfigurasi Masing-Masing Model

Untuk memastikan perbandingan performa dan efisiensi dapat dibaca secara objektif, Tabel 4.1 merangkum konfigurasi masing-masing dari 10 model yang diuji.

**Tabel 4.1.** Konfigurasi Masing-Masing Model yang Diuji

| Kelompok | Model | Basis Algoritma & Sumber | Konfigurasi Arsitektur & Parameter Utama | Mekanisme Adaptasi Drift |
|---|---|---|---|---|
| **Baseline Murni** | `DT` | **Decision Tree** (*Hoeffding Tree* tunggal; `river 0.22.0`, `HoeffdingTreeClassifier`) | `grace_period = 100`, `delta = 1e-4`, `split_criterion = "info_gain"`, `leaf_prediction = "nba"`, fitur mentah, pembaruan per sampel (`learn_one`). | Tidak ada detektor drift dan tidak ada pemangkasan cabang (*pruning*). |
| | `SVM` | **Online Linear SVM** (*SGD Hinge Loss*; `scikit-learn 1.7.2`, `SGDClassifier`) | `loss = "hinge"`, `penalty = "l2"`, `alpha = 1e-4`, `learning_rate = "optimal"`, `random_state = 42`, standardisasi `OnlineScaler` (algoritma Welford), `partial_fit` 1 kali/chunk. | Pembaruan inkremental pasif tanpa detektor drift. |
| | `ANN` | **Neural Network / MLP** (1 *hidden layer*; `scikit-learn 1.7.2`, `MLPClassifier`) | 1 *hidden layer* (32 neuron, aktivasi ReLU), `solver = "adam"`, `learning_rate_init = 0,005`, `max_iter = 1`, `warm_start = False`, `random_state = 42`, standardisasi `OnlineScaler`, `partial_fit` 1 kali/chunk. | Pembaruan inkremental pasif tanpa detektor drift. |
| **Hybrid Usulan (`+ASP`)** | `DT+ASP` | **Decision Tree + ASP** (`DT` + `DecoupledAdaptiveWrapper`) | *Base classifier* identik dengan `DT`; fitur mentah; bobot kelas dinamis ($w_a$) diteruskan penuh melalui parameter `w` pada `learn_one`. | Detektor *Multivariate Window CUSUM* + modul ASP (*filtering* $\phi$, augmentasi $\rho$, dan bobot dinamis $w_a$). |
| | `SVM+ASP` | **Online Linear SVM + ASP** (`SVM` + `DecoupledAdaptiveWrapper`) | *Base classifier* identik dengan `SVM` (`OnlineScaler`); bobot kelas dinamis ($w_a$) diteruskan penuh melalui `sample_weight` pada `partial_fit`. | Detektor *Multivariate Window CUSUM* + modul ASP (*filtering* $\phi$, augmentasi $\rho$, dan bobot dinamis $w_a$). |
| | `ANN+ASP` | **Neural Network / MLP + ASP** (`ANN` + `DecoupledAdaptiveWrapper`) | *Base classifier* identik dengan `ANN` (`OnlineScaler`, `max_iter = 1`); bobot dinamis $w_a$ belum diteruskan karena `MLPClassifier.partial_fit` belum mendukung `sample_weight`. | Detektor *Multivariate Window CUSUM* + modul ASP (*filtering* $\phi$ dan augmentasi $\rho$ aktif; $w_a$ belum aktif). |
| **Pembanding SOTA** | `HAT` | **Decision Tree Adaptif** (*Hoeffding Adaptive Tree* tunggal; `river 0.22.0`; Bifet & Gavaldà, 2009) | `grace_period = 100`, `delta = 1e-4` (diselaraskan dengan baseline `DT`, dibanding bawaan `200 / 1e-7`), `leaf_prediction = "nba"`, `bootstrap_sampling = True`, `seed = 42`, evaluasi *chunk-delayed* $S = 500$. | Detektor `ADWIN` ($\delta = 0{,}002$) pada tiap simpul untuk melatih cabang alternatif dan mengganti cabang lama secara otomatis (*pruning*). |
| | `ARF` | **Random Forest Adaptif** (ansambel *Hoeffding Tree*; `river 0.22.0`; Gomes et al., 2017) | Ansambel ringan `n_models = 10` pohon, `lambda_value = 6` (*online bagging* Poisson), `max_features = "sqrt"`, `grace_period = 50`, `delta = 0,01`, `leaf_prediction = "nba"`, `seed = 42`, evaluasi *chunk-delayed* $S = 500$. | Detektor `ADWIN` *warning* ($\delta_w = 0{,}01$) dan *drift* ($\delta_d = 0{,}001$) per pohon untuk melatih dan menukar pohon latar belakang otomatis. |
| | `BELS` | **Broad Learning System / Jaringan Saraf Datar** (ansambel *output layer* berbasis *sparse autoencoder* & *pseudoinverse*, tanpa *backpropagation*; kode resmi `sepehrbakhshi/BELS`; Bakhshi et al., 2023) | Topologi tetap *BELS2* ($N_1 = 5$ node pemetaan/jendela, $N_2 = 5$ jendela, $N_3 = 50$ node *enhancement*; $C = 2^{-30}$, $s = 0{,}8$), mini-chunk internal $S_c = 50$, seleksi otomatis `preprocess` pada 1.000 sampel awal, `seed = 42`, evaluasi *chunk-delayed* $S = 500$. | Ansambel pasif (tanpa detektor drift eksplisit) maks. $M_o = 75$ *output layer* aktif dengan *pool* cadangan maks. $M_p = 300$ (reaktivasi saat akurasi mini-chunk $> 50\%$). |
| | `DACD` | **Neural Network / MLP Monolitik** (`DACDNet`; re-implementasi PyTorch `2.14.1+cpu`; Qi et al., 2026) | `BatchNorm1d` → *embedding* `Linear + ReLU` otomatis untuk fitur biner ($\ge 50\%$ biner & $D \ge 10$: aktif di *LED* & *Covertype*) → `Linear(128)` → `ReLU` → `Dropout(0,2)` → `Linear(out)`; standardisasi z-score per chunk; `AdamW` (`lr = 0,001`, `weight_decay = 0,01`); `ReduceLROnPlateau` (`factor = 0,5`, `patience = 5`, `min_lr = 1e-4`); *loss* berbobot kelas CBCE/CCE; `batch_size = 256`; **`epochs = 50` per chunk**; `seed = 42` (CPU). | Detektor *Multivariate Window CUSUM* mandiri + filter sampel *low-confidence* $F$ (10 epoch pada chunk terkini) + augmentasi prioritas minoritas dari buffer terfilter ($\rho_{abrupt} = 0{,}3$; $\rho_{gradual} = 0{,}6$, tanpa SMOTE/jitter sintetis). |

Pada ketiga model hybrid usulan (`DT+ASP`, `SVM+ASP`, dan `ANN+ASP`), detektor *Multivariate Window CUSUM* memakai parameter seragam: ambang skor fitur $\omega = 4{,}5$, batas awal $\delta_0 = 0{,}3$ (menyesuaikan menjadi $\delta_{t+1} = 0{,}1$ saat *Abrupt* dan $0{,}3$ saat *Gradual*), serta jendela historis $W_h = 10$ chunk. Drift terkonfirmasi apabila minimal sepertiga fitur ($|J_d| \ge D/3$) melampaui $\omega$, dengan kategori peringatan $\theta \ge 1{,}5$ dan *severe* $\theta \ge 3{,}0$ (diklasifikasikan *Abrupt* jika $\theta \ge 3{,}0$ dan rentang transisi $L < 0{,}1 S$, selain itu *Gradual*).

Setiap kali drift terkonfirmasi, modul ASP memproses data latih melalui tiga langkah: (1) menyaring sampel historis pada buffer $W_h$ dengan ambang keyakinan $\phi = \min(1, 0{,}6 + 0{,}1\theta)$ untuk *Abrupt* atau $\phi = \min(1, 0{,}7 + 0{,}2\theta)$ untuk *Gradual*; (2) menambah sampel kelas minoritas dengan rasio $\rho_{abrupt} = 0{,}3$ dan $\rho_{gradual} = 0{,}6$ dari buffer terfilter, lalu melengkapi kekurangannya dengan interpolasi SMOTE kontinu ditambah derau Gaussian (*jitter*) $\sigma = 0{,}02$; serta (3) menghitung bobot kelas dinamis $w_a = (1 - p_a)(1 + 0{,}5\theta) + 0{,}1$ yang dinormalisasi agar rata-ratanya bernilai 1,0.

---

### 4.2 Gambaran Umum Hasil Pengujian

Analisis pada bagian ini berfokus pada nilai rata-rata dan standar deviasi (*standard deviation*, SD) untuk menggambarkan tingkat performa sekaligus kestabilan masing-masing model. Tabel 4.2 menyajikan rekapitulasi performa seluruh 10 model yang dihitung dari 30 eksekusi per model (10 dataset × 3 *stream seeds*), mencakup akurasi prequential ($racc_{eval}$), *Cohen's Kappa* ($\kappa_{eval}$), *Recovery Time* (RT), *Percentage of Degradation Episodes* (PDE, yaitu persentase frekuensi episode degradasi terhadap total chunk evaluasi), *Fraction of Time in Degradation Episodes* (FTDE), latensi per chunk, *Peak RAM*, serta indeks ketangguhan $R_{ALG}$ (jumlah rasio akurasi model terhadap akurasi terendah pada tiap dataset; nilai yang lebih besar menunjukkan performa lebih merata).

**Tabel 4.2.** Rekapitulasi Performa Keseluruhan 10 Model pada Seluruh 10 Dataset (300 Eksekusi, Rata-rata ± SD)

| Model | Kategori | Akurasi ± SD (%) | Kappa ± SD | RT ± SD (chunk) | PDE ± SD (%) | FTDE ± SD (%) | Latensi / Chunk (ms) | Peak RAM (MB) | $R_{ALG}$ |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| DACD | SOTA | 82,95 ± 10,74 | 0,690 ± 0,17 | 0,30 ± 0,24 | 7,23 ± 5,93 | 11,6 ± 9,2 | 1.216,0 | 389,8 | 13,343 |
| ARF | SOTA | 82,35 ± 12,01 | 0,705 ± 0,16 | 0,33 ± 0,35 | 6,23 ± 5,35 | 10,4 ± 9,3 | 3.250,8 | 220,8 | 13,287 |
| **ANN+ASP** | **Hybrid Usulan** | **80,90 ± 13,08** | **0,669 ± 0,16** | **0,51 ± 0,40** | **4,82 ± 4,29** | **11,5 ± 9,1** | **43,7** | **165,9** | **13,011** |
| BELS | SOTA | 80,32 ± 14,53 | 0,651 ± 0,21 | 0,39 ± 0,36 | 7,22 ± 5,88 | 12,3 ± 9,6 | 1.015,1 | 183,8 | 12,886 |
| ANN | Baseline | 79,93 ± 13,93 | 0,654 ± 0,17 | 0,64 ± 0,53 | 5,42 ± 5,28 | 12,0 ± 8,8 | 14,7 | 164,8 | 12,829 |
| HAT | SOTA | 79,19 ± 11,36 | 0,679 ± 0,14 | 1,36 ± 2,74 | 5,77 ± 4,81 | 12,2 ± 9,0 | 1.246,3 | 169,7 | 12,515 |
| **SVM+ASP** | **Hybrid Usulan** | **77,78 ± 13,46** | **0,615 ± 0,17** | **0,74 ± 1,01** | **9,07 ± 5,50** | **14,7 ± 9,0** | **42,7** | **164,9** | **12,393** |
| DT | Baseline | 77,11 ± 17,62 | 0,636 ± 0,18 | 1,12 ± 1,34 | 5,76 ± 5,45 | 12,1 ± 8,6 | 698,0 | 189,4 | 12,290 |
| **DT+ASP** | **Hybrid Usulan** | **76,12 ± 17,94** | **0,631 ± 0,18** | **1,37 ± 1,56** | **6,50 ± 6,49** | **13,7 ± 10,6** | **1.800,9** | **197,5** | **12,138** |
| SVM | Baseline | 72,38 ± 18,17 | 0,552 ± 0,25 | 2,04 ± 4,25 | 9,20 ± 5,55 | 15,4 ± 9,9 | 16,0 | 164,7 | 10,997 |

![Gambar 4.1: Ringkasan akurasi, resiliensi drift, Kappa, dan efisiensi komputasi 10 model](../image/accuracy_and_resilience_panel.png)

**Gambar 4.1.** Perbandingan 10 model pada metrik akurasi prequential (Panel A), resiliensi drift berupa RT dan FTDE (Panel B), *Cohen's Kappa* (Panel C), serta latensi dan penggunaan *Peak RAM* (Panel D).

Berdasarkan Tabel 4.2 dan Gambar 4.1, dua model SOTA dengan kapasitas terbesar menempati posisi teratas, yaitu `DACD` (82,95% ± 10,74%; $R_{ALG} = 13{,}343$) dan `ARF` (82,35% ± 12,01%; Kappa tertinggi 0,705 ± 0,16; FTDE terendah 10,4%). Model hybrid usulan **`ANN+ASP`** langsung berada di **peringkat ketiga keseluruhan** dengan rata-rata akurasi 80,90% ± 13,08%, Kappa 0,669 ± 0,16, RT 0,51 ± 0,40 chunk, dan FTDE 11,5%. Capaian ini melampaui seluruh tiga baseline murni sekaligus mengungguli dua pembanding SOTA, yaitu `BELS` (80,32% ± 14,53%) dan `HAT` (79,19% ± 11,36%).

Pada metrik frekuensi degradasi, **`ANN+ASP` mencatat nilai PDE terendah sekaligus paling stabil di antara seluruh 10 model** (4,82% ± 4,29%), lebih rendah dibandingkan baseline `ANN` (5,42% ± 5,28%) maupun seluruh pembanding SOTA (`HAT` 5,77%, `ARF` 6,23%, `BELS` 7,22%, dan `DACD` 7,23%). Nilai PDE `DACD` dan `BELS` yang sedikit lebih tinggi meskipun waktu pemulihannya sangat cepat (RT 0,30–0,39 chunk) menunjukkan bahwa kedua model tersebut lebih sering mengalami penurunan singkat pada chunk yang fluktuatif—terutama di dataset *real-world* seperti *Electricity* dan *Covertype*—lalu segera pulih kembali, sedangkan `ANN+ASP` lebih jarang jatuh ke bawah ambang degradasi 95%.

Nilai SD yang relatif besar pada Tabel 4.2 (±10,74% hingga ±18,17% pada akurasi) terutama disebabkan oleh perbedaan tingkat kesulitan antar-dataset, mulai dari *Tree* (45%–75%) hingga *Weather* dan *RBFBlips* (88%–99%). Meskipun demikian, besaran SD tersebut tetap informatif untuk melihat kestabilan lintas skenario. Model dengan SD lebih kecil seperti `DACD` (±10,74%), `HAT` (±11,36%), `ARF` (±12,01%), dan `ANN+ASP` (±13,08%) cenderung tidak mengalami penurunan tajam pada dataset tertentu dibandingkan baseline `SVM` (±18,17%) dan `DT` (±17,62%). Selain itu, selisih akurasi antara `ANN+ASP` dan dua SOTA teratas hanya sebesar 1,45–2,05 poin persentase, jauh lebih kecil dibandingkan sebaran SD lintas dataset, sementara `ANN+ASP` berjalan jauh lebih cepat dan hemat memori.

---

### 4.3 Pengaruh Penambahan *Adaptive Sample Processing* (Baseline vs Baseline + ASP)

Membandingkan tiap model baseline secara langsung dengan versi `+ASP`-nya menunjukkan bahwa dampak ASP sangat bergantung pada karakteristik *base classifier*. Perubahan tidak hanya terlihat pada rata-rata akurasi, tetapi juga pada penyusutan standar deviasi dan pemendekan waktu pemulihan (RT).

#### 1. `SVM` menuju `SVM+ASP` (Peningkatan Terbesar)

Penambahan ASP memberikan dampak paling besar pada keluarga *Online Linear SVM*. Rata-rata akurasi naik **+5,40 poin persentase** (dari 72,38% menjadi 77,78%), SD akurasi menyusut sebesar **4,71 poin** (dari ±18,17% menjadi ±13,46%), Kappa meningkat dari 0,552 menjadi 0,615, dan rata-rata RT berkurang **64,0%** (dari 2,04 ± 4,25 menjadi 0,74 ± 1,01 chunk). Metrik degradasi juga membaik, dengan FTDE turun dari 15,4% menjadi 14,7% dan PDE turun tipis dari 9,20% ± 5,55% menjadi 9,07% ± 5,50% (turun paling nyata pada *Kddcup99* dari 6,38% menjadi 4,66% dan *Covertype* dari 12,83% menjadi 11,37%). Kebutuhan *Peak RAM* hampir tidak berubah (164,7 MB menjadi 164,9 MB), dengan tambahan latensi yang masih sangat ringan (16,0 ms menjadi 42,7 ms/chunk).

Peningkatan tajam ini terjadi karena `SGDClassifier` mendukung parameter `sample_weight` secara penuh saat `partial_fit`. Dengan demikian, ketiga komponen ASP—penyaringan buffer historis ($\phi$), augmentasi kelas minoritas, dan pembobotan kelas dinamis ($w_a$)—dapat bekerja bersamaan untuk menggeser batas keputusan linear mengikuti konsep baru. Manfaatnya paling terlihat pada dataset yang sangat tidak seimbang seperti *Kddcup99* (naik +48,90 poin, dari 37,36% menjadi 86,26%, sekaligus memotong RT dari 14,00 menjadi 2,53 chunk) dan *Covertype* (naik +4,27 poin, dari 62,44% menjadi 66,71%). Hilangnya kegagalan ekstrem pada *Kddcup99* inilah yang secara langsung menekan SD akurasi `SVM+ASP`.

#### 2. `ANN` menuju `ANN+ASP` (Peningkatan Paling Konsisten)

Pada keluarga *Online ANN*, penambahan ASP menghasilkan perbaikan yang moderat namun konsisten di hampir semua pengujian. Rata-rata akurasi meningkat **+0,97 poin persentase** (dari 79,93% menjadi 80,90%) dengan kenaikan terjadi pada **9 dari 10 dataset**, dan hanya turun tipis 0,54 poin pada *Electricity* (74,27% menjadi 73,73%). Standar deviasi akurasi ikut membaik (dari ±13,93% menjadi ±13,08%), Kappa naik dari 0,654 menjadi 0,669, PDE turun dari **5,42% ± 5,28% menjadi 4,82% ± 4,29%** (terendah dari seluruh model), FTDE turun dari 12,0% menjadi 11,5%, serta RT memendek **20,3%** (dari 0,64 ± 0,53 menjadi 0,51 ± 0,40 chunk).

Penambahan sampel historis yang sudah disaring dan augmentasi minoritas membantu bobot jaringan saraf menyesuaikan perubahan distribusi lebih cepat, terutama pada *Tree* (naik dari 55,41% menjadi 58,46%) dan *LED_gradual* (naik dari 63,00% menjadi 66,01%). Kenaikan rata-ratanya memang tidak sebesar `SVM+ASP` karena dua batasan implementasi: `MLPClassifier.partial_fit` pada *scikit-learn* belum menerima parameter `sample_weight` sehingga pembobotan dinamis $w_a$ belum aktif, dan jumlah iterasi dibatasi hanya satu kali per chunk (`max_iter = 1`).

#### 3. `DT` menuju `DT+ASP` (Penurunan pada Dataset Berfitur Biner)

Berbeda dari dua model berbasis bobot kontinu di atas, integrasi ASP pada *Hoeffding Tree* justru menurunkan rata-rata akurasi sebesar **-0,99 poin persentase** (dari 77,11% menjadi 76,12%). Standar deviasi sedikit melebar (±17,62% menjadi ±17,94%), RT memanjang (1,12 menjadi 1,37 chunk), PDE naik dari 5,76% ± 5,45% menjadi 6,50% ± 6,49%, FTDE naik dari 12,1% menjadi 13,7%, dan latensi meningkat **2,58 kali lipat** (698,0 ms menjadi 1.800,9 ms/chunk).

Meskipun `DT+ASP` sempat membaik pada *Tree* (+3,21 poin), *Sea* (+0,37 poin), dan *Kddcup99* (+0,14 poin hingga mencapai skor tertinggi di dataset tersebut), performanya turun cukup dalam pada *Covertype* (-4,49 poin), *LED_gradual* (-4,01 poin), dan *LED_abrupt* (-3,80 poin). Ada tiga penyebab utama yang teramati dari kode dan hasil pengujian:
1. **Ketidakcocokan SMOTE/jitter dengan fitur biner:** Interpolasi kontinu dan derau Gaussian menghasilkan nilai pecahan (misalnya 0,38) pada atribut yang seharusnya bernilai 0 atau 1 (44 kolom *one-hot* pada *Covertype* dan 24 fitur biner pada *LED*), sehingga mengganggu ambang pemisahan cabang *Hoeffding Tree*.
2. **Ketiadaan pemangkasan cabang otomatis:** Karena `DT` murni tidak memiliki detektor drift internal maupun mekanisme *pruning*, cabang lama yang sudah tidak sesuai tetap bertahan di dalam pohon.
3. **Beban pembaruan per sampel:** Karena `DT` memperbarui pohon satu sampel demi satu sampel (`learn_one`), tambahan data hasil augmentasi ASP langsung menggandakan waktu pelatihan per chunk.

---

### 4.4 Performa pada Berbagai Jenis Drift dan Karakteristik Dataset

Rincian rata-rata akurasi prequential untuk seluruh 10 dataset ditampilkan pada Tabel 4.3, dilengkapi baris rata-rata terpisah untuk kelompok dataset sintetis dan *real-world*. Untuk melihat kestabilan pengulangan antar-*seed* pada masing-masing dataset, Tabel 4.4 menampilkan standar deviasi (SD) akurasi lintas 3 *stream seeds* pada 6 dataset sintetis.

**Tabel 4.3.** Rata-rata Akurasi Prequential ($racc_{eval}$, dalam %) per Dataset

| Dataset | DT | DT+ASP | SVM | SVM+ASP | ANN | ANN+ASP | HAT | ARF | BELS | DACD |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| LED_abrupt | 58,97 | 55,17 | 68,31 | 68,87 | 68,32 | 69,73 | 67,19 | **71,67** | 69,76 | 71,01 |
| RBFBlips | 91,43 | 90,73 | 97,96 | 97,95 | 94,91 | 95,58 | 95,24 | 97,70 | 98,22 | **98,67** |
| Tree | 45,00 | 48,21 | 55,45 | 55,26 | 55,41 | 58,46 | **74,88** | 65,73 | 54,00 | 65,27 |
| Sea | 84,24 | 84,61 | 81,68 | 80,31 | 87,01 | 87,18 | 86,51 | **88,14** | 87,35 | 87,35 |
| LED_gradual | 56,74 | 52,73 | 66,12 | 66,69 | 63,00 | 66,01 | 65,54 | 68,87 | 66,60 | **69,65** |
| Hyperplane | 86,22 | 86,05 | 86,50 | 87,00 | 90,40 | 90,84 | 85,98 | 84,04 | 90,61 | **92,16** |
| *Rata-rata Sintetis (6)* | *70,43* | *69,58* | *76,00* | *76,01* | *76,51* | *77,97* | *79,22* | *79,36* | *77,76* | ***80,68*** |
| Electricity | 74,89 | 74,83 | 71,41 | 72,90 | 74,27 | 73,73 | 75,87 | 77,73 | 67,86 | **80,51** |
| Weather | **99,07** | 98,62 | 96,54 | 95,82 | 92,32 | 92,75 | 98,44 | 98,21 | 92,51 | 88,24 |
| Kddcup99 | 96,88 | **97,02** | 37,36 | 86,26 | 96,51 | 96,72 | 67,73 | 97,00 | 96,65 | 92,78 |
| Covertype | 77,66 | 73,17 | 62,44 | 66,71 | 77,14 | 78,02 | 74,57 | 74,44 | 79,64 | **83,89** |
| *Rata-rata Real-World (4)* | ***87,12*** | *85,91* | *66,94* | *80,42* | *85,06* | *85,31* | *79,15* | *86,84* | *84,16* | *86,36* |
| **Rata-rata Total (10)** | **77,11** | **76,12** | **72,38** | **77,78** | **79,93** | **80,90** | **79,19** | **82,35** | **80,32** | **82,95** |
| **SD Lintas 30 Eksekusi** | **17,62** | **17,94** | **18,17** | **13,46** | **13,93** | **13,08** | **11,36** | **12,01** | **14,53** | **10,74** |

**Tabel 4.4.** Standar Deviasi (SD) Akurasi Antar-*Seed* (%) pada 6 Dataset Sintetis (3 *Stream Seeds*)

| Dataset Sintetis | DT | DT+ASP | SVM | SVM+ASP | ANN | ANN+ASP | HAT | ARF | BELS | DACD |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| LED_abrupt | 3,26 | 3,65 | 0,27 | 0,22 | 0,05 | 0,03 | 2,52 | 0,48 | 0,35 | 0,16 |
| RBFBlips | 0,36 | 0,46 | 0,07 | 0,10 | 0,02 | 0,05 | 0,12 | 0,02 | 0,03 | 0,03 |
| Tree | 1,25 | 0,93 | 0,13 | 0,22 | 0,24 | 0,29 | 0,61 | 0,45 | 0,25 | 0,50 |
| Sea | 0,14 | 0,15 | 0,05 | 0,20 | 0,15 | 0,06 | 0,22 | 0,10 | 0,27 | 0,19 |
| LED_gradual | 1,03 | 0,37 | 0,14 | 0,19 | 0,31 | 0,31 | 1,62 | 0,48 | 1,07 | 0,18 |
| Hyperplane | 0,74 | 0,56 | 0,16 | 0,22 | 0,82 | 0,64 | 0,34 | 0,41 | 0,20 | 0,17 |

*Catatan: Pada 4 dataset real-world (`Electricity`, `Weather`, `Kddcup99`, dan `Covertype`), SD antar-seed seluruh model bernilai 0,00% karena urutan aliran data bersifat tetap.*

#### 1. Dataset dengan *Abrupt Drift* (`LED_abrupt`, `RBFBlips`, `Tree`)

Pada ketiga dataset ini, perubahan konsep secara mendadak memicu penurunan akurasi tajam di titik transisi. Pada *LED_abrupt* (Gambar 4.2), `ANN+ASP` (69,73%) pulih lebih cepat dibandingkan `ANN` (68,32%; RT turun dari 0,38 menjadi 0,26 chunk), mendekati `BELS` (69,76%), mengungguli `HAT` (67,19%), serta tidak terpaut jauh dari `DACD` (71,01%) dan `ARF` (71,67%). Sebaliknya, `DT` dan `DT+ASP` membutuhkan banyak chunk setelah titik drift pada chunk 101 untuk kembali naik.

![Gambar 4.2: Perbandingan kurva akurasi prequential pada dataset LED_abrupt](../image/plot_LED_abrupt_s1_hybrid_comparison.png)

**Gambar 4.2.** Perbandingan langsung kurva akurasi antara baseline murni, hybrid `+ASP`, dan SOTA pada dataset `LED_abrupt` (`plot_LED_abrupt_s1_hybrid_comparison.png`).

Pada *RBFBlips*, seluruh model berbasis bobot kontinu dan ansambel mencatat akurasi tinggi, dengan `SVM+ASP` (97,95%) sejajar dengan `ARF` (97,70%), `BELS` (98,22%), dan `DACD` (98,67%). Pada *Tree* (30 fitur dengan pola batas keputusan berbentuk pohon), `HAT` unggul jelas (74,88%) diikuti `ARF` (65,73%) dan `DACD` (65,27%), karena struktur pohon adaptif sesuai dengan pola pembangkit data. Meski begitu, ASP tetap membantu menaikkan `ANN` (55,41% menjadi 58,46%, melampaui `BELS` 54,00%) maupun `DT` (45,00% menjadi 48,21%).

Dari Tabel 4.4, konsistensi pengulangan antar-*seed* pada `ANN+ASP` (SD 0,03%–0,64%) dan `SVM+ASP` (SD 0,10%–0,22%) tergolong sangat stabil, setara dengan `ARF` (0,02%–0,48%) dan `DACD` (0,03%–0,50%). Sebaliknya, keluarga pohon tunggal (`DT`, `DT+ASP`, dan `HAT`) lebih sensitif terhadap urutan sampel acak, dengan SD mencapai 2,52%–3,65% pada *LED_abrupt*.

#### 2. Dataset dengan *Gradual* dan *Incremental Drift* (`Sea`, `LED_gradual`, `Hyperplane`)

Pada drift yang berlangsung bertahap atau kontinu, model jaringan saraf dan *broad learning* bekerja dengan baik karena pembaruan bobotnya halus. Pada *LED_gradual*, `ANN+ASP` naik +3,01 poin atas `ANN` (63,00% menjadi 66,01%), sehingga melampaui `HAT` (65,54%) dan mendekati `BELS` (66,60%) di bawah `ARF` (68,87%) dan `DACD` (69,65%).

Pada *Sea*, `ANN+ASP` (87,18%) hampir menyamai `DACD` (87,35%) dan `BELS` (87,35%), serta hanya terpaut kurang dari satu poin dari `ARF` (88,14%). Pada *Hyperplane* yang memiliki pergeseran linear secara kontinu, `ANN+ASP` meraih 90,84%—tertinggi kedua setelah `DACD` (92,16%) sekaligus mengungguli `BELS` (90,61%) dan seluruh model berbasis pohon (`DT`, `HAT`, `ARF`).

#### 3. Dataset *Real-World* (`Electricity`, `Weather`, `Kddcup99`, `Covertype`)

Keempat dataset *real-world* menampilkan pola performa yang berbeda sesuai karakter masing-masing domain data.

**Electricity (45.312 sampel, 7 fitur, 90 chunk).** `DACD` meraih akurasi tertinggi (80,51%), diikuti `ARF` (77,73%) dan `HAT` (75,87%). Integrasi ASP meningkatkan `SVM` (+1,49 poin menjadi 72,90%), sedangkan `ANN+ASP` sedikit menurun (-0,54 poin menjadi 73,73%). Sementara itu, `BELS` tercatat di 67,86% karena protokol seragam *chunk-delayed* $S = 500$ membatasi adaptasi mini-chunk sangat kecil ($S_c = 2$) yang diandalkan `BELS` pada data harga listrik berautokorelasi tinggi (Bakhshi et al., 2023).

**Weather (96.453 sampel, 9 fitur, 192 chunk).** Keluarga pohon mendominasi dengan akurasi 98%–99% (`DT` 99,07%, `DT+ASP` 98,62%, `HAT` 98,44%, `ARF` 98,21%), jauh di atas `ANN+ASP` (92,75%), `BELS` (92,51%), dan `DACD` (88,24%). Pola hubungan sensor suhu dan kelembapan terhadap kategori presipitasi pada dataset ini lebih mudah dipisahkan oleh aturan ambang pohon dibandingkan bobot linear atau jaringan saraf satu lapis.

**Kddcup99 (494.020 sampel, 41 fitur, 988 chunk; Gambar 4.3).** Dataset dengan 23 kelas yang sangat tidak seimbang ini memperlihatkan manfaat paling nyata dari ASP. `SVM` murni anjlok hingga 37,36% karena terjebak pada kelas dominan di segmen panjang, lalu pulih drastis menjadi 86,26% (+48,90 poin) pada `SVM+ASP`. Selain itu, `DT+ASP` mencatat akurasi tertinggi (97,02%, unggul tipis atas `ARF` 97,00%), sedangkan `ANN+ASP` (96,72%) melampaui `BELS` (96,65%) dan `DACD` (92,78%). Sebaliknya, `HAT` turun ke 67,73% karena detektor ADWIN terlalu sering mengganti cabang serangan saat melewati blok lalu lintas `normal.` yang panjang, sehingga lambat beradaptasi ketika blok serangan berulang muncul kembali.

![Gambar 4.3: Perbandingan kurva akurasi prequential pada dataset Kddcup99](../image/plot_Kddcup99_s1_hybrid_comparison.png)

**Gambar 4.3.** Perbandingan langsung kurva akurasi pada dataset `Kddcup99` (`plot_Kddcup99_s1_hybrid_comparison.png`).

**Covertype (581.011 sampel, 54 fitur dengan 44 fitur biner, 1.162 chunk; Gambar 4.4).** `DACD` mencatat akurasi tertinggi (**83,89%**) berkat aktifnya lapisan *embedding* `Linear + ReLU` untuk fitur biner dan filter $F$ pada chunk terkini, diikuti `BELS` (79,64%). Pada kelompok model usulan, `ANN+ASP` meraih 78,02% (lebih baik daripada `ANN` 77,14%, `HAT` 74,57%, dan `ARF` 74,44%), dan `SVM+ASP` meningkat +4,27 poin atas `SVM` (62,44% menjadi 66,71%). Sebaliknya, `DT+ASP` turun dari 77,66% menjadi 73,17% akibat efek SMOTE/jitter kontinu pada 44 kolom biner *one-hot*.

![Gambar 4.4: Perbandingan kurva akurasi prequential pada dataset Covertype](../image/plot_Covertype_s1_hybrid_comparison.png)

**Gambar 4.4.** Perbandingan langsung kurva akurasi pada dataset `Covertype` (`plot_Covertype_s1_hybrid_comparison.png`).

---

### 4.5 Perbandingan dengan Model SOTA dan Efisiensi Komputasi

Keunggulan rata-rata akurasi `DACD` (82,95%) dan `ARF` (82,35%) sebesar 1,45–2,05 poin di atas `ANN+ASP` (80,90%) berkaitan langsung dengan kapasitas arsitektur dan intensitas pelatihannya (Tabel 4.1). `DACD` memakai jaringan 128 unit tersembunyi dengan `BatchNorm1d`, *embedding* otomatis, `Dropout`, fungsi *loss* berbobot kelas penuh, filter $F$ (10 epoch), serta pelatihan berulang **50 epoch per chunk**. Di sisi lain, `ARF` menggabungkan 10 pohon keputusan lengkap dengan pohon latar belakang otomatis (ukuran model rata-rata 31,7 MB di memori). Sementara itu, model hybrid usulan sengaja mempertahankan satu *base classifier* ringan (32 neuron dengan 1 kali pembaruan per chunk pada `ANN+ASP`, ukuran model hanya 0,004 MB) tanpa ansambel dan tanpa *pruning*.

Dengan perbedaan akurasi yang tipis tersebut, biaya komputasi dan penggunaan memorinya berbeda sangat jauh (Tabel 4.2 dan Gambar 4.1 Panel D). Pada lingkungan CPU yang setara, **`ANN+ASP`** hanya membutuhkan latensi rata-rata **43,7 ms/chunk** (inferensi 2,06 $\mu$s/sampel) dan **Peak RAM 165,9 MB**:
- **27,8× lebih cepat** dan **57,5% lebih hemat *Peak RAM*** dibandingkan `DACD` (1.216,0 ms/chunk; 389,8 MB).
- **74,4× lebih cepat** dan **24,9% lebih hemat *Peak RAM*** dibandingkan `ARF` (3.250,8 ms/chunk; inferensi 960,0 $\mu$s/sampel; 220,8 MB).
- **28,5× lebih cepat** dibandingkan `HAT` (1.246,3 ms/chunk; 169,7 MB) dan **23,2× lebih cepat** serta **9,8% lebih hemat *Peak RAM*** dibandingkan `BELS` (1.015,1 ms/chunk; 183,8 MB), sekaligus menghasilkan rata-rata akurasi yang lebih tinggi (+1,71 poin di atas `HAT` dan +0,58 poin di atas `BELS`).

Profil efisiensi `SVM+ASP` juga sangat ringan (**42,7 ms/chunk**; **Peak RAM 164,9 MB**; **28,5× lebih cepat** dan **57,7% lebih hemat RAM** dibandingkan `DACD`). Sebaliknya, `DT+ASP` (1.800,9 ms/chunk; 197,5 MB; akurasi 76,12%) kurang efisien dibandingkan `HAT` (1.246,3 ms/chunk; 169,7 MB; akurasi 79,19%) karena pembaruan pohon satu per satu atas sampel hasil augmentasi memakan waktu jauh lebih lama.

---

### 4.6 Uji Signifikansi Statistik (Friedman dan *Post-Hoc* Bonferroni-Dunn)

Untuk memastikan bahwa perbedaan performa antar model bukan sekadar kebetulan, dilakukan uji non-parametrik dua tahap mengikuti prosedur Demšar (2006) atas rata-rata akurasi prequential ($racc_{eval}$) pada $N = 10$ dataset dan $k = 10$ model (dihitung melalui skrip `src/runners/run_statistical_tests.py`).

#### 1. *Friedman Test* (*Average Ranking* Lintas Dataset)

*Friedman Test* membandingkan peringkat rata-rata (*average ranking*) seluruh algoritma di semua dataset, di mana peringkat 1 menunjukkan akurasi tertinggi dan peringkat 10 menunjukkan akurasi terendah pada suatu dataset. Hasil pengujian menunjukkan nilai statistik Friedman sebesar **$\chi_F^2 = 19{,}9855$** ($df = 9$) dengan nilai **$p = 0{,}0180$** (diperkuat oleh koreksi Iman-Davenport $F_F = 2{,}5690$, $p = 0{,}0118$). Karena **$p < 0{,}05$**, hipotesis nol ditolak—artinya terdapat perbedaan kinerja yang signifikan secara keseluruhan di antara ke-10 model yang dibandingkan.

**Tabel 4.5.** Peringkat Rata-rata (*Average Ranking*) 10 Model Berdasarkan Akurasi Prequential pada 10 Dataset ($1 =$ Terbaik)

| Urutan | Model | Kategori | *Average Rank* ($R_j$) | Rata-rata Akurasi (%) |
|---:|---|---|---:|---:|
| 1 | DACD | SOTA | 2,90 | 82,95 |
| 2 | ARF | SOTA | 3,60 | 82,35 |
| **3** | **ANN+ASP** | **Hybrid Usulan** | **4,70** | **80,90** |
| 4 | BELS | SOTA | 4,80 | 80,32 |
| 5 | HAT | SOTA | 5,90 | 79,19 |
| 6 | ANN | Baseline | 6,30 | 79,93 |
| 7 | DT | Baseline | 6,40 | 77,11 |
| **8** | **SVM+ASP** | **Hybrid Usulan** | **6,50** | **77,78** |
| 9 | SVM | Baseline | 6,90 | 72,38 |
| **10** | **DT+ASP** | **Hybrid Usulan** | **7,00** | **76,12** |

Pada Tabel 4.5, model usulan **`ANN+ASP`** kembali menempati **peringkat rata-rata ketiga** ($R = 4{,}70$), lebih baik dibandingkan `BELS` (4,80), `HAT` (5,90), serta seluruh tiga baseline murni (`ANN` 6,30; `DT` 6,40; `SVM` 6,90). Penambahan ASP juga memperbaiki peringkat rata-rata `ANN` sebesar 1,60 tingkat (6,30 menjadi 4,70) dan `SVM` sebesar 0,40 tingkat (6,90 menjadi 6,50), sedangkan `DT+ASP` turun 0,60 tingkat dibandingkan `DT` (6,40 menjadi 7,00).

#### 2. *Bonferroni-Dunn Post-Hoc Test* ($\alpha = 0{,}05$)

Karena *Friedman Test* menunjukkan perbedaan yang signifikan ($p < 0{,}05$), analisis dilanjutkan dengan *Bonferroni-Dunn Post-Hoc Test* pada tingkat signifikansi $\alpha = 0{,}05$ (dua arah) untuk mendeteksi algoritma mana saja yang berbeda secara signifikan terhadap model kontrol usulan (`ANN+ASP`, $R_c = 4{,}70$).

Dengan $k = 10$ model dan $N = 10$ dataset, *standard error* selisih peringkat adalah $SE = \sqrt{k(k+1)/(6N)} = \sqrt{110/60} = 1{,}3540$. Untuk $k - 1 = 9$ perbandingan berpasangan terhadap model kontrol, nilai kritis dua arah adalah $q_{0{,}05} = 2{,}7729$, sehingga diperoleh nilai ***Critical Difference* ($CD_{0{,}05}$)** sebesar **$q_{0{,}05} \times SE = 3{,}7546 \approx 3{,}75$**. Dua model dinyatakan berbeda secara signifikan apabila $|R_j - R_c| > 3{,}75$ (setara dengan $p_{\text{BD}} < 0{,}05$).

**Tabel 4.6.** Hasil *Bonferroni-Dunn Post-Hoc Test* terhadap Model Usulan `ANN+ASP` ($R_c = 4{,}70$; $CD_{0{,}05} = 3{,}75$; $\alpha = 0{,}05$)

| Model Pembanding | *Avg Rank* ($R_j$) | Selisih ($R_j - R_c$) | $z$ | $p_{\text{raw}}$ | $p_{\text{BD}}$ | Signifikan ($\alpha = 0{,}05$) | Keterangan |
|---|---:|---:|---:|---:|---:|:---:|---|
| DACD | 2,90 | -1,80 | -1,329 | 0,1837 | 1,0000 | Tidak | Tidak berbeda signifikan |
| ARF | 3,60 | -1,10 | -0,812 | 0,4166 | 1,0000 | Tidak | Tidak berbeda signifikan |
| BELS | 4,80 | +0,10 | +0,074 | 0,9411 | 1,0000 | Tidak | Tidak berbeda signifikan |
| HAT | 5,90 | +1,20 | +0,886 | 0,3755 | 1,0000 | Tidak | Tidak berbeda signifikan |
| ANN | 6,30 | +1,60 | +1,182 | 0,2373 | 1,0000 | Tidak | Tidak berbeda signifikan |
| DT | 6,40 | +1,70 | +1,256 | 0,2093 | 1,0000 | Tidak | Tidak berbeda signifikan |
| SVM+ASP | 6,50 | +1,80 | +1,329 | 0,1837 | 1,0000 | Tidak | Tidak berbeda signifikan |
| SVM | 6,90 | +2,20 | +1,625 | 0,1042 | 0,9378 | Tidak | Tidak berbeda signifikan |
| DT+ASP | 7,00 | +2,30 | +1,699 | 0,0894 | 0,8044 | Tidak | Tidak berbeda signifikan |

Hasil pada Tabel 4.6 memperlihatkan dua temuan utama. Pertama, tidak ada pembanding yang kalah unggul secara signifikan di bawah `ANN+ASP` pada $\alpha = 0{,}05$ karena seluruh selisih peringkat berada di bawah ambang $CD_{0{,}05} = 3{,}75$ (selisih terbesar adalah terhadap `DT+ASP` sebesar 2,30 dan `SVM` sebesar 2,20). Kedua, **`ANN+ASP` juga tidak kalah secara signifikan dari dua SOTA peringkat teratas (`DACD` dengan $|\Delta R| = 1{,}80$; `ARF` dengan $|\Delta R| = 1{,}10$; keduanya $p_{\text{BD}} = 1{,}0000$)**. Artinya, secara statistik pada $\alpha = 0{,}05$, kinerja akurasi `ANN+ASP` setara dengan `DACD` dan `ARF` meskipun menggunakan arsitektur yang jauh lebih ringan dan 27,8×–74,4× lebih cepat.

Sebagai pembanding tambahan, jika `DACD` ($R_c = 2{,}90$) dijadikan kontrol, hanya dua model terbawah yang kalah unggul secara signifikan pada $\alpha = 0{,}05$, yakni `DT+ASP` ($\Delta R = 4{,}10 > 3{,}75$; $p_{\text{BD}} = 0{,}0222$) dan `SVM` murni ($\Delta R = 4{,}00 > 3{,}75$; $p_{\text{BD}} = 0{,}0282$). Menariknya, setelah dilengkapi ASP menjadi `SVM+ASP`, jarak peringkatnya terhadap `DACD` menyusut menjadi $\Delta R = 3{,}60 < 3{,}75$ ($p_{\text{BD}} = 0{,}0706$) sehingga tidak lagi kalah signifikan dari model peringkat pertama.

---

### 4.7 Keterbatasan Eksperimen dan Catatan Evaluasi

Agar hasil pengujian dapat dibaca secara proporsional, terdapat lima keterbatasan teknis yang perlu dicatat:

1. **Keterbatasan implementasi wrapper pada `ANN+ASP` dan `SVM+ASP`:** Pada `ANN+ASP`, metode `MLPClassifier.partial_fit` di *scikit-learn* belum mendukung `sample_weight`, sehingga pembobotan kelas dinamis $w_a$ belum bekerja pada pembaruan bobot jaringan. Selain itu, pada tahap *confidence filtering* ($\phi$) di dalam `DecoupledAdaptiveWrapper`, evaluasi buffer historis untuk `ANN+ASP` maupun `SVM+ASP` masih dilakukan pada skala fitur mentah sebelum standardisasi `OnlineScaler`.
2. **Tingginya sensitivitas detektor CUSUM dan sifat SMOTE kontinu:** Pengaturan *Multivariate Window CUSUM* ($\omega = 4{,}5$, $\delta_0 = 0{,}3$) tergolong sensitif sehingga mengonfirmasi drift pada sebagian besar chunk—yakni 199 dari 200 chunk di seluruh dataset sintetis, 89 dari 90 chunk di *Electricity*, 191 dari 192 chunk di *Weather*, 273 dari 988 chunk di *Kddcup99*, dan 917 dari 1.162 chunk di *Covertype*. Karena modul ASP aktif setiap kali drift terkonfirmasi, latensi `DT+ASP` ikut meningkat drastis. Di samping itu, augmentasi SMOTE/jitter kontinu belum sesuai untuk atribut biner sehingga menurunkan akurasi `DT+ASP` pada *Covertype* dan *LED*.
3. **Penyelarasan protokol pembanding SOTA:** Agar seluruh 10 model diuji secara seragam pada protokol *chunk-delayed* $S = 500$ dengan waktu eksekusi yang terkelola untuk 300 run, beberapa penyelarasan diterapkan: `ARF` menggunakan 10 pohon (bukan 100 pohon seperti sebagian eksperimen Gomes et al., 2017); `HAT` menyetel `grace_period = 100` dan `delta = 1e-4` agar sejajar dengan baseline `DT`; serta `BELS` menggunakan topologi tetap `BELS2` dengan $S_c = 50$ tanpa pencarian *grid* penuh pada seluruh kombinasi topologi dan ukuran mini-chunk. Oleh sebab itu, skor absolut ketiga SOTA tersebut tidak dimaksudkan untuk dibandingkan langsung dengan angka protokol *per-sample* atau *mini-chunk* pada publikasi aslinya.
4. **Cakupan uji ablasi, kekuatan uji statistik, dan sifat data *real-world*:** Penelitian ini mengevaluasi paket ASP secara utuh tanpa studi ablasi terpisah untuk masing-masing sub-komponen (*filtering*, augmentasi, dan pembobotan). Pada uji *post-hoc* Bonferroni-Dunn, kombinasi $N = 10$ dataset dengan $k = 10$ model menghasilkan nilai kritis yang cukup konservatif ($CD_{0{,}05} = 3{,}75$) sehingga perbedaan peringkat yang moderat belum terdeteksi signifikan secara statistik; penambahan jumlah dataset uji akan meningkatkan daya uji (*statistical power*). Selain itu, pada 4 dataset *real-world*, urutan aliran data yang tetap menghasilkan SD antar-*seed* sebesar 0,00%, serta *Kddcup99* dan *Covertype* pada dasarnya merupakan data statis yang diproses secara berurutan sebagai aliran data.
5. **Pengukuran latensi pada lingkungan CPU paralel:** Seluruh 300 eksekusi diukur secara seragam pada CPU dalam proses terisolasi sehingga perbandingan *Peak RAM* dan rasio kecepatan antar model sudah konsisten. Namun, angka latensi absolut per chunk (ms) dipengaruhi beban eksekusi paralel CPU dan akan berbeda jika dijalankan secara tunggal tanpa beban paralel atau dengan akselerasi GPU (seperti pada Qi et al., 2026).

Secara keseluruhan, hasil pengujian menunjukkan bahwa pemisahan mekanisme adaptasi melalui *Adaptive Sample Processing* efektif meningkatkan rata-rata akurasi, mempercepat pemulihan drift, dan menekan standar deviasi pada model ringan berbasis bobot kontinu (`SVM+ASP` dan `ANN+ASP`). Secara khusus, `ANN+ASP` berhasil menempati peringkat ketiga keseluruhan (rata-rata akurasi 80,90%; *average rank* 4,70) di atas `BELS` dan `HAT`, mencatat frekuensi episode degradasi (PDE) terendah (4,82% ± 4,29%), serta secara statistik pada uji Friedman dan Bonferroni-Dunn ($\alpha = 0{,}05$) tidak berbeda signifikan dari `DACD` dan `ARF` sembari berjalan **27,8×–74,4× lebih cepat** dan **24,9%–57,5% lebih hemat RAM**. Sebaliknya, penerapan ASP pada pohon keputusan (`DT+ASP`) masih memerlukan penyesuaian untuk fitur biner dan mekanisme pemangkasan cabang. Temuan ini menjadi dasar perumusan kesimpulan pada Bagian 5.
