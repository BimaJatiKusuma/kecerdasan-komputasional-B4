# BELS — Broad Ensemble Learning System

- **Paper:** Bakhshi, S., Ghahramanian, P., Bonab, H., & Can, F. (2023). *A Broad Ensemble Learning System for Drifting Stream Classification*. IEEE Access, 11, 89315–89330. DOI: <https://doi.org/10.1109/ACCESS.2023.3306957>
- **Sumber Implementasi Resmi Penulis:** <https://github.com/sepehrbakhshi/BELS>
- **Isi Modul:**
  - `BELS.py` & `Enhanced_BLS.py` — Salinan utuh (*verbatim*) kode resmi penulis (*sparse autoencoder* `Enhanced_BLS`, *incremental cumulative pseudoinverse* $C=2^{-30}$, $s=0{,}8$, ansambel hingga $M_o=75$ *output layers*, *pool* learner nonaktif hingga $M_p=300$ dengan ambang reaktivasi $\eta=0{,}5$, serta ambang dinamis $\delta$).
  - `adapter.py` — Pembungkus antarmuka `BELSModel` (`StreamModelBase`) dengan *compatibility shim* NumPy 2.x (`np.mat = np.asmatrix`), perbaikan *tie-breaking* multi-kelas saat `test_chunk`, dan seleksi otomatis `preprocess ∈ {False, True}` pada 1.000 sampel awal yang telah diamati tanpa *data leakage*.
- **Catatan Kesesuaian terhadap Protokol Paper:**
  - Demi keterkelolaan waktu komputasi lintas 300 run benchmark, `adapter.py` menetapkan topologi tunggal **`BELS2`** ($N_1=5, N_2=5, N_3=50$) dan ukuran mini-chunk internal **$S_c = 50$**, serta hanya menyetel `preprocess ∈ {False, True}` pada 1.000 sampel awal (tidak menjalankan *local grid search* penuh 15 kombinasi `{BELS1, BELS2, BELS3}` × $S_c \in \{2, 5, 10, 20, 50\}$ seperti Bagian IV-B paper).
  - Evaluasi mengikuti protokol *strict chunk-delayed prequential* seragam ($S = 500$ sampel diuji sekaligus di `test_chunk` sebelum pembaruan 10 mini-chunk di `train_chunk`), sehingga BELS tidak dapat beradaptasi di tengah blok 500 sampel seperti evaluasi *mini-chunk* asli pada Bakhshi et al. (2023)—berdampak paling terasa pada stream berautokorelasi tinggi seperti *Electricity*.
