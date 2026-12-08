# Uji Statistik Friedman dan Post-Hoc Bonferroni-Dunn (`avg_racc_eval`)

## 1. Ringkasan Uji Friedman

- **Jumlah dataset ($N$):** 10
- **Jumlah model ($k$):** 10
- **Tingkat signifikansi ($\alpha$):** 0.05
- **Statistik Friedman ($\chi_F^2$):** 19.9855 ($df = 9$)
- **Nilai $p$ Friedman:** 0.0180 (signifikan, $p < 0.05$)
- **Iman-Davenport ($F_F$):** 2.5690 ($p = 0.0118$)

## 2. Peringkat Rata-rata (*Average Ranking*)

| Peringkat | Model | Average Rank | Mean Metrik |
|---:|---|---:|---:|
| 1 | DACD | 2.90 | 82.95% |
| 2 | ARF | 3.60 | 82.35% |
| 3 | ANN+ASP | 4.70 | 80.90% |
| 4 | BELS | 4.80 | 80.32% |
| 5 | HAT | 5.90 | 79.19% |
| 6 | ANN | 6.30 | 79.93% |
| 7 | DT | 6.40 | 77.11% |
| 8 | SVM+ASP | 6.50 | 77.78% |
| 9 | SVM | 6.90 | 72.38% |
| 10 | DT+ASP | 7.00 | 76.12% |

## 3. Uji Post-Hoc Bonferroni-Dunn (Kontrol: `ANN+ASP`)

- **Average Rank kontrol ($R_c$):** 4.70
- **Standard Error ($SE = \sqrt{k(k+1)/(6N)}$):** 1.3540
- **Nilai kritis $q_{0.05}$ (dua arah, $k-1 = 9$ perbandingan):** 2.7729
- **Critical Difference ($CD_{0.05} = q \times SE$):** **3.7546**

| Pembanding | Avg Rank ($R_j$) | Selisih ($R_j - R_c$) | $z$ | $p_{\text{raw}}$ | $p_{\text{BD}}$ | Signifikan ($\alpha=0.05$) | Keterangan |
|---|---:|---:|---:|---:|---:|:---:|---|
| DACD | 2.90 | -1.80 | -1.329 | 0.1837 | 1.0000 | Tidak | Tidak berbeda signifikan |
| ARF | 3.60 | -1.10 | -0.812 | 0.4166 | 1.0000 | Tidak | Tidak berbeda signifikan |
| BELS | 4.80 | +0.10 | +0.074 | 0.9411 | 1.0000 | Tidak | Tidak berbeda signifikan |
| HAT | 5.90 | +1.20 | +0.886 | 0.3755 | 1.0000 | Tidak | Tidak berbeda signifikan |
| ANN | 6.30 | +1.60 | +1.182 | 0.2373 | 1.0000 | Tidak | Tidak berbeda signifikan |
| DT | 6.40 | +1.70 | +1.256 | 0.2093 | 1.0000 | Tidak | Tidak berbeda signifikan |
| SVM+ASP | 6.50 | +1.80 | +1.329 | 0.1837 | 1.0000 | Tidak | Tidak berbeda signifikan |
| SVM | 6.90 | +2.20 | +1.625 | 0.1042 | 0.9378 | Tidak | Tidak berbeda signifikan |
| DT+ASP | 7.00 | +2.30 | +1.699 | 0.0894 | 0.8044 | Tidak | Tidak berbeda signifikan |

## 3. Uji Post-Hoc Bonferroni-Dunn (Kontrol: `DACD`)

- **Average Rank kontrol ($R_c$):** 2.90
- **Standard Error ($SE = \sqrt{k(k+1)/(6N)}$):** 1.3540
- **Nilai kritis $q_{0.05}$ (dua arah, $k-1 = 9$ perbandingan):** 2.7729
- **Critical Difference ($CD_{0.05} = q \times SE$):** **3.7546**

| Pembanding | Avg Rank ($R_j$) | Selisih ($R_j - R_c$) | $z$ | $p_{\text{raw}}$ | $p_{\text{BD}}$ | Signifikan ($\alpha=0.05$) | Keterangan |
|---|---:|---:|---:|---:|---:|:---:|---|
| ARF | 3.60 | +0.70 | +0.517 | 0.6052 | 1.0000 | Tidak | Tidak berbeda signifikan |
| ANN+ASP | 4.70 | +1.80 | +1.329 | 0.1837 | 1.0000 | Tidak | Tidak berbeda signifikan |
| BELS | 4.80 | +1.90 | +1.403 | 0.1605 | 1.0000 | Tidak | Tidak berbeda signifikan |
| HAT | 5.90 | +3.00 | +2.216 | 0.0267 | 0.2404 | Tidak | Tidak berbeda signifikan |
| ANN | 6.30 | +3.40 | +2.511 | 0.0120 | 0.1083 | Tidak | Tidak berbeda signifikan |
| DT | 6.40 | +3.50 | +2.585 | 0.0097 | 0.0877 | Tidak | Tidak berbeda signifikan |
| SVM+ASP | 6.50 | +3.60 | +2.659 | 0.0078 | 0.0706 | Tidak | Tidak berbeda signifikan |
| SVM | 6.90 | +4.00 | +2.954 | 0.0031 | 0.0282 | Ya | DACD unggul signifikan |
| DT+ASP | 7.00 | +4.10 | +3.028 | 0.0025 | 0.0222 | Ya | DACD unggul signifikan |
