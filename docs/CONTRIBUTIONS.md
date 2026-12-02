# Dokumentasi Kontribusi

Koordinator: Daffa Aditya Putra Ellyas (diasumsikan, konfirmasi bila berbeda).

| Anggota | NIM | Kontribusi teknis | Bukti kontribusi |
|---|---|---|---|
| Daffa Aditya Putra Ellyas | 2410511150 | EDA, dedup, split data, modul normalisasi slang, baseline BiLSTM (E0 sampai E2) | `notebooks/01_eda_split.ipynb`, `notebooks/02_bilstm.ipynb`, `src/normalize.py`, commit, log |
| Riziq Hafid Apriyanto | 2410511100 | Fine-tuning IndoBERT (E3 sampai E7), pengaturan memori GPU | `notebooks/03_indobert.ipynb`, commit, log |
| Jilan Atrida Wavi | 2410511100 (perlu dikonfirmasi, sama dengan Riziq) | Fungsi evaluasi bersama, bootstrap, analisis kesalahan, visualisasi, tabel hasil | `src/evaluate.py`, `notebooks/04_analysis.ipynb`, `results/` |

## Pembagian bagian laporan
| Bagian | Penulis utama | Peninjau |
|---|---|---|
| Abstrak, Pendahuluan | Daffa | Jilan |
| Dataset dan Metodologi | Daffa (data, BiLSTM), Riziq (IndoBERT) | Jilan |
| Hasil dan Pembahasan | Jilan | Daffa, Riziq |
| Kesimpulan, Pekerjaan Lanjutan | Riziq | Daffa |
| Daftar Pustaka, Lampiran | Jilan | Riziq |

Semua anggota wajib memahami seluruh project. Tiap anggota juga mereview dan menjalankan ulang minimal satu eksperimen anggota lain (Daffa menjalankan ulang E3, Riziq menjalankan ulang E0, Jilan menjalankan ulang E5 dan memeriksa skrip evaluasi dengan data E0).

## Log Kontribusi
| Tanggal | Anggota | Pekerjaan |
|---|---|---|
| 2026-12-02 | Daffa | Inisialisasi repo, design doc, rencana, proposal, kerangka laporan |
