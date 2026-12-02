# Experiment Log

Satu entri per ID eksperimen (E0 sampai E7), termasuk yang gagal atau tidak membaik. Salin templat di bawah, isi, dan commit dengan `exp(<scope>): ...`.

## Templat
```
### E? - <judul singkat>
- Tanggal / penanggung jawab:
- Tujuan (RQ):
- Konfigurasi: model, normalisasi slang, loss, lr, batch, epoch, max_len, optimizer
- Seed: 42 / 43 / 44
- File hasil: results/runs/E?_seed?.json
- Hasil (validation dan test): macro-F1, accuracy, F1 per kelas (mean +- std)
- Observasi:
- Keputusan berikutnya:
```

## Catatan setup
- 2026-12-02: label test SmSA resmi disamarkan, dicek langsung pada berkas. Split dibuat sendiri (lihat design doc). Dikerjakan: Daffa.

## Catatan perubahan kode
- 2026-12-02, perbaikan BiLSTM: `BiLSTMClassifier` sekarang memakai `pack_padded_sequence`. Pada versi lama logit berubah sekitar 0,04 hanya karena panjang padding (arah mundur LSTM membaca pad lebih dulu, dan panjang pad berbeda antar split). E0, E1, E2 dijalankan ulang (3 seed). Hasil E0 sampai E2 sebelum perbaikan ada di riwayat git (commit 80c0b69). E3 tidak terpengaruh.
- 2026-12-02, normalisasi slang: pemetaan mentah Kamus Alay mengubah hanya 0,53% token di train dan banyak yang keliru (`bca`→`baca`, `to`→`tapi`, `in`→`ini`, `it`→`itu`, `kaya`→`kayak`, `sma`→`sama`). `SlangNormalizer` kini melewati token < 3 karakter dan daftar `SLANG_EXCLUDE` (src/config.py). E1 dijalankan ulang; hasil dengan leksikon mentah disimpan di `results/runs_archive/E1_rawlexicon_seed*.json` sebagai pembanding. Semua run slang (E1, E4, E7) harus memakai normalizer versi ini.
- 2026-12-02, `env.git_dirty_src` ditambahkan ke JSON hasil agar terlihat bila kode `src/` belum di-commit saat run.
- 2026-12-02, kategori analisis kesalahan di notebook 04 diganti: `kategori_otomatis` (heuristik) dan `kategori_manual` (diisi manual untuk laporan).
- 2026-12-02, `E4_seed42.json` dari run IndoBERT lama dipindah ke `results/runs_archive/E4_rawlexicon_seed42.json` karena memakai leksikon slang mentah. E4 sampai E7 harus dijalankan penuh (3 seed) dengan normalizer terbaru.
- 2026-12-02, notebook 03 tidak lagi memaksa mode offline; model dimuat dari cache lokal dan diunduh bila belum ada, sehingga bisa dijalankan di mesin anggota lain.

## Entri
Ringkasan hasil E0 sampai E7 ada di `results/tables/main.csv` dan `docs/report_keypoints.md`.
