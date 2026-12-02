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

## Entri
(belum ada eksperimen)
