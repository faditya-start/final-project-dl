# Rencana Implementasi

Rujukan desain: `docs/superpowers/specs/2026-12-02-sentimen-smsa-design.md`. Tenggat belum diketahui, jadi fase diurutkan tanpa tanggal. Isi tenggat di tabel fase begitu ada.

## Fase

| Fase | Isi | Penanggung jawab utama | Keluaran | Selesai bila |
|---|---|---|---|---|
| 0 Setup | venv Python 3.12, install dependensi, cek `torch.cuda.is_available()` | Semua | `requirements.txt` jalan di tiga mesin | semua anggota bisa menjalankan notebook kosong |
| 1 Data | unduh SmSA, cek lisensi, EDA, dedup, split 80/10/10 seed 42 | Daffa | `notebooks/01_eda_split.ipynb`, `results/split_indices.csv`, `results/eda_*.png` | split tersimpan, distribusi label per split tercatat |
| 2 Normalisasi | modul normalisasi slang + laporan cakupan | Daffa | `src/normalize.py`, entri log | persen token berubah dan 20 contoh keliru tercatat |
| 3 Evaluasi bersama | fungsi metrik, confusion matrix, bootstrap, penyimpan hasil | Jilan | `src/evaluate.py`, `results/runs/*.json` format seragam | dapat dipakai Daffa dan Riziq dengan satu pemanggilan |
| 4 Baseline | E0, E1, E2 (3 seed) | Daffa | `notebooks/02_bilstm.ipynb`, entri E0 sampai E2 | 9 run tercatat |
| 5 IndoBERT | E3, E4, E5, E6, E7 (3 seed) | Riziq | `notebooks/03_indobert.ipynb`, entri E3 sampai E7 | 15 run tercatat |
| 6 Analisis | tabel gabungan, bootstrap, error analysis 30 sampel per model, grafik | Jilan | `notebooks/04_analysis.ipynb`, `results/tables/` | jawaban RQ1 sampai RQ3 ada beserta penyebab yang diduga |
| 7 Silang tinjau | tiap anggota menjalankan ulang satu eksperimen anggota lain | Semua | catatan di log | selisih hasil < variasi antar seed |
| 8 Laporan | isi Google Docs laporan, sinkron dengan notebook | Semua (lihat pembagian bagian) | laporan 6 sampai 10 halaman | checklist Lampiran A tercentang |
| 9 Presentasi | slide + latihan tanya jawab individual | Semua | slide | tiap anggota bisa menjelaskan seluruh proyek |

Fase 3 bisa dimulai sejajar dengan fase 1. Fase 4 dan 5 bisa berjalan paralel setelah fase 1 dan 2.

## Urutan kerja minimal (jika waktu mepet)
1, 2, 3, 4 (E0 dan E2), 5 (E3 dan E5 dengan 1 seed), 6, 8. Tambahkan seed dan E6/E7 bila waktu ada. Cantumkan di laporan apa yang tidak sempat dijalankan.

## Aturan eksperimen
- Seed 42, 43, 44. Seed dicatat di log dan di JSON hasil.
- Satu run satu file `results/runs/<ID>_seed<seed>.json` berisi konfigurasi, metrik validation dan test, durasi, prediksi test (untuk bootstrap).
- Test dipakai sekali per run akhir. Pemilihan epoch dan hyperparameter hanya dari validation.
- Entri `docs/experiment_log.md` untuk setiap ID, termasuk yang gagal atau tidak membaik.
- Angka di laporan disalin dari `results/tables/`, bukan diketik ulang.

## Alur Git dan Conventional Commits
- Cabang kerja: `feat/<anggota>-<topik>` atau `docs/<topik>`, lalu gabung ke `main` lewat PR (atau merge cepat bila dikerjakan serial).
- Setiap anggota commit dengan identitas sendiri (`git config user.name` dan `user.email`). Ini bukti kontribusi (butir 51).
- Format: `<type>(<scope>): <deskripsi imperatif huruf kecil>`.

| type | Dipakai untuk | Contoh |
|---|---|---|
| feat | kode atau notebook baru | `feat(data): add stratified split and eda notebook` |
| exp | hasil dan catatan eksperimen | `exp(bilstm): record e0 baseline for 3 seeds` |
| fix | perbaikan bug | `fix(eval): use macro average for f1` |
| docs | proposal, laporan, log, sumber | `docs(sources): add kamus alay license` |
| refactor | ubah struktur tanpa ubah hasil | `refactor(train): extract seed helper` |
| test | pengujian | `test(normalize): cover elongation cases` |
| chore | setup, dependensi | `chore: pin torch cuda wheel` |

- Scope yang disarankan: `data`, `bilstm`, `indobert`, `eval`, `normalize`, `report`, `sources`.
- Satu commit satu perubahan logis. Jangan commit `data/`, bobot model (`*.pt`, `*.bin`), atau `.env`.

## Setup lingkungan (PowerShell)
```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install torch --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
python -c "import torch; print(torch.cuda.is_available())"
```
Jika `py -3.12` tidak ada, pasang Python 3.12 dulu. Versi CUDA wheel disesuaikan dengan petunjuk di pytorch.org.
