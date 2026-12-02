# Sentimen Ulasan Bahasa Indonesia: BiLSTM vs IndoBERT

Final Project Deep Learning. Repo ini berisi proposal, notebook, hasil eksperimen, dan dokumentasi kontribusi.

**Anggota:** Daffa Aditya Putra Ellyas (2410511150, koordinator), Riziq Hafid Apriyanto (2410511140), Jilan Atrida Wavi (2410511134).

## Masalah
Klasifikasi sentimen (positif / netral / negatif) pada teks berbahasa Indonesia yang informal (slang, singkatan, typo).

## Pertanyaan Eksperimen
- **RQ1**: Seberapa besar peningkatan fine-tuning IndoBERT dibanding baseline BiLSTM?
- **RQ2**: Apakah normalisasi kata tidak baku (slang) meningkatkan performa, dan apakah pengaruhnya berbeda antar model?
- **RQ3**: Apakah penanganan class imbalance (class-weighted loss) meningkatkan macro-F1, khususnya pada kelas minoritas?

## Dataset
IndoNLU SmSA: https://github.com/indobenchmark/indonlu/tree/master/dataset/smsa_doc-sentiment-prosa

- Train 11.000, valid 1.260, test 500. **Label test resmi disamarkan**, jadi split dibuat sendiri dari 12.260 data berlabel (stratified 80/10/10, seed 42).
- Distribusi berlabel: positif 58,3%, negatif 31,2%, netral 10,4%.
- Lisensi masih perlu dipastikan (lihat `docs/SOURCES.md`).

## Dokumen
- Desain: `docs/superpowers/specs/2026-12-02-sentimen-smsa-design.md`
- Rencana dan alur Git: `docs/PLAN.md`
- PRD implementasi (kontrak modul dan kriteria selesai): `docs/PRD.md`
- Proposal: `docs/proposal.md` (salinan Google Docs ada di Drive pemilik repo)
- Kerangka laporan: `docs/report_skeleton.md` (versi kerja ada di Google Docs)
- `docs/CONTRIBUTIONS.md`: tabel dan log kontribusi anggota
- `docs/experiment_log.md`: catatan setiap eksperimen
- `docs/SOURCES.md`: dataset, kode referensi, publikasi

## Struktur Repo
- `notebooks/` : notebook implementasi
- `src/` : kode pendukung
- `results/` : tabel, grafik, dan hasil per run
- `data/` : data lokal (tidak di-commit)

## Setup (PowerShell, Python 3.12)
```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install torch --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
python -c "import torch; print(torch.cuda.is_available())"
```

## Aturan Kerja Tim
- Setiap anggota commit atas nama sendiri (bukti kontribusi).
- Pesan commit memakai Conventional Commits: `feat`, `exp`, `fix`, `docs`, `refactor`, `test`, `chore` (lihat `docs/PLAN.md`).
- Satu eksperimen = satu entri di `docs/experiment_log.md`, termasuk yang gagal.
- Seed tetap (42, 43, 44) dan dicatat. Split data dibuat sekali dan disimpan.
- Semua kode eksternal dicantumkan di `docs/SOURCES.md`.
