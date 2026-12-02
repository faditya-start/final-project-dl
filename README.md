# Sentimen Ulasan Bahasa Indonesia: BiLSTM vs IndoBERT

Final Project Deep Learning. Repo ini berisi proposal, notebook, hasil eksperimen, dan dokumentasi kontribusi.

## Masalah
Klasifikasi sentimen (positif / netral / negatif) pada teks berbahasa Indonesia yang informal (slang, singkatan, typo).

## Pertanyaan Eksperimen
- **RQ1**: Seberapa besar peningkatan fine-tuning IndoBERT dibanding baseline BiLSTM?
- **RQ2**: Apakah normalisasi kata tidak baku (slang) meningkatkan performa, dan apakah pengaruhnya berbeda antar model?
- **RQ3**: Apakah penanganan class imbalance (class-weighted loss) meningkatkan macro-F1, khususnya pada kelas minoritas?

## Dataset
IndoNLU SmSA (sentiment analysis dokumen): https://github.com/IndoNLP/indonlu
(TODO: verifikasi URL langsung, lisensi, jumlah data, dan distribusi label sebelum proposal dikumpulkan.)

## Struktur Repo
- `docs/proposal.md` : proposal (3-5 halaman)
- `docs/CONTRIBUTIONS.md` : tabel dan log kontribusi anggota
- `docs/experiment_log.md` : catatan setiap eksperimen (konfigurasi, hasil, observasi)
- `docs/SOURCES.md` : daftar dataset, kode referensi, publikasi
- `notebooks/` : notebook implementasi
- `src/` : kode pendukung
- `results/` : tabel dan grafik hasil
- `data/` : data lokal (tidak di-commit)

## Aturan Kerja Tim
- Setiap anggota commit atas nama sendiri (bukti kontribusi).
- Satu eksperimen = satu entri di `docs/experiment_log.md`, termasuk yang gagal.
- Seed tetap dan dicatat. Split data dibuat sekali dan disimpan.
- Semua kode eksternal dicantumkan di `docs/SOURCES.md`.
