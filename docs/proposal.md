# Proposal: Klasifikasi Sentimen Teks Bahasa Indonesia

## 1. Judul dan Identitas
Judul: Pengaruh Pretrained Model, Normalisasi Teks Informal, dan Penanganan Class Imbalance pada Klasifikasi Sentimen Bahasa Indonesia
Anggota (NAMA / NIM): ...
Koordinator: ...

## 2. Latar Belakang dan Rumusan Masalah
Teks media sosial/ulasan berbahasa Indonesia penuh slang, singkatan, dan typo. Model dari nol sulit menangkap konteksnya, sedangkan model pretrained berbahasa Indonesia berpotensi lebih baik. Project ini menguji seberapa besar manfaatnya dan faktor apa yang berpengaruh.
Pertanyaan eksperimen: lihat README (RQ1-RQ3).

## 3. Dataset
IndoNLU SmSA. URL: https://github.com/IndoNLP/indonlu (TODO verifikasi). Jumlah data, distribusi label, dan rencana split: TODO.

## 4. Pendekatan dan Baseline
- Baseline: Embedding + BiLSTM (dilatih dari awal).
- Model utama: fine-tuning IndoBERT (indobenchmark/indobert-base-p1).
- Modifikasi substantif: (a) normalisasi slang, (b) class-weighted loss, (c) variasi strategi fine-tuning (freeze layer vs full).
- Sumber kode referensi: TODO.

## 5. Rancangan Eksperimen
| ID | Model | Preprocessing | Loss | Tujuan |
|----|-------|---------------|------|--------|
| E0 | BiLSTM | dasar | CE | baseline |
| E1 | BiLSTM | + normalisasi slang | CE | RQ2 |
| E2 | BiLSTM | dasar | weighted CE | RQ3 |
| E3 | IndoBERT | dasar | CE | RQ1 |
| E4 | IndoBERT | + normalisasi slang | CE | RQ2 |
| E5 | IndoBERT | dasar | weighted CE | RQ3 |
Metrik: accuracy, macro-F1, F1 per kelas, confusion matrix. Setiap konfigurasi dijalankan dengan 3 seed (mean +- std). Analisis error: contoh salah prediksi per kelas.

## 6. Pembagian Kontribusi
Lihat docs/CONTRIBUTIONS.md.

## 7. Referensi
Lihat docs/SOURCES.md.
