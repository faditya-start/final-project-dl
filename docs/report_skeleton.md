# Pengaruh Model Pretrained, Normalisasi Kata Tidak Baku, dan Pembobotan Kelas pada Klasifikasi Sentimen Teks Bahasa Indonesia: Perbandingan BiLSTM dan IndoBERT pada Dataset SmSA

Daffa Aditya Putra Ellyas (2410511150), Riziq Hafid Apriyanto (2410511100), Jilan Atrida Wavi (NIM perlu dikonfirmasi)

Koordinator: Daffa Aditya Putra Ellyas

## Abstrak

[ISI setelah hasil final. 150 sampai 250 kata: masalah, metode, hasil utama dengan angka macro-F1, kesimpulan.]

**Kata kunci:** analisis sentimen, bahasa Indonesia, IndoBERT, BiLSTM, normalisasi teks, class imbalance

## Pendahuluan

Analisis sentimen pada teks berbahasa Indonesia sulit karena kata tidak baku, singkatan, salah ketik, dan sumber daya berlabel yang terbatas. Model urutan dari nol seperti BiLSTM harus mempelajari seluruh representasi bahasa dari data kecil, sedangkan IndoBERT sudah dilatih pada korpus Indo4B. Laporan ini mengukur secara terkontrol seberapa besar manfaat model pretrained dan dua modifikasi (normalisasi kata tidak baku dan pembobotan kelas) pada klasifikasi sentimen tiga kelas.

**Rumusan masalah dan pertanyaan eksperimen**
- RQ1: Seberapa besar peningkatan macro-F1 fine-tuning IndoBERT dibanding baseline BiLSTM dari nol?
- RQ2: Apakah normalisasi kata tidak baku meningkatkan performa, dan apakah pengaruhnya berbeda antar model?
- RQ3: Apakah class-weighted loss meningkatkan macro-F1, khususnya pada kelas netral?

**Kontribusi:** (1) protokol evaluasi terkontrol dengan tiga seed dan split tetap, (2) studi pengaruh normalisasi slang dan pembobotan kelas pada dua keluarga model, (3) analisis kesalahan per kelas. [Sesuaikan setelah hasil ada.]

## Dataset dan Metodologi

### Dataset
SmSA dari benchmark IndoNLU (Wilie dkk., 2020). URL: https://github.com/indobenchmark/indonlu/tree/master/dataset/smsa_doc-sentiment-prosa. Tiga kelas (positive, neutral, negative). Berkas resmi: train 11.000, valid 1.260, test 500 dengan label disamarkan. Data berlabel gabungan 12.260 (positif 58,3%, negatif 31,2%, netral 10,4%). Teks sudah lowercase dan dipisah spasi; median 28 kata, maksimum 110 kata. [ISI: jumlah duplikat yang dibuang, lisensi final.]

### Pembagian data
Gabungan train dan valid dibagi stratified 80/10/10 dengan seed 42 setelah duplikat dibuang: [ISI jumlah akhir] train, validation, test. Label test resmi tidak dapat dipakai, sehingga hasil tidak sebanding dengan leaderboard IndoNLU. Vocab, bobot kelas, dan statistik normalisasi dihitung hanya dari train. [ISI tabel distribusi label per split.]

### Baseline dan model
- Baseline BiLSTM: [ISI konfigurasi final: embedding, lapisan, hidden, dropout, optimizer, epoch].
- IndoBERT: indobenchmark/indobert-base-p1, [ISI learning rate, batch, epoch, max_len, fp16].
- Sumber kode referensi dan bagian yang diadaptasi: [ISI dari docs/SOURCES.md].

### Modifikasi
1. Normalisasi kata tidak baku dengan Kamus Alay (Salsabila dkk., 2018). Cakupan: [ISI persen token berubah].
2. Class-weighted loss dengan bobot N / (K x n_c) dari train.
3. Strategi fine-tuning: encoder dibekukan (E6).

### Rancangan eksperimen
[ISI tabel E0 sampai E7 dari proposal.] Setiap konfigurasi dijalankan dengan seed 42, 43, 44. Metrik utama macro-F1, pendamping accuracy, F1 per kelas, confusion matrix. Selisih kunci dilengkapi paired bootstrap 95% CI.

## Hasil dan Pembahasan

### Hasil utama
[ISI Tabel 1: macro-F1 dan accuracy (mean +- std, 3 seed) untuk E0 sampai E7 pada test.]

### Pengaruh model pretrained (RQ1)
[ISI E3 vs E0, CI bootstrap, penjelasan penyebab.]

### Pengaruh normalisasi slang (RQ2)
[ISI E1 vs E0, E4 vs E3, contoh normalisasi yang membantu dan yang keliru.]

### Pengaruh pembobotan kelas (RQ3)
[ISI E2 vs E0, E5 vs E3, F1 kelas netral sebelum dan sesudah.]

### Strategi fine-tuning dan kombinasi
[ISI E6 dan E7.]

### Analisis kesalahan
[ISI confusion matrix, 30 kesalahan per model dalam kategori: netral tertukar, negasi atau sarkasme, sentimen campuran, slang, label meragukan.]

### Keterbatasan
[ISI: split buatan sendiri, test kecil, tiga seed, satu dataset, hanya dua keluarga model, kualitas kamus slang.]

## Kesimpulan dan Pekerjaan Lanjutan

[ISI jawaban RQ1 sampai RQ3 berdasarkan angka, keterbatasan utama, dan pekerjaan lanjutan misalnya IndoBERTweet atau augmentasi data.]

## Kontribusi Anggota

| Anggota | Kontribusi teknis | Bukti kontribusi |
|---|---|---|
| Daffa Aditya Putra Ellyas | EDA, dedup, split, normalisasi slang, baseline BiLSTM (E0 sampai E2) | Notebook 01 dan 02, src/normalize.py, riwayat commit |
| Riziq Hafid Apriyanto | Fine-tuning IndoBERT (E3 sampai E7) | Notebook 03, riwayat commit, log eksperimen |
| Jilan Atrida Wavi | Evaluasi bersama, bootstrap, analisis kesalahan, visualisasi | src/evaluate.py, notebook 04, hasil di results/ |

## Daftar Pustaka

1. Wilie, B., dkk. (2020). IndoNLU: Benchmark and Resources for Evaluating Indonesian Natural Language Understanding. AACL-IJCNLP 2020, 843-857. https://aclanthology.org/2020.aacl-main.85
2. Purwarianti, A., & Crisdayanti, I. A. P. A. (2019). Improving Bi-LSTM Performance for Indonesian Sentiment Analysis Using Paragraph Vector. ICAICTA 2019.
3. Salsabila, N. A., Winatmoko, Y. A., Septiandri, A. A., & Jamal, A. (2018). Colloquial Indonesian Lexicon. IALP 2018. https://github.com/nasalsabila/kamus-alay
4. Devlin, J., Chang, M.-W., Lee, K., & Toutanova, K. (2019). BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding. NAACL 2019.
5. Model: https://huggingface.co/indobenchmark/indobert-base-p1

## Lampiran

[ISI jika perlu: konfigurasi terperinci, tabel hasil per seed, contoh kesalahan.]
