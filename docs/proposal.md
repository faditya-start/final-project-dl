# Proposal Final Project Deep Learning

## 1. Judul dan Identitas Kelompok

**Judul:** Pengaruh Model Pretrained, Normalisasi Kata Tidak Baku, dan Pembobotan Kelas pada Klasifikasi Sentimen Teks Bahasa Indonesia: Perbandingan BiLSTM dan IndoBERT pada Dataset SmSA

| Nama | NIM | Peran |
|---|---|---|
| Daffa Aditya Putra Ellyas | 2410511150 | Koordinator |
| Riziq Hafid Apriyanto | 2410511100 | Anggota |
| Jilan Atrida Wavi | 2410511100 (perlu dikonfirmasi, sama dengan anggota lain) | Anggota |

## 2. Latar Belakang dan Rumusan Masalah

Analisis sentimen membantu membaca opini pengguna secara otomatis, misalnya pada ulasan tempat makan dan komentar tentang berita. Teks berbahasa Indonesia sulit diproses karena banyak kata tidak baku (misalnya "gue", "banget", singkatan, dan salah ketik), ejaan yang tidak konsisten, dan sumber daya berlabel yang lebih sedikit dibanding bahasa Inggris. Model urutan yang dilatih dari nol, seperti BiLSTM, harus mempelajari seluruh representasi bahasa dari data yang terbatas. Model berbasis Transformer yang sudah dilatih pada korpus Indonesia berskala besar (IndoBERT, Indo4B) berpotensi lebih baik, tetapi biayanya lebih besar dan manfaat tepatnya pada data informal belum tentu seragam.

Dengan demikian Deep Learning relevan untuk masalah ini: representasi kata dan konteks dipelajari dari data, tanpa fitur manual. Project ini tidak mengejar skor tertinggi. Tujuannya mengukur secara terkontrol faktor apa yang berpengaruh pada klasifikasi sentimen tiga kelas (positif, netral, negatif).

**Tujuan:** (1) membangun baseline BiLSTM dan model IndoBERT yang dapat dibandingkan secara adil, (2) menguji dua modifikasi, yaitu normalisasi kata tidak baku dan pembobotan kelas, (3) menganalisis hasil dan kesalahan model.

**Pertanyaan eksperimen**
- **RQ1:** Seberapa besar peningkatan macro-F1 fine-tuning IndoBERT dibanding baseline BiLSTM dari nol?
- **RQ2:** Apakah normalisasi kata tidak baku meningkatkan performa, dan apakah pengaruhnya berbeda antara BiLSTM dan IndoBERT?
- **RQ3:** Apakah class-weighted loss meningkatkan macro-F1, khususnya pada kelas netral yang minoritas?

## 3. Dataset

**Nama:** IndoNLU SmSA (sentiment analysis tingkat dokumen). Teks dari ulasan dan kalimat opini berbahasa Indonesia, dilabeli positive, neutral, atau negative.

**URL langsung:** https://github.com/indobenchmark/indonlu/tree/master/dataset/smsa_doc-sentiment-prosa (repositori utama: https://github.com/IndoNLP/indonlu; versi Hugging Face: https://huggingface.co/datasets/indonlp/indonlu).

**Publikasi:** benchmark IndoNLU (Wilie dkk., 2020); SmSA bersumber dari Purwarianti dan Crisdayanti (2019).

**Karakteristik (hasil pengecekan langsung pada berkas):**

| Split resmi | Jumlah | positive | negative | neutral |
|---|---|---|---|---|
| train | 11.000 | 6.416 | 3.436 | 1.148 |
| valid | 1.260 | 735 | 394 | 131 |
| test | 500 | label disamarkan | | |

- Input: satu dokumen teks (lowercase, sudah dipisah spasi per token). Median 28 kata, maksimum 110 kata.
- Target: tiga kelas. Distribusi tidak seimbang: pada 12.260 data berlabel, positif 58,3%, negatif 31,2%, netral 10,4%.
- **Temuan penting:** label test resmi disamarkan (berkas `test_preprocess_masked_label.tsv`, semua bernilai "neutral" sebagai placeholder) sehingga tidak dapat dipakai untuk evaluasi. Karena itu hasil kami tidak sebanding langsung dengan leaderboard IndoNLU.

**Rencana pembagian data:** train dan valid resmi digabung (12.260), duplikat persis dibuang, lalu dibagi stratified 80/10/10 dengan seed 42, sekitar 9.808 train, 1.226 validation, dan 1.226 test. Indeks split disimpan dan dipakai semua eksperimen. Validation dipakai untuk early stopping dan pemilihan konfigurasi; test dipakai sekali untuk pelaporan akhir. Vocab, bobot kelas, dan statistik normalisasi dihitung hanya dari train untuk mencegah kebocoran data. Data bukan time series, jadi pembagian acak stratified sesuai.

**Lisensi:** sumber yang ditemukan tidak seragam (kartu Hugging Face menyebut MIT, mirror lain menyebut CC BY-SA 4.0, kode IndoNLU memakai Apache 2.0). Kami akan memverifikasi di repositori dataset dan mencantumkan atribusi sesuai ketentuan.

## 4. Pendekatan dan Baseline

**Baseline (E0):** Embedding 300 dimensi (acak, dilatih bersama model) + BiLSTM (1 sampai 2 lapis, hidden 128) + max-pooling + dropout + lapisan linear tiga kelas. Dilatih dari nol dengan tokenisasi spasi dan vocab dari train. Dipilih karena sederhana, umum dipakai pada analisis sentimen, dan menjadi pembanding yang jelas terhadap model pretrained.

**Model utama:** fine-tuning `indobenchmark/indobert-base-p1` (Wilie dkk., 2020), model BERT-base yang dilatih pada korpus Indo4B (sekitar 4 miliar kata). Dipilih karena tokenisasi dan pretraining sesuai bahasa target, dan masih muat pada GPU 6 GB (RTX 4050 Laptop) dengan fp16.

**Modifikasi yang diuji (kontribusi substantif):**
1. *Normalisasi kata tidak baku:* memetakan kata slang ke bentuk baku memakai Kamus Alay (Salsabila dkk., 2018). Kami juga mengukur cakupan (persentase token yang berubah) dan mencatat pemetaan yang keliru.
2. *Class-weighted loss:* bobot per kelas berbanding terbalik dengan frekuensi kelas di train, untuk menangani kelas netral yang minoritas.
3. *Strategi fine-tuning:* IndoBERT dengan encoder dibekukan (hanya kepala klasifikasi) dibandingkan fine-tuning penuh.

**Sumber implementasi:** loop pelatihan ditulis sendiri mengikuti dokumentasi fine-tuning Hugging Face Transformers; bila ada kode dari repositori IndoNLU atau contoh lain yang diadaptasi, URL dan bagian yang diubah dicantumkan pada daftar sumber dan laporan.

## 5. Rancangan Eksperimen

| ID | Model | Normalisasi slang | Loss | Tujuan |
|---|---|---|---|---|
| E0 | BiLSTM | tidak | CE | baseline |
| E1 | BiLSTM | ya | CE | RQ2 |
| E2 | BiLSTM | tidak | weighted CE | RQ3 |
| E3 | IndoBERT | tidak | CE | RQ1 |
| E4 | IndoBERT | ya | CE | RQ2 |
| E5 | IndoBERT | tidak | weighted CE | RQ3 |
| E6 | IndoBERT, encoder dibekukan | tidak | CE | strategi fine-tuning |
| E7 | IndoBERT | ya | weighted CE | kombinasi |

**Alasan perubahan:** setiap eksperimen mengubah satu faktor terhadap konfigurasi pembanding (E1 dan E2 terhadap E0; E4 dan E5 terhadap E3; E6 terhadap E3) sehingga pengaruhnya dapat diisolasi. E7 memeriksa apakah dua modifikasi saling melengkapi.

**Konfigurasi tetap:** semua konfigurasi dijalankan dengan tiga seed (42, 43, 44) dengan split yang sama. IndoBERT: learning rate 2e-5, batch 16, 3 sampai 4 epoch, warmup 10%, fp16, early stopping pada macro-F1 validation. Panjang maksimum token ditentukan dari persentil 95 panjang token.

**Metrik:** macro-F1 (utama, karena kelas tidak seimbang), accuracy, precision/recall/F1 per kelas, dan confusion matrix. Pelaporan: mean dan simpangan baku antar seed.

**Rencana analisis:** selisih macro-F1 pasangan kunci (E3 vs E0, E4 vs E3, E5 vs E3) dilengkapi paired bootstrap 95% CI pada data test. Analisis kesalahan: 30 prediksi salah per model dikelompokkan (netral tertukar, negasi atau sarkasme, sentimen campuran, pengaruh slang, label meragukan). Hasil yang tidak membaik tetap dilaporkan dan dicari penyebabnya. Seluruh eksperimen, termasuk yang gagal, dicatat di log eksperimen.

## 6. Pembagian Kontribusi

| Anggota | Tanggung jawab teknis awal | Bentuk kontribusi |
|---|---|---|
| Daffa Aditya Putra Ellyas (koordinator) | EDA, dedup, split data, modul normalisasi slang, baseline BiLSTM (E0 sampai E2) | notebook, `src/normalize.py`, commit, log |
| Riziq Hafid Apriyanto | Fine-tuning IndoBERT (E3 sampai E7), pengaturan memori GPU | notebook, commit, log |
| Jilan Atrida Wavi | Fungsi evaluasi bersama, bootstrap, analisis kesalahan, visualisasi, tabel hasil | `src/evaluate.py`, notebook analisis, grafik |

Semua anggota memahami seluruh project, ikut mereview, dan menjalankan ulang minimal satu eksperimen anggota lain. Setiap anggota commit atas nama sendiri.

## 7. Referensi

1. Wilie, B., dkk. (2020). IndoNLU: Benchmark and Resources for Evaluating Indonesian Natural Language Understanding. AACL-IJCNLP 2020, 843-857. https://aclanthology.org/2020.aacl-main.85
2. Purwarianti, A., & Crisdayanti, I. A. P. A. (2019). Improving Bi-LSTM Performance for Indonesian Sentiment Analysis Using Paragraph Vector. ICAICTA 2019.
3. Salsabila, N. A., Winatmoko, Y. A., Septiandri, A. A., & Jamal, A. (2018). Colloquial Indonesian Lexicon. IALP 2018. https://ieeexplore.ieee.org/abstract/document/8629151 ; data: https://github.com/nasalsabila/kamus-alay
4. Devlin, J., dkk. (2019). BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding. NAACL 2019.
5. Dataset dan kode: https://github.com/indobenchmark/indonlu ; https://huggingface.co/datasets/indonlp/indonlu ; model: https://huggingface.co/indobenchmark/indobert-base-p1

Daftar lengkap ada di `docs/SOURCES.md`.
