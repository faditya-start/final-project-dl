# Kata Kunci per Poin Laporan

Urutan mengikuti bagian 11 PDF ketentuan (mini research paper, 6 sampai 10 halaman di luar daftar pustaka). Tiap poin berisi kata kunci dan angka yang boleh langsung dijadikan kalimat. Semua angka diambil dari `results/tables/main.csv` dan `bootstrap.csv` (dari `results/runs/`). Commit kode: E0 sampai E2 `47c7f00`, E3 `231a901`, E4 sampai E7 `f6d106a`; kode model dan pelatihan tidak berubah di antaranya.

## 11.1 Judul, penulis, abstrak
**Judul (pilih satu):**
- Pengaruh Model Pretrained, Normalisasi Kata Tidak Baku, dan Pembobotan Kelas pada Klasifikasi Sentimen Teks Bahasa Indonesia: BiLSTM vs IndoBERT pada SmSA
- BiLSTM vs IndoBERT untuk Klasifikasi Sentimen Bahasa Indonesia: Studi Terkontrol Normalisasi Slang dan Class-Weighted Loss

**Penulis:** Daffa Aditya Putra Ellyas (2410511150, koordinator), Riziq Hafid Apriyanto (2410511140), Jilan Atrida Wavi (2410511134).

**Abstrak (150 sampai 250 kata), urutan kalimat:**
1. Masalah: sentimen teks Indonesia informal, data berlabel terbatas, kelas netral minoritas (10,4%).
2. Metode: BiLSTM dari nol vs fine-tuning IndoBERT-base; dua modifikasi (normalisasi slang Kamus Alay, class-weighted loss); satu variasi strategi (encoder dibeku-kan).
3. Desain: SmSA 12.179 data setelah dedup, split stratified 80/10/10, 8 konfigurasi x 3 seed, metrik macro-F1.
4. Hasil: IndoBERT macro-F1 0,911 +- 0,002 vs BiLSTM 0,837 +- 0,013; normalisasi slang dan pembobotan tidak memberi perubahan konsisten pada BiLSTM; pada IndoBERT slang (0,906) dan weighted (0,906) tidak melampaui baseline (0,911), encoder beku turun ke 0,879, dan kombinasi slang + weighted 0,913 +- 0,011 (selisih dari E3 kecil dan tidak konsisten antar seed).
5. Kesimpulan: model pretrained unggul jelas; modifikasi prapemrosesan dan loss tidak menggeser hasil lebih besar dari variasi antar seed ; fine-tuning penuh perlu dipertahankan (encoder beku turun 0,03).

**Kata kunci:** analisis sentimen, bahasa Indonesia, IndoBERT, BiLSTM, normalisasi teks, class imbalance, SmSA.

## 11.2 Pendahuluan
- **Latar belakang:** opini online berbahasa Indonesia penuh slang, singkatan, typo; sumber daya berlabel lebih sedikit dari bahasa Inggris.
- **Mengapa Deep Learning:** representasi dipelajari dari data tanpa fitur manual; model pretrained memindahkan pengetahuan bahasa.
- **Celah:** manfaat pretraining dan prapemrosesan pada data informal belum tentu seragam. Rujuk: IndoBERTweet (Koto dkk., 2021) untuk pretraining teks informal; MultiLexNorm (van der Goot dkk., 2021) untuk normalisasi leksikal; NusaX (Winata dkk., 2023) memakai SmSA sebagai dasar.
- **Rumusan masalah:** tiga RQ.
  - RQ1: selisih macro-F1 IndoBERT vs BiLSTM.
  - RQ2: pengaruh normalisasi slang, apakah berbeda antar model.
  - RQ3: pengaruh class-weighted loss, khususnya kelas netral. Rujuk Henning dkk. (2023) dan Liu dkk. (2025): pembobotan tidak selalu mengalahkan cross-entropy, jadi tanpa hipotesis arah.
- **Tujuan:** perbandingan terkontrol, bukan mengejar skor tertinggi.
- **Kontribusi:** (1) protokol terkontrol satu split, tiga seed, hyperparameter sama dalam satu keluarga model; (2) studi pengaruh slang dan pembobotan di dua keluarga model; (3) audit kualitas leksikon slang (banyak pemetaan keliru); (4) analisis kesalahan per kelas.

## 11.3 Dataset dan Metodologi
**Dataset**
- Nama dan URL: IndoNLU SmSA, https://github.com/indobenchmark/indonlu/tree/master/dataset/smsa_doc-sentiment-prosa
- Tiga kelas: positive, neutral, negative. Teks sudah lowercase dan dipisah spasi.
- Berkas resmi: train 11.000, valid 1.260, test 500. **Label test resmi disamarkan** (semua "neutral"), jadi tidak dipakai.
- Data berlabel gabungan 12.260; 81 duplikat teks dengan label sama dibuang; tidak ada duplikat berlabel konflik; hasil 12.179.
- Panjang: median 28 kata, maksimum 110 kata; token IndoBERT median 33, P95 79, maksimum 108. `max_len=128` tidak memotong teks apa pun.
- Lisensi: sumber tidak seragam (MIT di kartu Hugging Face, CC BY-SA 4.0 di mirror, Apache 2.0 untuk kode). **Cek dan tulis hasil akhirnya.**

**Pembagian data**
- Split stratified 80/10/10, seed 42: train 9.743, validation 1.218, test 1.218.
- Distribusi sama di tiap split: positif 58,4%, negatif 31,2%, netral 10,4% (train: 5.689 / 3.041 / 1.013).
- Anti-bocor: dedup sebelum split; vocab, bobot kelas hanya dari train; validation untuk early stopping; test hanya sekali per run akhir; tes otomatis memeriksa tidak ada id atau teks yang muncul di dua split.
- Konsekuensi: tidak sebanding dengan leaderboard IndoNLU; split acak cenderung optimistis (Søgaard dkk., 2021).

**Baseline BiLSTM (E0)**
- Embedding 300 dimensi acak (trainable), 1 lapis BiLSTM hidden 128, `pack_padded_sequence`, max-pooling bermasker, dropout 0,3, linear 3 kelas.
- Vocab dari train, frekuensi minimal 2: 8.528 token. OOV val 4,30%, test 4,14%.
- Adam lr 1e-3, batch 64, maksimum 20 epoch, early stopping sabar 3 pada macro-F1 validation, clip gradien 1,0.

**IndoBERT**
- `indobenchmark/indobert-base-p1`, AdamW lr 2e-5, weight decay 0,01, batch 16, 4 epoch, warmup 10%, linear decay, fp16, clip gradien 1,0, `max_len` 128.
- Variasi E6: encoder dibekukan, hanya kepala klasifikasi (lr 1e-3, batch 32, maksimum 10 epoch).

**Modifikasi**
- Normalisasi slang: Kamus Alay, pencocokan token persis, pemetaan paling sering bila ada beberapa. Leksikon mentah 4.330 entri; **temuan audit:** banyak pemetaan keliru (`bca`→`baca` padahal bank BCA; `to`→`tapi`, `in`→`ini`, `it`→`itu` padahal kata Inggris; `kaya`→`kayak`; `sma`→`sama`). Filter: token < 3 karakter dan 13 token pengecualian dari inspeksi 70 pemetaan terbanyak di train. Entri aktif 4.174. Token berubah: 0,26% di train (mentah 0,53%), 0,24% val, 0,29% test.
- Class-weighted loss: w_c = N / (K x n_c) dari train.
- Strategi fine-tuning: penuh vs encoder beku.

**Rancangan eksperimen:** tabel E0 sampai E7 (model, slang, loss, tujuan), tiga seed (42, 43, 44), satu faktor berubah per perbandingan; alasan: isolasi pengaruh; fine-tuning BERT bervariasi antar seed (Mosbach dkk., 2021).

**Metrik dan analisis:** macro-F1 (utama, karena netral 10%), accuracy, F1 per kelas, confusion matrix; mean +- std tiga seed; paired bootstrap 1.000 resample, 95% CI selisih macro-F1 pada test.

**Lingkungan:** RTX 4050 Laptop 6 GB, PyTorch 2.6 CUDA 12.4, Python 3.12. Rata-rata waktu per run: BiLSTM 2 sampai 3 menit (tiga seed berurutan), IndoBERT penuh sekitar 13 menit.

**Sumber kode:** loop pelatihan ditulis sendiri mengikuti dokumentasi fine-tuning Hugging Face; isi bagian yang benar-benar diadaptasi dari `docs/SOURCES.md`.

## 11.4 Hasil dan Pembahasan
**Tabel 1 (test, mean +- std, 3 seed)**

| ID | Model | Slang | Loss | Macro-F1 | Accuracy | F1 netral |
|---|---|---|---|---|---|---|
| E0 | BiLSTM | tidak | CE | 0,837 +- 0,013 | 0,871 +- 0,007 | 0,772 |
| E1 | BiLSTM | ya | CE | 0,830 +- 0,007 | 0,863 +- 0,005 | 0,766 |
| E2 | BiLSTM | tidak | weighted | 0,835 +- 0,014 | 0,868 +- 0,008 | 0,771 |
| E3 | IndoBERT | tidak | CE | 0,911 +- 0,002 | 0,935 +- 0,001 | 0,856 |
| E4 | IndoBERT | ya | CE | 0,906 +- 0,002 | 0,932 +- 0,001 | 0,846 |
| E5 | IndoBERT | tidak | weighted | 0,906 +- 0,003 | 0,933 +- 0,001 | 0,845 |
| E6 | IndoBERT (encoder beku) | tidak | CE | 0,879 +- 0,005 | 0,914 +- 0,004 | 0,809 |
| E7 | IndoBERT | ya | weighted | 0,913 +- 0,011 | 0,935 +- 0,006 | 0,864 |

**RQ1, model pretrained**
- Selisih E3 - E0: +0,090 (seed 42), +0,060 (seed 43), +0,072 (seed 44); CI 95% bootstrap tidak mencakup 0 pada ketiganya.
- Kelas netral naik 0,772 → 0,856; negatif 0,828 → 0,920; positif 0,912 → 0,957.
- Variasi antar seed jauh lebih kecil pada IndoBERT (std 0,002 vs 0,013).
- Biaya: sekitar 13 menit per run vs sekitar 2 sampai 3 menit; memori GPU 6 GB cukup dengan fp16.
- Kemungkinan penyebab: pretraining Indo4B, tokenisasi subword menangani kata langka dan OOV (4% pada BiLSTM), konteks dua arah yang lebih kaya.

**RQ2, normalisasi slang**
- BiLSTM: E1 - E0 rata-rata -0,007; per seed +0,013, -0,027, -0,009; hanya satu seed yang CI-nya tidak mencakup 0 (dan negatif). Tidak ada pengaruh yang konsisten.
- IndoBERT (E4 vs E3): rata-rata -0,005 (0,906 vs 0,911); per seed -0,009, -0,001, -0,004; CI 95% mencakup 0 pada ketiganya. Tidak ada manfaat; kecenderungannya sedikit negatif tetapi tidak signifikan.
- Penjelasan yang didukung data: hanya 0,26% token berubah; SmSA sudah lowercase dan terprapemroses, slang jarang; pemetaan leksikon berisik; subword IndoBERT sudah menangani bentuk tidak baku.
- Pelajaran: kualitas leksikon menentukan; filter token pendek dan ambigu perlu.

**RQ3, class-weighted loss**
- BiLSTM: E2 - E0 rata-rata -0,002; per seed +0,010, -0,027, +0,011; F1 netral 0,771 vs 0,772 (tidak naik).
- IndoBERT (E5 vs E3): rata-rata -0,005; per seed -0,007, -0,000, -0,008; CI mencakup 0 pada ketiganya. F1 netral 0,845 vs 0,856 (tidak naik, sedikit turun); F1 negatif 0,918 vs 0,920, positif 0,956 vs 0,957.
- Sejalan dengan temuan bahwa pembobotan tidak selalu melampaui cross-entropy (Liu dkk., 2025). Diskusikan: bobot netral sekitar 3,2x, tetapi kelas netral mungkin sulit dibedakan secara semantik, bukan sekadar jarang.

**Strategi fine-tuning dan kombinasi (E6, E7)**
- E6 (encoder beku) vs E3: -0,037, -0,024, -0,035 per seed; CI mengecualikan 0 pada ketiganya. Rata-rata 0,879 vs 0,911; F1 netral 0,809 vs 0,856. Waktu per run 374 +- 96 detik vs 789 +- 30 detik (sekitar separuh), tetapi masih jauh di atas BiLSTM dan tetap di bawah fine-tuning penuh. Catatan: E6 memakai lr 1e-3, batch 32, hingga 10 epoch, sehingga bukan perbandingan satu faktor murni; sebutkan sebagai keterbatasan.
- E7 (slang + weighted) vs E3: -0,003, +0,015, -0,008; hanya seed 43 yang CI-nya mengecualikan 0 (positif). Rata-rata 0,913 +- 0,011 vs 0,911; std jauh lebih besar dari E3 (0,002), jadi kenaikan 0,002 tidak dapat dibedakan dari variasi seed. F1 netral 0,864 +- 0,022 vs 0,856.
- Kesimpulan: dua modifikasi yang masing-masing tidak membantu tidak menjadi membantu bila digabung; tidak ada bukti saling melengkapi. Catatan waktu E7 lebih singkat (562 +- 108 detik) karena variasi epoch terbaik dan stopping; jangan dibahas sebagai keunggulan.

**Analisis kesalahan**
- Confusion matrix E0 dan E3 seed 42 (`results/figures/cm_e0_e3_seed42.png`).
- 30 kesalahan acak per model dalam `results/tables/error_analysis.csv`. **Isi kolom `kategori_manual` sendiri** setelah membaca kalimat; jangan pakai `kategori_otomatis` sebagai temuan (hanya heuristik kata kunci).
- Kategori: netral tertukar, negasi atau sarkasme, sentimen campuran, pengaruh slang, label meragukan.
- Bandingkan: kesalahan E0 yang diperbaiki E3, dan kesalahan yang tersisa di keduanya.
- Contoh membaik dan memburuk akibat normalisasi (E3 vs E4): bandingkan prediksi E3 dan E4 pada id yang sama (`test_ids`, `test_pred` di JSON); karena hanya 0,29% token test berubah, kebanyakan prediksi identik, jadi laporkan jumlah prediksi yang berbeda dan beberapa contoh.

**Keterbatasan**
- Satu dataset, test 1.218 data, tiga seed.
- Split dibuat sendiri dan acak, bisa optimistis; tidak sebanding dengan leaderboard.
- Hanya dua keluarga model; embedding BiLSTM acak (tidak pretrained) sehingga RQ1 mencampur arsitektur dan pretraining.
- Tanpa pencarian hyperparameter; IndoBERT seed 43 dan 44 memilih epoch 4 dari 4, belum tentu plateau.
- Bootstrap hanya mengukur variasi sampel test untuk satu run, bukan variasi seed; karena itu dilaporkan per seed.
- Leksikon slang berisik; SmSA sudah terprapemroses sehingga pengujian RQ2 lemah secara desain.
- Label dataset dapat mengandung ketidaksesuaian (kategori "label meragukan").

## 11.5 Kesimpulan dan pekerjaan lanjutan
- Jawab RQ1: ya, IndoBERT unggul 0,06 sampai 0,09 macro-F1, konsisten di semua seed.
- Jawab RQ2: tidak ada manfaat terukur. BiLSTM tidak konsisten (+0,013, -0,027, -0,009); IndoBERT -0,005 rata-rata, tidak signifikan di semua seed.
- Jawab RQ3: pembobotan kelas tidak menaikkan macro-F1 maupun F1 netral, baik pada BiLSTM maupun IndoBERT (E5 -0,005, F1 netral 0,845 vs 0,856).
- Tambahan: fine-tuning penuh perlu (encoder beku -0,032); slang + weighted (E7) 0,913 setara dengan baseline dalam variasi seed.
- Penegasan: hasil negatif tetap bermakna karena eksperimen terkontrol dan dianalisis.
- Lanjutan: IndoBERTweet atau model multibahasa; data yang belum terprapemroses; leksikon slang yang dikurasi atau normalisasi neural (ByT5); focal loss atau oversampling; embedding pretrained untuk BiLSTM; validasi silang atau split ganda; label netral dinilai ulang.

## 11.6 Daftar pustaka (2021 sampai 2026)
Koto dkk. 2021 (IndoBERTweet); van der Goot dkk. 2021 (MultiLexNorm); Mosbach dkk. 2021 (stabilitas fine-tuning); Søgaard dkk. 2021 (random splits); Henning dkk. 2023 (class imbalance NLP); Winata dkk. 2023 (NusaX); Liu dkk. 2025 (cross-entropy sebagai default). Rincian lengkap ada di `docs/SOURCES.md`. Dataset, model, dan Kamus Alay dicantumkan lewat URL; publikasi asli sebelum 2021 ada di bagian terpisah `docs/SOURCES.md` (tanyakan dosen apakah boleh dicantumkan sebagai catatan kaki).

## 11.7 Lampiran
- Konfigurasi lengkap tiap eksperimen (tabel hyperparameter).
- Hasil per seed untuk semua run (tabel dari `results/tables/main.csv`).
- Daftar pemetaan slang yang keliru dan token pengecualian (`SLANG_EXCLUDE`).
- Keterbukaan proses: baseline BiLSTM diperbaiki memakai `pack_padded_sequence` karena logit berubah sekitar 0,04 hanya akibat panjang padding, lalu E0 sampai E2 dijalankan ulang (rata-rata E0 sebelum 0,836, sesudah 0,837). Run E1 dengan leksikon mentah (model lama) disimpan di `results/runs_archive/` sebagai pembanding, tidak dipakai di tabel utama.
- Contoh kesalahan tambahan.

## Tabel kontribusi anggota (wajib di laporan)

| Anggota | Kontribusi teknis | Bukti |
|---|---|---|
| Daffa Aditya Putra Ellyas | EDA, dedup, split, normalisasi slang, baseline BiLSTM (E0 sampai E2) | notebook 01 dan 02, `src/data.py`, `src/normalize.py`, riwayat commit |
| Riziq Hafid Apriyanto | Fine-tuning IndoBERT (E3 sampai E7) | notebook 03, `src/models.py` (IndoBERT), log eksperimen |
| Jilan Atrida Wavi | Evaluasi bersama, bootstrap, analisis kesalahan, visualisasi | `src/evaluate.py`, notebook 04, `results/` |

## Checklist sebelum menulis
- Pastikan angka laporan sama persis dengan `results/tables/main.csv`.
- Tulis lisensi dataset dan Kamus Alay setelah dicek.
- Isi `kategori_manual` pada `error_analysis.csv`.
- Setiap anggota siap menjelaskan seluruh proyek secara individual.
