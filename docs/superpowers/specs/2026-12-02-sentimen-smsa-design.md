# Design: Klasifikasi Sentimen Bahasa Indonesia (SmSA), BiLSTM vs IndoBERT

Tanggal: 2026-12-02. Status: disetujui pengguna secara lisan ("kerjakan semuanya"); pemeriksaan builder oleh subagen dilewati karena pengguna memilih tidak ada putaran tanya jawab tambahan.

## Maksud dan alasan
Final Project Deep Learning menilai kualitas rancangan eksperimen, ketepatan evaluasi, dan kedalaman analisis, bukan skor tertinggi. Hasil modifikasi yang tidak lebih baik dari baseline tetap diterima bila dianalisis dengan baik. Karena itu proyek dirancang sebagai studi perbandingan terkontrol dengan tiga pertanyaan penelitian (RQ), bukan sebagai upaya mengejar skor.

## Tujuan
- G1: Mengukur selisih fine-tuning IndoBERT terhadap baseline BiLSTM dari nol (RQ1).
- G2: Mengukur pengaruh normalisasi kata tidak baku (RQ2), per model.
- G3: Mengukur pengaruh class-weighted loss pada macro-F1, khususnya kelas netral (RQ3).
- G4: Setiap anggota punya bagian teknis yang jelas dan dapat dibuktikan lewat commit dan log.

## Bukan tujuan
- Mengalahkan leaderboard IndoNLU. Label test publik SmSA disembunyikan, jadi angka kita tidak sebanding dengan leaderboard.
- Menemukan arsitektur baru, atau menjalankan pencarian hyperparameter besar.
- Membuat aplikasi atau demo web.

## Anti-tujuan (dianggap gagal walau jalan)
- Menjalankan ulang kode referensi tanpa modifikasi yang dievaluasi (ketentuan butir 31, 34).
- Melaporkan hanya seed terbaik (butir 44).
- Data leakage, misalnya data uji dipakai memilih hyperparameter atau membangun vocab.
- Angka di laporan tidak cocok dengan notebook (butir 12 dan checklist).
- Satu anggota mengerjakan hampir semuanya.

## Fakta dataset yang sudah diverifikasi (2026-12-02)
Sumber: https://github.com/indobenchmark/indonlu/tree/master/dataset/smsa_doc-sentiment-prosa (folder yang sama dirujuk repo IndoNLP/indonlu).

| Split resmi | Jumlah | positive | negative | neutral |
|---|---|---|---|---|
| train | 11.000 | 6.416 | 3.436 | 1.148 |
| valid | 1.260 | 735 | 394 | 131 |
| test | 500 | label disamarkan (semua tertulis "neutral") | | |

- Nama file test: `test_preprocess_masked_label.tsv`. Isinya hanya placeholder, jadi tidak dapat dipakai untuk evaluasi.
- Data berlabel gabungan: 12.260 (positive 7.151 = 58,3%; negative 3.830 = 31,2%; neutral 1.279 = 10,4%).
- Teks sudah lowercase dan ditokenisasi spasi ("tahu , dipadu"). Median 28 kata, maksimum 110 kata.
- Isi campuran: ulasan tempat makan dan kalimat berita/opini. Slang ada (misal "gue", "boro-boro").
- Lisensi: kartu dataset Hugging Face menyebut MIT, mirror SEACrowd menyebut CC BY-SA 4.0, repo kode IndoNLU memakai Apache 2.0. Belum ada sumber tunggal. Tindakan: baca `LICENSE`/README folder dataset saat implementasi, catat di `docs/SOURCES.md`, dan cantumkan atribusi di laporan.

## Pendekatan yang dipertimbangkan

| Opsi | Isi | Kelebihan | Kekurangan |
|---|---|---|---|
| A (dipilih) | BiLSTM dari nol vs IndoBERT-base, desain faktorial kecil (slang x loss), 3 seed | Menjawab RQ1 sampai RQ3 langsung, murah di GPU 6 GB, mudah dibagi tiga orang | Hanya dua keluarga model |
| B | Tambah model ketiga (IndoBERTweet atau IndoBERT-lite) | Perbandingan pretrained lebih kaya | Waktu dan beban analisis naik, tidak ada pertanyaan yang tidak terjawab tanpanya |
| C | Fokus satu model, tuning besar | Skor tinggi | Lemah di baseline dan rancangan eksperimen, tidak sesuai penilaian |

Opsi B disimpan sebagai pekerjaan lanjutan bila waktu tersisa.

## Keputusan desain
1. **Split dibuat sendiri.** Gabungkan train dan valid resmi (12.260), buang duplikat persis (jumlah dicatat), lalu bagi stratified 80/10/10 dengan seed 42: sekitar 9.808 train, 1.226 validation, 1.226 test. Indeks split disimpan di `results/split_indices.csv` dan dipakai semua eksperimen. Test dipakai sekali per konfigurasi, hanya untuk pelaporan akhir. Vocab BiLSTM, statistik normalisasi, dan bobot kelas dihitung hanya dari train.
2. **Metrik utama macro-F1**, pendamping accuracy, F1 per kelas, confusion matrix. Alasan: kelas netral hanya 10%.
3. **Baseline (E0):** Embedding 300-dim acak (trainable) + BiLSTM 1 sampai 2 lapis (hidden 128) + max-pooling + dropout 0,3, tokenisasi spasi, vocab dari train (min frekuensi 2).
4. **Model utama (E3):** `indobenchmark/indobert-base-p1`, learning rate 2e-5, batch 16, 3 sampai 4 epoch, warmup 10%, fp16, early stopping pada macro-F1 validation. `max_len` ditentukan dari persentil 95 panjang token pada EDA (rentang 128 sampai 192).
5. **Normalisasi slang:** pemetaan token slang ke bentuk baku memakai Kamus Alay (Salsabila dkk., 2018, https://github.com/nasalsabila/kamus-alay, 15.396 baris). Dicatat: persentase token yang berubah dan contoh pemetaan yang keliru (kata ambigu). Pemetaan hanya mengubah token yang ada di kamus.
6. **Class-weighted loss:** bobot `w_c = N / (K * n_c)` dari train.
7. **Faktorial dan ekstra:**

| ID | Model | Slang | Loss | Menjawab |
|---|---|---|---|---|
| E0 | BiLSTM | tidak | CE | baseline |
| E1 | BiLSTM | ya | CE | RQ2 |
| E2 | BiLSTM | tidak | weighted | RQ3 |
| E3 | IndoBERT | tidak | CE | RQ1 |
| E4 | IndoBERT | ya | CE | RQ2 |
| E5 | IndoBERT | tidak | weighted | RQ3 |
| E6 | IndoBERT, encoder dibekukan | tidak | CE | strategi fine-tuning |
| E7 | IndoBERT | ya | weighted | kombinasi |

   Tiap konfigurasi dijalankan dengan seed 42, 43, 44 (24 run). Seed mengubah inisialisasi dan urutan batch; split tetap.
8. **Analisis:** mean dan simpangan baku antar seed; paired bootstrap (1.000 resample) 95% CI untuk selisih macro-F1 pada pasangan kunci (E3 vs E0, E4 vs E3, E5 vs E3); confusion matrix; analisis 30 kesalahan per model yang dikelompokkan (netral tertukar, negasi/sarkasme, sentimen campuran, slang, label meragukan).
9. **Kode referensi:** sebisa mungkin loop pelatihan ditulis sendiri mengikuti dokumentasi Hugging Face (fine-tuning dengan PyTorch). Setiap bagian yang diadaptasi dari repo IndoNLU atau contoh Hugging Face wajib dicatat di `docs/SOURCES.md` beserta URL dan bagian yang diubah.
10. **Lingkungan:** Python 3.12 (venv) karena Python 3.14 lokal berisiko belum punya wheel PyTorch CUDA. GPU: RTX 4050 Laptop, sekitar 6 GB. Estimasi: BiLSTM beberapa menit per run, IndoBERT sekitar 10 sampai 20 menit per run, total sekitar 2 sampai 5 jam GPU.

## Risiko
| Risiko | Mitigasi |
|---|---|
| OOM di GPU 6 GB | batch 8 + gradient accumulation 2, fp16, max_len lebih kecil |
| Normalisasi slang merusak makna | catat contoh keliru, jadikan bahan analisis (hasil negatif tetap valid) |
| Beda hasil antar seed besar | tampilkan mean, std, dan CI; jangan klaim selisih kecil |
| NIM anggota tidak konsisten | konfirmasi sebelum proposal dikumpulkan |
| Lisensi dataset ambigu | verifikasi di folder dataset dan catat |

## Diserahkan ke pelaksana
Ukuran hidden/lapisan BiLSTM final, persen `max_len` final, kode referensi yang dipakai, templat kategori kesalahan, dan jadwal (tenggat belum diketahui).

## Pembagian kerja
Lihat `docs/CONTRIBUTIONS.md`. Implementasi dikerjakan oleh anggota sendiri; asisten menyiapkan dokumen, rencana, proposal, dan kerangka laporan.
