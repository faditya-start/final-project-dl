# Sumber

Semua sumber eksternal yang dipakai wajib tercantum di sini (ketentuan butir 29, 35, 56). Kolom "Status" diperbarui saat implementasi.

## Dataset
| Sumber | URL | Catatan | Status |
|---|---|---|---|
| IndoNLU SmSA (berkas asli) | https://github.com/indobenchmark/indonlu/tree/master/dataset/smsa_doc-sentiment-prosa | train 11.000, valid 1.260, test 500 (label disamarkan). Dicek 2026-12-02. | terverifikasi |
| Repo IndoNLU | https://github.com/IndoNLP/indonlu | Kode Apache 2.0 | terverifikasi |
| Versi Hugging Face | https://huggingface.co/datasets/indonlp/indonlu | Kartu menyebut lisensi MIT | lisensi dataset perlu dipastikan |
| Mirror SEACrowd | https://huggingface.co/datasets/SEACrowd/smsa | Menyebut CC BY-SA 4.0 | lisensi berbeda dari sumber lain, perlu dipastikan |

## Model dan lexicon
| Sumber | URL | Dipakai untuk |
|---|---|---|
| IndoBERT base p1 | https://huggingface.co/indobenchmark/indobert-base-p1 | model utama (E3 sampai E7) |
| Kamus Alay (Colloquial Indonesian Lexicon) | https://github.com/nasalsabila/kamus-alay | pemetaan slang ke baku (E1, E4, E7). Cek lisensi file saat implementasi. |

## Publikasi
- Wilie, B., dkk. (2020). IndoNLU: Benchmark and Resources for Evaluating Indonesian Natural Language Understanding. AACL-IJCNLP 2020, hlm. 843-857. https://aclanthology.org/2020.aacl-main.85 (DOI 10.18653/v1/2020.aacl-main.85)
- Purwarianti, A., & Crisdayanti, I. A. P. A. (2019). Improving Bi-LSTM Performance for Indonesian Sentiment Analysis Using Paragraph Vector. ICAICTA 2019. (verifikasi detail halaman sebelum laporan akhir)
- Salsabila, N. A., Winatmoko, Y. A., Septiandri, A. A., & Jamal, A. (2018). Colloquial Indonesian Lexicon. IALP 2018. https://ieeexplore.ieee.org/abstract/document/8629151
- Devlin, J., Chang, M.-W., Lee, K., & Toutanova, K. (2019). BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding. NAACL 2019.

## Kode referensi
Diisi saat implementasi. Untuk tiap entri tulis: URL langsung, bagian yang diadaptasi, bagian yang diubah atau ditambahkan sendiri, dan anggota yang bertanggung jawab.

| URL | Diadaptasi | Diubah / ditambah sendiri | Penanggung jawab |
|---|---|---|---|
| (kandidat) Dokumentasi fine-tuning Hugging Face Transformers, https://huggingface.co/docs/transformers/training | pola loop pelatihan | weighted loss, early stopping macro-F1, pencatatan hasil | (isi) |
| (kandidat) https://github.com/IndoNLP/indonlu (skrip contoh) | (isi bila dipakai) | (isi) | (isi) |

## Pustaka
PyTorch, Hugging Face Transformers, Hugging Face Datasets (opsional), scikit-learn, pandas, matplotlib, seaborn. Versi dicatat otomatis di notebook (`pip freeze`).
