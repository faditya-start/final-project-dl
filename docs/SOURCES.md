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

## Publikasi untuk daftar pustaka (2021 sampai 2026)
Dipakai di proposal dan laporan. Detail dicek lewat ACL Anthology dan arXiv pada 2026-12-02.
- Koto, F., Lau, J. H., & Baldwin, T. (2021). IndoBERTweet. EMNLP 2021, hlm. 10660-10668. https://aclanthology.org/2021.emnlp-main.833
- van der Goot, R., dkk. (2021). MultiLexNorm. W-NUT 2021, hlm. 493-509. https://aclanthology.org/2021.wnut-1.55
- Mosbach, M., Andriushchenko, M., & Klakow, D. (2021). On the Stability of Fine-tuning BERT. ICLR 2021. https://arxiv.org/abs/2006.04884
- Søgaard, A., Ebert, S., Bastings, J., & Filippova, K. (2021). We Need To Talk About Random Splits. EACL 2021, hlm. 1823-1832. https://aclanthology.org/2021.eacl-main.156
- Henning, S., Beluch, W., Fraser, A., & Friedrich, A. (2023). A Survey of Methods for Addressing Class Imbalance in Deep-Learning Based NLP. EACL 2023. https://arxiv.org/abs/2210.04675
- Winata, G. I., dkk. (2023). NusaX. EACL 2023, hlm. 815-834. https://aclanthology.org/2023.eacl-main.57 (dataset NusaX dibuat dengan menerjemahkan SmSA; lisensi NusaX CC-BY-SA, kode Apache-2.0)
- Liu, J., dkk. (2025). Lightweight Baselines for Medical Abstract Classification: DistilBERT with Cross-Entropy as a Strong Default. arXiv:2510.10025. https://arxiv.org/abs/2510.10025 (preprint)

## Publikasi asli dataset, model, lexicon (sebelum 2021)
Tidak masuk daftar pustaka 5 tahun terakhir, tetapi tetap wajib diakui sebagai pembuat asli sumber yang dipakai (ketentuan butir 29 dan 36). Cantumkan sebagai catatan kaki atau di bagian dataset bila dosen mengizinkan.
- Wilie, B., dkk. (2020). IndoNLU. AACL-IJCNLP 2020, hlm. 843-857. https://aclanthology.org/2020.aacl-main.85
- Purwarianti, A., & Crisdayanti, I. A. P. A. (2019). Improving Bi-LSTM Performance for Indonesian Sentiment Analysis Using Paragraph Vector. ICAICTA 2019. (verifikasi detail halaman)
- Salsabila, N. A., dkk. (2018). Colloquial Indonesian Lexicon. IALP 2018. https://ieeexplore.ieee.org/abstract/document/8629151
- Devlin, J., dkk. (2019). BERT. NAACL 2019.

## Kode referensi
Diisi saat implementasi. Untuk tiap entri tulis: URL langsung, bagian yang diadaptasi, bagian yang diubah atau ditambahkan sendiri, dan anggota yang bertanggung jawab.

| URL | Diadaptasi | Diubah / ditambah sendiri | Penanggung jawab |
|---|---|---|---|
| (kandidat) Dokumentasi fine-tuning Hugging Face Transformers, https://huggingface.co/docs/transformers/training | pola loop pelatihan | weighted loss, early stopping macro-F1, pencatatan hasil | (isi) |
| (kandidat) https://github.com/IndoNLP/indonlu (skrip contoh) | (isi bila dipakai) | (isi) | (isi) |

## Pustaka
PyTorch, Hugging Face Transformers, Hugging Face Datasets (opsional), scikit-learn, pandas, matplotlib, seaborn. Versi dicatat otomatis di notebook (`pip freeze`).
