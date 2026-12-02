# PRD Implementasi

Dokumen ini untuk yang menulis kode. Alasan desain ada di `docs/superpowers/specs/2026-12-02-sentimen-smsa-design.md`, urutan kerja di `docs/PLAN.md`. Bagian bertanda **[keputusan asisten]** adalah pilihan yang boleh diubah asal dicatat di `docs/experiment_log.md`.

## 1. Tujuan produk
Satu pipeline yang dapat diulang untuk menjalankan 8 konfigurasi (E0 sampai E7) x 3 seed pada SmSA, lalu menghasilkan tabel dan grafik yang langsung dipakai di laporan. Notebook menjalankan dan menampilkan; logika inti ada di `src/` supaya tidak disalin antar notebook.

## 2. Struktur target
```
src/
  config.py      # konstanta: LABELS, SEEDS, path, hyperparameter default
  data.py        # load_raw(), build_split(), load_split()
  normalize.py   # SlangNormalizer
  vocab.py       # Vocab (khusus BiLSTM)
  models.py      # BiLSTMClassifier, build_indobert()
  train.py       # set_seed(), fit() generik, class_weights()
  evaluate.py    # metrics(), bootstrap_diff(), save_run(), load_runs()
notebooks/
  01_eda_split.ipynb   02_bilstm.ipynb   03_indobert.ipynb   04_analysis.ipynb
results/
  split_indices.csv    runs/E?_seed?.json    tables/    figures/
data/raw/smsa/         # tidak di-commit
tests/                 # tes kecil untuk kontrak di bagian 4
```

## 3. Kontrak data

**Berkas mentah** (unduh manual dari URL di `docs/SOURCES.md`, simpan di `data/raw/smsa/`): `train_preprocess.tsv`, `valid_preprocess.tsv`. TSV tanpa header, dua kolom: `teks<TAB>label`. Jangan pakai `test_preprocess_masked_label.tsv` (label disamarkan).

**Label:** `LABELS = ["negative", "neutral", "positive"]`, indeks 0, 1, 2. **[keputusan asisten]** urutan alfabet agar stabil.

**Pembentukan split** (`build_split`, dijalankan sekali di notebook 01):
1. Gabung train + valid = 12.260 baris. Beri `id` 0..N-1 berdasarkan urutan gabungan.
2. Duplikat teks persis: bila labelnya sama, simpan satu; bila labelnya berbeda, buang semuanya. Catat jumlah masing-masing. **[keputusan asisten]**
3. `train_test_split` stratified dua tahap, `random_state=42`: 80% train, lalu sisa dibagi dua sama besar menjadi validation dan test.
4. Simpan `results/split_indices.csv` dengan kolom `id,label,split` (split bernilai train, val, test). Teks tidak disimpan di file ini.
5. `load_split()` membaca berkas mentah dan CSV ini, mengembalikan tiga DataFrame berkolom `id,text,label`.

Semua eksperimen wajib memakai `load_split()`. Dilarang membuat split lain.

## 4. Aturan anti-bocor (wajib dites)
- `tests/test_split.py`: tidak ada `id` atau teks yang muncul di dua split; proporsi label tiap split berbeda < 1 poin persen dari total; jumlah baris sesuai catatan.
- Vocab BiLSTM, bobot kelas, dan statistik apa pun dihitung dari train saja. Tes: membuat vocab lalu memastikan tidak ada token yang hanya muncul di val atau test.
- Test set tidak dipakai untuk early stopping, memilih epoch, atau memilih hyperparameter. Test dihitung sekali setelah model terbaik (menurut validation) dipilih.

## 5. Modul

### 5.1 `normalize.py`
```python
class SlangNormalizer:
    def __init__(self, lexicon_csv: str): ...
    def __call__(self, text: str) -> str: ...
    def stats(self, texts: list[str]) -> dict   # token_total, token_changed, pct_changed, top_mappings
```
- Sumber: `colloquial-indonesian-lexicon.csv` dari Kamus Alay (kolom `slang,formal,In-dictionary,...`; baca dengan pandas karena ada kolom ber-kutip dan berkoma). Simpan salinannya di `data/raw/` (tidak di-commit) dan cek lisensi sebelum redistribusi.
- Pencocokan: token hasil `text.split()` persis (teks sudah lowercase dan berspasi). Ganti hanya bila token ada di kamus dan `formal != slang`.
- Satu slang punya beberapa baris: ambil `formal` yang paling sering. **[keputusan asisten]**
- Token lebih pendek dari 3 karakter dan daftar `SLANG_EXCLUDE` di `src/config.py` tidak diganti. Alasannya: pemetaan mentah Kamus Alay salah untuk banyak token pendek atau ambigu (misalnya `bca`→`baca`, `to`→`tapi`, `in`→`ini`). Daftar dibuat dengan memeriksa 70 pemetaan paling sering di train saja. `SlangNormalizer(..., min_slang_len=1, exclude=())` memberi perilaku mentah untuk perbandingan.
- Jangan ubah token tanda baca atau angka. Jangan melakukan stemming atau menghapus stopword.
- Leksikon eksternal, bukan dipelajari dari data, jadi aman diterapkan sama ke train, val, dan test.
- Keluaran yang dicatat untuk laporan: persen token berubah per split, 20 pemetaan paling sering, dan 20 pemetaan yang menurut Anda keliru.

### 5.2 `vocab.py` (BiLSTM)
- Tokenisasi `split()`. Token khusus `<pad>=0`, `<unk>=1`. Hanya token dengan frekuensi >= 2 di train. Panjang maksimum 128 token (potong di akhir). **[keputusan asisten]**; ganti bila EDA menunjukkan persentil 95 jauh di bawah itu.

### 5.3 `models.py`
- `BiLSTMClassifier(vocab_size, emb_dim=300, hidden=128, layers=1, dropout=0.3, n_classes=3)`: Embedding (padding_idx=0, acak, ikut dilatih) -> BiLSTM dengan `pack_padded_sequence` (agar hasil tidak bergantung pada panjang padding) -> max-pooling atas waktu dengan masking pad -> dropout -> Linear. Embedding tidak diinisialisasi dari pretrained (itu akan mengaburkan perbandingan RQ1).
- `build_indobert(freeze_encoder: bool)`: `AutoModelForSequenceClassification.from_pretrained("indobenchmark/indobert-base-p1", num_labels=3)`. Bila `freeze_encoder`, set `requires_grad=False` untuk semua parameter `bert.*`; hanya `classifier` yang dilatih (E6).

### 5.4 `train.py`
- `set_seed(seed)`: python, numpy, torch (cpu dan cuda). Catat versi torch dan nama GPU di JSON hasil.
- `class_weights(train_labels) -> Tensor`: `w_c = N / (K * n_c)`. Hanya untuk konfigurasi weighted (E2, E5, E7). Konfigurasi CE memakai bobot None.
- `fit(model, loaders, loss_fn, optimizer, scheduler, epochs, patience, device, fp16)`: per epoch hitung macro-F1 validation, simpan state terbaik di memori, stop bila tidak membaik selama `patience`. Kembalikan model terbaik dan riwayat per epoch (loss train, loss val, macro-F1 val). Satu fungsi dipakai BiLSTM dan IndoBERT.

Hyperparameter default **[keputusan asisten]**:

| | BiLSTM | IndoBERT penuh | IndoBERT beku (E6) |
|---|---|---|---|
| Optimizer | Adam, lr 1e-3 | AdamW, lr 2e-5, wd 0,01 | AdamW, lr 1e-3 (hanya head) |
| Batch | 64 | 16 (bila OOM: 8 x akumulasi 2) | 32 |
| Epoch maks | 20, patience 3 | 4, pilih terbaik | 10, patience 3 |
| Scheduler | tidak | linear, warmup 10% | tidak |
| Lain | clip grad 1,0 | fp16, clip grad 1,0 | fp16 |
| max_len | 128 token | persentil 95 token IndoBERT, maks 192 | sama dengan penuh |

Hyperparameter tidak disetel per konfigurasi. Semua konfigurasi dalam satu keluarga memakai nilai yang sama supaya selisihnya berasal dari faktor yang diuji.

### 5.5 `evaluate.py`
```python
def metrics(y_true, y_pred) -> dict      # accuracy, macro_f1, per_class {precision, recall, f1}, confusion_matrix
def bootstrap_diff(y_true, pred_a, pred_b, n=1000, seed=0) -> dict   # mean_diff, ci95_low, ci95_high pada macro-F1
def save_run(path, run: dict) -> None
def load_runs(dir) -> pandas.DataFrame
```
Bootstrap: resample indeks test dengan pengembalian, hitung macro-F1 kedua prediksi pada indeks yang sama, ambil persentil 2,5 dan 97,5 dari selisih.

**Skema `results/runs/<ID>_seed<seed>.json`:**
```json
{
  "id": "E3", "seed": 42,
  "config": {"model": "indobert", "slang_norm": false, "loss": "ce", "freeze": false,
             "lr": 2e-5, "batch": 16, "epochs": 4, "max_len": 128},
  "env": {"torch": "...", "cuda": "...", "gpu": "...", "git_commit": "..."},
  "history": [{"epoch": 1, "train_loss": 0.0, "val_loss": 0.0, "val_macro_f1": 0.0}],
  "best_epoch": 3,
  "val": {"macro_f1": 0.0, "accuracy": 0.0},
  "test": {"macro_f1": 0.0, "accuracy": 0.0, "per_class": {}, "confusion_matrix": [[0]]},
  "test_pred": [0, 1, 2],
  "test_ids": [0, 1, 2],
  "train_seconds": 0.0
}
```
`test_pred` dan `test_ids` wajib ada supaya bootstrap dan analisis kesalahan bisa dilakukan tanpa melatih ulang.

## 6. Notebook dan kriteria selesai

| Notebook | Isi | Selesai bila |
|---|---|---|
| 01_eda_split | distribusi label, panjang teks (kata dan token IndoBERT), contoh slang, dedup, split, cakupan normalisasi | `split_indices.csv` ada, tes anti-bocor lulus, grafik distribusi tersimpan |
| 02_bilstm | E0, E1, E2 x 3 seed | 9 berkas JSON; tiap run memakai `fit()` dan `save_run()` yang sama |
| 03_indobert | E3 sampai E7 x 3 seed | 15 berkas JSON; run IndoBERT penuh muat di GPU 6 GB |
| 04_analysis | tabel mean +- std, bootstrap pasangan kunci, confusion matrix, 30 kesalahan per model | `results/tables/main.csv`, grafik, dan entri jawaban RQ1 sampai RQ3 |

Setiap notebook: tulis sumber data dan kode referensi di sel awal, tampilkan konfigurasi, dan jangan menyimpan hasil yang tidak berasal dari run yang dijalankan.

## 7. Analisis (notebook 04)
1. Tabel utama: E0 sampai E7, macro-F1 dan accuracy (mean +- std atas 3 seed), plus F1 per kelas.
2. Pasangan kunci dengan `bootstrap_diff` pada seed 42 dan, sebagai pengecekan, pada seed lain: E3 vs E0, E4 vs E3, E1 vs E0, E5 vs E3, E2 vs E0, E6 vs E3, E7 vs E3.
3. Confusion matrix E0 dan E3 (seed 42).
4. Analisis kesalahan: ambil 30 prediksi salah acak (seed tetap) untuk E0 dan E3, beri kategori manual: netral tertukar, negasi/sarkasme, sentimen campuran, pengaruh slang, label meragukan. Simpan di `results/tables/error_analysis.csv` dengan kolom `id,model,true,pred,teks,kategori_otomatis,kategori_manual,catatan`. `kategori_otomatis` hanya heuristik kata kunci sebagai bantuan; laporan memakai `kategori_manual` yang diisi setelah membaca tiap kalimat.
5. Normalisasi: untuk kalimat yang prediksinya berubah antara E3 dan E4, tampilkan contoh yang membaik dan yang memburuk.

## 8. Kebutuhan non-fungsional
- Satu run IndoBERT penuh harus selesai di bawah sekitar 20 menit di RTX 4050 6 GB. Bila lebih lama, kecilkan `max_len` atau pakai gradient accumulation, lalu catat.
- Seed tetap 42, 43, 44. Dua run dengan seed sama harus menghasilkan macro-F1 yang selisihnya sangat kecil (tidak harus identik di GPU).
- Jangan commit `data/`, bobot model, atau `.env`. Boleh commit `results/runs/*.json` (kecil) dan tabel.
- Kode harus berjalan dari nol pada venv Python 3.12 dengan `requirements.txt`.

## 9. Pembagian dan antarmuka
- Daffa: `config.py`, `data.py`, `normalize.py`, `vocab.py`, notebook 01 dan 02. Menyerahkan `load_split()` dan `SlangNormalizer` lebih dulu karena dipakai Riziq.
- Jilan: `evaluate.py`, `train.py` bagian `fit()` dan `set_seed()` bersama Riziq, notebook 04. Menyerahkan `metrics()` dan `save_run()` lebih dulu karena dipakai semua run.
- Riziq: `models.py` (IndoBERT), notebook 03.
- Kontrak antar modul hanya yang tertulis di dokumen ini. Mengubah tanda tangan fungsi atau skema JSON harus diumumkan ke dua anggota lain dan dicatat di commit (`feat!:` atau badan commit).

## 10. Definition of done proyek
- 24 berkas JSON di `results/runs/`, semuanya dari kode di repo.
- Tabel di laporan sama dengan `results/tables/main.csv`.
- Semua entri `docs/experiment_log.md` terisi, termasuk yang tidak membaik.
- `docs/SOURCES.md` memuat setiap kode, model, dan lexicon eksternal beserta bagian yang diadaptasi.
- Tiap anggota sudah menjalankan ulang satu eksperimen anggota lain dan hasilnya tercatat.
- Checklist Lampiran A pada PDF ketentuan tercentang.
