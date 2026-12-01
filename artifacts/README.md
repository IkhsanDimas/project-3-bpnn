# Kontrak Integrasi `artifacts/` (Jembatan Orang 1, 2, 3, dan 4)

Folder `artifacts/` berisi file penghubung antara tahap riset data, preprocessing, pemodelan BPNN, dan aplikasi Streamlit. Dengan menyepakati format file di bawah ini, **Orang 4 dapat langsung membangun aplikasi sejak Hari 1** dan otomatis terhubung saat Orang 1–3 menyelesaikan bagiannya.

---

## Daftar File di `artifacts/`

| File | Pembuat | Status Awal | Kegunaan di Aplikasi |
| :--- | :--- | :--- | :--- |
| `features_config.json` | Orang 1 & Orang 4 | Template contoh | Mengatur form input dinamis, metadata masalah, sumber dataset, target, dan referensi tiap fitur |
| `preprocessor.joblib` | Orang 2 | Belum ada (opsional hingga Hari 3) | Menyimpan objek `StandardScaler` / `MinMaxScaler` / `ColumnTransformer` yang sudah di-`fit` pada data training |
| `best_model.joblib` | Orang 3 | Belum ada (opsional hingga Hari 4–5) | Menyimpan model BPNN terbaik (mis. `MLPClassifier` atau `MLPRegressor` dari `scikit-learn`) |
| `experiments_summary.json` | Orang 3 | Template contoh | Menyimpan detail arsitektur BPNN terbaik dan tabel hasil minimal 3 eksperimen |

---

## Catatan Penting untuk Orang 2 (`preprocessor.joblib`)
Saat memproses data training, **jangan hanya mengekspor CSV bersih**. Simpan juga objek scaler/encoder-nya agar input baru dari pengguna di aplikasi melewati transformasi yang identik:

```python
import joblib

# Contoh jika memakai StandardScaler / ColumnTransformer dari scikit-learn
joblib.dump(preprocessor, "artifacts/preprocessor.joblib")
```

> Pastikan urutan kolom fitur saat `fit(X_train)` sama persis dengan urutan `name` di `artifacts/features_config.json`.

---

## Catatan Penting untuk Orang 3 (`best_model.joblib` & `experiments_summary.json`)
1. Simpan model BPNN terbaik (misal `MLPClassifier` atau `MLPRegressor`):
   ```python
   import joblib

   joblib.dump(best_model, "artifacts/best_model.joblib")
   ```
2. Perbarui isi `artifacts/experiments_summary.json` dengan konfigurasi arsitektur final dan minimal 3 hasil eksperimen (lihat struktur yang sudah tersedia di `artifacts/experiments_summary.json`).
3. Jika memilih framework lain (misalnya TensorFlow/Keras `.keras` atau PyTorch `.pt`), koordinasikan dengan Orang 4 agar `app/predictor.py` disesuaikan.

---

## Cara Menghapus Data Contoh Sebelum Pengumpulan
File `features_config.json` dan `experiments_summary.json` saat ini berisi data contoh bertanda `[CONTOH/DUMMY]` (`"is_dummy": true`). Saat dataset dan model asli sudah siap, ubah nilainya sesuai hasil asli dan set `"is_dummy": false`.
