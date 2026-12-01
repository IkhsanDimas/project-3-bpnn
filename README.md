# Project 3 Data Science — Aplikasi Prediksi/Klasifikasi Berbasis BPNN

Repository kelompok untuk **Tugas Project 3 Mata Kuliah Data Sains**: pengembangan model **Backpropagation Neural Network (BPNN)** beserta aplikasi sederhana menggunakan **Streamlit**.

---

## Pembagian Anggota, Branch, dan Folder Kerja

Setiap anggota bekerja di **branch** dan **folder** masing-masing agar tidak terjadi konflik saat mengembangkan fitur secara paralel:

| Anggota | Peran | Branch Git | Folder Tanggung Jawab | Output Utama |
| :--- | :--- | :--- | :--- | :--- |
| **Orang 1** | Ketua & Data Research | `org1` | `data/raw/` | Dataset mentah, daftar fitur & target, referensi jurnal tiap fitur, deskripsi masalah |
| **Orang 2** | Data Processing | `org2` | `src/preprocessing/`, `data/processed/` | Script preprocessing, dataset bersih & split train/test, `artifacts/preprocessor.joblib` |
| **Orang 3** | Model BPNN & Eksperimen | `org3` | `src/modeling/` | Script BPNN, minimal 3 eksperimen, `artifacts/best_model.joblib`, `artifacts/experiments_summary.json` |
| **Orang 4** | Aplikasi & Dokumentasi | `org4` | `app/`, `docs/` | Aplikasi Streamlit, integrasi model, screenshot, dokumentasi penggunaan, outline slide |

> **Catatan penting:** File penghubung antar anggota disimpan di folder `artifacts/`. Baca aturan formatnya di [artifacts/README.md](artifacts/README.md).

---

## Panduan Setup untuk Anggota Kelompok

### 1. Clone Repository (Sekali di Awal)
```bash
git clone <URL_REPO_GITHUB>
cd <NAMA_FOLDER_REPO>
```

### 2. Siapkan Virtual Environment & Install Library
**Windows (PowerShell):**
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

**macOS / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 3. Pindah ke Branch Masing-masing Sebelum Mulai Kerja
Pilih **satu** perintah sesuai peranmu:
```bash
# Orang 1
git checkout org1

# Orang 2
git checkout org2

# Orang 3
git checkout org3

# Orang 4
git checkout org4
```

### 4. Menyimpan & Mengirim Pekerjaan ke GitHub
Pastikan kamu sedang berada di branch milikmu (`git branch` untuk mengecek), lalu jalankan:
```bash
git status
git add .
git commit -m "isi pesan singkat perubahanmu"
git push origin <nama_branch_kamu>
```
Contoh untuk Orang 2:
```bash
git push origin org2
```

---

## Menjalankan Aplikasi (Streamlit)

Dari root folder repository (pastikan virtual environment aktif):
```bash
streamlit run app/main.py
```

Selama model final dan preprocessor dari Orang 2 & Orang 3 belum tersedia di `artifacts/`, aplikasi otomatis berjalan dalam **Mode Simulasi (Dummy Model)** menggunakan konfigurasi contoh di `artifacts/features_config.json`.

---

## Alur Penggabungan (Untuk Orang 4 / Koordinator Integrasi)

1. **Sinkronisasi Tengah Jalan (Hari 3 — setelah Orang 1 & 2 selesai):**
   Gabungkan `org1` dan `org2` ke `main` agar Orang 3 dapat langsung mengambil dataset bersih:
   ```bash
   git checkout main
   git pull origin main
   git merge org1
   git merge org2
   git push origin main
   ```
   Setelah itu, Orang 3 dan Orang 4 menarik pembaruan dari `main` ke branch masing-masing:
   ```bash
   git checkout org3
   git merge main
   ```

2. **Integrasi Akhir (Hari 5–6 — setelah Orang 3 & 4 selesai):**
   ```bash
   git checkout main
   git merge org3
   git merge org4
   # Uji aplikasi end-to-end dengan model & data asli
   streamlit run app/main.py
   git push origin main
   ```

3. **Pembersihan Branch Sementara (Opsional setelah semua final):**
   ```bash
   # Hapus branch lokal
   git branch -d org1 org2 org3 org4

   # Hapus branch di GitHub
   git push origin --delete org1 org2 org3 org4
   ```
