# Panduan Penggunaan Aplikasi (Template)

> Ganti bagian bertanda `[...]` setelah dataset dan model final selesai diintegrasikan.

## 1. Informasi Umum
- **Nama Aplikasi:** `[Nama Aplikasi Kelompok]`
- **Metode:** Backpropagation Neural Network (BPNN)
- **Jenis Tugas:** `[Klasifikasi / Regresi]`

## 2. Cara Menjalankan Aplikasi Secara Lokal
1. Buka terminal pada folder root project.
2. Aktifkan virtual environment:
   ```powershell
   .venv\Scripts\Activate.ps1
   ```
3. Jalankan aplikasi:
   ```bash
   streamlit run app/main.py
   ```
4. Buka browser pada alamat yang muncul (default `http://localhost:8501`).

## 3. Cara Menggunakan Fitur Aplikasi
1. **Tab Prediksi / Klasifikasi:**
   - Masukkan nilai seluruh fitur input pada formulir yang tersedia.
   - Klik tombol **Jalankan Prediksi**.
   - Lihat hasil prediksi beserta skor keyakinan (untuk klasifikasi) atau nilai estimasi (untuk regresi).
2. **Tab Informasi Model & Eksperimen:**
   - Menampilkan konfigurasi arsitektur BPNN terbaik (input, hidden layer, aktivasi, learning rate, epoch, batch size, optimizer).
   - Menampilkan tabel dan grafik perbandingan minimal 3 eksperimen.
3. **Tab Dataset & Referensi Fitur:**
   - Menampilkan sumber dataset, jumlah data, pembagian data train/test, dan referensi pendukung untuk setiap fitur.

## 4. Lampiran Screenshot
Simpan screenshot aplikasi ke folder `docs/screenshots/` dan sisipkan pada laporan akhir:
- `01_halaman_prediksi.png`
- `02_hasil_prediksi.png`
- `03_informasi_model_eksperimen.png`
- `04_dataset_referensi_fitur.png`
