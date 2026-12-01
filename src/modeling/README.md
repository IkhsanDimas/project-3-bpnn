# Area Kerja Orang 3 (`branch: org3`) — Model BPNN & Eksperimen

Letakkan script Python (`.py`) atau Jupyter Notebook (`.ipynb`) pelatihan dan evaluasi model Backpropagation Neural Network (BPNN) di folder ini.

## Yang Wajib Dilakukan
1. Bangun model BPNN (misalnya dengan `MLPClassifier` / `MLPRegressor` dari `scikit-learn` atau framework Neural Network lain).
2. Jalankan **minimal 3 eksperimen konfigurasi** berbeda (variasikan hidden layer/neuron, fungsi aktivasi, learning rate, epoch, batch size, optimizer).
3. Evaluasi dan bandingkan semua eksperimen:
   - **Klasifikasi:** Accuracy, Precision, Recall, F1-Score, Confusion Matrix.
   - **Regresi:** MAE, MSE, RMSE, R², MAPE (jika sesuai).
4. Simpan model terbaik ke `artifacts/best_model.joblib`:
   ```python
   import joblib
   joblib.dump(best_model, "artifacts/best_model.joblib")
   ```
5. Perbarui `artifacts/experiments_summary.json` dengan spesifikasi arsitektur terbaik dan tabel hasil 3+ eksperimen agar otomatis tampil di aplikasi.
