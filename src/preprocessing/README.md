# Area Kerja Orang 2 (`branch: org2`) — Script Preprocessing

Letakkan script Python (`.py`) atau Jupyter Notebook (`.ipynb`) preprocessing di folder ini.

## Yang Wajib Dilakukan
1. Data cleaning (missing value, duplikasi data, penanganan outlier jika perlu).
2. Encoding fitur kategorikal & normalisasi/standardisasi fitur numerik.
3. Pembagian data training & testing (misal `80%` train – `20%` test atau `70%` train – `15%` val – `15%` test).
4. Simpan dataset hasil ke `data/processed/`.
5. **Wajib simpan objek preprocessing yang sudah di-`fit` pada data training** ke `artifacts/preprocessor.joblib`:

```python
import joblib
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

# Pastikan urutan fitur sesuai dengan artifacts/features_config.json
joblib.dump(preprocessor, "artifacts/preprocessor.joblib")
```

Dengan menyimpan `preprocessor.joblib`, aplikasi Streamlit akan menormalisasi input pengguna secara identik dengan data training.
