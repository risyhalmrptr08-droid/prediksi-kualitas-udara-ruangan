import json
import os
import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

# 1. Baca dataset
df = pd.read_csv("dataset_udara_ruangan_jadwal.csv")
print("Kolom dataset:", list(df.columns))
print("Jumlah data:", len(df))

# Sesuaikan nama kolom target (kolom terakhir biasanya label/target)
target_col = df.columns[-1]
feature_cols = [c for c in df.columns if c != target_col]

X = df[feature_cols]
y = df[target_col]

# Pisahkan kolom numerik dan kategorikal
cat_cols = X.select_dtypes(include=["object", "category"]).columns.tolist()
num_cols = [c for c in feature_cols if c not in cat_cols]

# 2. Buat pipeline preprocessing + Random Forest
preprocessor = ColumnTransformer(
    transformers=[
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
        ("num", "passthrough", num_cols),
    ]
)

model = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("classifier", RandomForestClassifier(n_estimators=100, random_state=42)),
    ]
)

# 3. Bagi data latih & uji, lalu latih model
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
model.fit(X_train, y_train)

# 4. Evaluasi akurasi
y_pred = model.predict(X_test)
acc = accuracy_score(y_test, y_pred)
print(f"\nAkurasi Model: {acc * 100:.2f}%")
print("\nLaporan Klasifikasi:")
print(classification_report(y_test, y_pred))

# 5. Simpan model dan metadata ke folder models/
os.makedirs("models", exist_ok=True)
model_path = "models/model_udara_v1.joblib"
joblib.dump(model, model_path)

metadata = {
    "model_version": "v1",
    "algorithm": "RandomForestClassifier",
    "accuracy": round(float(acc), 4),
    "features": feature_cols,
    "numeric_features": num_cols,
    "categorical_features": cat_cols,
    "target": target_col,
    "classes": [str(c) for c in model.classes_],
    "versions": {
        "scikit-learn": sklearn.__version__,
        "pandas": pd.__version__,
        "numpy": np.__version__,
        "joblib": joblib.__version__,
    },
}

with open("models/metadata_v1.json", "w", encoding="utf-8") as f:
    json.dump(metadata, f, indent=2, ensure_ascii=False)

with open("models/requirements_deploy.txt", "w", encoding="utf-8") as f:
    f.write(
        f"scikit-learn=={sklearn.__version__}\n"
        f"pandas=={pd.__version__}\n"
        f"numpy=={np.__version__}\n"
        f"joblib=={joblib.__version__}\n"
    )

print("\nSelesai! File model berhasil disimpan di folder models/")