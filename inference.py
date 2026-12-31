import joblib
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "model_udara_v1.joblib"

model = joblib.load(MODEL_PATH)

def predict_air_quality(data: dict) -> dict:
    df = pd.DataFrame([{
        "ruangan": data["ruangan"],
        "suhu": float(data["suhu"]),
        "kelembaban": float(data["kelembaban"]),
        "co2": float(data["co2"]),
        "jenis_ruangan": data["jenis_ruangan"],
    }])

    prediction = model.predict(df)[0]
    probabilities = model.predict_proba(df)[0]
    classes = [str(c) for c in model.classes_]
    prob_dict = {cls: round(float(prob), 4) for cls, prob in zip(classes, probabilities)}

    return {
        "prediksi": str(prediction),
        "probabilitas": prob_dict,
    }