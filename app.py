from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel
from pathlib import Path
from inference import predict_air_quality

app = FastAPI(title="API Prediksi Kualitas Udara Ruangan")

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"

if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


class AirQualityInput(BaseModel):
    ruangan: str
    suhu: float
    kelembaban: float
    co2: float
    jenis_ruangan: str


@app.get("/")
def read_root():
    index_file = STATIC_DIR / "index.html"
    if index_file.exists():
        return FileResponse(index_file)
    return {"message": "Server Prediksi Kualitas Udara Ruangan Aktif!"}


@app.post("/predict")
def predict(data: AirQualityInput):
    result = predict_air_quality(data.model_dump())
    return result