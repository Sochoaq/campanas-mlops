"""API del modelo de conversiones."""
from pathlib import Path

import joblib
import pandas as pd
from flask import Flask, jsonify, request

from src.train import FEATURES, NUM

MODEL_PATH = Path(__file__).resolve().parent / "models" / "model_conversions.joblib"

app = Flask(__name__)
model = joblib.load(MODEL_PATH)


@app.get("/health")
def health():
    return jsonify({"status": "ok"})


@app.post("/predict")
def predict():
    data = request.get_json(silent=True)
    if data is None:
        return jsonify({"error": "El cuerpo debe ser JSON"}), 400
    faltantes = [f for f in FEATURES if f not in data]
    if faltantes:
        return jsonify({"error": f"Faltan campos: {faltantes}"}), 400
    X = pd.DataFrame([data])[FEATURES]
    for c in NUM:                                   # null se acepta: el Pipeline lo imputa
        X[c] = pd.to_numeric(X[c], errors="coerce")
        if X[c].isna().any() and data[c] is not None:
            return jsonify({"error": f"'{c}' debe ser numérico o null"}), 400
    return jsonify({"conversions": round(float(model.predict(X)[0]), 2)})
