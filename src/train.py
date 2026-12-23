"""Entrena el modelo de conversiones esperables (dado el gasto y las impresiones del día) y lo guarda.

Uso: detectar fallas de medición y evaluar rendimiento frente a lo esperable para el volumen
entregado. No es un pronóstico del día siguiente: las impresiones reales se conocen al terminar
el día (ver README, "Limitación conocida").

Anti-fuga:
- Split por fecha: se entrena con el pasado y se evalúa con el futuro.
- La imputación y la codificación viven dentro del Pipeline: se aprenden solo con train
  y se guardan junto al modelo, así producción transforma igual que el entrenamiento.
- No se usan clicks ni conversions del día como variables: son resultado, no volumen entregado.
"""
import json
import logging
from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
MODELS = ROOT / "models"

CAT = ["channel", "objective", "client"]
NUM = ["spend_cop", "impressions", "dow"]
FEATURES = CAT + NUM
TARGET = "conversions"
PROHIBIDAS = {"clicks", "conversions", "ctr", "cvr", "cpa"}   # se conocen solo después del día
CORTE = "2026-11-01"

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("train")


def build_model():
    pre = ColumnTransformer([
        ("num", SimpleImputer(strategy="median"), NUM),
        ("cat", Pipeline([
            ("imp", SimpleImputer(strategy="most_frequent")),
            ("ohe", OneHotEncoder(handle_unknown="ignore")),
        ]), CAT),
    ])
    return Pipeline(
        [("pre", pre), ("rf", RandomForestRegressor(
            n_estimators=100, max_depth=12, min_samples_leaf=3, random_state=42, n_jobs=-1
        ))]
    )


def revisar_fuga(train, test):
    """Falla si hay señales de fuga de datos antes de entrenar."""
    if train["date"].max() >= test["date"].min():
        raise RuntimeError("Fuga: el entrenamiento tiene fechas iguales o posteriores al test")
    if PROHIBIDAS & set(FEATURES):
        raise RuntimeError(f"Fuga: variables que no se conocen al predecir: {PROHIBIDAS & set(FEATURES)}")
    log.info("Sin fuga: train hasta %s, test desde %s", train["date"].max().date(), test["date"].min().date())


def metricas(y, p):
    return {
        "MAE": round(float(mean_absolute_error(y, p)), 3),
        "RMSE": round(float(mean_squared_error(y, p) ** 0.5), 3),
        "R2": round(float(r2_score(y, p)), 3),
    }


def main():
    df = pd.read_csv(DATA / "metrics_clean.csv", parse_dates=["date"])
    df["dow"] = df["date"].dt.dayofweek

    train = df[df["date"] < CORTE]
    test = df[df["date"] >= CORTE]
    revisar_fuga(train, test)

    base = train.groupby("campaign_id")[TARGET].mean()
    pred_base = test["campaign_id"].map(base).fillna(train[TARGET].mean())

    model = build_model()
    model.fit(train[FEATURES], train[TARGET])
    pred = model.predict(test[FEATURES])

    resultado = {"baseline": metricas(test[TARGET], pred_base), "modelo": metricas(test[TARGET], pred)}
    log.info("Resultados: %s", resultado)

    if resultado["modelo"]["MAE"] >= resultado["baseline"]["MAE"]:
        raise RuntimeError("El modelo no le gana al baseline: no se guarda")

    # Evaluación honesta hecha. La versión final se reentrena con todo el histórico
    # (en producción no hay "test": se usan todos los datos disponibles a la fecha)
    model.fit(df[FEATURES], df[TARGET])
    MODELS.mkdir(exist_ok=True)
    joblib.dump(model, MODELS / "model_conversions.joblib", compress=3)
    (MODELS / "metrics.json").write_text(json.dumps(resultado, indent=2))
    log.info("Modelo guardado en %s", MODELS / "model_conversions.joblib")


if __name__ == "__main__":
    main()
