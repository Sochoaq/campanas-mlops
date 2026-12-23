"""Pipeline de datos: carga, limpieza y validación de métricas de campañas.

Regla anti-fuga: aquí solo van correcciones que NO aprenden de los datos (formatos, duplicados,
signos, texto). Todo lo que se calcula a partir de los datos (medianas, escalado, codificación)
va dentro del Pipeline de scikit-learn en train.py, que lo aprende solo del entrenamiento.
"""
import logging
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"

MAX_VACIOS_CLICS = 0.05   # más de 5 % de clics vacíos indica un problema en la fuente

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("pipeline")


def load(path_met=DATA / "daily_metrics.csv", path_camp=DATA / "campaigns.csv"):
    met = pd.read_csv(path_met)
    camp = pd.read_csv(path_camp)
    log.info("Cargadas %d filas de métricas y %d campañas", len(met), len(camp))
    return met, camp


def clean(met, camp):
    met = met.drop_duplicates().copy()
    camp = camp.copy()

    iso = pd.to_datetime(met["date"], format="%Y-%m-%d", errors="coerce")
    dmy = pd.to_datetime(met["date"], format="%d/%m/%Y", errors="coerce")
    met["date"] = iso.fillna(dmy)

    met["spend_cop"] = met["spend_cop"].abs()

    # Clics imposibles: se vacían. NO se imputan aquí (sería fuga: la mediana usaría datos de test)
    imposibles = met["clicks"] > met["impressions"]
    met.loc[imposibles, "clicks"] = np.nan
    log.info("Clics imposibles vaciados: %d | clics vacíos en total: %d",
             imposibles.sum(), met["clicks"].isna().sum())

    camp["channel"] = camp["channel"].str.strip().str.title()

    df = met.merge(camp, on="campaign_id", how="left")
    log.info("Limpieza terminada: %d filas", len(df))
    return df


def validate(df):
    errores = []
    if df.duplicated(["campaign_id", "date"]).any():
        errores.append("duplicados por campaña y fecha")
    if (df["spend_cop"] < 0).any():
        errores.append("gasto negativo")
    if (df["clicks"] > df["impressions"]).any():
        errores.append("clics mayores que impresiones")
    if df[["impressions", "spend_cop", "conversions"]].isna().any().any():
        errores.append("nulos en impresiones, gasto o conversiones")
    if df["clicks"].isna().mean() > MAX_VACIOS_CLICS:
        errores.append(f"más de {MAX_VACIOS_CLICS:.0%} de clics vacíos")
    if df["date"].isna().any():
        errores.append("fechas inválidas")
    if df["channel"].isna().any():
        errores.append("campañas sin canal")
    if errores:
        raise ValueError(f"Validación fallida: {errores}")
    log.info("Validación OK")


def main():
    met, camp = load()
    df = clean(met, camp)
    validate(df)
    out = DATA / "metrics_clean.csv"
    df.to_csv(out, index=False)
    log.info("Guardado %s", out)


if __name__ == "__main__":
    main()
