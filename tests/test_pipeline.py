import pandas as pd
import pytest

from src.pipeline import clean, validate


def fila(**cambios):
    base = {
        "campaign_id": "C1", "date": pd.Timestamp("2026-11-01"), "impressions": 100,
        "clicks": 5, "spend_cop": 1000, "conversions": 1, "channel": "Search",
    }
    base.update(cambios)
    return pd.DataFrame([base])


def test_validacion_ok():
    validate(fila())


def test_detecta_gasto_negativo():
    with pytest.raises(ValueError):
        validate(fila(spend_cop=-10))


def test_detecta_clics_mayores_que_impresiones():
    with pytest.raises(ValueError):
        validate(fila(clicks=500))


def test_clean_unifica_fechas_y_canal():
    met = pd.DataFrame({
        "campaign_id": ["C1", "C1"], "date": ["2026-11-01", "02/11/2026"],
        "impressions": [100, 100], "clicks": [5, 6], "spend_cop": [-1000, 1000], "conversions": [1, 1],
    })
    camp = pd.DataFrame({"campaign_id": ["C1"], "channel": ["SOCIAL "]})
    df = clean(met, camp)
    assert df["date"].notna().all()
    assert (df["spend_cop"] >= 0).all()
    assert df["channel"].iloc[0] == "Social"


def test_clean_no_imputa_clics():
    """La limpieza vacía los clics imposibles pero NO los rellena (eso es del Pipeline)."""
    met = pd.DataFrame({
        "campaign_id": ["C1"] * 3, "date": ["2026-11-01", "2026-11-02", "2026-11-03"],
        "impressions": [100, 100, 100], "clicks": [5, 500, None], "spend_cop": [1, 1, 1],
        "conversions": [1, 1, 1],
    })
    df = clean(met, pd.DataFrame({"campaign_id": ["C1"], "channel": ["Search"]}))
    assert df["clicks"].isna().sum() == 2


def test_validacion_falla_con_demasiados_clics_vacios():
    df = pd.concat([fila(date=pd.Timestamp("2026-11-01") + pd.Timedelta(days=i), clicks=None)
                    for i in range(10)])
    with pytest.raises(ValueError):
        validate(df)
