import numpy as np
import pandas as pd
import pytest

from src.train import FEATURES, NUM, PROHIBIDAS, build_model, revisar_fuga


def datos(n, inicio, valor):
    return pd.DataFrame({
        "date": pd.date_range(inicio, periods=n), "channel": "Search", "objective": "conversion",
        "client": "A", "spend_cop": valor, "impressions": valor, "dow": 1, "conversions": 1.0,
    })


def test_imputador_aprende_solo_de_train():
    train = datos(20, "2026-01-01", 100.0)
    train.loc[0, "spend_cop"] = np.nan
    test = datos(20, "2026-03-01", 9999.0)          # valores muy distintos en el "futuro"
    modelo = build_model().fit(train[FEATURES], train["conversions"])
    imp = modelo.named_steps["pre"].named_transformers_["num"]
    assert imp.statistics_[NUM.index("spend_cop")] == 100.0   # no vio los 9999 de test
    test.loc[0, "spend_cop"] = np.nan
    assert np.isfinite(modelo.predict(test[FEATURES])).all()  # predice aunque falten datos


def test_no_usa_variables_prohibidas():
    assert not PROHIBIDAS & set(FEATURES)


def test_revisar_fuga_detecta_fechas_cruzadas():
    with pytest.raises(RuntimeError):
        revisar_fuga(datos(5, "2026-02-01", 1.0), datos(5, "2026-01-30", 1.0))
