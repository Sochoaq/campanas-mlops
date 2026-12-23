from app import app

EJEMPLO = {
    "channel": "Search", "objective": "conversion", "client": "RetailMax",
    "spend_cop": 1500000, "impressions": 120000, "dow": 2,
}


def test_health():
    r = app.test_client().get("/health")
    assert r.status_code == 200


def test_predict():
    r = app.test_client().post("/predict", json=EJEMPLO)
    assert r.status_code == 200
    assert r.get_json()["conversions"] >= 0


def test_predict_campo_faltante():
    datos = dict(EJEMPLO)
    datos.pop("channel")
    r = app.test_client().post("/predict", json=datos)
    assert r.status_code == 400


def test_predict_acepta_null_y_lo_imputa():
    datos = dict(EJEMPLO, spend_cop=None)
    r = app.test_client().post("/predict", json=datos)
    assert r.status_code == 200


def test_predict_rechaza_texto_en_numero():
    datos = dict(EJEMPLO, spend_cop="mucho")
    r = app.test_client().post("/predict", json=datos)
    assert r.status_code == 400
