import io, sys
import numpy as np
import pandas as pd
import pytest
import os
RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(RAIZ, "src"))
from limpiador import leer, limpiar, exportar

PRAC = os.path.join(RAIZ, "data") + "/"

def L(df, **k):
    return limpiar(df, mostrar=False, **k)

def probs(rep):
    return " || ".join(rep["problema"].astype(str))

# --- datos de práctica: los 6 errores ---------------------------------------------------
def test_practica_metricas():
    met = pd.read_csv(PRAC + "daily_metrics.csv")
    l, r = L(met, reglas=["clicks <= impressions"], claves=["campaign_id", "date"],
             columnas_no_negativas=["spend_cop"], grupo="campaign_id")
    assert len(l) == 4767                                           # 25 duplicados
    assert str(l["date"].dtype).startswith("datetime") and l["date"].isna().sum() == 0
    assert (r.problema == "fila duplicada exacta").sum() == 25
    assert (r.problema == "valor negativo inesperado").sum() == 15
    assert (r.problema == "no cumple regla: clicks <= impressions").sum() == 5
    assert (r.problema == "valor vacío").sum() == 30 and l["clicks"].isna().sum() == 0   # imputados
    # fechas ambiguas resueltas como día/mes (formato que más filas explica)
    orig = pd.read_csv(PRAC + "daily_metrics.csv")
    ref = pd.to_datetime(orig["date"], format="%Y-%m-%d", errors="coerce").fillna(
          pd.to_datetime(orig["date"], format="%d/%m/%Y", errors="coerce"))
    assert (l["date"] == ref.loc[l.index]).all()

def test_practica_campanas():
    camp = pd.read_csv(PRAC + "campaigns.csv")
    l, r = L(camp)
    assert sorted(l["channel"].unique()) == ["Display", "Search", "Social", "Video"]
    assert str(l["start_date"].dtype).startswith("datetime")

def test_lectura_como_texto_y_mismo_resultado():
    l, _ = L(leer(PRAC + "daily_metrics.csv"), grupo="campaign_id")
    assert len(l) == 4767 and pd.api.types.is_numeric_dtype(l["impressions"])

# --- casos difíciles ------------------------------------------------------------------------
def test_ceros_a_la_izquierda_se_conservan():
    df = pd.DataFrame({"nit": ["0012345", "0098765", "1234567"], "codigo_postal": ["050001", "110111", "760001"],
                       "valor": ["1", "2", "3"]})
    l, r = L(df)
    assert l["nit"].tolist() == ["0012345", "0098765", "1234567"]
    assert l["codigo_postal"].iloc[0] == "050001"
    assert pd.api.types.is_numeric_dtype(l["valor"])

def test_numeros_formato_colombiano_y_us():
    co = pd.DataFrame({"v": ["1.234", "12.345,50", "$ 2.000.000", "300", "(1.500)", "15%"]})
    l, _ = L(co)
    assert l["v"].tolist() == [1234, 12345.5, 2000000, 300, -1500, 0.15]
    us = pd.DataFrame({"v": ["1,234", "12,345.50", "2,000,000", "300", "0.25"]})
    l, _ = L(us)
    assert l["v"].tolist() == [1234, 12345.5, 2000000, 300, 0.25]

def test_fecha_excel_serial():
    df = pd.DataFrame({"fecha": [45291, 45292, 45300], "x": [1, 2, 3]})
    l, _ = L(df)
    assert l["fecha"].iloc[0] == pd.Timestamp("2023-12-31")

def test_fecha_imposible_y_futura():
    df = pd.DataFrame({"fecha": ["2026-01-01", "31/13/2026", "2099-01-01", "2026-02-02", "2026-03-03"]})
    l, r = L(df)
    assert "fecha imposible" in probs(r) and "fuera de rango" in probs(r)

def test_invisibles_espacios_y_vacios_falsos():
    df = pd.DataFrame({"n": range(7), "ciudad": ["Bogotá\xa0", "\u200bBogotá", " bogota ", "#N/A", "N/A", "Cali", "  "]})
    l, r = L(df, imputar="no")
    assert set(l["ciudad"].dropna()) == {"Bogotá", "Cali"}
    assert l["ciudad"].isna().sum() == 3

def test_nombres_de_columna():
    df = pd.DataFrame([[1, 2, 3, 4]], columns=["\ufeffNombre Cliente ", "Ventas $", "ventas", "Unnamed: 3"])
    l, r = L(df)
    assert list(l.columns[:-1]) == ["nombre_cliente", "ventas", "ventas_2", "sin_nombre_3"]

def test_booleanos():
    df = pd.DataFrame({"activo": ["Sí", "no", "SI", "No", None]})
    l, _ = L(df)
    assert l["activo"].dtype == "boolean" and l["activo"].iloc[0] == True

def test_duplicados_indican_origen():
    df = pd.DataFrame({"a": [1, 2, 1, 1], "b": ["x", "y", "x", "x"]})
    l, r = L(df)
    d = r[r.problema == "fila duplicada exacta"]
    assert len(l) == 2 and set(d["fila"]) == {2, 3} and set(d["valor_original"]) == {"copia de la fila 0"}

def test_fila_total_eliminada():
    df = pd.DataFrame({"cliente": ["A", "B", "Total"], "ventas": [10, 20, 30]})
    l, r = L(df)
    assert len(l) == 2 and "totales" in probs(r)

def test_codigo_de_vacio_y_negativos_y_atipicos():
    v = list(np.random.default_rng(0).integers(100, 200, 50)) + [-999, -999, -999, 5000]
    l, r = L(pd.DataFrame({"n": range(len(v)), "x": v}))
    t = probs(r)
    assert "código de vacío (-999)" in t and "atípico" in t
    assert l["x"].isna().sum() == 0                     # -999 vaciado y luego rellenado
    w = v[:-4] + [-5, 120]
    l, r = L(pd.DataFrame({"n": range(len(w)), "x": w}))
    assert "negativo" in probs(r)

def test_reglas_texto_funcion_y_con_vacios():
    df = pd.DataFrame({"a": [1, 5, np.nan, 2], "b": [2, 3, 1, 3]})
    l, r = L(df, reglas=["a <= b", lambda d: d["b"] > 0], imputar="no")
    assert (r.problema == "no cumple regla: a <= b").sum() == 1
    assert "no evaluables por vacíos" in probs(r)
    l, r = L(df, reglas=["columna_que_no_existe > 1"])
    assert "no se pudo evaluar" in probs(r)

def test_imputacion_por_grupo_y_umbral():
    df = pd.DataFrame({"n": range(10), "g": ["a"] * 5 + ["b"] * 5,
                       "v": [10, 10, 10, 10, np.nan, 100, 100, 100, 100, np.nan],
                       "casi": [np.nan] * 6 + [1, 2, 3, 4]})
    l, r = L(df, grupo="g")
    assert l["v"].tolist()[4] == 10 and l["v"].tolist()[9] == 100
    assert l["casi"].isna().sum() == 6 and "demasiados para imputar" in probs(r)

def test_texto_mezclado_y_columna_categoria():
    df = pd.DataFrame({"canal": pd.Categorical(["Search", "search", "SOCIAL ", "Social", "Social"])})
    l, _ = L(df)
    assert sorted(l["canal"].unique()) == ["Search", "Social"]

def test_columnas_y_filas_vacias_y_constantes_identicas():
    df = pd.DataFrame({"a": [1, 2, None], "b": [1, 2, None], "vacia": [None] * 3, "k": [7, 7, None]})
    l, r = L(df)
    t = probs(r)
    assert "vacia" not in l.columns and "contenido idéntico" in t and len(l) == 2

def test_idempotente():
    met = pd.read_csv(PRAC + "daily_metrics.csv")
    l1, _ = L(met, grupo="campaign_id")
    l2, r2 = L(l1, grupo="campaign_id")
    assert r2["accion"].str.startswith("corregido").sum() == 0
    pd.testing.assert_frame_equal(l1.drop(columns="_problemas"), l2.drop(columns="_problemas"))

def test_no_modifica_el_original():
    met = pd.read_csv(PRAC + "daily_metrics.csv")
    copia = met.copy()
    L(met)
    pd.testing.assert_frame_equal(met, copia)

def test_csv_con_punto_y_coma_y_latin1(tmp_path):
    p = tmp_path / "x.csv"
    p.write_bytes("Ciudad;Valor;Código\nMedellín;1.500,5;007\nBogotá;2.000;008\n".encode("latin-1"))
    df = leer(str(p))
    l, _ = L(df)
    assert l["ciudad"].tolist() == ["Medellín", "Bogotá"] and l["valor"].tolist() == [1500.5, 2000]
    assert l["codigo"].tolist() == ["007", "008"]

def test_excel_y_exportar(tmp_path):
    p = tmp_path / "x.xlsx"
    pd.DataFrame({"id": ["001", "002"], "v": ["1", None]}).to_excel(p, index=False)
    l, r = L(leer(str(p)))
    arch = exportar(l, r, str(tmp_path / "x"))
    assert l["id"].tolist() == ["001", "002"] and len(arch) == 3

def test_preguntar_enter_acepta(monkeypatch):
    monkeypatch.setattr("builtins.input", lambda *_: "")
    df = pd.DataFrame({"v": [1.0, 2.0, np.nan, 4.0]})
    l, _ = limpiar(df, imputar="preguntar", mostrar=False)
    assert l["v"].isna().sum() == 0

def test_tabla_vacia_y_parametro_malo():
    l, r = L(pd.DataFrame({"a": [], "b": []}))
    assert len(l) == 0
    with pytest.raises(TypeError):
        limpiar(pd.DataFrame({"a": [1]}), parametro_inventado=1)

def test_rendimiento_un_millon():
    import time
    n = 1_000_000
    rng = np.random.default_rng(1)
    df = pd.DataFrame({"id": rng.integers(0, 500, n).astype(str), "fecha": ["2026-01-01"] * n,
                       "v": rng.normal(100, 10, n), "canal": rng.choice(["Search", "search", "Social"], n)})
    t = time.perf_counter()
    l, r = L(df, grupo="id")
    seg = time.perf_counter() - t
    print("1M filas:", round(seg, 1), "s")
    assert seg < 60


def test_rellenar_valor_fijo():
    met = pd.read_csv(PRAC + "daily_metrics.csv")
    l, r = L(met, grupo="campaign_id", rellenar={"clicks": 0, "no_existe": 1})
    vac = r[(r.columna == "clicks") & (r.problema == "valor vacío")]
    assert len(vac) == 30 and (vac.valor_nuevo == 0).all()
    assert l["clicks"].isna().sum() == 0 and (l.loc[vac.fila, "clicks"] == 0).all()
    assert "rellenar: la columna no existe" in probs(r)


def _con_respuestas(monkeypatch, respuestas):
    it = iter(respuestas)
    monkeypatch.setattr("builtins.input", lambda *_: next(it))

def test_menu_elige_opciones_y_devuelve_decisiones(monkeypatch):
    met = pd.read_csv(PRAC + "daily_metrics.csv")
    # orden: fecha ambigua, atípicos clicks, negativos spend_cop, atípicos conversions, vacíos clicks, regla
    _con_respuestas(monkeypatch, ["dia_mes", "", "", "2", "", "cero", "eliminar"])
    l, r = limpiar(met, modo="preguntar", grupo="campaign_id", columnas_no_negativas=["spend_cop"],
                   reglas=["clicks <= impressions"], mostrar=False)
    d = r.attrs["decisiones"]
    assert d["fecha:date"] == "dia_mes" and d["negativos:spend_cop"] == "absoluto"
    assert d["vacios:clicks"] == "cero" and d["regla:clicks <= impressions"] == "eliminar"
    assert (l["spend_cop"] >= 0).all() and l["clicks"].isna().sum() == 0
    assert (l["clicks"] <= l["impressions"]).all()
    # repetir sin preguntas con las decisiones guardadas
    monkeypatch.setattr("builtins.input", lambda *_: pytest.fail("no debía preguntar"))
    l2, _ = limpiar(met, decisiones=d, grupo="campaign_id", columnas_no_negativas=["spend_cop"],
                    reglas=["clicks <= impressions"], mostrar=False)
    pd.testing.assert_frame_equal(l, l2)

def test_regla_vaciar_y_rellenar():
    met = pd.read_csv(PRAC + "daily_metrics.csv")
    l, r = L(met, grupo="campaign_id", reglas=["clicks <= impressions"],
             decisiones={"regla:clicks <= impressions": "vaciar_clicks"})
    assert (l["clicks"] <= l["impressions"]).sum() + (r.problema.str.contains("aún después")).sum() == len(l)
    assert "vaciado y rellenado" in " ".join(r.accion)

def test_opcion_invalida_usa_recomendada():
    df = pd.DataFrame({"n": range(5), "v": [1.0, np.nan, 3.0, 4.0, 5.0]})
    l, r = L(df, decisiones={"vacios:v": "inventada"})
    assert l["v"].isna().sum() == 0 and "no válida" in probs(r)

def test_fecha_mes_dia_y_clave_primera_y_recortar():
    df = pd.DataFrame({"fecha": ["03/04/2026", "13/04/2026", "2026-04-05", "2026-04-06", "2026-04-07"]})
    l, _ = L(df, decisiones={"fecha:fecha": "mes_dia"})
    assert l["fecha"].iloc[0] == pd.Timestamp("2026-03-04")
    df = pd.DataFrame({"id": ["a", "a", "b"], "v": [1, 2, 3]})
    l, _ = L(df, claves=["id"], decisiones={"clave:id": "primera"})
    assert l["v"].tolist() == [1, 3]
    v = [100, 104, 103, 108, 101, 107, 102, 109, 105, 106, 104, 103, 100, 108, 107, 101, 109, 102, 105, 106, 10_000]
    l, _ = L(pd.DataFrame({"n": range(21), "x": v}), decisiones={"atipicos:x": "recortar"})
    assert l["x"].max() < 10_000

def test_valor_escrito_en_menu(monkeypatch):
    _con_respuestas(monkeypatch, ["valor", "7"])
    df = pd.DataFrame({"n": range(4), "v": [1.0, np.nan, 3.0, 4.0]})
    l, r = limpiar(df, modo="preguntar", mostrar=False)
    assert l["v"].tolist()[1] == 7 and r.attrs["decisiones"]["vacios:v"] == "valor=7"


# --- regresiones de la revisión senior: cada caso reproducía un error real ----------------
def test_C1_id_numerico_no_se_imputa():
    l, r = L(pd.DataFrame({"user_id": [101, 102, None, 104, 105], "v": [1, 2, 3, 4, 5]}))
    assert pd.isna(l["user_id"].iloc[2]) and "no se imputa" in probs(r)
    ids = pd.DataFrame({"n": [float(i) for i in range(30)] , "v": range(30)})
    ids.loc[5, "n"] = np.nan
    l, _ = L(ids)
    assert pd.isna(l["n"].iloc[5])

def test_C2_no_convierte_a_fecha_por_subcadena():
    df = pd.DataFrame({"media_spend": [25000, 31000, 45999, 60000], "time_on_site": [21000, 30000, 40000, 50000]})
    l, _ = L(df)
    assert pd.api.types.is_numeric_dtype(l["media_spend"]) and pd.api.types.is_numeric_dtype(l["time_on_site"])

def test_C3_separadores_mezclados_no_se_adivinan():
    # mayoría con punto decimal (1,234.5 / 3.5 / 4,000): los de coma decimal NO se adivinan
    l, r = L(pd.DataFrame({"n": range(5), "m": ["1,5", "2,25", "1,234.5", "3.5", "4,000"]}))
    assert pd.isna(l["m"].iloc[0]) and pd.isna(l["m"].iloc[1])
    assert l["m"].tolist()[2:] == [1234.5, 3.5, 4000]
    assert "separador decimal contrario" in probs(r)

def test_C4_NA_como_region_se_conserva():
    reg = ["NA", "EU", "NA", "LATAM", "EU", "APAC", "EU", "LATAM", "EU", "APAC"]
    l, r = L(pd.DataFrame({"region": reg, "v": range(10)}))
    assert (l["region"] == "NA").sum() == 2 and "código real" in probs(r)
    l, _ = L(pd.DataFrame({"comentario": ["muy buen servicio", "N/A", "na", "llegó tarde el pedido"], "v": range(4)}),
             decisiones={"vacios:comentario": "vacio"})
    assert l["comentario"].isna().sum() == 2

def test_H1_texto_que_empieza_por_total_no_se_borra():
    df = pd.DataFrame({"descripcion": ["Total refund client", "Compra normal", "Sum Kim order", "Total:"],
                       "monto": [10, 20, 30, 60]})
    l, _ = L(df)
    assert len(l) == 3

def test_H2_regla_con_vacio_en_otra_columna_se_reporta():
    df = pd.DataFrame({"clicks": [10, 500], "impressions": [100, 100], "nota": ["a", None]})
    l, r = L(df, reglas=["clicks <= impressions"], imputar="no")
    assert (r.problema == "no cumple regla: clicks <= impressions").sum() == 1

def test_H3_indice_repetido_no_se_cae_y_se_restaura():
    df = pd.DataFrame({"canal": ["search", "Search", "social", "Social", "social"], "v": [1, 2, 3, 4, 5]},
                      index=[0, 0, 1, 1, 2])
    l, r = L(df)
    assert list(l.index) == [0, 0, 1, 1, 2]
    assert l["canal"].str.lower().tolist() == ["search", "search", "social", "social", "social"]
    assert l["canal"].nunique() == 2
    assert "indice_original" in r.columns and r["fila_en_archivo"].isna().all()

def test_H4_valor_ilegible_no_se_imputa():
    df = pd.DataFrame({"n": range(6), "edad": ["30", "40", "50", "35", "45", "pendiente"]})
    l, r = L(df)
    assert pd.isna(l["edad"].iloc[5]) and "no numérico" in probs(r)

def test_M1_fila_en_archivo_con_lineas_en_blanco(tmp_path):
    p = tmp_path / "b.csv"
    p.write_text("a,b\n1,x\n\n\n2,\n")
    l, r = L(leer(str(p)), decisiones={"vacios:b": "vacio"})
    fila = r[(r.columna == "b") & (r.problema.str.startswith("valor vacío"))]["fila_en_archivo"].iloc[0]
    assert fila == 5

def test_M2_timedelta_y_nombres_que_chocan():
    l, _ = L(pd.DataFrame({"dur": pd.to_timedelta([1, -2, 3], unit="h"), "v": [1, 2, 3]}))
    df = pd.DataFrame([[1, 2, 3]], columns=["a b", "a_b", "a_b_2"])
    l, _ = L(df)
    assert len(set(l.columns)) == 4

def test_M4_tipos_no_cambian_sin_necesidad():
    df = pd.DataFrame({"n": [1, 2, 3], "o": [1, "a", 2.5]})
    l, _ = L(df)
    assert l["n"].dtype == "int64" and l["o"].tolist() == [1, "a", 2.5]

def test_M6_fechas_con_zona_horaria():
    l, r = L(pd.DataFrame({"created_at": ["2024-01-01T10:00:00Z", "2024-01-02T11:00:00-05:00", "2024-01-03T00:00:00Z"]}))
    assert str(l["created_at"].dtype).startswith("datetime") and l["created_at"].iloc[1].hour == 16

def test_determinista_con_fecha_referencia():
    df = pd.DataFrame({"fecha": ["2026-01-01", "2027-06-01", "2026-02-02"]})
    _, r = L(df, fecha_referencia="2026-01-15")
    assert "fuera de rango" in probs(r)
    _, r = L(df, fecha_referencia="2027-01-15")
    assert "fuera de rango" not in probs(r)

def test_rendimiento_con_muchos_grupos():
    import time
    n = 200_000
    rng = np.random.default_rng(2)
    df = pd.DataFrame({"g": rng.integers(0, 50_000, n), "v": rng.normal(100, 10, n),
                       "k1": rng.integers(0, 10**6, n), "k2": rng.integers(0, 10, n)})
    t = time.perf_counter()
    L(df, grupo="g", claves=["k1", "k2"])
    assert time.perf_counter() - t < 15


def test_enteros_leidos_como_texto_quedan_int():
    l, _ = L(leer(PRAC + "campaigns.csv"))
    assert l["daily_budget_cop"].dtype == "int64"
    l, _ = L(pd.DataFrame({"n": range(4), "v": ["1", "2", None, "4"]}), decisiones={"vacios:v": "vacio"})
    assert l["v"].dtype == "float64"                   # con vacíos se mantiene decimal
