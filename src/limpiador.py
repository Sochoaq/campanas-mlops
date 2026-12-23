"""
limpiador.py - Auditoría y limpieza genérica para cualquier tabla (CSV, Excel o DataFrame).

Uso rápido en un notebook:
    from limpiador import leer, limpiar
    df = leer("archivo.csv")                       # detecta separador, codificación, conserva ceros
    df_limpio, reporte = limpiar(df)               # automático, cero preguntas

Con contexto de negocio (opcional):
    df_limpio, reporte = limpiar(df,
        reglas=["clicks <= impressions", "spend_cop >= 0"],
        claves=["campaign_id", "date"],            # combinación que no debe repetirse
        grupo="campaign_id",                       # atípicos e imputación por grupo
        formatos_fecha={"date": ["%Y-%m-%d", "%d/%m/%Y"]})

Modo con confirmación (Enter acepta la recomendación):
    df_limpio, reporte = limpiar(df, imputar="preguntar")

Desde la terminal:
    python limpiador.py archivo.csv [--sin-imputar]

Salida:
    df_limpio : tabla corregida + columna "_problemas" con lo pendiente en cada fila.
    reporte   : un registro por hallazgo: fila, fila_en_archivo, columna, problema,
                valor_original, valor_nuevo, accion ("corregido ..." / "revisar" / "info").

Principio: corrige automáticamente lo que no es ambiguo, imputa con criterios conservadores
y documentados, y marca todo lo demás. Nunca borra datos válidos sin dejar registro.
"""
import os
import re
import sys
import unicodedata

import numpy as np
import pandas as pd

# ------------------------------------------------------------------------------------------
# Configuración
# ------------------------------------------------------------------------------------------
VACIOS_TEXTO = {"", "na", "n/a", "n.a.", "nan", "null", "none", "nil", "-", "--", "---", "?",
                "sin dato", "sin datos", "s/d", "sd", "no aplica", "no disponible", "nd",
                "#n/a", "#n/d", "#value!", "#valor!", "#ref!", "#div/0!", "#name?", "#nombre?",
                "#num!", "#null!", "undefined", "missing", "vacio", "vacío"}
VERDADERO = {"true", "verdadero", "si", "sí", "yes", "y", "s", "x", "activo"}
FALSO = {"false", "falso", "no", "n", "inactivo"}
FORMATOS_FECHA = ["%Y-%m-%d", "%d/%m/%Y", "%m/%d/%Y", "%Y/%m/%d", "%d-%m-%Y", "%d.%m.%Y",
                  "%Y-%m-%d %H:%M:%S", "%Y-%m-%dT%H:%M:%S", "%Y-%m-%d %H:%M",
                  "%d/%m/%Y %H:%M", "%d/%m/%Y %H:%M:%S", "%d/%m/%y", "%Y%m%d"]
PISTAS_CODIGO = re.compile(r"(^|_)(id|cod|codigo|code|nit|cedula|cc|documento|doc|telefono|"
                           r"tel|celular|movil|phone|zip|postal|cuenta|account|sku|ref|"
                           r"referencia|placa|serial)(_|$)")
PISTAS_FECHA = re.compile(r"(^|_)(fecha|fechas|date|dates|dia|day|hora|periodo|mes|month|"
                          r"timestamp|datetime|created|updated|fec)(_|$)")
FILAS_TOTAL = re.compile(r"^(total|totales|subtotal|sub total|gran total|total general|grand total|"
                         r"suma|suma total)\s*:?$")
VACIOS_AMBIGUOS = {"na", "nd", "sd", "n", "s"}   # pueden ser códigos reales (NA = Norteamérica)
DIA_PRIMERO = {"%d/%m/%Y", "%d-%m-%Y", "%d.%m.%Y", "%d/%m/%y", "%d/%m/%Y %H:%M", "%d/%m/%Y %H:%M:%S"}
MES_PRIMERO = {"%m/%d/%Y"}
CODIGOS_VACIO = [-1, -99, -999, -9999, -99999, 9999, 99999, 999999, 9999999]
INVISIBLES = re.compile(r"[\u200b\u200c\u200d\u2060\ufeff]")


# ------------------------------------------------------------------------------------------
# Lectura robusta
# ------------------------------------------------------------------------------------------
def leer(ruta, hoja=0):
    """Lee CSV/TXT/Excel como texto (conserva ceros a la izquierda) detectando separador y
    codificación. La conversión de tipos la hace limpiar() de forma controlada."""
    if str(ruta).lower().endswith((".xlsx", ".xlsm", ".xls")):
        return pd.read_excel(ruta, sheet_name=hoja, dtype=str)
    ultimo = None
    for cod in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
        try:
            # skip_blank_lines=False: las líneas en blanco se conservan para que el número de
            # fila del reporte coincida con la línea del archivo (luego se eliminan y reportan)
            return pd.read_csv(ruta, sep=None, engine="python", dtype=str, encoding=cod,
                               keep_default_na=False, skip_blank_lines=False)
        except UnicodeDecodeError as e:
            ultimo = e
    raise ultimo


# ------------------------------------------------------------------------------------------
# Reporte (vectorizado: un DataFrame por hallazgo masivo)
# ------------------------------------------------------------------------------------------
class _Reporte:
    COLS = ["fila", "columna", "problema", "valor_original", "valor_nuevo", "accion"]

    def __init__(self):
        self.partes = []

    def add(self, fila, columna, problema, original=None, nuevo=None, accion="revisar"):
        self.partes.append(pd.DataFrame([[fila, columna, problema, original, nuevo, accion]],
                                        columns=self.COLS))

    def add_muchas(self, mascara_o_indices, columna, problema, originales=None, nuevos=None,
                   accion="revisar"):
        m = mascara_o_indices
        if isinstance(m, pd.Series) and pd.api.types.is_bool_dtype(m):
            idx = m.index[m.fillna(False).astype(bool).to_numpy()]
        else:
            idx = pd.Index(m)
        if len(idx) == 0:
            return
        def alinear(v):
            if v is None:
                return [None] * len(idx)
            if isinstance(v, pd.Series):
                return v.loc[idx].astype(object).where(v.loc[idx].notna(), None).tolist()
            return list(v)
        self.partes.append(pd.DataFrame({
            "fila": list(idx), "columna": columna, "problema": problema,
            "valor_original": alinear(originales), "valor_nuevo": alinear(nuevos),
            "accion": accion}))

    def tabla(self):
        if not self.partes:
            return pd.DataFrame(columns=self.COLS)
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", FutureWarning)
            return pd.concat(self.partes, ignore_index=True)


# ------------------------------------------------------------------------------------------
# Utilidades
# ------------------------------------------------------------------------------------------
def _sin_tildes(s):
    return unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode()


def _nombre_limpio(nombre):
    s = _sin_tildes(INVISIBLES.sub("", str(nombre)))
    s = re.sub(r"[^0-9a-zA-Z]+", "_", s.strip().lower()).strip("_")
    return s or "columna"


def _clave_texto(serie):
    """Versión normalizada para comparar categorías: sin tildes, minúsculas, sin espacios extra."""
    return (serie.astype("string").str.normalize("NFKD")
            .str.encode("ascii", "ignore").str.decode("ascii")
            .str.lower().str.replace(r"\s+", " ", regex=True).str.strip())


def _es_texto(s):
    return s.dtype == object or pd.api.types.is_string_dtype(s)


def _parece_codigo(nombre, s):
    """Columnas que parecen números pero son identificadores: no se convierten."""
    if PISTAS_CODIGO.search(nombre):
        return True
    v = s.dropna().astype("string")
    if v.empty:
        return False
    ceros = v.str.match(r"^0\d+$").mean()           # 00123, 0570
    return ceros > 0.05


def _a_numero(s):
    """Texto -> número detectando la convención de la columna (1.234,5 vs 1,234.5),
    símbolos de moneda, porcentajes y negativos contables (300)."""
    t = s.astype("string").str.strip()
    t = t.str.replace(r"(?i)\s*(cop|usd|eur|mxn|\$|€|£)\s*", "", regex=True).str.replace(" ", "")
    pct = t.str.endswith("%").fillna(False)
    t = t.str.rstrip("%")
    neg = t.str.match(r"^\(.*\)$").fillna(False)
    t = t.str.strip("()")
    es_coma = (t.str.match(r"^-?\d{1,3}(\.\d{3})+(,\d+)?$") | t.str.match(r"^-?\d+,\d{1,2}$")
               | t.str.match(r"^-?\d+,\d{4,}$")).fillna(False)
    es_punto = (t.str.match(r"^-?\d{1,3}(,\d{3})+(\.\d+)?$") | t.str.match(r"^-?\d+\.\d{1,2}$")
                | t.str.match(r"^-?\d+\.\d{4,}$")).fillna(False)
    coma_dec, punto_dec = int(es_coma.sum()), int(es_punto.sum())
    contrarios = (es_punto & ~es_coma) if coma_dec > punto_dec else (es_coma & ~es_punto)
    if coma_dec > punto_dec:
        t = t.str.replace(".", "", regex=False).str.replace(",", ".", regex=False)
        convencion = "1.234,56"
    else:
        t = t.str.replace(",", "", regex=False)
        convencion = "1,234.56"
    num = pd.to_numeric(t, errors="coerce")
    num = num.where(~pct, num / 100).where(~neg, -num)
    num = num.mask(contrarios).astype("float64")        # no se adivina: queda vacío y se reporta
    return num, convencion, contrarios


def _a_fecha(s, formatos):
    t = s.astype("string").str.strip()
    intentos = {}
    for f in formatos:
        r = pd.to_datetime(t, format=f, errors="coerce")
        if r.notna().any():
            intentos[f] = r
    if not intentos or max(r.notna().sum() for r in intentos.values()) < 0.8 * t.notna().sum():
        iso = pd.to_datetime(t, format="ISO8601", utc=True, errors="coerce")
        if iso.notna().sum() >= 0.8 * max(t.notna().sum(), 1):
            return iso.dt.tz_convert(None), pd.Series(False, index=s.index), ["ISO8601 con zona (a UTC)"]
    if not intentos:
        return None, None, []
    orden = sorted(intentos, key=lambda f: intentos[f].notna().sum(), reverse=True)
    res = intentos[orden[0]].copy()
    for f in orden[1:]:
        res = res.fillna(intentos[f])
    ambiguas = pd.Series(False, index=s.index)
    for i, a in enumerate(orden):
        for b in orden[i + 1:]:
            ambiguas |= intentos[a].notna() & intentos[b].notna() & (intentos[a] != intentos[b])
    return res, ambiguas, orden


def _como_regla(r):
    if callable(r):
        return r
    return lambda d, expr=r: d.eval(expr)


def _preguntar(texto, opciones, defecto):
    while True:
        r = input(f"{texto} [Enter = {defecto}]: ").strip().lower() or defecto
        if r in opciones:
            return r
        print(f"  Opción no válida. Escribe una de: {', '.join(opciones)}")


# ------------------------------------------------------------------------------------------
# Función principal
# ------------------------------------------------------------------------------------------
def limpiar(df, reglas=None, claves=None, formatos_fecha=None, columnas_no_negativas=None,
            grupo=None, rellenar=None, decisiones=None, modo="auto", imputar=None,
            umbral_imputar=0.30, eliminar_filas_total=True, fecha_referencia=None, mostrar=True,
            **kwargs):
    """Audita y limpia una tabla.

    reglas: lista de condiciones en texto ("clicks <= impressions") o funciones df -> bool,
            o diccionario {"descripción": condición}.
    claves: columnas cuya combinación no debe repetirse.
    formatos_fecha: {"columna": [formatos]} para resolver fechas ambiguas (día/mes).
    columnas_no_negativas: columnas donde cualquier negativo es error.
    grupo: columna para atípicos e imputación por grupo (ej. "campaign_id").
    rellenar: {"columna": valor} para decidir tú con qué llenar los vacíos (ej. {"clicks": 0});
              tiene prioridad sobre la imputación automática y no aplica el umbral.
    modo: "auto" (cero preguntas: aplica la opción recomendada) o "preguntar" (menú por cada
          decisión; Enter acepta la recomendada).
    decisiones: respuestas guardadas de una corrida anterior, ej.
          {"vacios:clicks": "cero", "negativos:spend_cop": "absoluto", "regla:clicks <= impressions": "eliminar"}.
          Con ellas el proceso corre sin preguntar. Al final se imprimen las decisiones usadas
          (también en reporte.attrs["decisiones"]) para copiarlas y reutilizarlas.
    umbral_imputar: con más vacíos que este % la recomendación es no imputar.
    imputar: compatibilidad con versiones anteriores ("preguntar" = modo preguntar, "no" = no imputar).
    """
    grupo = grupo or kwargs.pop("grupo_atipicos", None)
    if kwargs:
        raise TypeError(f"Parámetros no reconocidos: {list(kwargs)}")
    if imputar == "preguntar":
        modo = "preguntar"
    if modo not in ("auto", "preguntar"):
        raise ValueError('modo debe ser "auto" o "preguntar"')
    decisiones = dict(decisiones or {})
    usadas = {}

    def decidir(clave, titulo, opciones, recomendada, detalle=""):
        """Devuelve la opción elegida: guardada > preguntada > recomendada."""
        if clave in decisiones:
            r = str(decisiones[clave])
        elif modo == "preguntar":
            print(f"\n{titulo}")
            if detalle:
                print(f"  {detalle}")
            codigos = list(opciones)
            for i, k in enumerate(codigos, 1):
                marca_r = "   <- recomendada" if k == recomendada else ""
                print(f"   {i}. {opciones[k]}{marca_r}")
            while True:
                r = input(f"  Elige número u opción [Enter = {recomendada}]: ").strip().lower() or recomendada
                if r.isdigit() and 1 <= int(r) <= len(codigos):
                    r = codigos[int(r) - 1]
                if r == "valor" and "valor" in opciones:
                    r = "valor=" + input("  Valor: ").strip()
                if r.split("=")[0] in opciones:
                    break
                print(f"  Opción no válida: {', '.join(codigos)}")
        else:
            r = recomendada
        if r.split("=")[0] not in opciones:
            rep.add(None, None, f"decisión '{clave}': opción '{r}' no válida, se usó '{recomendada}'",
                    accion="info")
            r = recomendada
        usadas[clave] = r
        return r

    def es_id(c, s):
        if PISTAS_CODIGO.search(c):
            return True
        v = s.dropna()
        # entero, sin repetidos y casi siempre consecutivo (1, 2, 3...) = identificador secuencial
        return bool(pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s)
                    and len(v) >= 20 and v.is_unique and (v % 1 == 0).all()
                    and (v.sort_values().diff().dropna() == 1).mean() > 0.9)

    rep = _Reporte()
    df = df.copy()
    formatos_fecha = formatos_fecha or {}
    if "_problemas" in df.columns:                      # permite volver a pasar una tabla limpia
        df = df.drop(columns="_problemas")
    filas_ini, cols_ini = df.shape
    indice_original = df.index
    indice_simple = isinstance(df.index, pd.RangeIndex) and df.index.start == 0 and df.index.step == 1
    df = df.reset_index(drop=True)                    # posiciones 0..n-1 aunque el índice se repita
    no_imputar = {}                                   # celdas que no se pudieron leer: no se inventan

    # 1. Nombres de columna: únicos, sin tildes/espacios/símbolos/invisibles ----------------
    nuevos, vistos = [], {}
    for pos, c in enumerate(df.columns):
        n = f"sin_nombre_{pos}" if re.match(r"^unnamed:\s*\d+$", str(c).strip().lower()) \
            or str(c).strip() == "" else _nombre_limpio(c)
        if n in vistos:
            base, k = n, vistos[n]
            while f"{base}_{k + 1}" in vistos or f"{base}_{k + 1}" in [_nombre_limpio(x) for x in df.columns]:
                k += 1
            vistos[base] = k + 1
            n = f"{base}_{k + 1}"
            rep.add(None, str(c), "nombre de columna repetido", str(c), n, "corregido")
        vistos[n] = vistos.get(n, 1)
        nuevos.append(n)
    cambiados = [(a, b) for a, b in zip(df.columns, nuevos) if str(a) != b]
    if cambiados:
        rep.add(None, None, f"{len(cambiados)} nombres de columna normalizados",
                "; ".join(str(a) for a, _ in cambiados)[:500],
                "; ".join(b for _, b in cambiados)[:500], "corregido")
    df.columns = nuevos
    renombre = dict(zip([str(a) for a, _ in cambiados], [b for _, b in cambiados]))
    norm = lambda c: renombre.get(c, _nombre_limpio(c)) if c is not None else None
    grupo = norm(grupo)
    claves = [norm(c) for c in claves] if claves else None
    formatos_fecha = {norm(k): v for k, v in formatos_fecha.items()}
    columnas_no_negativas = {norm(c) for c in (columnas_no_negativas or [])}
    rellenar = {norm(k): v for k, v in (rellenar or {}).items()}
    for k in rellenar:
        if k not in df.columns:
            rep.add(None, k, "rellenar: la columna no existe", accion="info")

    # 2. Texto: categorías -> texto, invisibles, espacios, apóstrofo de Excel, vacíos falsos --
    for c in df.columns:
        if isinstance(df[c].dtype, pd.CategoricalDtype):
            df[c] = df[c].astype(object)
        if not _es_texto(df[c]):
            continue
        original = df[c]
        es_str = original.map(lambda x: isinstance(x, str))
        if not es_str.any():
            continue
        t = original.where(es_str).astype("string")
        nuevo = (t.str.replace(INVISIBLES, "", regex=True).str.replace("\xa0", " ", regex=False)
                 .str.normalize("NFC").str.replace(r"^'", "", regex=True)
                 .str.replace(r"\s+", " ", regex=True).str.strip())
        cambio = (t != nuevo).fillna(False)
        rep.add_muchas(cambio, c, "espacios/caracteres invisibles sobrantes", t, nuevo, "corregido")
        low = nuevo.str.lower()
        falso_vacio = low.isin(VACIOS_TEXTO - VACIOS_AMBIGUOS).fillna(False) | nuevo.eq("").fillna(False)
        ambiguo = low.isin(VACIOS_AMBIGUOS).fillna(False)
        if ambiguo.any():
            resto = nuevo[es_str & ~ambiguo & ~falso_vacio].dropna()
            parecen_codigos = len(resto) and resto.str.len().median() <= 5
            if parecen_codigos:
                rep.add_muchas(ambiguo, c, "¿vacío o código real? (ej. NA = Norteamérica): se conserva", t)
            else:
                falso_vacio = falso_vacio | ambiguo
        rep.add_muchas(falso_vacio & t.notna(), c, "vacío escrito como texto", t, None, "corregido")
        nuevo = nuevo.mask(falso_vacio)
        df[c] = original.where(~es_str, nuevo.astype(object).where(nuevo.notna(), np.nan))

    # 3. Filas y columnas totalmente vacías; filas de totales -------------------------------
    vacias_col = [c for c in df.columns if df[c].isna().all()]
    for c in vacias_col:
        rep.add(None, c, "columna completamente vacía", accion="corregido (eliminada)")
    df = df.drop(columns=vacias_col)
    vacias_fila = df.isna().all(axis=1)
    rep.add_muchas(vacias_fila, None, "fila completamente vacía", accion="corregido (eliminada)")
    df = df[~vacias_fila]
    texto_cols = [c for c in df.columns if _es_texto(df[c])]
    if texto_cols:
        total = pd.Series(False, index=df.index)
        donde = pd.Series(None, index=df.index, dtype=object)
        for c in texto_cols:
            m = df[c].astype("string").str.lower().str.strip().str.match(FILAS_TOTAL).fillna(False)
            donde = donde.mask(m & donde.isna(), c)
            total |= m
        if total.any():
            accion = "corregido (eliminada)" if eliminar_filas_total else "revisar"
            rep.add_muchas(total, None, "fila de totales/subtotales (duplica la suma)",
                           donde.map(lambda c: f"etiqueta en '{c}'"), None, accion)
            if eliminar_filas_total:
                df = df[~total]

    # 4. Tipos: booleanos, fechas, números (respetando códigos con ceros) ------------------
    for c in [c for c in df.columns if _es_texto(df[c])]:
        s = df[c]
        n = int(s.notna().sum())
        if n == 0:
            continue
        low = s.astype("string").str.lower()
        vals = set(low.dropna().unique())
        if vals and vals <= (VERDADERO | FALSO) and len(vals) >= 2 and vals & VERDADERO and vals & FALSO:
            df[c] = low.map(lambda x: x in VERDADERO, na_action="ignore").astype("boolean")
            rep.add(None, c, "sí/no guardado como texto", accion="corregido (convertido a booleano)")
            continue
        if _parece_codigo(c, s):
            rep.add(None, c, "parece código/identificador: se conserva como texto",
                    accion="info")
            continue
        # fechas
        formatos = formatos_fecha.get(c, FORMATOS_FECHA)
        if c not in formatos_fecha and not PISTAS_FECHA.search(c):
            formatos = [f for f in formatos if f != "%Y%m%d"]   # 8 dígitos solo si el nombre lo sugiere
        fechas, ambiguas, orden = _a_fecha(s, formatos)
        if fechas is not None and fechas.notna().sum() / n >= 0.8:
            if len(orden) > 1:
                rep.add(None, c, f"fechas en varios formatos: {orden}", accion="info")
            if ambiguas.any() and c not in formatos_fecha:
                op = decidir(f"fecha:{c}", f"Columna '{c}': {int(ambiguas.sum())} fechas ambiguas "
                             f"(ej. {s[ambiguas].iloc[0]}): ¿día/mes o mes/día?",
                             {"mayoria": "usar el formato que más filas explica",
                              "dia_mes": "día/mes (formato Colombia)",
                              "mes_dia": "mes/día (formato EE. UU.)"}, "mayoria")
                if op != "mayoria":
                    quitar = MES_PRIMERO if op == "dia_mes" else DIA_PRIMERO
                    fechas, _, orden = _a_fecha(s, [f for f in formatos if f not in quitar])
                rep.add_muchas(ambiguas, c, f"fecha ambigua día/mes (interpretada: {op})", s,
                               fechas.astype(str), "corregido" if op != "mayoria" else "revisar")
            fallan = s.notna() & fechas.isna()
            rep.add_muchas(fallan, c, "fecha imposible o no reconocida (quedó vacía)", s, None)
            no_imputar.setdefault(c, set()).update(fallan[fallan].index)
            df[c] = fechas
            rep.add(None, c, f"fecha guardada como texto (formatos {orden})",
                    accion="corregido (convertida a fecha)")
            continue
        # números
        num, conv, contrarios = _a_numero(s)
        if (num.notna().sum() + contrarios.sum()) / n >= 0.8:
            fallan = s.notna() & num.isna() & ~contrarios
            if num.notna().all() and len(num) and (num % 1 == 0).all() and num.abs().max() < 2**62:
                num = num.astype("int64")             # 1500.0 -> 1500 si todos son enteros sin vacíos
            df[c] = num
            rep.add(None, c, f"número guardado como texto (formato {conv})",
                    accion="corregido (convertido a número)")
            rep.add_muchas(contrarios, c, f"separador decimal contrario al de la columna ({conv}): "
                           "ambiguo, quedó vacío", s, None)
            rep.add_muchas(fallan, c, "valor no numérico en columna numérica (quedó vacío)", s, None)
            no_imputar.setdefault(c, set()).update((fallan | contrarios)[lambda x: x].index)
            continue
        tipos = s.dropna().map(lambda x: type(x).__name__).value_counts()
        if len(tipos) > 1:
            rep.add(None, c, f"tipos mezclados: {tipos.to_dict()}")

    # 4b. Fechas de Excel guardadas como número (45291 = 2023-12-31) -----------------------
    for c in df.select_dtypes(include="number").columns:
        v = df[c].dropna()
        if (PISTAS_FECHA.search(c) and not PISTAS_CODIGO.search(c) and len(v) and (v % 1 == 0).all()
                and v.between(20000, 80000).all() and v.max() - v.min() < 36500):
            df[c] = pd.to_datetime(df[c], unit="D", origin="1899-12-30")
            rep.add(None, c, "fecha de Excel guardada como número de serie",
                    accion="corregido (convertida a fecha)")

    # 5. Categorías escritas distinto (Bogotá / bogota / BOGOTA) -> la más frecuente --------
    for c in [c for c in df.columns if _es_texto(df[c])]:
        s = df[c].dropna().astype("string")
        if s.empty or s.nunique() > max(50, 0.5 * len(s)):
            continue                                   # texto libre o identificador
        clave = _clave_texto(s)
        conteo = pd.DataFrame({"k": clave, "v": s}).value_counts()
        ganador = conteo.reset_index().drop_duplicates("k").set_index("k")["v"]
        nuevo = clave.map(ganador)
        cambio = nuevo != s
        if cambio.any():
            rep.add_muchas(cambio, c, "misma categoría escrita distinto", s, nuevo, "corregido")
            df.loc[cambio[cambio].index, c] = nuevo[cambio].astype(object)

    # 6. Duplicados exactos (indica de qué fila es copia) -----------------------------------
    h = pd.util.hash_pandas_object(df, index=False)
    primera_fila = pd.Series(df.index, index=df.index).groupby(h.values).transform("first")
    dup = df.duplicated(keep="first")
    if dup.any():
        op = decidir("duplicados", f"{int(dup.sum())} filas idénticas a otra",
                     {"eliminar": "eliminar las copias", "marcar": "dejarlas y marcarlas (si pueden ser reales)"},
                     "eliminar")
        acc = "corregido (eliminada)" if op == "eliminar" else "revisar"
        rep.add_muchas(dup, None, "fila duplicada exacta",
                       primera_fila.map(lambda i: f"copia de la fila {i}"), None, acc)
        if op == "eliminar":
            df = df[~dup]

    # 7. Claves repetidas, columnas idénticas, constantes, casi vacías ----------------------
    if claves:
        faltan = [k for k in claves if k not in df.columns]
        if faltan:
            rep.add(None, str(faltan), "las claves indicadas no existen en la tabla")
        else:
            dk = df.duplicated(subset=claves, keep=False)
            if dk.any():
                op = decidir(f"clave:{'+'.join(claves)}",
                             f"{int(dk.sum())} filas comparten {'+'.join(claves)} con valores distintos",
                             {"marcar": "dejarlas y marcarlas", "primera": "conservar la primera",
                              "ultima": "conservar la última"}, "marcar")
                etiqueta = df[claves[0]].astype(str).str.cat([df[k].astype(str) for k in claves[1:]], sep=" | ") \
                    if len(claves) > 1 else df[claves[0]].astype(str)
                if op == "marcar":
                    rep.add_muchas(dk, "+".join(claves), "clave repetida con valores distintos", etiqueta)
                else:
                    sobra = df.duplicated(subset=claves, keep="first" if op == "primera" else "last")
                    rep.add_muchas(sobra, "+".join(claves), "clave repetida con valores distintos",
                                   etiqueta, None, f"corregido (eliminada, se conservó la {op})")
                    df = df[~sobra]
    cols = list(df.columns)
    firmas = {c: pd.util.hash_pandas_object(df[c], index=False).sum() for c in cols}
    for i, a in enumerate(cols):
        for b in cols[i + 1:]:
            if firmas[a] == firmas[b] and df[a].equals(df[b]):
                rep.add(None, f"{a} / {b}", "columnas con contenido idéntico (¿sobra una?)")
    for c in cols:
        v = df[c].dropna()
        if len(v) > 1 and v.nunique() == 1:
            rep.add(None, c, f"columna constante (siempre {v.iloc[0]}), no aporta información", accion="info")
        if len(df) and df[c].isna().mean() > 0.95:
            rep.add(None, c, f"columna casi vacía ({df[c].isna().mean():.0%} vacíos)")

    # 8. Numéricas: infinitos, códigos de vacío, negativos, atípicos -------------------------
    usar_grupo = grupo in df.columns if grupo else False
    if grupo and not usar_grupo:
        rep.add(None, grupo, "la columna de grupo no existe; se usa la tabla completa", accion="info")
    for c in df.select_dtypes(include="number", exclude=["timedelta"]).columns:
        if pd.api.types.is_bool_dtype(df[c]) or es_id(c, df[c]):
            continue
        s = df[c]
        inf = pd.Series(np.isinf(s.to_numpy(dtype=float, na_value=np.nan)), index=s.index)
        if inf.any():
            rep.add_muchas(inf, c, "valor infinito (¿división por cero?)", s, None, "corregido (vaciado)")
            df.loc[inf, c] = np.nan
            s = df[c]
        v = s.dropna()
        if v.empty:
            continue
        q1, q3 = v.quantile([0.25, 0.75])
        iqr = q3 - q1
        for cod in CODIGOS_VACIO:
            es = (s == cod).fillna(False)
            if es.sum() >= 3 and iqr > 0 and (cod < q1 - 3 * iqr or cod > q3 + 3 * iqr):
                op = decidir(f"codigo_vacio:{c}:{cod}",
                             f"Columna '{c}': {int(es.sum())} veces el valor {cod}, que parece código de vacío",
                             {"vaciar": "tratarlo como vacío (luego se decide cómo llenarlo)",
                              "marcar": "dejarlo y marcarlo"}, "vaciar")
                if op == "vaciar":
                    rep.add_muchas(es, c, f"código de vacío ({cod}) usado como dato", s, None,
                                   "corregido (vaciado)")
                    df.loc[es, c] = np.nan
                else:
                    rep.add_muchas(es, c, f"posible código de vacío ({cod}) usado como dato", s)
                s = df[c]
        neg = (s < 0).fillna(False)
        if neg.any() and (c in columnas_no_negativas or neg.mean() < 0.2):
            op = decidir(f"negativos:{c}", f"Columna '{c}': {int(neg.sum())} valores negativos",
                         {"marcar": "dejarlos y marcarlos", "absoluto": "quitar el signo (error de signo)",
                          "vaciar": "tratarlos como vacío", "eliminar": "eliminar esas filas"},
                         "absoluto" if c in columnas_no_negativas else "marcar",
                         f"ejemplos: {s[neg].head(3).tolist()}")
            if op == "marcar":
                rep.add_muchas(neg, c, "valor negativo inesperado", s)
            elif op == "absoluto":
                rep.add_muchas(neg, c, "valor negativo inesperado", s, s.abs(), "corregido (signo quitado)")
                df.loc[neg, c] = s[neg].abs()
            elif op == "vaciar":
                rep.add_muchas(neg, c, "valor negativo inesperado", s, None, "corregido (vaciado)")
                df.loc[neg, c] = np.nan
            else:
                rep.add_muchas(neg, c, "valor negativo inesperado", s, None, "corregido (fila eliminada)")
                df = df[~neg]
            s = df[c]
        if usar_grupo:
            gq = df.groupby(grupo)[c]
            qs = gq.quantile([0.25, 0.75]).unstack()
            n_g = gq.count()
            a_ = df[grupo].map(qs[0.25])
            b_ = df[grupo].map(qs[0.75])
            valido = df[grupo].map(n_g) >= 8
        else:
            v_ = s.dropna()
            a_ = pd.Series(v_.quantile(0.25) if len(v_) else np.nan, index=df.index)
            b_ = pd.Series(v_.quantile(0.75) if len(v_) else np.nan, index=df.index)
            valido = pd.Series(len(v_) >= 8, index=df.index)
        r_ = b_ - a_
        inf_l, sup_l = a_ - 3 * r_, b_ + 3 * r_
        fuera_m = (valido & (r_ > 0) & ((s < inf_l) | (s > sup_l))).fillna(False)
        if fuera_m.any():
            fi = fuera_m[fuera_m].index
            lim_inf, lim_sup = inf_l, sup_l
            texto_at = "valor atípico extremo (3xIQR" + (f" dentro de su {grupo})" if usar_grupo else ")")
            op = decidir(f"atipicos:{c}", f"Columna '{c}': {len(fi)} valores atípicos extremos",
                         {"marcar": "dejarlos y marcarlos (pueden ser reales, ej. Black Friday)",
                          "recortar": "recortarlos al límite 3xIQR",
                          "vaciar": "tratarlos como vacío"}, "marcar",
                         f"ejemplos: {s.loc[fi[:3]].tolist()}")
            if op == "marcar":
                rep.add_muchas(fi, c, texto_at, s)
            elif op == "recortar":
                nuevo = s.loc[fi].clip(lower=lim_inf.loc[fi], upper=lim_sup.loc[fi])
                rep.add_muchas(fi, c, texto_at, s, nuevo, "corregido (recortado)")
                df.loc[fi, c] = nuevo
            else:
                rep.add_muchas(fi, c, texto_at, s, None, "corregido (vaciado)")
                df.loc[fi, c] = np.nan

    # 9. Fechas fuera de rango ---------------------------------------------------------------
    hoy = pd.Timestamp(fecha_referencia) if fecha_referencia else pd.Timestamp.today().normalize()
    for c in df.select_dtypes(include="datetime").columns:
        s = df[c]
        raro = ((s > hoy + pd.Timedelta(days=366)) | (s < pd.Timestamp("1900-01-01"))).fillna(False)
        rep.add_muchas(raro, c, "fecha fuera de rango razonable", s.astype(str))

    # 10. Vacíos: opciones por columna; recomendada según tipo y % de vacíos -------------
    def opciones_vacios(c, s):
        es_num = pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s)
        ops = {}
        if es_id(c, s) or (claves and c in claves):
            pass                                        # identificadores y claves: nunca se inventan
        elif es_num:
            if usar_grupo and c != grupo:
                ops["mediana_grupo"] = f"mediana de su {grupo}"
            ops.update({"mediana": "mediana de la columna", "media": "media de la columna", "cero": "0"})
        elif _es_texto(s) and not _parece_codigo(c, s) and not (claves and c in claves):
            ops["sin_dato"] = "'Sin dato'"
            ops["moda"] = "valor más frecuente"
        ops.update({"valor": "un valor que yo escriba", "vacio": "dejar vacío y marcar",
                    "eliminar": "eliminar esas filas"})
        imputables = [k for k in ops if k not in ("valor", "vacio", "eliminar", "cero", "moda")]
        reco = imputables[0] if imputables and s.isna().mean() <= umbral_imputar else "vacio"
        if imputar == "no":
            reco = "vacio"
        return ops, reco, es_num

    def rellenar_con(c, s, op):
        if op == "mediana_grupo":
            v = s.fillna(df.groupby(grupo)[c].transform("median")).fillna(s.median())
        elif op == "mediana":
            v = s.fillna(s.median())
        elif op == "media":
            v = s.fillna(s.mean())
        elif op == "cero":
            v = s.fillna(0)
        elif op == "sin_dato":
            v = s.fillna("Sin dato")
        elif op == "moda":
            v = s.fillna(s.mode().iloc[0]) if not s.mode().empty else s
        elif op.startswith("valor="):
            x = op.split("=", 1)[1]
            if pd.api.types.is_numeric_dtype(s):
                x = pd.to_numeric(x.replace(",", "."), errors="coerce")
            v = s.fillna(x)
        else:
            return s
        if pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s) \
                and len(s.dropna()) and (s.dropna() % 1 == 0).all() and op in ("mediana_grupo", "mediana", "media"):
            v = v.round()
        return v

    for c in [c for c in df.columns if df[c].isna().any()]:
        s = df[c]
        ilegibles = df.index.isin(list(no_imputar.get(c, set())))
        vacio = s.isna() & ~ilegibles
        if not vacio.any():
            continue
        ops, reco, es_num = opciones_vacios(c, s)
        if c in rellenar:
            decisiones.setdefault(f"vacios:{c}", f"valor={rellenar[c]}")
        detalle = (f"mediana={s.median():.4g}  media={s.mean():.4g}  mín={s.min():.4g}  máx={s.max():.4g}"
                   if es_num else f"más frecuente: {s.mode().iloc[0] if not s.mode().empty else '-'}")
        op = decidir(f"vacios:{c}", f"Columna '{c}': {int(vacio.sum())} vacíos ({vacio.mean():.1%})",
                     ops, reco, detalle)
        if op == "eliminar":
            rep.add_muchas(vacio, c, "valor vacío", None, None, "corregido (fila eliminada)")
            df = df[~vacio]
        elif op == "vacio":
            motivo = "valor vacío"
            if vacio.mean() > umbral_imputar and reco == "vacio":
                motivo = f"valor vacío (columna con {vacio.mean():.0%} vacíos: demasiados para imputar)"
            if "mediana" not in ops and "sin_dato" not in ops:
                motivo = "valor vacío (fecha/identificador/clave: no se imputa)"
            rep.add_muchas(vacio, c, motivo)
        else:
            nuevo = rellenar_con(c, s, op).where(~ilegibles, s)
            df[c] = nuevo
            nombre = ops.get(op.split("=")[0], op)
            if op.startswith("valor="):
                nombre = f"valor {op.split('=', 1)[1]!r}"
            rep.add_muchas(vacio, c, "valor vacío", None, nuevo, f"corregido (rellenado: {nombre})")

    # 11. Reglas de negocio (después de imputar: también valida lo imputado) --------------------------------------------------------------------
    if isinstance(reglas, dict):
        lista_reglas = list(reglas.items())
    else:
        lista_reglas = [(r if isinstance(r, str) else getattr(r, "__name__", "regla"), r)
                        for r in (reglas or [])]
    for desc, regla in lista_reglas:
        try:
            cumple = pd.Series(_como_regla(regla)(df), index=df.index)
        except Exception as e:
            rep.add(None, None, f"regla '{desc}' no se pudo evaluar: {e}. Columnas: {list(df.columns)}")
            continue
        falla = cumple.eq(False)
        usa = [c for c in df.columns if isinstance(desc, str) and re.search(rf"\b{re.escape(c)}\b", desc)]
        con_vacios = falla & (df[usa].isna().any(axis=1) if usa else df.isna().any(axis=1))
        malas = falla & ~con_vacios
        if malas.any():
            cols_regla = [c for c in df.columns if isinstance(desc, str) and re.search(rf"\b{re.escape(c)}\b", desc)]
            ops = {"marcar": "dejarlas y marcarlas", "eliminar": "eliminar esas filas"}
            for c in cols_regla:
                if pd.api.types.is_numeric_dtype(df[c]):
                    ops[f"vaciar_{c}"] = f"vaciar '{c}' y rellenarlo como sus vacíos"
            op = decidir(f"regla:{desc}", f"{int(malas.sum())} filas no cumplen: {desc}", ops, "marcar")
            if op == "marcar":
                rep.add_muchas(malas, None, f"no cumple regla: {desc}")
            elif op == "eliminar":
                rep.add_muchas(malas, None, f"no cumple regla: {desc}", None, None, "corregido (fila eliminada)")
                df = df[~malas]
            else:
                c = op[len("vaciar_"):]
                antes = df[c].copy()
                df.loc[malas, c] = np.nan
                metodo = usadas.get(f"vacios:{c}") or opciones_vacios(c, df[c])[1]
                if metodo in ("vacio", "eliminar"):
                    metodo = "mediana_grupo" if usar_grupo and c != grupo else "mediana"
                df[c] = rellenar_con(c, df[c], metodo)
                sigue = pd.Series(_como_regla(regla)(df), index=df.index).eq(False) & malas
                rep.add_muchas(malas & ~sigue, c, f"no cumple regla: {desc}", antes, df[c],
                               f"corregido (vaciado y rellenado: {metodo})")
                rep.add_muchas(sigue, c, f"no cumple regla: {desc} (aún después de rellenar)", antes, df[c])
        if con_vacios.any():
            rep.add(None, None, f"regla '{desc}': {int(con_vacios.sum())} filas no evaluables por vacíos",
                    accion="info")

    # Resultado --------------------------------------------------------------------------------
    reporte = rep.tabla()
    reporte["fila"] = pd.to_numeric(reporte["fila"], errors="coerce").astype("Int64")
    pend = reporte[(reporte["accion"] == "revisar") & reporte["fila"].notna()]
    texto = pend["columna"].fillna("").astype(str).str.cat(pend["problema"], sep=": ").str.lstrip(": ")
    marca = texto.groupby(pend["fila"].values).agg(lambda x: " | ".join(dict.fromkeys(x)))
    df["_problemas"] = df.index.map(marca).fillna("")
    fila_num = reporte["fila"]
    # posición 0 = línea 2 del archivo (la 1 es el encabezado); solo si el índice era 0..n-1
    reporte.insert(1, "fila_en_archivo", (fila_num + 2) if indice_simple else pd.array([pd.NA] * len(reporte), dtype="Int64"))
    if not indice_simple:
        reporte.insert(2, "indice_original", fila_num.map(
            lambda i: indice_original[int(i)] if pd.notna(i) else None))
    df.index = indice_original[df.index.to_numpy()]
    reporte.attrs["metricas"] = {
        "filas_entrada": filas_ini, "filas_salida": len(df),
        "celdas_corregidas": int(reporte["accion"].str.startswith("corregido").sum()),
        "pendientes": int((reporte["accion"] == "revisar").sum()),
        "filas_con_pendientes": int((df["_problemas"] != "").sum())}

    reporte.attrs["decisiones"] = usadas
    if mostrar:
        _imprimir_resumen(reporte, filas_ini, cols_ini, df)
        if usadas:
            print("\nDecisiones aplicadas (cópialas para repetir la limpieza sin preguntas):")
            print("decisiones = {")
            for k, v in usadas.items():
                print(f"    {k!r}: {v!r},")
            print("}")
    return df, reporte


def _imprimir_resumen(reporte, filas_ini, cols_ini, df):
    corr = reporte["accion"].str.startswith("corregido")
    rev = reporte["accion"] == "revisar"
    print("=" * 78)
    print(f"Tabla: {filas_ini:,} filas x {cols_ini} columnas  ->  {len(df):,} filas x {df.shape[1] - 1} columnas")
    print(f"Corregido automáticamente: {int(corr.sum()):,} | Para revisar: {int(rev.sum()):,} "
          f"(en {int((df['_problemas'] != '').sum()):,} filas)")
    print("=" * 78)
    if reporte.empty:
        print("Sin hallazgos: la tabla está limpia.")
        return
    resumen = (reporte.assign(columna=reporte["columna"].fillna("(fila)"))
               .groupby(["accion", "columna", "problema"]).size().rename("veces").reset_index())
    orden = {"revisar": 0, "info": 2}
    resumen["o"] = resumen["accion"].map(lambda a: orden.get(a, 1))
    resumen = resumen.sort_values(["o", "veces"], ascending=[True, False]).drop(columns="o")
    with pd.option_context("display.max_colwidth", 80, "display.width", 220, "display.max_rows", 200):
        print(resumen.to_string(index=False))
    print("\nVer detalle: reporte[reporte.accion == 'revisar']   |   "
          "Filas pendientes: df_limpio[df_limpio._problemas != '']")


def limpiar_interactivo(df, **kwargs):
    """Igual que limpiar(), pero con menú en cada decisión (Enter acepta la recomendada)."""
    return limpiar(df, modo="preguntar", **kwargs)


def exportar(df_limpio, reporte, base):
    """Guarda <base>_limpio.csv y <base>_reporte.csv (y un .xlsx con ambas hojas si hay openpyxl)."""
    df_limpio.to_csv(f"{base}_limpio.csv", index=False, encoding="utf-8-sig")
    reporte.to_csv(f"{base}_reporte.csv", index=False, encoding="utf-8-sig")
    archivos = [f"{base}_limpio.csv", f"{base}_reporte.csv"]
    try:
        with pd.ExcelWriter(f"{base}_limpieza.xlsx") as xl:
            df_limpio.to_excel(xl, sheet_name="limpio", index=False)
            reporte.to_excel(xl, sheet_name="reporte", index=False)
        archivos.append(f"{base}_limpieza.xlsx")
    except Exception as e:
        print(f"Aviso: no se generó el Excel ({e}); los CSV sí se guardaron.")
    return archivos


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Audita y limpia un CSV o Excel.")
    ap.add_argument("archivo", nargs="?")
    ap.add_argument("--sin-imputar", action="store_true", help="marca los vacíos sin rellenarlos")
    args, _ = ap.parse_known_args()                    # ignora argumentos de Colab/Jupyter (-f ...)
    if not args.archivo or not os.path.isfile(args.archivo):
        print("Uso desde terminal: python limpiador.py archivo.csv|.xlsx [--sin-imputar]\n"
              "En un notebook:     from limpiador import leer, limpiar")
        if "ipykernel" not in sys.modules:
            sys.exit(1)
    else:
        tabla = leer(args.archivo)
        limpio, reporte = limpiar(tabla, imputar="no" if args.sin_imputar else "auto")
        for a in exportar(limpio, reporte, args.archivo.rsplit(".", 1)[0]):
            print("Guardado:", a)
