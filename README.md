# campanas-mlops

Estimación de las conversiones esperables por campaña y día, dado el volumen entregado (gasto e impresiones): limpieza auditada, modelado sin fuga de datos, API, pruebas automáticas, CI y despliegue con Docker.

**Usos:** detectar fallas de medición (muchas menos conversiones de las esperables para el volumen del día suelen indicar un píxel o una página caída), evaluar el rendimiento separando volumen de calidad, y planear cuando las impresiones se contratan por adelantado.

**Resultado:** el modelo reduce el error (MAE) un 32 % frente al baseline (promedio histórico por campaña), evaluado en noviembre con entrenamiento de julio a octubre.

| | MAE | RMSE | R² |
|---|---|---|---|
| Baseline | 18,4 | 42,8 | 0,70 |
| Modelo (Random Forest en Pipeline) | 12,5 | 29,7 | 0,85 |

## Estructura

```
data/                     datos de entrada (CSV)
notebooks/
  01_limpieza.ipynb       exploración, los 6 errores, limpieza manual vs automática, contraste con Power Query
  02_modelo.ipynb         regresión, demostración de fuga, validación temporal, clasificación, clustering
src/
  pipeline.py             carga, limpieza y validación (lo que no aprende de los datos)
  train.py                split por fecha, control de fuga, baseline, Pipeline y guardado del modelo
  limpiador.py            auditor/limpiador genérico para cualquier tabla (reporte por fila y columna)
app.py                    API Flask: /health y /predict
tests/                    pytest: pipeline, entrenamiento sin fuga, API y limpiador (59 pruebas)
Dockerfile                imagen de producción (entrena el modelo al construirse)
.github/workflows/ci.yml  CI: pipeline + entrenamiento + pruebas + build de Docker en cada push
```

## Cómo correrlo

```bash
pip install -r requirements.txt -r requirements-dev.txt
python src/pipeline.py      # limpia y valida -> data/metrics_clean.csv
python src/train.py         # entrena -> models/model_conversions.joblib (solo si le gana al baseline)
pytest -q                   # 59 pruebas
flask --app app run         # API local en http://127.0.0.1:5000
```

Con Docker:

```bash
docker build -t campanas-mlops .
docker run -p 8000:8000 campanas-mlops
```

## Probar la API

```bash
curl -X POST http://127.0.0.1:5000/predict -H "Content-Type: application/json" \
  -d '{"channel":"Search","objective":"conversion","client":"RetailMax","spend_cop":1500000,"impressions":120000,"dow":2}'
```

Un campo numérico puede llegar como `null`: el imputador del Pipeline lo rellena con lo aprendido en entrenamiento. Un texto en un campo numérico o un campo faltante devuelven error 400.

## Datos y limpieza

Los datos originales tenían 6 tipos de error: 25 filas duplicadas, 30 clics vacíos, 15 gastos negativos, 15 fechas en formato día/mes/año mezcladas con año-mes-día, 5 filas con más clics que impresiones y el canal escrito de varias formas. El detalle de cada decisión está en `notebooks/01_limpieza.ipynb`.

`src/limpiador.py` sirve para cualquier tabla nueva:

```python
from limpiador import leer, limpiar
df_limpio, reporte = limpiar(leer("archivo.csv"), modo="preguntar")   # la primera vez, con menú
df_limpio, reporte = limpiar(leer("archivo.csv"), decisiones=decisiones)  # luego, sin preguntas
```

## Cómo se evita la fuga de datos (data leakage)

| Paso | Dónde va | Por qué |
|---|---|---|
| Formatos de fecha, duplicados, signo del gasto, texto del canal | `src/pipeline.py` (antes del split) | No aprende nada de los datos: es verdad para cualquier fila |
| Clics imposibles (clics > impresiones) | `src/pipeline.py`: se **vacían**, no se rellenan | Rellenar con una mediana usaría datos del futuro |
| Imputar vacíos y codificar categorías | `SimpleImputer` + `OneHotEncoder` **dentro del Pipeline** en `src/train.py` | Se aprenden solo con entrenamiento y se guardan con el modelo |
| Split | Por fecha (`CORTE = 2026-11-01`) | En producción siempre se predice el futuro |
| Variables | Sin `clicks` ni `conversions` del mismo día | No se conocen en el momento de predecir |

`train.py` ejecuta `revisar_fuga()` y se detiene si el entrenamiento tiene fechas del periodo de prueba o si una variable prohibida entra al modelo. `tests/test_train.py` comprueba que la mediana del imputador sale solo del entrenamiento.

## Decisiones de diseño

- **Baseline obligatorio:** si el modelo no le gana al promedio histórico por campaña, `train.py` falla y no se guarda.
- **El modelo no se sube a Git:** se entrena al construir la imagen, con las mismas versiones de librerías que lo cargan.
- **Validación que falla rápido:** si los datos llegan mal, el pipeline se detiene en vez de entregar datos malos al modelo.

## Limitación conocida

Las impresiones y el gasto reales se conocen al terminar el día. Con solo información previa (presupuesto, día de la semana e historia de los 7 días anteriores) el modelo no le gana al promedio por campaña (MAE 19,2 frente a 18,4), así que **no es un pronóstico del día siguiente**. Para pronosticar habría que predecir primero las impresiones a partir del presupuesto (modelo en dos etapas) o usarlas cuando vienen contratadas. El análisis está en `notebooks/02_modelo.ipynb`, sección 6.1.

## Siguientes pasos para producción real

Registro de experimentos y modelos (MLflow), monitoreo de deriva de datos y del error, reentrenamiento programado y alertas.
