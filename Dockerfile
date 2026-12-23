FROM python:3.12-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# El modelo se entrena al construir la imagen: así no se sube a Git
# y siempre queda con las mismas versiones de librerías que lo van a cargar
RUN python src/pipeline.py && python src/train.py

ENV PORT=8000
EXPOSE 8000
CMD gunicorn --bind 0.0.0.0:$PORT --workers 2 app:app
