FROM python:3.12-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY backend/ ./backend/
COPY ml/weights/nacare_cls.onnx ./ml/weights/nacare_cls.onnx
COPY ml/weights/class_names.json ./ml/weights/class_names.json
COPY ml/weights/prototypes.json ./ml/weights/prototypes.json
COPY web/ ./web/
COPY Dataset_Clean/ ./Dataset_Clean/

RUN mkdir -p /app/backend/feedback_images && chmod -R 777 /app/backend

EXPOSE 10000
CMD ["sh", "-c", "uvicorn main:app --app-dir /app/backend --host 0.0.0.0 --port ${PORT:-10000}"]
