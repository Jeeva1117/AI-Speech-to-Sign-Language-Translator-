# SignAI — AI Speech-to-Sign Language Translator (ISL & ASL)
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PORT=8000 \
    HOST=0.0.0.0

RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .
RUN pip install --upgrade pip && pip install -r requirements.txt

COPY backend/ ./backend/
COPY frontend/ ./frontend/
COPY training/ ./training/
COPY data/ ./data/
COPY assets/ ./assets/
COPY models/ ./models/
COPY dataset/WLASL/landmarks/ ./dataset/WLASL/landmarks/
COPY dataset/reports/ ./dataset/reports/
COPY dataset/dataset_registry.json dataset/az_coverage.json dataset/manifest.json dataset/sign_to_animation_registry.json ./dataset/
COPY hand_landmarker.task pose_landmarker.task ./

EXPOSE 8000

CMD ["sh", "-c", "uvicorn backend.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
