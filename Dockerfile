FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    BACKEND_STORAGE_DIR=/app/storage \
    BACKEND_DB_PATH=/app/storage/jobs.db

WORKDIR /app

# Minimal native libraries needed by OpenCV / Open3D / Pillow
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements-local.txt requirements-backend.txt ./
RUN pip install --upgrade pip \
    && pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu \
    && pip install -r requirements-local.txt -r requirements-backend.txt

COPY ai_engine ./ai_engine
COPY backend ./backend
COPY docs/benchmark_stage3 ./docs/benchmark_stage3

RUN mkdir -p /app/storage
EXPOSE 8000

CMD ["uvicorn", "backend.app:app", "--host", "0.0.0.0", "--port", "8000"]
