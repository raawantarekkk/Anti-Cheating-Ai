# syntax=docker/dockerfile:1
# -----------------------------------------------------------------------
# Anti-Cheating AI Microservice — Production Dockerfile
# Base: python:3.10-slim  (Debian Bookworm slim)
# -----------------------------------------------------------------------

FROM python:3.10-slim

# ---------------------- System dependencies ----------------------------
# libGL + libglib: required by OpenCV and MediaPipe
RUN apt-get update && apt-get install -y --no-install-recommends \
        libgl1 \
        libglib2.0-0 \
        libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# ---------------------- Working directory ------------------------------
WORKDIR /app

# ---------------------- Python dependencies ----------------------------
# Copy requirements first for layer caching
COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir -r requirements.txt

# ---------------------- Application code -------------------------------
COPY app/    ./app/
COPY models/ ./models/

# ---------------------- Pre-download Models ----------------------------
# Download YOLO model at build time to prevent slow startup/download in production
RUN python -c "from ultralytics import YOLO; YOLO('models/yolov8n.pt')"

# ---------------------- Runtime ----------------------------------------
# PORT is injected by Railway/Render; defaults to 8000
ENV PORT=8000
ENV PYTHONUNBUFFERED=1
ENV PYTHONDONTWRITEBYTECODE=1
EXPOSE 8000

# Use shell form so $PORT expands correctly
CMD uvicorn app.main:app --host 0.0.0.0 --port $PORT --workers 1
