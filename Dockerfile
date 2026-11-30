# Stage 1: Build the React + Vite + Three.js frontend
FROM node:22-slim AS frontend-builder

WORKDIR /app/frontend

COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci

COPY frontend/ ./
RUN npm run build


# Stage 2: Python 3.11 runtime with FastAPI + YOLOv8 + PyTorch LSTM + built SPA
FROM python:3.11-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=8000 \
    ULTRALYTICS_CONFIG_DIR=/tmp/ultralytics

WORKDIR /app

# System libraries required by OpenCV and video decoding
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender1 \
    ffmpeg \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Install CPU PyTorch first so ultralytics reuses it instead of pulling CUDA wheels
RUN pip install --no-cache-dir \
    torch torchvision --index-url https://download.pytorch.org/whl/cpu && \
    pip install --no-cache-dir \
    ultralytics \
    opencv-python-headless \
    fastapi \
    "uvicorn[standard]" \
    websockets \
    pydantic \
    PyYAML \
    numpy \
    pandas \
    python-dotenv

# Copy backend source, configs, pre-trained weights, and 4-way demo feeds
COPY traffic_signal_ml/configs ./traffic_signal_ml/configs
COPY traffic_signal_ml/src ./traffic_signal_ml/src
COPY traffic_signal_ml/main.py ./traffic_signal_ml/main.py
COPY traffic_signal_ml/artifacts/detector_best.pt ./traffic_signal_ml/artifacts/detector_best.pt
COPY traffic_signal_ml/artifacts/lstm_predictor.pt ./traffic_signal_ml/artifacts/lstm_predictor.pt
COPY traffic_signal_ml/artifacts/demo_videos ./traffic_signal_ml/artifacts/demo_videos

# Copy compiled React frontend from Stage 1
COPY --from=frontend-builder /app/frontend/dist ./frontend/dist

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=25s --retries=3 \
    CMD curl -fsS http://127.0.0.1:${PORT}/api/health || exit 1

CMD ["sh", "-c", "uvicorn src.server.api:app --app-dir traffic_signal_ml --host 0.0.0.0 --port ${PORT}"]
