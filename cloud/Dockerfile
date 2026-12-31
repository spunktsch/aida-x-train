# Unified single-container build for AIDA-X Cloud Studio on Google Cloud Run.
# Stage 1 builds the static Next.js Studio UI; Stage 2 serves both UI and FastAPI + Edge Impulse worker.

FROM node:22-alpine AS web-builder
WORKDIR /web

COPY web/package.json web/package-lock.json ./
RUN npm ci

COPY web/ ./
ENV STATIC_EXPORT=1
ENV NEXT_TELEMETRY_DISABLED=1
RUN npm run build

FROM python:3.11-slim
WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    libsndfile1 \
    && rm -rf /var/lib/apt/lists/*

COPY cloud/requirements.txt ./cloud/requirements.txt
RUN pip install --no-cache-dir -r cloud/requirements.txt

COPY core/ ./core/
COPY ei/ ./ei/
COPY cloud/ ./cloud/
COPY updated_capture_files.py rename_and_copy_aidax.py ./
COPY --from=web-builder /web/out /app/static

ENV PYTHONUNBUFFERED=1
ENV PORT=8080
ENV CLOUD_DATA_DIR=/tmp/aida_cloud_jobs
ENV STATIC_DIR=/app/static

EXPOSE 8080

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
  CMD python -c "import os, urllib.request; urllib.request.urlopen(f'http://127.0.0.1:{os.environ.get(\"PORT\", \"8080\")}/api/health', timeout=4)"

CMD ["sh", "-c", "uvicorn cloud.app:app --host 0.0.0.0 --port ${PORT}"]
