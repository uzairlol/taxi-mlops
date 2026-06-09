FROM python:3.11-slim

# Reproducible, non-interactive builds
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# Install dependencies first (layer-cached until requirements change)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Application source
COPY src/         /app/src/
COPY api/         /app/api/
COPY config.yaml  /app/config.yaml

# Pre-built model artifact (baked into image at build time)
COPY models/      /app/models/

# Processed feature parquet (baked in; feature_store.db is volume-mounted)
COPY data/processed/ /app/data/processed/

# Create the data directory so SQLite feature store can be written there
# when a volume is mounted at /app/data at runtime.
RUN mkdir -p /app/data

EXPOSE 8000

CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
