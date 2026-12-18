# syntax=docker/dockerfile:1
FROM python:3.12-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    FLEETOPS_INFERENCE_ARTIFACTS_DIR=/app/artifacts \
    FLEETOPS_INFERENCE_ORT_THREADS=1 \
    FLEETOPS_INFERENCE_API_KEY=change-me-in-production

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app ./app
COPY artifacts ./artifacts

RUN useradd --system --uid 10001 --create-home --shell /usr/sbin/nologin fleetops \
    && chown -R root:root /app \
    && chmod -R a+rX /app

USER 10001

EXPOSE 8000

HEALTHCHECK --interval=10s --timeout=3s --start-period=10s --retries=5 \
    CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/readyz', timeout=2).status == 200 else 1)"

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1", "--no-access-log"]
