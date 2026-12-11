FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src \
    EGLASS_DB_PATH=/app/data/eglass_size_sync.sqlite3

WORKDIR /app

COPY pyproject.toml README.md ./
COPY config ./config
COPY src ./src
COPY tests ./tests

RUN mkdir -p /app/data

EXPOSE 8080

HEALTHCHECK --interval=20s --timeout=3s --start-period=5s --retries=3 \
    CMD python3 -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8080/healthz', timeout=2).read()"

CMD ["python3", "-m", "eglass_size_sync", "serve", "--host", "0.0.0.0", "--port", "8080", "--db", "/app/data/eglass_size_sync.sqlite3"]
