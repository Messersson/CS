FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    TZ=Asia/Shanghai \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# Timezone data + libgomp1 (OpenMP runtime required by LightGBM/XGBoost)
RUN apt-get update \
    && apt-get install -y --no-install-recommends tzdata libgomp1 \
    && ln -snf /usr/share/zoneinfo/$TZ /etc/localtime \
    && echo $TZ > /etc/timezone \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt pyproject.toml ./
RUN pip install --upgrade pip \
    && pip install -r requirements.txt

COPY run_server.py VERSION CHANGELOG.md ./
COPY src ./src
COPY web ./web
COPY scripts ./scripts

# Run as non-root user; /app/data is mounted as a persistent host volume
RUN useradd --create-home --shell /bin/bash appuser \
    && mkdir -p /app/data /app/logs \
    && chown -R appuser:appuser /app

USER appuser

EXPOSE 8765

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8765/api/health', timeout=4).read()" || exit 1

CMD ["python", "run_server.py", "--host", "0.0.0.0", "--port", "8765"]
