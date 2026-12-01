FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

COPY requirements-api.txt .
RUN pip install -r requirements-api.txt

COPY src ./src

RUN useradd --create-home --uid 1000 app && mkdir -p data/index data/raw && chown -R app data
USER app

# Inside the container the API listens on all interfaces; docker-compose.yml publishes
# the port on the host's 127.0.0.1 only.
ENV API_HOST=0.0.0.0 \
    API_PORT=8000
EXPOSE 8000

CMD ["python", "-m", "src.api.main"]
