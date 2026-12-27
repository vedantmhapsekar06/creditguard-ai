FROM python:3.11-slim

RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home app
WORKDIR /app
ENV PYTHONUNBUFFERED=1 PYTHONPATH=/app/src PORT=7860

COPY requirements-serve.txt .
RUN pip install --no-cache-dir -r requirements-serve.txt
COPY src src
COPY web web
COPY models models
COPY data/processed data/processed
COPY reports/results.json reports/results.json

USER app
EXPOSE 7860
CMD ["sh", "-c", "uvicorn creditguard.api:app --host 0.0.0.0 --port ${PORT}"]
