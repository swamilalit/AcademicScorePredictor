# Stage 1 trains both models from the public data, so the image is reproducible from source.
# In production the API would instead pull the MLflow `champion` versions (see README).
FROM python:3.12-slim AS train
ENV PIP_NO_CACHE_DIR=1 PYTHONUNBUFFERED=1 MLFLOW_DISABLE_AGENT_HINT=1
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install ".[train]"
ARG TRIALS=40
RUN python -m scorepredictor.train --stage start --trials ${TRIALS} \
 && python -m scorepredictor.train --stage mid --trials ${TRIALS}

# Stage 2: slim serving image with only the serving dependencies and the trained models.
FROM python:3.12-slim
ENV PIP_NO_CACHE_DIR=1 PYTHONUNBUFFERED=1 MODELS_DIR=/app/models
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
LABEL org.opencontainers.image.source="https://github.com/swamilalit/AcademicScorePredictor" \
      org.opencontainers.image.licenses="MIT"
WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install ".[serve]"
COPY --from=train /app/models ./models
RUN useradd --create-home --uid 10001 app
USER app
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"
CMD ["uvicorn", "scorepredictor.api:app", "--host", "0.0.0.0", "--port", "8000"]
