# syntax=docker/dockerfile:1.7
#
# SolarOps Triage Copilot API.
#   docker build -t solarops-triage-copilot .
#   docker run --env-file .env -p 8000:8000 solarops-triage-copilot
#
# If artifacts/model.joblib is in the build context it is baked in for fast
# start-up; otherwise the classifier is trained during the build (~1 min).

ARG PYTHON_VERSION=3.13

# ---------------------------------------------------------------------------
# Builder: resolve dependencies into an isolated venv
# ---------------------------------------------------------------------------
FROM python:${PYTHON_VERSION}-slim AS builder

ENV PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1
RUN python -m venv /opt/venv
ENV PATH=/opt/venv/bin:$PATH

WORKDIR /build
COPY requirements.txt constraints.txt ./
RUN pip install -r requirements.txt -c constraints.txt

# ---------------------------------------------------------------------------
# Runtime
# ---------------------------------------------------------------------------
FROM python:${PYTHON_VERSION}-slim AS runtime

ENV PATH=/opt/venv/bin:$PATH \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MLFLOW_DISABLE_AGENT_HINT=1

RUN useradd --create-home --uid 10001 app
WORKDIR /app
COPY --from=builder /opt/venv /opt/venv

COPY pyproject.toml ./
COPY core ./core
COPY ml_pipeline ./ml_pipeline
COPY rag_pipeline ./rag_pipeline
COPY agent ./agent
COPY api ./api
COPY evals ./evals
COPY scripts ./scripts
COPY data ./data
COPY artifacts ./artifacts

# Train only if no pre-built model was supplied. Build-time MLflow tracking goes to
# a throwaway SQLite DB and is removed, so the image carries just the model.
RUN if [ ! -f artifacts/model.joblib ]; then \
        echo "No artifacts/model.joblib in context: training during build"; \
        MLFLOW_TRACKING_URI=sqlite:////tmp/build-mlflow.db python -m ml_pipeline.train && \
        rm -rf /tmp/build-mlflow.db /app/mlruns; \
    fi \
    && chown -R app:app /app

USER app
EXPOSE 8000

# /health is 503 only when the model is missing; a Pinecone/LLM outage reports
# "degraded" with 200 so the container is not restarted for upstream problems.
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
    CMD python -c "import sys, urllib.request; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4).status == 200 else 1)"

CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000", "--proxy-headers"]
