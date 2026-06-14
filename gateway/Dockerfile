FROM python:3.10-slim

WORKDIR /app

# Install a minimal dependency set for the CPU-bound gateway.
COPY requirements.txt .
RUN pip install --no-cache-dir fastapi uvicorn redis pydantic pydantic-settings \
    langgraph grpcio protobuf boto3 aiohttp mlflow \
    opentelemetry-api opentelemetry-sdk \
    opentelemetry-exporter-otlp-proto-grpc \
    opentelemetry-instrumentation-fastapi \
    opentelemetry-instrumentation-grpc \
    prometheus-client

COPY common/ /app/common/
COPY gateway/ /app/gateway/

ENV PYTHONPATH=/app

EXPOSE 8000

CMD ["uvicorn", "gateway.main:app", "--host", "0.0.0.0", "--port", "8000"]
