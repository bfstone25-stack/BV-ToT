import os
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    """Global configuration shared by all microservices.

    Values are typically injected via environment variables so that
    the same container image can run in local docker-compose or in
    a Kubernetes cluster without code changes.
    """

    APP_NAME: str = "BV-ToT-Reasoning"
    ENV: str = os.getenv("ENV", "local")

    # gRPC endpoint for the GPU worker service.
    GPU_WORKER_TARGET: str = os.getenv("GPU_WORKER_TARGET", "localhost:50051")

    # Caching layer (Redis)
    REDIS_URL: str = os.getenv("REDIS_URL", "redis://localhost:6379/0")

    # Object storage (S3-compatible)
    S3_ENDPOINT: str = os.getenv("S3_ENDPOINT", "http://localhost:9000")
    S3_BUCKET: str = os.getenv("S3_BUCKET", "bv-tot-data")
    S3_ACCESS_KEY: str = os.getenv("S3_ACCESS_KEY", "minioadmin")
    S3_SECRET_KEY: str = os.getenv("S3_SECRET_KEY", "minioadmin")

    # Spark cluster for offline analytics
    SPARK_MASTER: str = os.getenv("SPARK_MASTER", "local[*]")


settings = Settings()
