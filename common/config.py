import os
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    """Global configuration shared by all microservices.

    Values are typically injected via environment variables so that
    the same container images can run in local docker-compose or in
    a Kubernetes cluster without code changes.
    """
    # APP名称
    APP_NAME: str = "BV-ToT-Reasoning"
    # 环境标识，从环境变量读取，默认 "local"
    ENV: str = os.getenv("ENV", "local")

    # gRPC endpoint for the GPU worker service.
    # 指定 GPU 工作服务的 gRPC 地址，默认开发用"localhost:50051"
    GPU_WORKER_TARGET: str = os.getenv("GPU_WORKER_TARGET", "localhost:50051")
    # Caching layer (Redis)
    # Redis 连接 URL数据库
    REDIS_URL: str = os.getenv("REDIS_URL", "redis://localhost:6379/0")

    # Object storage (S3-compatible)
    # 对象存储配置(S3 / MinIO)
    S3_ENDPOINT: str = os.getenv("S3_ENDPOINT", "http://localhost:9000")
    S3_BUCKET: str = os.getenv("S3_BUCKET", "bv-tot-data")
    S3_ACCESS_KEY: str = os.getenv("S3_ACCESS_KEY", "minioadmin")
    S3_SECRET_KEY: str = os.getenv("S3_SECRET_KEY", "minioadmin")

    # Spark cluster for offline analytics
    # 大数据处理配置，Spark 集群：用于离线数据分析
    SPARK_MASTER: str = os.getenv("SPARK_MASTER", "local[*]")


settings = Settings()
