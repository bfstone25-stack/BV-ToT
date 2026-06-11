"""
Global configuration / 全局配置模块

All settings are read from environment variables so the same Docker image
can run in local dev, docker-compose, GCP Cloud Run, or a Kubernetes cluster
without any code changes — just change the env vars.

所有配置项都从环境变量中读取。这样同一份 Docker 镜像可以在本地开发、
docker-compose、GCP Cloud Run 或 Kubernetes 集群中无缝切换，
只需修改环境变量，代码不用改。

How to configure / 如何配置：
  Local dev:   copy .env.example → .env and fill in values
               复制 .env.example → .env 并填入配置值
  Docker:      pass via docker-compose environment section (reads from .env)
               通过 docker-compose 的 environment 字段传入（自动读取 .env）
  GCP GKE:     use K8s Secrets or Workload Identity; inject as env vars in PodSpec
               用 K8s Secrets 或 Workload Identity；在 PodSpec 里注入为环境变量
  GCP Cloud Run: set via Cloud Run environment variables or Secret Manager
                 通过 Cloud Run 的环境变量设置，或者用 Secret Manager 注入
"""
import os
from pydantic_settings import BaseSettings


class Settings(BaseSettings):

    # ── Application identity / 应用标识 ───────────────────────────────────────
    APP_NAME: str = "BV-ToT-Reasoning"

    # Runtime environment tag — used for log level decisions and feature flags
    # 运行环境标识，用于日志级别控制和功能开关
    # "local" → verbose logging; "prod" → warnings only
    # "local" → 详细日志；"prod" → 只输出警告以上
    ENV: str = os.getenv("ENV", "local")

    # ── gRPC / gRPC 通信 ───────────────────────────────────────────────────────
    # Address of the GPU worker's gRPC server, format: "host:port"
    # GPU Worker gRPC 服务的地址，格式：host:port
    # Local: "localhost:50051"  /  Docker: "worker-node:50051"
    # GKE: "worker-service.default.svc.cluster.local:50051"
    GPU_WORKER_TARGET: str = os.getenv("GPU_WORKER_TARGET", "localhost:50051")

    # ── Redis cache / Redis 缓存 ───────────────────────────────────────────────
    # Redis connection URL — used for verifier result caching
    # Redis 连接地址，用于缓存验证器计算结果，避免重复 GPU 调用
    # Local:         "redis://localhost:6379/0"
    # Docker:        "redis://redis:6379/0"
    # GCP Memorystore: "redis://10.x.x.x:6379/0"  (same Redis protocol)
    #                  (Memorystore 协议与标准 Redis 完全相同，换 IP 即可)
    REDIS_URL: str = os.getenv("REDIS_URL", "redis://localhost:6379/0")

    # ── Object storage / 对象存储 ─────────────────────────────────────────────
    # S3-compatible object storage.
    # 兼容 S3 协议的对象存储，三种模式只需改环境变量：
    #
    # Mode 1 — Local MinIO (dev):
    # 本地 MinIO（开发）：
    #   S3_ENDPOINT=http://localhost:9000
    #   S3_ACCESS_KEY=<minio-root-user>
    #   S3_SECRET_KEY=<minio-root-password>
    #
    # Mode 2 — AWS S3 (prod):
    # AWS S3（生产）：
    #   S3_ENDPOINT=""  (leave empty — boto3 uses default AWS endpoints)
    #   S3_ACCESS_KEY=<iam-access-key>
    #   S3_SECRET_KEY=<iam-secret-key>
    #
    # Mode 3 — GCP Cloud Storage via HMAC keys (prod):
    # GCP Cloud Storage，用 HMAC 密钥（生产）：
    #   S3_ENDPOINT=https://storage.googleapis.com
    #   S3_ACCESS_KEY=<gcs-hmac-access-key>
    #   S3_SECRET_KEY=<gcs-hmac-secret>
    # Or use Workload Identity on GKE — no keys needed at all.
    # GKE 上用 Workload Identity 则不需要任何密钥。
    S3_ENDPOINT: str = os.getenv("S3_ENDPOINT", "http://localhost:9000")
    S3_BUCKET: str = os.getenv("S3_BUCKET", "bvtot-lake")
    S3_ACCESS_KEY: str = os.getenv("S3_ACCESS_KEY", "")
    S3_SECRET_KEY: str = os.getenv("S3_SECRET_KEY", "")

    # ── Spark / 离线数据处理 ──────────────────────────────────────────────────
    # Spark master URL for offline ETL analytics
    # Spark 集群地址，用于离线数据分析和 ETL 任务
    SPARK_MASTER: str = os.getenv("SPARK_MASTER", "local[*]")

    # ── vLLM model serving / vLLM 模型推理服务 ────────────────────────────────
    # When USE_VLLM=true, the worker delegates all inference to an external
    # vLLM server via HTTP instead of loading model weights into its own process.
    # This enables PagedAttention: all ToT branches share the same KV Cache
    # in VRAM, dramatically reducing GPU memory usage.
    #
    # USE_VLLM=true 时，worker 通过 HTTP 把推理请求转发给外部 vLLM 服务，
    # 自身不加载模型权重。好处：vLLM 的 PagedAttention 让所有推理分支
    # 共享同一块 KV Cache，大幅降低显存占用，提升并发吞吐量。
    #
    # GCP: replace vLLM with Vertex AI Model Garden or Cloud Run + vLLM container.
    # GCP 上可以把 vLLM 换成 Vertex AI Model Garden，或部署 vLLM 容器到 Cloud Run。
    USE_VLLM: bool = os.getenv("USE_VLLM", "false").lower() == "true"
    VLLM_ENDPOINT: str = os.getenv("VLLM_ENDPOINT", "http://vllm-server:8080")
    VLLM_MODEL: str = os.getenv("VLLM_MODEL", "llava-hf/llava-1.5-7b-hf")

    # ── MLflow experiment tracking / MLflow 实验追踪 ──────────────────────────
    # URI of the MLflow tracking server where run params/metrics are logged.
    # MLflow 追踪服务器地址，推理实验的参数和指标会记录在这里。
    # Local:    "http://localhost:5000"
    # Docker:   "http://mlflow:5000"
    # GCP:      Use Cloud SQL as backend, GCS as artifact store. See docker-compose.yml.
    # GCP 上：用 Cloud SQL 做后端数据库，GCS 存实验文件。参考 docker-compose.yml 的注释。
    MLFLOW_TRACKING_URI: str = os.getenv("MLFLOW_TRACKING_URI", "http://mlflow:5000")
    MLFLOW_EXPERIMENT: str = os.getenv("MLFLOW_EXPERIMENT", "bvtot-reasoning")

    # ── OpenTelemetry / 链路追踪 ─────────────────────────────────────────────
    # OTLP endpoint for span export (Jaeger locally, Cloud Trace on GCP).
    # OpenTelemetry span 数据的发送地址（本地用 Jaeger，GCP 上用 Cloud Trace）。
    # Local / Docker: "http://jaeger:4317"
    # GCP Cloud Trace: "https://telemetry.googleapis.com:443"
    OTEL_EXPORTER_OTLP_ENDPOINT: str = os.getenv(
        "OTEL_EXPORTER_OTLP_ENDPOINT", "http://jaeger:4317"
    )

    # ── GCP-specific / GCP 专用配置 ───────────────────────────────────────────
    # These are only used when deploying to Google Cloud Platform.
    # 仅在部署到 GCP 时才会用到这些配置项。
    #
    # GCP_PROJECT_ID: Your GCP project ID (e.g. "my-project-123456").
    #                 你的 GCP 项目 ID（例如 "my-project-123456"）。
    #                 Used for Cloud Trace, Cloud Monitoring, Vertex AI integration.
    #                 用于 Cloud Trace、Cloud Monitoring 和 Vertex AI 集成。
    GCP_PROJECT_ID: str = os.getenv("GCP_PROJECT_ID", "")

    # GCP_REGION: Compute region for Cloud Run, GKE, Vertex AI workloads.
    # GCP 计算区域，适用于 Cloud Run、GKE、Vertex AI。
    GCP_REGION: str = os.getenv("GCP_REGION", "us-central1")


settings = Settings()
