"""
OpenTelemetry tracing initialization / 链路追踪初始化模块

What is distributed tracing? / 什么是链路追踪？
  When a request arrives, the system automatically records which functions it
  passes through and how long each one takes. Jaeger visualizes this as a
  "call tree" so you can instantly see where time is being spent.

  当一个请求进来，系统自动记录它经过了哪些函数、每个函数花了多少时间。
  Jaeger 把这些数据画成"调用树"，让你一眼看出耗时瓶颈在哪里。

Three-level tracing as defined in the design doc / 设计文档规定的三层追踪：
  L1 — Total request latency  / 总请求延迟（整个 /reason 接口的耗时）
  L2 — Per-iteration latency  / 每步迭代耗时（ToT 每深入一层的时间）
  L3 — Per-component latency  / 具体组件耗时（Generate / 每个 Verify 的时间）

Span data is exported to Jaeger via the OTLP gRPC protocol.
追踪数据通过 OTLP gRPC 协议发送到 Jaeger 容器存储，可在 Jaeger UI 中查看。
"""
import logging
import os

from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor
from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import OTLPSpanExporter
from opentelemetry.sdk.resources import Resource

logger = logging.getLogger(__name__)


def setup_tracing(service_name: str) -> trace.Tracer:
    """
    Initialize the global tracer. Call this once at service startup.
    初始化全局追踪器，在服务启动时调用一次即可，后续代码无需重复配置。

    :param service_name: Service label shown in the Jaeger UI service list.
                         服务标识名，会显示在 Jaeger 界面的服务列表里，例如 "bvtot-gateway"。
    :return: Configured Tracer instance for creating spans manually.
             配置好的 Tracer 实例，用于在代码中手动创建计时区间（span）。
    """
    # Read Jaeger OTLP endpoint from env; defaults to the docker-compose service name
    # 从环境变量读取 Jaeger 地址，默认指向 docker-compose 里的 jaeger 容器
    jaeger_endpoint = os.environ.get("OTEL_EXPORTER_OTLP_ENDPOINT", "http://jaeger:4317")

    # Resource carries metadata labels (e.g. service name) attached to every span
    # Resource 是一组元数据标签，告诉 Jaeger 每条追踪数据来自哪个服务
    resource = Resource.create({"service.name": service_name})

    # TracerProvider is the "control center" that creates and manages all spans
    # TracerProvider 是追踪系统的总控，负责创建和管理所有的 span
    provider = TracerProvider(resource=resource)

    # OTLPSpanExporter sends spans to Jaeger via gRPC
    # insecure=True disables TLS — safe for internal Docker networking
    # OTLPSpanExporter 通过 gRPC 把 span 数据发给 Jaeger
    # insecure=True 表示不加密，在 Docker 内网里够用
    exporter = OTLPSpanExporter(endpoint=jaeger_endpoint, insecure=True)

    # BatchSpanProcessor buffers spans and sends them in bulk — much more efficient
    # than sending each span individually over the network
    # BatchSpanProcessor 把多个 span 攒在一起批量发送，比逐个发网络开销小很多
    provider.add_span_processor(BatchSpanProcessor(exporter))

    # Set as the global default — all subsequent trace.get_tracer() calls will use it
    # 设为全局默认，后续所有 trace.get_tracer() 都会自动用这个 provider
    trace.set_tracer_provider(provider)

    logger.info(
        "Tracing initialized / 链路追踪已初始化 → %s (service / 服务: %s)",
        jaeger_endpoint, service_name,
    )

    return trace.get_tracer(service_name)
