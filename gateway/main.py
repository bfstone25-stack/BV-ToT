"""
BV-ToT Gateway — FastAPI application entry point
BV-ToT Gateway — FastAPI 应用入口

This file does three things / 这个文件做三件事：
  1. Start the FastAPI app and expose /reason, /health, /metrics endpoints
     启动 FastAPI 应用，对外暴露 /reason（推理）、/health（健康检查）、/metrics（指标）接口
  2. Initialize distributed tracing (OpenTelemetry) at startup so every
     request is automatically traced and visible in Jaeger
     应用启动时初始化链路追踪（OpenTelemetry），让每个请求自动被记录并在 Jaeger 可见
  3. Expose /metrics so Prometheus can scrape system performance data
     暴露 /metrics 接口，让 Prometheus 定期来抓取系统性能指标

Architecture / 架构：
  Client → NGINX (port 80) → Gateway (port 8000) → LangGraph ToT loop
                                                  → Worker gRPC → vLLM
  客户端 → NGINX（80端口）→ Gateway（8000端口）→ LangGraph ToT 搜索
                                               → Worker gRPC → vLLM 模型服务
"""
import logging
import time
import uuid

import uvicorn
from fastapi import Depends, FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from pydantic import BaseModel

from common.metrics import REASONING_ERRORS, REASONING_LATENCY, REASONING_REQUESTS
from common.schemas import ReasoningResponse, SearchState
from common.telemetry import setup_tracing
from gateway.core.brain import BVToTEngine
from gateway.middleware.auth import check_rate_limit, verify_api_key

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ── Application initialization / 应用初始化 ───────────────────────────────────

app = FastAPI(
    title="BV-ToT Gateway Service",
    description=(
        "Bidirectional Visual Tree-of-Thoughts reasoning API. "
        "图文双向验证思维树推理 API。"
    ),
    version="1.0.0",
)

# CORS middleware: allows browsers and API clients from any origin to call this API.
# CORS 中间件：允许任意来源的浏览器和 API 客户端调用这个接口。
# In production, replace "*" with your actual frontend domain for better security.
# 生产环境建议把 "*" 换成实际的前端域名，安全性更高。
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_headers=["*"],
    allow_methods=["*"],
)

# FastAPIInstrumentor auto-generates an OTel span for every HTTP request (L1 tracing).
# FastAPIInstrumentor 为每个 HTTP 请求自动生成一个 OTel span（L1 层追踪）。
# This means /reason calls show up in Jaeger without any extra code.
# 这样 /reason 调用无需额外代码就能在 Jaeger 里看到完整调用链。
FastAPIInstrumentor.instrument_app(app)

# Initialize the tracer at startup — sends spans to Jaeger via OTLP gRPC.
# 启动时初始化追踪器——通过 OTLP gRPC 把 span 数据发送到 Jaeger。
# "bvtot-gateway" is the service name shown in the Jaeger service list.
# "bvtot-gateway" 是这个服务在 Jaeger 界面里的服务名称。
setup_tracing("bvtot-gateway")

# Single engine instance — created once at startup to avoid repeated graph compilation.
# 单例推理引擎——启动时创建一次，避免每次请求都重新编译 LangGraph 图。
_engine = BVToTEngine()


# ── Endpoint: health check / 健康检查接口 ────────────────────────────────────

@app.get("/health")
async def health() -> dict:
    """
    Liveness check used by Docker HEALTHCHECK, K8s liveness probes, and NGINX.
    供 Docker HEALTHCHECK、K8s liveness probe 和 NGINX 使用的存活检查接口。

    Returns 200 OK if the service is up. No dependency checks here — those
    belong in a separate readiness probe.
    服务在线就返回 200 OK。这里不检查依赖服务——那是 readiness probe 的职责。
    """
    return {"status": "ok"}


# ── Endpoint: Prometheus metrics / Prometheus 指标接口 ───────────────────────

@app.get("/metrics")
async def metrics() -> Response:
    """
    Prometheus text-format metrics endpoint.
    Prometheus 文本格式指标接口。

    Prometheus scrapes this endpoint every ~15 seconds (configured in prometheus.yml).
    It stores the values in a time-series database and Grafana draws charts from it.
    Prometheus 每约 15 秒访问这个接口一次（在 prometheus.yml 中配置）。
    它把数字存入时序数据库，Grafana 从中查询数据画成图表。

    This endpoint is protected by NGINX: only internal Docker IPs can access it.
    这个接口受 NGINX 保护：只有内部 Docker 网络 IP 才能访问。
    """
    # generate_latest() serializes all in-memory Counter/Histogram/Gauge values
    # into the Prometheus text format that Prometheus scraper understands.
    # generate_latest() 把内存里所有 Counter/Histogram/Gauge 的当前值
    # 序列化成 Prometheus 能读懂的文本格式。
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


# ── Endpoint: main reasoning API / 主推理接口 ─────────────────────────────────

class ReasonRequest(BaseModel):
    """Request body for POST /reason. / POST /reason 的请求体。"""
    question: str
    image_id: str


@app.post("/reason", response_model=ReasoningResponse)
async def reason(
    request: ReasonRequest,
    http_request: Request,
    _api_key: str = Depends(verify_api_key),   # API Key 认证 / API Key auth
) -> ReasoningResponse:
    """
    BV-ToT main reasoning endpoint.
    BV-ToT 主推理接口。

    Accepts a question and an image ID, runs the Tree-of-Thoughts search
    (Generate → VerifyAndScore → [loop or END]), and returns the final answer
    along with all surviving reasoning branches.

    接收问题和图片 ID，运行思维树搜索
    （Generate → VerifyAndScore → [继续循环 或 结束]），
    返回最终答案和所有推理分支的完整记录。

    Response time: typically 10-60s depending on tree depth and GPU speed.
    响应时间：取决于树的深度和 GPU 速度，通常 10-60 秒。
    """
    trace_id = str(uuid.uuid4())  # Unique ID for correlating logs across services / 唯一请求 ID，跨服务日志关联用

    logger.info(
        "Reasoning request received / 收到推理请求: trace_id=%s image_id=%s question=%.80s",
        trace_id, request.image_id, request.question,
    )

    # Increment request counter (L1 Prometheus metric) / 请求计数器 +1（L1 Prometheus 指标）
    # 限流检查（超出则抛 429）/ Rate limit check (raises 429 if exceeded)
    check_rate_limit(http_request, "reason")

    REASONING_REQUESTS.inc()
    start_time = time.perf_counter()

    try:
        # Build the initial LangGraph state dict.
        # 构建初始的 LangGraph 状态字典。
        # active_branches=[] means the search starts fresh from root.
        # active_branches=[] 表示从根节点开始全新的搜索。
        init_state = SearchState(
            trace_id=trace_id,
            question=request.question,
            image_id=request.image_id,
            active_branches=[],
        ).dict()

        # ainvoke runs the LangGraph graph asynchronously:
        # ainvoke 异步运行 LangGraph 图：
        #   generate → verify_and_score → [route: continue or end] → ...
        final_state = await _engine.app.ainvoke(init_state)

        answer = final_state.get("final_answer") or "No answer available."
        branches = final_state.get("active_branches") or []

        return ReasoningResponse(
            trace_id=trace_id,
            answer=answer,
            branches=branches,
        )

    except Exception as exc:
        # Increment error counter and propagate — FastAPI returns 500 automatically.
        # 失败计数器 +1，然后把异常抛出——FastAPI 自动返回 500 状态码。
        REASONING_ERRORS.inc()
        logger.error(
            "Reasoning failed / 推理失败: trace_id=%s error=%s", trace_id, exc, exc_info=True
        )
        raise

    finally:
        # Record end-to-end latency regardless of success or failure.
        # 无论成功还是失败，都记录本次请求的端到端延迟。
        elapsed = time.perf_counter() - start_time
        REASONING_LATENCY.observe(elapsed)
        logger.info(
            "Request complete / 请求完成: trace_id=%s elapsed=%.3fs", trace_id, elapsed
        )


if __name__ == "__main__":
    uvicorn.run(
        "main:app",
        host="0.0.0.0",   # Listen on all interfaces — required inside a container / 监听所有接口，容器内必须用 0.0.0.0
        port=8000,
        reload=True,       # Hot-reload on file changes (dev only) / 文件改动后自动重启（仅开发环境）
        log_level="info",
    )
