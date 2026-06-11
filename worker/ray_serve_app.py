"""
BV-ToT Ray Serve 推理应用 / BV-ToT Ray Serve Inference Application

为什么同时用 gRPC + Ray Serve 两种调用方式？
Why have both gRPC and Ray Serve call paths?

  gRPC（已有）：gateway ← gRPC → worker
    优点：延迟极低（二进制协议）、强类型（protobuf 自动生成接口）
    缺点：扩缩容需手动管理，无法利用 Ray 并行调度

  Ray Serve（新增）：gateway ← HTTP → Ray Serve → [Vv, Vt, Vl] 并行
    优点：三个验证器自动并行（asyncio.gather 等价于 ray.get([...])），
          根据负载自动扩缩容（minReplicas/maxReplicas 控制 GPU Pod 数量），
          dashboard 可实时看到每个 deployment 的 QPS / latency
    缺点：HTTP JSON 比 gRPC 稍慢，但对 10-60s 的 ToT 推理来说可忽略

  两个路径同时存在，用环境变量切换：
    USE_RAY_SERVE=false  → gateway 走原有 gRPC（默认，本地开发用）
    USE_RAY_SERVE=true   → gateway 走 Ray Serve（K8s 生产用）

架构 / Architecture:
  ┌─────────────────────────────────────────────────────────┐
  │  BVToTPipelineDeployment  (entry point, 2 replicas)     │
  │    ↓ simultaneously calls ↓                             │
  │  ┌───────────┐  ┌──────────┐  ┌───────────────────┐    │
  │  │VisualVerif│  │TextVision│  │  LogicVerifier     │    │
  │  │  (Vv)     │  │  (Vt)    │  │  (Vl)             │    │
  │  │2 replicas │  │2 replicas│  │  2 replicas        │    │
  │  └───────────┘  └──────────┘  └───────────────────┘    │
  │    ↓ model call ↓                                       │
  │  InferenceDeployment  (1 replica, 1 GPU)                │
  └─────────────────────────────────────────────────────────┘

在 K8s head node 上部署（3行）/ Deploy on K8s head node (3 lines):
  ray.init("ray://ray-head.bvtot.svc.cluster.local:10001")
  from worker.ray_serve_app import bvtot_app
  serve.run(bvtot_app, host="0.0.0.0", port=8000)

本地开发调试 / Local development:
  RAY_SERVE_ENDPOINT=http://localhost:8001
  python worker/ray_serve_app.py   # 会启动一个本地 Ray 集群
"""
import asyncio
import json
import logging
import os
from typing import Any

import ray
from ray import serve
from starlette.requests import Request
from starlette.responses import JSONResponse

logger = logging.getLogger(__name__)


# ══════════════════════════════════════════════════════════════════════════════
# 1. 推理后端：包装 vLLM / Inference backend: wraps vLLM
# ══════════════════════════════════════════════════════════════════════════════

@serve.deployment(
    name="InferenceDeployment",
    num_replicas=1,
    # ray_actor_options 声明每个 replica 需要的资源
    # ray_actor_options declares resources required per replica
    ray_actor_options={"num_gpus": 1, "num_cpus": 2},
    # 请求队列最大长度——超出则返回 429，防止 GPU OOM
    # Max queue length — beyond this returns 429, prevents GPU OOM
    max_ongoing_requests=8,
)
class InferenceDeployment:
    """
    vLLM 推理后端，每个 replica 占用 1 块 GPU。
    vLLM inference backend; each replica occupies 1 GPU.

    调用方（验证器或管道）通过 DeploymentHandle 调用，不直接发 HTTP 请求。
    Callers (verifiers or pipeline) call via DeploymentHandle, not direct HTTP.
    """

    def __init__(self):
        # 根据 USE_VLLM 选择后端（本地 mock vs 真实 vLLM）
        # Choose backend based on USE_VLLM (local mock vs real vLLM)
        use_vllm = os.getenv("USE_VLLM", "false").lower() == "true"
        if use_vllm:
            from worker.inference.model_loader import VLLMInferenceEngine
            self._engine = VLLMInferenceEngine()
        else:
            from worker.inference.model_loader import InferenceEngine
            self._engine = InferenceEngine()
        logger.info("InferenceDeployment 初始化完成 / InferenceDeployment initialized, use_vllm=%s", use_vllm)

    async def generate(self, image_id: str, prompt: str) -> str:
        """生成推理候选答案 / Generate a reasoning candidate answer."""
        response = await self._engine.run_inference(image_id=image_id, prompt=prompt)
        return response.text if response else ""

    async def verify_visual(self, image_id: str, hypothesis: str) -> dict:
        """Vv: 视觉验证 / Visual hypothesis verification."""
        response = await self._engine.verify_visual(image_id=image_id, hypothesis=hypothesis)
        if not response:
            return {"is_valid": False, "confidence": 0.0, "feedback": "engine unavailable"}
        return {
            "is_valid": response.is_valid,
            "confidence": response.confidence,
            "feedback": response.feedback,
        }

    async def verify_text_vision(self, image_id: str, text: str) -> dict:
        """Vt: 文本视觉覆盖验证 / Text-vision entity coverage verification."""
        response = await self._engine.verify_text_vision_coverage(image_id=image_id, text=text)
        if not response:
            return {"is_valid": False, "confidence": 0.0, "feedback": "engine unavailable"}
        return {
            "is_valid": response.is_valid,
            "confidence": response.confidence,
            "feedback": response.feedback,
        }

    async def verify_logic(self, context: str, hypothesis: str) -> dict:
        """Vl: 逻辑一致性验证 / Logical consistency verification."""
        response = await self._engine.verify_logical_consistency(context=context, hypothesis=hypothesis)
        if not response:
            return {"is_consistent": False, "confidence": 0.0, "reason": "engine unavailable"}
        return {
            "is_consistent": response.is_consistent,
            "confidence": response.confidence,
            "reason": response.reason,
        }


# ══════════════════════════════════════════════════════════════════════════════
# 2. BV-ToT 主管道：并行调用3个验证器 / Main pipeline: parallel 3-verifier calls
# ══════════════════════════════════════════════════════════════════════════════

@serve.deployment(
    name="BVToTPipelineDeployment",
    num_replicas=2,   # 2 个 replica 分摊并发请求 / 2 replicas share concurrent requests
    ray_actor_options={"num_cpus": 1},
    max_ongoing_requests=20,
)
class BVToTPipelineDeployment:
    """
    BV-ToT 主推理管道，通过 Ray Serve 组合（Composition）调用推理后端。
    BV-ToT main pipeline using Ray Serve composition to call the inference backend.

    关键设计：三个验证器 Vv / Vt / Vl 在同一个 asyncio.gather() 里并行执行，
    比 gRPC 串行调用快约 3 倍（等待时间从最慢验证器决定，而非三者之和）。

    Key design: the three verifiers Vv / Vt / Vl run concurrently in asyncio.gather(),
    making it ~3× faster than sequential gRPC calls (wall time = slowest verifier, not sum).

    HTTP API:
      POST /reason
      Body: { "image_id": "...", "question": "...", "hypothesis": "...", "context": "..." }
      Response: { "answer": "...", "vv": {...}, "vt": {...}, "vl": {...}, "score": 0.0 }
    """

    def __init__(self, inference_handle: serve.handle.DeploymentHandle):
        # serve.handle 是 Ray Serve 的内部 RPC 机制
        # serve.handle is Ray Serve's internal RPC mechanism
        # 不同于 gRPC stub，它感知 replica 位置，自动路由到空闲的 GPU replica
        # Unlike gRPC stub, it's replica-aware and routes to idle GPU replicas
        self._inference = inference_handle
        logger.info("BVToTPipelineDeployment 初始化完成 / BVToTPipelineDeployment initialized")

    async def __call__(self, http_request: Request) -> JSONResponse:
        """
        HTTP 入口：接收 JSON 请求，并行运行推理 + 3 个验证器，返回得分。
        HTTP entry point: receive JSON, run inference + 3 verifiers in parallel, return score.
        """
        body = await http_request.json()
        image_id: str = body.get("image_id", "")
        question: str = body.get("question", "")
        hypothesis: str = body.get("hypothesis", "")
        context: str = body.get("context", "")

        # ── 第一步：生成候选答案 / Step 1: generate candidate answer ─────────────
        # 如果 hypothesis 已由 gateway 提供，直接用；否则先让 LLM 生成
        # If hypothesis already provided by gateway, use it; else generate first
        if not hypothesis:
            hypothesis = await self._inference.generate.remote(image_id, question)

        # ── 第二步：并行运行3个验证器 / Step 2: run 3 verifiers in parallel ──────
        # asyncio.gather + Ray Serve remote handle 实现真正的并行 I/O
        # asyncio.gather + Ray Serve remote handles achieve genuine parallel I/O
        vv_fut = self._inference.verify_visual.remote(image_id, hypothesis)
        vt_fut = self._inference.verify_text_vision.remote(image_id, hypothesis)
        vl_fut = self._inference.verify_logic.remote(context, hypothesis)

        vv, vt, vl = await asyncio.gather(
            asyncio.wrap_future(vv_fut._to_object_ref()),
            asyncio.wrap_future(vt_fut._to_object_ref()),
            asyncio.wrap_future(vl_fut._to_object_ref()),
        )

        # ── 第三步：计算综合得分 / Step 3: compute composite score ───────────────
        # BV-ToT 得分公式：score = α*Vv + β*Vt + δ*Vl
        # BV-ToT scoring formula: score = α*Vv + β*Vt + δ*Vl
        # 权重来自论文设定 / Weights from the paper
        alpha, beta, delta = 0.3, 0.3, 0.2
        score = (
            alpha * (vv.get("confidence", 0.0) if vv.get("is_valid") else 0.0)
            + beta * (vt.get("confidence", 0.0) if vt.get("is_valid") else 0.0)
            + delta * (vl.get("confidence", 0.0) if vl.get("is_consistent") else 0.0)
        )

        return JSONResponse({
            "answer": hypothesis,
            "score": round(score, 4),
            "verifiers": {
                "vv": vv,   # VisualVerifier 结果 / visual verifier result
                "vt": vt,   # TextVisionVerifier 结果
                "vl": vl,   # LogicVerifier 结果
            },
        })


# ══════════════════════════════════════════════════════════════════════════════
# 3. 应用组合：把 deployment 绑定在一起 / App binding: wire deployments together
# ══════════════════════════════════════════════════════════════════════════════

# Ray Serve 的 bind() 相当于依赖注入：
# Ray Serve's bind() is equivalent to dependency injection:
#   InferenceDeployment.bind() 先创建推理后端，
#   InferenceDeployment.bind() creates the inference backend first,
#   然后把它的 handle 注入到 BVToTPipelineDeployment
#   then injects its handle into BVToTPipelineDeployment
_inference_app = InferenceDeployment.bind()
bvtot_app = BVToTPipelineDeployment.bind(_inference_app)


# ══════════════════════════════════════════════════════════════════════════════
# 4. 本地启动入口（开发/测试用）/ Local startup entrypoint (dev/test)
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    # 本地开发时直接运行此文件即可启动 Ray Serve
    # During local development, run this file to start Ray Serve
    # 生产环境在 K8s head node 里通过 RayJob entrypoint 启动
    # In production, started via RayJob entrypoint on K8s head node

    ray.init(ignore_reinit_error=True)

    serve.start(
        detached=False,
        http_options={
            "host": "0.0.0.0",
            "port": 8001,   # 本地端口 8001，与 K8s Service 的 serve port 对应
        },
    )

    serve.run(bvtot_app)
    logger.info(
        "Ray Serve 已启动 / Ray Serve started. "
        "测试地址 / Test URL: http://localhost:8001/reason\n"
        "Ray Dashboard: http://localhost:8265"
    )

    # 保持进程运行 / Keep process running
    import time
    while True:
        time.sleep(10)
