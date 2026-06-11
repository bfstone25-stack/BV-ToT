"""
BV-ToT Mock gRPC Worker — 本地调试用，无需 GPU / For local debugging, no GPU needed
==================================================================================

这个文件实现了一个轻量级的 gRPC 服务器，用于在没有 NVIDIA GPU 的 Mac 上
模拟真实的 GPU Worker。它实现了 verifier.proto 里所有 6 个 RPC 方法，
返回随机但合理的模拟数据，让 gateway 的 LangGraph ToT 搜索流程可以完整跑通。

This is a lightweight gRPC server that mimics the real GPU Worker for local
development on Mac (no CUDA needed). It implements all 6 RPC methods from
verifier.proto with randomized but realistic mock responses, so the gateway's
LangGraph ToT search loop runs end-to-end.

运行方式 / How to run:
    cd /Users/blazefrankstone/Projects/BV-ToT
    PYTHONPATH=. python scripts/mock_worker.py

监听端口 / Port: 50051
"""

import asyncio
import logging
import random
import sys
import time

import grpc

# 把项目根目录加入模块搜索路径，确保能 import common.protos
# Add project root to module search path so we can import common.protos
sys.path.insert(0, ".")

from common.protos import verifier_pb2, verifier_pb2_grpc

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [MOCK-WORKER] %(levelname)s %(message)s",
)
logger = logging.getLogger(__name__)

# ── 模拟推理答案库 / Simulated inference answer pool ────────────────────────────
# 这些是 LLaVA 风格的答案，orchestration.py 会解析 "ASSISTANT:" 后面的内容
# These are LLaVA-style answers; orchestration.py parses the part after "ASSISTANT:"
_INFERENCE_ANSWERS = [
    "ASSISTANT: The image shows a busy street scene with multiple vehicles and pedestrians. "
    "There appears to be a traffic light at the intersection, and several storefronts are visible in the background.",
    "ASSISTANT: I can see an outdoor market with colorful stalls selling fruits and vegetables. "
    "People are browsing the produce, and the scene appears to be taken during daytime.",
    "ASSISTANT: The image depicts a modern office space with open-plan seating. "
    "Several people are working at computers, and natural light comes in through large windows.",
    "ASSISTANT: This appears to be a park scene with a pond or lake in the center. "
    "Trees surround the water, and a few people are walking along the path.",
    "ASSISTANT: The photograph shows a restaurant interior with wooden tables and warm lighting. "
    "The menu is visible on a chalkboard, and some patrons are seated at the counter.",
    "ASSISTANT: Based on the visual content, the image contains a domestic setting — "
    "specifically a living room with a sofa, coffee table, and television visible.",
]

# ── 模拟视觉验证反馈 / Simulated visual verification feedback ────────────────────
_VISUAL_FEEDBACK = [
    "Visual hypothesis is consistent with image features detected.",
    "Image content largely supports the stated hypothesis with minor gaps.",
    "High alignment between described elements and visual evidence.",
    "Detected scene objects match the hypothesis description.",
    "Visual confidence is moderate; key entities are identifiable.",
]

# ── 模拟文本视觉覆盖反馈 / Simulated text-vision coverage feedback ────────────────
_TEXT_VISION_FEEDBACK = [
    "All major entities in the text are visible in the image.",
    "Most text entities match image regions; 1 entity is ambiguous.",
    "Text coverage score is high; primary subjects confirmed visually.",
    "Entity overlap is strong between description and image content.",
    "Detected 4/5 described entities; coverage threshold met.",
]

# ── 模拟逻辑一致性反馈 / Simulated logical consistency feedback ───────────────────
_LOGICAL_REASONS = [
    "No contradictions detected between reasoning steps.",
    "Current hypothesis is consistent with prior inference chain.",
    "Logic flow is coherent; conclusion follows from premises.",
    "Reasoning chain maintains internal consistency.",
    "No conflicting claims found across reasoning history.",
]


class MockVerifierService(verifier_pb2_grpc.VerifierServiceServicer):
    """
    轻量级 mock 实现，不需要任何 GPU 或模型权重。
    Lightweight mock implementation — no GPU or model weights required.

    所有返回值都是合理范围内的随机数，足以驱动 BV-ToT 的 beam search 逻辑：
    - 大部分 confidence 分数 > 0.35（threshold），保证推理链能延伸
    - 偶尔低分模拟真实的剪枝行为（pruning）
    All return values are randomized within realistic ranges to drive BV-ToT
    beam search properly: most confidence > 0.35 (threshold) so branches grow,
    with occasional low scores to trigger real pruning behavior.
    """

    # ── RPC 1: 健康检查 / Health check ─────────────────────────────────────────
    async def Ping(self, request, context):
        logger.info("Ping: %s", request.msg)
        return verifier_pb2.PingResponse(msg=f"pong — mock worker is alive (echo: {request.msg})")

    # ── RPC 2: GPU 信息 / GPU info ──────────────────────────────────────────────
    async def GetGPUInfo(self, request, context):
        # 返回虚构的 A100 GPU 信息，让监控仪表盘显示合理数据
        # Return a fake A100 GPU profile so monitoring dashboards show sensible data
        logger.info("GetGPUInfo called")
        return verifier_pb2.GPUInfoResponse(
            gpu_name="NVIDIA A100-SXM4-80GB (MOCK)",
            cuda_version="12.1",
            vram_total=81920,                           # 80 GB in MB
            vram_free=random.randint(40000, 75000),     # 动态变化 / Dynamic
            temperature=random.uniform(45.0, 72.0),
            utilization=random.uniform(10.0, 85.0),
        )

    # ── RPC 3: 文本/图文推理 / Inference ────────────────────────────────────────
    async def RunInference(self, request, context):
        """
        模拟 LLaVA 推理，返回 "ASSISTANT: <答案>" 格式
        Mimics LLaVA inference; returns "ASSISTANT: <answer>" format.
        orchestration.py 会解析并提取 ASSISTANT: 后面的内容。
        orchestration.py will parse and extract the part after "ASSISTANT:".
        """
        logger.info("RunInference: image_id=%s prompt_len=%d", request.image_id, len(request.prompt))
        # 加一点延迟模拟真实模型调用（10~80ms）/ Simulate real model latency
        await asyncio.sleep(random.uniform(0.01, 0.08))
        answer = random.choice(_INFERENCE_ANSWERS)
        return verifier_pb2.InferenceResponse(text=answer)

    # ── RPC 4: Vv — 视觉假设验证 / Visual hypothesis verification ───────────────
    async def VerifyVisual(self, request, context):
        """
        Vv 验证器：检查假设是否有视觉依据。
        Vv verifier: check if hypothesis is visually grounded.

        confidence 范围 [0.45, 0.92]，大多数会超过 threshold=0.35
        Confidence range [0.45, 0.92]; most scores exceed threshold=0.35
        """
        await asyncio.sleep(random.uniform(0.02, 0.06))
        confidence = random.uniform(0.45, 0.92)
        logger.info("VerifyVisual: image_id=%s conf=%.3f", request.image_id, confidence)
        return verifier_pb2.VisualResponse(
            is_valid=True,
            confidence=confidence,
            feedback=random.choice(_VISUAL_FEEDBACK),
        )

    # ── RPC 5: Vt — 文本视觉覆盖验证 / Text-vision coverage check ───────────────
    async def VerifyTextVisionCoverage(self, request, context):
        """
        Vt 验证器：检查文本描述中的实体在图像里是否都能找到。
        Vt verifier: check if entities in the text appear in the image.

        confidence 范围 [0.40, 0.88]，偶尔低分触发真实剪枝行为
        Range [0.40, 0.88]; occasional low scores trigger real pruning
        """
        await asyncio.sleep(random.uniform(0.02, 0.06))
        # 有 10% 概率给出较低分数，测试 pruning 逻辑 / 10% chance of low score to test pruning
        if random.random() < 0.10:
            confidence = random.uniform(0.20, 0.34)
        else:
            confidence = random.uniform(0.40, 0.88)
        logger.info("VerifyTextVisionCoverage: conf=%.3f", confidence)
        return verifier_pb2.TextVisionResponse(
            is_valid=confidence >= 0.35,
            confidence=confidence,
            feedback=random.choice(_TEXT_VISION_FEEDBACK),
        )

    # ── RPC 6: Vl — 逻辑一致性验证 / Logical consistency check ─────────────────
    async def VerifyLogicalConsistency(self, request, context):
        """
        Vl 验证器：检查新假设是否与已有推理历史存在逻辑矛盾。
        Vl verifier: check if new hypothesis contradicts prior reasoning.

        confidence 范围 [0.50, 0.95]，逻辑一致性通常较高
        Range [0.50, 0.95]; logical consistency is typically high
        """
        await asyncio.sleep(random.uniform(0.01, 0.04))
        confidence = random.uniform(0.50, 0.95)
        logger.info("VerifyLogicalConsistency: conf=%.3f", confidence)
        return verifier_pb2.LogicalConsistencyResponse(
            is_consistent=True,
            confidence=confidence,
            reason=random.choice(_LOGICAL_REASONS),
        )


async def serve():
    """
    启动 async gRPC 服务器，监听 50051 端口
    Start async gRPC server listening on port 50051.

    使用 grpc.aio（asyncio 原生）匹配真实 worker/server.py 的实现方式，
    保证 mock 和真实 worker 行为完全一致。
    Using grpc.aio (asyncio-native) to match the real worker/server.py
    so mock behavior is identical to the real server.
    """
    port = 50051
    server = grpc.aio.server()
    verifier_pb2_grpc.add_VerifierServiceServicer_to_server(MockVerifierService(), server)
    listen_addr = f"[::]:{port}"
    server.add_insecure_port(listen_addr)

    logger.info("=" * 60)
    logger.info("BV-ToT Mock Worker 启动 / starting on port %d", port)
    logger.info("所有 6 个 RPC 方法均已就绪 / All 6 RPC methods ready")
    logger.info("无需 GPU / No GPU required")
    logger.info("按 Ctrl+C 停止 / Press Ctrl+C to stop")
    logger.info("=" * 60)

    await server.start()

    try:
        await server.wait_for_termination()
    except KeyboardInterrupt:
        logger.info("收到停止信号，正在关闭... / Shutting down...")
        await server.stop(grace=2)


if __name__ == "__main__":
    asyncio.run(serve())
