"""
BV-ToT GPU Worker — Async gRPC server entry point
BV-ToT GPU Worker — 异步 gRPC 服务端入口

Why async gRPC (grpc.aio)? / 为什么用异步 gRPC？
  The original sync gRPC server used a thread-pool (ThreadPoolExecutor).
  Each concurrent request occupied a thread. With many ToT branches running
  in parallel, threads piled up and wasted memory waiting on GPU I/O.

  原来的同步 gRPC 服务器用线程池处理并发请求。每条 ToT 分支并行运行时，
  会有很多线程在等 GPU 返回结果，大量占用内存却没有在做实际工作。

  grpc.aio runs on asyncio instead of threads. The event loop can handle
  many concurrent requests with a single OS thread — much more efficient
  when most time is spent waiting (GPU calls, HTTP to vLLM).

  grpc.aio 基于 asyncio 而不是线程。事件循环用单个操作系统线程就能处理
  大量并发请求——在大部分时间都在等待（GPU 调用、HTTP 请求到 vLLM）的
  场景下，效率远高于线程池。

  This also matches the gateway's async FastAPI style, making the whole
  codebase consistent. / 这也与 gateway 的异步 FastAPI 风格一致，整个代码库风格统一。

gRPC methods exposed / 暴露的 gRPC 方法：
  1. Ping                          — health check         / 健康检查
  2. GetGPUInfo                    — GPU status           / GPU 状态查询
  3. RunInference                  — generate a candidate / 生成推理候选答案
  4. VerifyVisual (Vv)             — visual check         / 视觉假设验证
  5. VerifyTextVisionCoverage (Vt) — entity coverage      / 文本实体覆盖验证
  6. VerifyLogicalConsistency (Vl) — logic check          / 逻辑一致性验证
"""
import asyncio
import logging

import grpc
import grpc.aio
import torch

from common.config import settings
from common.protos import verifier_pb2, verifier_pb2_grpc
from worker.inference.model_loader import InferenceEngine, VLLMInferenceEngine

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class WorkerService(verifier_pb2_grpc.VerifierServiceServicer):
    """
    Async gRPC service implementation — routes each RPC to the inference engine.
    异步 gRPC 服务实现类——把每个 RPC 调用路由到对应的推理引擎方法。

    All methods are async (async def) to work with grpc.aio's event loop.
    All methods are async (async def) to integrate seamlessly with grpc.aio and asyncio.
    所有方法都是 async def，与 grpc.aio 的事件循环无缝配合。
    """

    def __init__(self):
        # Select inference backend based on environment variable USE_VLLM
        # 根据环境变量 USE_VLLM 选择推理后端
        if settings.USE_VLLM:
            # vLLM mode: this worker is stateless — no GPU memory held here.
            # All inference is forwarded via HTTP to the external vLLM server.
            # vLLM 模式：worker 本身无状态，不持有模型权重。
            # 所有推理请求通过 HTTP 转发给外部 vLLM 服务。
            self.inferenceengine = VLLMInferenceEngine()
            logger.info("Backend: vLLM server at %s / 推理后端：vLLM 服务 %s", settings.VLLM_ENDPOINT, settings.VLLM_ENDPOINT)
        else:
            # Transformers mode: load model weights into this process at startup.
            # Requires a local GPU. Good for single-machine development.
            # Transformers 模式：启动时在本进程内加载模型权重。
            # 需要本机有 GPU，适合单机开发调试。
            self.inferenceengine = InferenceEngine()
            self.inferenceengine.onlineload()
            logger.info("Backend: local Transformers (HuggingFace) / 推理后端：本地 Transformers 模型")

    # ── 1. Health check / 健康检查 ────────────────────────────────────────────
    async def Ping(self, request, context):
        """Simple ping-pong to verify the worker is reachable. / 简单 ping-pong，确认 worker 在线。"""
        return verifier_pb2.PingResponse(msg=f"pong: {request.msg}")

    # ── 2. GPU status / GPU 状态查询 ──────────────────────────────────────────
    async def GetGPUInfo(self, request, context):
        """
        Return current GPU status: name, CUDA version, VRAM total/free.
        返回当前 GPU 状态：型号、CUDA 版本、显存总量/剩余量。
        Returns CPU_ONLY if no GPU is available (e.g., in CI or dev without GPU).
        没有 GPU 时（如 CI 环境或无 GPU 的开发机）返回 CPU_ONLY。
        """
        try:
            if not torch.cuda.is_available():
                return verifier_pb2.GPUInfoResponse(
                    gpu_name="CPU_ONLY",
                    cuda_version="NONE",
                    vram_total=0,
                    vram_free=0,
                    temperature=0.0,
                    utilization=0.0,
                )

            gpu_id = 0
            props = torch.cuda.get_device_properties(gpu_id)
            # Convert bytes → MB for readability / 把字节转换为 MB，方便阅读
            total_mb = props.total_memory // (1024 ** 2)
            free_mb = torch.cuda.mem_get_info(gpu_id)[0] // (1024 ** 2)

            return verifier_pb2.GPUInfoResponse(
                gpu_name=props.name,
                cuda_version=torch.version.cuda,
                vram_total=total_mb,
                vram_free=free_mb,
                temperature=0.0,    # TODO: integrate pynvml for live temperature
                utilization=0.0,    # TODO: 接入 pynvml 获取实时利用率和温度
            )
        except Exception as exc:
            logger.error("GPU info query failed / GPU 状态查询失败: %s", exc)
            context.set_code(grpc.StatusCode.INTERNAL)
            return verifier_pb2.GPUInfoResponse()

    # ── 3. Generate — image-conditioned inference / 图片条件推理 ──────────────
    async def RunInference(self, request, context):
        """
        Given an image and a prompt, generate one candidate reasoning answer.
        给定图片和提示词，生成一条候选推理答案（对应 ToT 的 Generate 步骤）。
        """
        logger.info("RunInference: image_id=%s / 推理请求 image_id=%s", request.image_id, request.image_id)
        try:
            # Run blocking model call in a thread pool so we don't block the event loop
            # 在线程池里运行阻塞的模型调用，避免卡住 asyncio 事件循环
            loop = asyncio.get_event_loop()
            generated = await loop.run_in_executor(
                None,
                lambda: self.inferenceengine.predict(
                    image_id=request.image_id,
                    prompt=request.prompt,
                ),
            )
        except Exception as exc:
            logger.error("Inference failed / 推理失败: %s", exc, exc_info=True)
            context.set_details(str(exc))
            context.set_code(grpc.StatusCode.INTERNAL)
            return verifier_pb2.InferenceResponse(text="ERROR")

        return verifier_pb2.InferenceResponse(text=generated)

    # ── 4. Vv — Visual verifier / 视觉验证器 ─────────────────────────────────
    async def VerifyVisual(self, request, context):
        """
        Vv: Check whether a hypothesis is visually supported by the image.
        Vv 视觉验证：检查假设在图像中是否有视觉依据，返回 is_valid 和置信度分数。
        """
        logger.info(
            "VerifyVisual: image_id=%s hypothesis=%.60s / 视觉验证 image_id=%s",
            request.image_id, request.hypothesis, request.image_id,
        )
        try:
            loop = asyncio.get_event_loop()
            generated = await loop.run_in_executor(
                None,
                lambda: self.inferenceengine._verify_vision(
                    image_id=request.image_id,
                    hypothesis=request.hypothesis,
                ),
            )
        except Exception as exc:
            logger.error("VerifyVisual failed / 视觉验证失败: %s", exc, exc_info=True)
            context.set_details(str(exc))
            context.set_code(grpc.StatusCode.INTERNAL)
            return verifier_pb2.VisualResponse(
                is_valid=False, confidence=0.0, feedback="Error during visual verification."
            )

        # Parse the model's text output to determine pass/fail and confidence
        # 解析模型的文本输出，判断验证是否通过并给出置信度
        text_lower = generated.lower()
        is_valid = ("yes" in text_lower) or ("no" not in text_lower)
        confidence = 0.9 if is_valid else 0.2

        return verifier_pb2.VisualResponse(
            is_valid=is_valid,
            confidence=confidence,
            feedback=generated,
        )

    # ── 5. Vt — Text-vision coverage verifier / 文本视觉覆盖验证器 ────────────
    async def VerifyTextVisionCoverage(self, request, context):
        """
        Vt: Check whether all entities mentioned in the text are present in the image.
        Vt 文本视觉覆盖验证：检查答案中提到的每个实体在图像里是否都能找到。
        """
        logger.info("VerifyTextVisionCoverage: image_id=%s / 文本视觉覆盖验证", request.image_id)
        try:
            loop = asyncio.get_event_loop()
            generated = await loop.run_in_executor(
                None,
                lambda: self.inferenceengine._verify_text_vision(
                    image_id=request.image_id,
                    text=request.text,
                ),
            )
        except Exception as exc:
            logger.error("VerifyTextVisionCoverage failed / 文本视觉覆盖验证失败: %s", exc, exc_info=True)
            context.set_details(str(exc))
            context.set_code(grpc.StatusCode.INTERNAL)
            return verifier_pb2.TextVisionResponse(
                is_valid=False, confidence=0.0, feedback="Error during text-vision verification."
            )

        text_lower = generated.lower()
        is_valid = ("yes" in text_lower) or ("no" not in text_lower)
        confidence = 0.9 if is_valid else 0.2

        return verifier_pb2.TextVisionResponse(
            is_valid=is_valid,
            confidence=confidence,
            feedback=generated,
        )

    # ── 6. Vl — Logical consistency verifier / 逻辑一致性验证器 ──────────────
    async def VerifyLogicalConsistency(self, request, context):
        """
        Vl: Check whether the new hypothesis contradicts the prior reasoning chain.
        Vl 逻辑一致性验证：检查新候选答案是否与之前的推理链存在逻辑矛盾。
        """
        logger.info(
            "VerifyLogicalConsistency: context=%.60s / 逻辑一致性验证",
            request.context,
        )
        try:
            loop = asyncio.get_event_loop()
            generated = await loop.run_in_executor(
                None,
                lambda: self.inferenceengine._verify_logic(
                    context=request.context,
                    hypothesis=request.hypothesis,
                ),
            )
        except Exception as exc:
            logger.error("VerifyLogicalConsistency failed / 逻辑一致性验证失败: %s", exc, exc_info=True)
            return verifier_pb2.LogicalConsistencyResponse(
                is_consistent=False,
                confidence=0.0,
                reason="Error during logical consistency check.",
            )

        # "Consistent" → pass; "Contradiction" → fail
        # "Consistent" 表示通过；"Contradiction" 表示有矛盾
        text_lower = generated.lower()
        is_consistent = ("consistent" in text_lower) or ("contradiction" not in text_lower)
        confidence = 0.9 if is_consistent else 0.2

        return verifier_pb2.LogicalConsistencyResponse(
            is_consistent=is_consistent,
            confidence=confidence,
            reason=generated,
        )


async def serve():
    """
    Start the async gRPC server and wait for termination signal.
    启动异步 gRPC 服务，等待退出信号（Ctrl+C 或 SIGTERM）。

    grpc.aio.server() creates an asyncio-native server — no thread pool needed.
    grpc.aio.server() 创建原生 asyncio 服务器，不需要线程池。
    """
    # Extract port from config, e.g. "0.0.0.0:50051" → "50051"
    # 从配置里提取端口号，格式 "host:port" → "port"
    port = settings.GPU_WORKER_TARGET.split(":")[-1] or "50051"

    # Create the async gRPC server / 创建异步 gRPC 服务器
    server = grpc.aio.server()

    # Register the service implementation / 注册服务实现类
    verifier_pb2_grpc.add_VerifierServiceServicer_to_server(WorkerService(), server)

    # Listen on all network interfaces so the container is reachable from Docker network
    # 监听所有网络接口，确保容器可以从 Docker 网络内部访问
    server.add_insecure_port(f"[::]:{port}")

    logger.info(
        "GPU Worker (async) listening on port %s / GPU Worker（异步模式）启动，监听端口 %s",
        port, port,
    )

    await server.start()
    # Block here until SIGTERM / KeyboardInterrupt / 阻塞，直到收到退出信号
    await server.wait_for_termination()


if __name__ == "__main__":
    # asyncio.run() creates a new event loop and runs serve() inside it
    # asyncio.run() 创建事件循环并在其中运行 serve() 协程
    asyncio.run(serve())
