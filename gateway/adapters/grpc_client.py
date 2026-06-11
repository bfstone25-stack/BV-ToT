"""
gRPC client adapter / gRPC 客户端适配器

This module is the only place in the gateway that knows how to talk to the
GPU worker service. All other code (orchestration, etc.) calls this client
without needing to know any gRPC details.

这个模块是 gateway 中唯一知道如何与 GPU worker 通信的地方。
编排层等上层代码只需调用这里的方法，无需了解任何 gRPC 细节。

Why gRPC instead of REST? / 为什么用 gRPC 而不是 REST？
  gRPC uses binary Protobuf serialization which is much faster than JSON.
  It also generates strongly-typed client/server stubs automatically from
  the .proto file, reducing human error.

  gRPC 使用二进制 Protobuf 序列化，比 JSON 快很多，延迟更低。
  同时它从 .proto 文件自动生成强类型的客户端/服务端代码，减少手写错误。
"""
import logging
import time
from collections import deque
from typing import Optional

import grpc

from common.config import settings

logger = logging.getLogger(__name__)


# ── 简单熔断器 / Simple circuit breaker ───────────────────────────────────────
# 三态：CLOSED（正常）→ OPEN（熔断）→ HALF-OPEN（试探）
# Three states: CLOSED (normal) → OPEN (tripped) → HALF-OPEN (probing)
class _CircuitBreaker:
    """
    轻量级熔断器，保护 gRPC Worker 不被持续失败的请求打爆。
    Lightweight circuit breaker protecting gRPC Worker from cascading failures.

    策略 / Policy:
      - 连续 5 次失败 → OPEN（停止调用 worker，立即返回 None）
        5 consecutive failures → OPEN (stop calling worker, return None immediately)
      - OPEN 持续 30s 后进入 HALF-OPEN（放一条探测请求进去）
        After 30s OPEN, enter HALF-OPEN (let one probe request through)
      - 探测成功 → 回到 CLOSED；探测失败 → 继续 OPEN
        Probe succeeds → back to CLOSED; probe fails → stay OPEN
    """
    _FAILURE_THRESHOLD = 5    # 触发熔断的连续失败次数 / failures to trip
    _RECOVERY_TIMEOUT = 30.0  # 熔断后等待重试的秒数 / seconds before probing

    def __init__(self) -> None:
        self._failures = 0
        self._state = "CLOSED"      # CLOSED | OPEN | HALF-OPEN
        self._opened_at: float = 0.0

    def is_open(self) -> bool:
        """是否处于熔断状态（应跳过本次调用）。
        Is the breaker tripped (should skip this call)?
        """
        if self._state == "CLOSED":
            return False

        if self._state == "OPEN":
            if time.monotonic() - self._opened_at >= self._RECOVERY_TIMEOUT:
                self._state = "HALF-OPEN"
                logger.info("熔断器进入 HALF-OPEN 状态，发送探测请求 / Circuit breaker → HALF-OPEN, sending probe")
                return False    # 放一条探测请求通过 / allow probe through
            return True         # 仍在熔断窗口内 / still within open window

        return False            # HALF-OPEN：放行探测

    def record_success(self) -> None:
        """记录一次成功（关闭熔断）。/ Record success (close breaker)."""
        if self._state != "CLOSED":
            logger.info("熔断器恢复 CLOSED / Circuit breaker recovered → CLOSED")
        self._failures = 0
        self._state = "CLOSED"

    def record_failure(self) -> None:
        """记录一次失败（达到阈值时打开熔断）。
        Record failure (open breaker if threshold reached).
        """
        self._failures += 1
        if self._state == "HALF-OPEN" or self._failures >= self._FAILURE_THRESHOLD:
            self._state = "OPEN"
            self._opened_at = time.monotonic()
            logger.warning(
                "熔断器触发 OPEN（连续失败 %d 次）/ Circuit breaker → OPEN (failures=%d)",
                self._failures, self._failures,
            )


_breaker = _CircuitBreaker()  # 全局单例 / global singleton


class GPUClusterClient:
    """
    Async gRPC client for the GPU worker service.
    GPU Worker 服务的异步 gRPC 客户端。

    Each method opens a short-lived channel, sends one RPC, and closes it.
    For production high-throughput scenarios, a persistent channel pool would
    be more efficient — but this is clean and correct for current usage.

    每个方法都会打开一个临时 gRPC channel，发送一次 RPC 请求后关闭。
    生产高并发场景可以改成持久化 channel 池提升效率，目前这种写法简单正确。
    """

    def __init__(self) -> None:
        # Target address is read from config, e.g. "worker-node:50051"
        # 目标地址从配置读取，例如 "worker-node:50051"（容器内用服务名）
        self._target = settings.GPU_WORKER_TARGET

    async def _call(self, rpc_coro):
        """
        带熔断 + 自动重试的 RPC 调用包装器。
        RPC call wrapper with circuit breaker + automatic retry.

        重试策略 / Retry policy:
          最多重试 3 次，等待时间指数增长（1s → 2s → 4s）。
          Up to 3 retries with exponential backoff (1s → 2s → 4s).
          只对瞬时错误（UNAVAILABLE / DEADLINE_EXCEEDED）重试；
          只对 transient errors (UNAVAILABLE / DEADLINE_EXCEEDED) retry;
          业务逻辑错误（INVALID_ARGUMENT 等）立即失败。
          logic errors (INVALID_ARGUMENT etc.) fail immediately.

        熔断策略 / Circuit breaker:
          连续 5 次失败后 OPEN 30s，期间跳过 gRPC 调用直接返回 None。
          After 5 consecutive failures, OPEN for 30s; calls skip to return None.
        """
        # 熔断器检查 / Circuit breaker check
        if _breaker.is_open():
            logger.warning(
                "熔断器 OPEN，跳过 gRPC 调用 / Circuit breaker OPEN — skipping gRPC call to %s",
                self._target,
            )
            return None

        try:
            from common.protos import verifier_pb2, verifier_pb2_grpc  # type: ignore
        except ImportError:
            logger.error(
                "Cannot import protobuf stubs. "
                "Run: python -m grpc_tools.protoc ... common/protos/verifier.proto\n"
                "无法导入 protobuf 存根，请先运行 protoc 编译 verifier.proto 文件。"
            )
            return None

        # 可重试的错误码 / Retryable gRPC status codes
        _RETRYABLE = {grpc.StatusCode.UNAVAILABLE, grpc.StatusCode.DEADLINE_EXCEEDED}
        max_attempts = 3
        wait = 1.0   # 首次重试等待 1s，之后翻倍 / initial wait 1s, doubles each retry

        for attempt in range(1, max_attempts + 1):
            try:
                async with grpc.aio.insecure_channel(self._target) as channel:
                    result = await rpc_coro(verifier_pb2, verifier_pb2_grpc, channel)
                _breaker.record_success()
                return result

            except grpc.aio.AioRpcError as exc:
                is_retryable = exc.code() in _RETRYABLE
                is_last = attempt == max_attempts

                if is_retryable and not is_last:
                    logger.warning(
                        "gRPC 瞬时错误，%.1fs 后重试（%d/%d）/ "
                        "Transient gRPC error, retrying in %.1fs (%d/%d): %s",
                        wait, attempt, max_attempts, wait, attempt, max_attempts, exc.code(),
                    )
                    await __import__("asyncio").sleep(wait)
                    wait *= 2   # 指数退避 / exponential backoff
                else:
                    logger.error(
                        "gRPC 调用最终失败 / gRPC call ultimately failed "
                        "(attempt %d/%d, code=%s): %s",
                        attempt, max_attempts, exc.code(), exc,
                    )
                    _breaker.record_failure()
                    return None

    async def inference(self, image_id: str, prompt: str) -> Optional[object]:
        """
        RunInference RPC — generate a reasoning answer given an image and prompt.
        RunInference RPC：给定图片和提示词，生成一条推理候选答案。

        :param image_id: Image identifier (local path or MinIO key)
                         图片标识符（本地路径或 MinIO 存储的 key）
        :param prompt:   Full LLaVA-format prompt string / 完整的 LLaVA 格式提示词
        :return:         InferenceResponse protobuf with .text field
                         包含 .text 字段的 InferenceResponse protobuf 对象
        """
        async def _rpc(pb2, pb2_grpc, channel):
            stub = pb2_grpc.VerifierServiceStub(channel)
            request = pb2.InferenceRequest(image_id=image_id, prompt=prompt)
            return await stub.RunInference(request, timeout=500.0)

        return await self._call(_rpc)

    async def verify_visual(self, image_id: str, hypothesis: str) -> Optional[object]:
        """
        VerifyVisual RPC (Vv) — check if a hypothesis is visually supported.
        VerifyVisual RPC（Vv 视觉验证）：检查假设在图像中是否有视觉依据。

        :return: VisualResponse with .is_valid, .confidence, .feedback
        """
        async def _rpc(pb2, pb2_grpc, channel):
            stub = pb2_grpc.VerifierServiceStub(channel)
            request = pb2.VisualRequest(image_id=image_id, hypothesis=hypothesis)
            return await stub.VerifyVisual(request, timeout=500.0)

        return await self._call(_rpc)

    async def verify_textvisioncoverage(self, image_id: str, text: str) -> Optional[object]:
        """
        VerifyTextVisionCoverage RPC (Vt) — check if entities in the text
        are all present in the image.
        VerifyTextVisionCoverage RPC（Vt 文本视觉覆盖验证）：
        检查答案中提到的实体在图像里是否都能找到。

        :return: TextVisionResponse with .is_valid, .confidence, .feedback
        """
        async def _rpc(pb2, pb2_grpc, channel):
            stub = pb2_grpc.VerifierServiceStub(channel)
            request = pb2.TextVisionRequest(image_id=image_id, text=text)
            return await stub.VerifyTextVisionCoverage(request, timeout=500.0)

        return await self._call(_rpc)

    async def verify_logical_consistency(self, history: str, hypothesis: str) -> Optional[object]:
        """
        VerifyLogicalConsistency RPC (Vl) — check if the new hypothesis
        contradicts the existing reasoning history.
        VerifyLogicalConsistency RPC（Vl 逻辑一致性验证）：
        检查新候选答案是否与已有的推理历史存在矛盾。

        :return: LogicalConsistencyResponse with .is_consistent, .confidence, .reason
        """
        async def _rpc(pb2, pb2_grpc, channel):
            stub = pb2_grpc.VerifierServiceStub(channel)
            request = pb2.LogicalConsistencyRequest(context=history, hypothesis=hypothesis)
            return await stub.VerifyLogicalConsistency(request, timeout=500.0)

        return await self._call(_rpc)
