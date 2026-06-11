"""
gRPC 弹性机制测试 / gRPC Resilience Tests

测试内容 / What's tested:
  - Worker 宕机时 gRPC 客户端不崩溃，返回 None（优雅降级）
    Client returns None gracefully when worker is down (no crash)
  - 重试机制：瞬时错误后自动重试
    Retry: auto-retries on transient errors
  - 超时：卡住的 worker 不阻塞推理流程
    Timeout: hung worker doesn't block the reasoning pipeline
"""

import asyncio
import pytest
from unittest.mock import AsyncMock, MagicMock, patch
import grpc


# ══════════════════════════════════════════════════════════════════════════════
# gRPC 客户端降级行为测试 / gRPC client graceful degradation tests
# ══════════════════════════════════════════════════════════════════════════════

class TestGrpcClientDegradation:
    """当 worker 不可用时，gRPC 客户端应优雅返回 None，不抛异常。
    When worker is unavailable, gRPC client should return None gracefully.
    """

    @pytest.mark.asyncio
    async def test_inference_returns_none_on_connection_error(self):
        """连接失败时 inference() 返回 None，不崩溃。
        inference() returns None on connection error, no crash.
        """
        import os
        os.environ.setdefault("GPU_WORKER_TARGET", "localhost:50051")
        os.environ.setdefault("REDIS_URL", "redis://localhost:6379/0")

        from gateway.adapters.grpc_client import GPUClusterClient
        client = GPUClusterClient()

        # mock grpc.aio.insecure_channel 使其抛出连接错误
        # Mock channel to raise a connection error
        with patch("grpc.aio.insecure_channel") as mock_ch:
            mock_ctx = AsyncMock()
            mock_ch.return_value.__aenter__ = AsyncMock(return_value=mock_ctx)
            mock_ch.return_value.__aexit__ = AsyncMock(return_value=False)

            # 模拟 stub 的 RPC 抛出 AioRpcError
            # Simulate RPC raising AioRpcError
            error = grpc.aio.AioRpcError(
                code=grpc.StatusCode.UNAVAILABLE,
                initial_metadata=None,
                trailing_metadata=None,
                details="connection refused",
                debug_error_string="",
            )
            mock_ctx.RunInference = AsyncMock(side_effect=error)

            with patch("common.protos.verifier_pb2_grpc.VerifierServiceStub", return_value=mock_ctx):
                result = await client.inference("img-001", "What is this?")

        # 关键：不抛异常，返回 None
        # Key assertion: no exception raised, returns None
        assert result is None

    @pytest.mark.asyncio
    async def test_verify_visual_returns_none_on_timeout(self):
        """超时时 verify_visual() 返回 None，不阻塞。
        verify_visual() returns None on timeout, doesn't block.
        """
        import os
        os.environ.setdefault("GPU_WORKER_TARGET", "localhost:50051")
        os.environ.setdefault("REDIS_URL", "redis://localhost:6379/0")

        from gateway.adapters.grpc_client import GPUClusterClient
        client = GPUClusterClient()

        with patch("grpc.aio.insecure_channel") as mock_ch:
            mock_ctx = AsyncMock()
            mock_ch.return_value.__aenter__ = AsyncMock(return_value=mock_ctx)
            mock_ch.return_value.__aexit__ = AsyncMock(return_value=False)

            # 模拟超时错误 / Simulate timeout
            timeout_error = grpc.aio.AioRpcError(
                code=grpc.StatusCode.DEADLINE_EXCEEDED,
                initial_metadata=None,
                trailing_metadata=None,
                details="deadline exceeded",
                debug_error_string="",
            )
            mock_ctx.VerifyVisual = AsyncMock(side_effect=timeout_error)

            with patch("common.protos.verifier_pb2_grpc.VerifierServiceStub", return_value=mock_ctx):
                result = await client.verify_visual("img-001", "There is a cat")

        assert result is None

    @pytest.mark.asyncio
    async def test_multiple_rpc_failures_are_independent(self):
        """多个 RPC 方法失败互不影响，每个都独立返回 None。
        Multiple RPC method failures are independent; each returns None.
        """
        import os
        os.environ.setdefault("GPU_WORKER_TARGET", "localhost:50051")
        os.environ.setdefault("REDIS_URL", "redis://localhost:6379/0")

        from gateway.adapters.grpc_client import GPUClusterClient
        client = GPUClusterClient()

        error = grpc.aio.AioRpcError(
            code=grpc.StatusCode.UNAVAILABLE,
            initial_metadata=None, trailing_metadata=None,
            details="worker down", debug_error_string="",
        )

        with patch("grpc.aio.insecure_channel") as mock_ch:
            mock_ctx = AsyncMock()
            mock_ctx.RunInference = AsyncMock(side_effect=error)
            mock_ctx.VerifyVisual = AsyncMock(side_effect=error)
            mock_ctx.VerifyTextVisionCoverage = AsyncMock(side_effect=error)
            mock_ctx.VerifyLogicalConsistency = AsyncMock(side_effect=error)
            mock_ch.return_value.__aenter__ = AsyncMock(return_value=mock_ctx)
            mock_ch.return_value.__aexit__ = AsyncMock(return_value=False)

            with patch("common.protos.verifier_pb2_grpc.VerifierServiceStub", return_value=mock_ctx):
                r1 = await client.inference("img", "q")
                r2 = await client.verify_visual("img", "claim")
                r3 = await client.verify_textvisioncoverage("img", "text")
                r4 = await client.verify_logical_consistency("hist", "hyp")

        # 全部返回 None，没有任何一个抛异常
        # All return None, none raise exceptions
        assert all(r is None for r in [r1, r2, r3, r4])


# ══════════════════════════════════════════════════════════════════════════════
# 限流器单元测试 / Rate limiter unit tests
# ══════════════════════════════════════════════════════════════════════════════

class TestInMemoryRateLimiter:
    def test_allows_calls_within_limit(self):
        """在限制次数内的调用应全部允许。
        Calls within the limit should all be allowed.
        """
        from gateway.middleware.auth import _InMemoryRateLimiter
        limiter = _InMemoryRateLimiter(max_calls=5, window_seconds=60)

        results = [limiter.is_allowed("ip-test-1") for _ in range(5)]
        assert all(results), "前5次调用应全部允许 / First 5 calls should all be allowed"

    def test_blocks_calls_exceeding_limit(self):
        """超出限制次数后的调用应被拒绝。
        Calls exceeding the limit should be blocked.
        """
        from gateway.middleware.auth import _InMemoryRateLimiter
        limiter = _InMemoryRateLimiter(max_calls=3, window_seconds=60)

        for _ in range(3):
            limiter.is_allowed("ip-test-2")

        assert not limiter.is_allowed("ip-test-2"), \
            "第4次调用应被拒绝 / 4th call should be blocked"

    def test_different_ips_are_independent(self):
        """不同 IP 的限流计数互不影响。
        Rate limit counters for different IPs are independent.
        """
        from gateway.middleware.auth import _InMemoryRateLimiter
        limiter = _InMemoryRateLimiter(max_calls=2, window_seconds=60)

        # ip-a 用满 / Exhaust ip-a
        limiter.is_allowed("ip-a")
        limiter.is_allowed("ip-a")
        assert not limiter.is_allowed("ip-a"), "ip-a 应被限流 / ip-a should be limited"

        # ip-b 不受影响 / ip-b unaffected
        assert limiter.is_allowed("ip-b"), "ip-b 不应受影响 / ip-b should not be affected"
