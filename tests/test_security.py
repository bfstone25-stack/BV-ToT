"""
安全层测试 / Security Layer Tests

测试内容 / What's tested:
  - API Key 认证：正确 key 通过，错误 key 403，无 key 401
    API Key auth: valid key passes, wrong key → 403, no key → 401
  - 限流：短时间超出次数时返回 429
    Rate limiting: returns 429 after exceeding call limit
  - 公开端点（/health /metrics）不需要 key
    Public endpoints (/health /metrics) require no key
"""

import os
import pytest
from unittest.mock import AsyncMock, patch
from fastapi.testclient import TestClient


# ── 测试前设置环境变量 / Set env vars before importing app ───────────────────
# 必须在 import app 前设置，否则 auth.py 里的 _VALID_KEYS 已经初始化为空
# Must be set BEFORE importing the app; otherwise auth.py's _VALID_KEYS is already empty
os.environ.setdefault("API_KEYS", "test-key-valid,test-key-alt")
os.environ.setdefault("GPU_WORKER_TARGET", "localhost:50051")
os.environ.setdefault("REDIS_URL", "redis://localhost:6379/0")
os.environ.setdefault("MLFLOW_TRACKING_URI", "http://localhost:5001")


@pytest.fixture(scope="module")
def client():
    """
    创建测试用 FastAPI 客户端；mock 掉真实推理引擎。
    Create test FastAPI client; mock out the real reasoning engine.
    """
    # 用 mock 替代 BVToTEngine，避免测试时需要 gRPC worker
    # Mock BVToTEngine to avoid needing a live gRPC worker during tests
    with patch("gateway.core.brain.BVToTEngine") as MockEngine:
        mock_instance = MockEngine.return_value
        mock_instance.app = AsyncMock()
        mock_instance.app.ainvoke = AsyncMock(return_value={
            "final_answer": "mock answer",
            "active_branches": [],
        })

        from gateway.main import app
        yield TestClient(app, raise_server_exceptions=False)


# ══════════════════════════════════════════════════════════════════════════════
# 公开端点测试 / Public endpoint tests (no auth required)
# ══════════════════════════════════════════════════════════════════════════════

class TestPublicEndpoints:
    def test_health_no_key_returns_200(self, client):
        """/health 不需要 API Key，K8s probe 需要这个能免认证访问。
        /health requires no API Key — K8s probes must access it auth-free.
        """
        resp = client.get("/health")
        assert resp.status_code == 200
        assert resp.json()["status"] == "ok"

    def test_metrics_no_key_returns_200(self, client):
        """/metrics 不需要 API Key，Prometheus scraper 需要能直接访问。
        /metrics requires no API Key — Prometheus scraper needs direct access.
        """
        resp = client.get("/metrics")
        assert resp.status_code == 200
        assert "bvtot" in resp.text or "python" in resp.text  # Prometheus 格式内容


# ══════════════════════════════════════════════════════════════════════════════
# API Key 认证测试 / API Key auth tests
# ══════════════════════════════════════════════════════════════════════════════

class TestApiKeyAuth:
    _PAYLOAD = {"question": "What is shown?", "image_id": "test-img-001"}

    def test_valid_key_returns_200(self, client):
        """有效的 API Key 应该通过认证，推理接口正常响应。
        Valid API Key should pass auth and return 200.
        """
        resp = client.post(
            "/reason",
            json=self._PAYLOAD,
            headers={"X-API-Key": "test-key-valid"},
        )
        assert resp.status_code == 200

    def test_alternate_valid_key_returns_200(self, client):
        """支持多个 API Key（多租户场景）。
        Multiple API keys supported (multi-tenant scenario).
        """
        resp = client.post(
            "/reason",
            json=self._PAYLOAD,
            headers={"X-API-Key": "test-key-alt"},
        )
        assert resp.status_code == 200

    def test_missing_key_returns_401(self, client):
        """没有 X-API-Key Header 时应返回 401（未认证）。
        Missing X-API-Key header should return 401 (unauthenticated).
        """
        resp = client.post("/reason", json=self._PAYLOAD)
        assert resp.status_code == 401

    def test_wrong_key_returns_403(self, client):
        """错误的 API Key 应返回 403（已认证但无权限）。
        Wrong API Key should return 403 (authenticated but forbidden).
        """
        resp = client.post(
            "/reason",
            json=self._PAYLOAD,
            headers={"X-API-Key": "totally-wrong-key"},
        )
        assert resp.status_code == 403

    def test_empty_key_returns_401(self, client):
        """空字符串 Key 应返回 401。
        Empty string key should return 401.
        """
        resp = client.post(
            "/reason",
            json=self._PAYLOAD,
            headers={"X-API-Key": ""},
        )
        assert resp.status_code == 401


# ══════════════════════════════════════════════════════════════════════════════
# 限流测试 / Rate limiting tests
# ══════════════════════════════════════════════════════════════════════════════

class TestRateLimiting:
    def test_rate_limit_triggers_429(self, client):
        """超过限流阈值后应返回 429 Too Many Requests。
        Exceeding rate limit should return 429 Too Many Requests.
        """
        from gateway.middleware.auth import _reason_limiter

        # 直接修改限流器为低阈值，测试后恢复
        # Temporarily lower the limit to trigger it in tests
        orig_max = _reason_limiter.max_calls
        _reason_limiter.max_calls = 2

        try:
            headers = {"X-API-Key": "test-key-valid"}
            payload = {"question": "test?", "image_id": "img-001"}

            # 前 2 次应该通过 / First 2 should pass
            r1 = client.post("/reason", json=payload, headers=headers)
            r2 = client.post("/reason", json=payload, headers=headers)
            # 第 3 次应该触发限流 / Third should hit rate limit
            r3 = client.post("/reason", json=payload, headers=headers)

            assert r1.status_code in (200, 500)  # 可能因 mock 返回 500，但不是 429
            assert r2.status_code in (200, 500)
            assert r3.status_code == 429
            assert "Retry-After" in r3.headers
        finally:
            _reason_limiter.max_calls = orig_max
            _reason_limiter._calls.clear()   # 重置计数 / Reset counters
