"""
Unit tests for common/config.py
common/config.py 的单元测试

Verify that the Settings object loads correctly and all defaults are sane.
验证 Settings 对象能正确加载，所有默认值都合理。
"""
import os
import pytest
from common.config import Settings


class TestSettings:
    """Tests for the global Settings model.
    全局 Settings 模型的测试。"""

    def test_default_app_name(self):
        """APP_NAME should default to 'BV-ToT-Reasoning'.
        APP_NAME 默认值应为 'BV-ToT-Reasoning'。"""
        s = Settings()
        assert s.APP_NAME == "BV-ToT-Reasoning"

    def test_default_grpc_target(self):
        """GPU_WORKER_TARGET should default to localhost for local dev.
        GPU_WORKER_TARGET 本地开发默认应指向 localhost。"""
        s = Settings()
        assert "50051" in s.GPU_WORKER_TARGET

    def test_vllm_disabled_by_default(self):
        """USE_VLLM should default to False — local transformers mode.
        USE_VLLM 默认应为 False，即使用本地 Transformers 模式。"""
        s = Settings()
        assert s.USE_VLLM is False

    def test_env_override(self, monkeypatch):
        """Environment variables should override default values.
        环境变量应该能覆盖默认配置值。"""
        monkeypatch.setenv("USE_VLLM", "true")
        monkeypatch.setenv("VLLM_ENDPOINT", "http://my-vllm:9999")
        s = Settings()
        assert s.USE_VLLM is True
        assert s.VLLM_ENDPOINT == "http://my-vllm:9999"

    def test_redis_url_format(self):
        """REDIS_URL should be a valid redis:// URL.
        REDIS_URL 应该是有效的 redis:// 格式 URL。"""
        s = Settings()
        assert s.REDIS_URL.startswith("redis://")
