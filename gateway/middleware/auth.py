"""
BV-ToT Gateway 安全中间件 / Security Middleware

功能 / Features:
  1. API Key 认证：所有请求需在 Header 携带 X-API-Key
     API Key auth: all requests must carry X-API-Key header
  2. 限流：每个 IP 每分钟最多 60 次 /reason 请求（防滥用）
     Rate limiting: max 60 /reason requests per IP per minute (abuse prevention)

跳过认证的端点 / Endpoints that skip auth:
  /health  — K8s liveness probe，必须不鉴权 / must be auth-free for K8s probes
  /metrics — Prometheus scraper，内网访问 / internal Prometheus scraper

配置方式 / Configuration:
  在 .env 或 K8s Secret 里设置 API_KEYS（逗号分隔多个 key）：
  Set API_KEYS in .env or K8s Secret (comma-separated):
    API_KEYS=key-prod-abc123,key-dev-xyz789

  客户端调用方式 / Client usage:
    curl -H "X-API-Key: key-prod-abc123" http://api.yourdomain.com/reason ...
"""

import os
import time
import logging
from collections import defaultdict
from threading import Lock

from fastapi import HTTPException, Request, Security
from fastapi.security.api_key import APIKeyHeader

logger = logging.getLogger(__name__)

# ── API Key 配置 / API Key configuration ─────────────────────────────────────
# 从环境变量读取，逗号分隔多个 key（方便多租户或多服务各用一个 key）
# Read from env var, comma-separated (multiple tenants/services each get their key)
_raw_keys = os.getenv("API_KEYS", "")
_VALID_KEYS: set[str] = {
    k.strip() for k in _raw_keys.split(",") if k.strip()
}

# 开发环境（没有配置 API_KEYS）：打印警告并允许所有请求
# Dev mode (API_KEYS not set): warn and allow all requests
_DEV_MODE = len(_VALID_KEYS) == 0
if _DEV_MODE:
    logger.warning(
        "API_KEYS 未配置，认证已禁用（仅开发环境可接受）/ "
        "API_KEYS not set — auth disabled (acceptable in dev only)"
    )

# FastAPI 的 APIKeyHeader 会自动从请求中提取该 Header
# FastAPI's APIKeyHeader auto-extracts this header from the request
_API_KEY_HEADER = APIKeyHeader(name="X-API-Key", auto_error=False)

# 无需认证的端点白名单 / Auth-free endpoint whitelist
_PUBLIC_PATHS = {"/health", "/metrics", "/docs", "/openapi.json", "/redoc"}


async def verify_api_key(api_key: str = Security(_API_KEY_HEADER)) -> str:
    """
    FastAPI 依赖注入函数：验证 X-API-Key Header。
    FastAPI dependency: validates the X-API-Key header.

    用法 / Usage:
        @app.post("/reason")
        async def reason(request: ..., _: str = Depends(verify_api_key)):
            ...
    """
    if _DEV_MODE:
        return "dev-mode"

    if not api_key:
        raise HTTPException(
            status_code=401,
            detail="缺少 X-API-Key Header / Missing X-API-Key header",
            headers={"WWW-Authenticate": "ApiKey"},
        )
    if api_key not in _VALID_KEYS:
        # 故意不说"key 无效"，避免泄露 key 是否存在
        # Deliberately vague — don't reveal whether the key exists
        raise HTTPException(
            status_code=403,
            detail="API Key 无效或已过期 / Invalid or expired API key",
        )
    return api_key


# ── 轻量内存限流器 / Lightweight in-memory rate limiter ──────────────────────
# 生产建议换 Redis 后端（多副本部署时内存限流器各自独立）
# For production with multiple replicas, switch to Redis backend
# 现在用内存实现简单够用（gateway 副本少，推理请求本身耗时长）
# In-memory is fine now (few gateway replicas, each reasoning request takes seconds)

class _InMemoryRateLimiter:
    """
    滑动窗口限流器（内存版）。
    Sliding window rate limiter (in-memory).
    每个 key（通常是 IP）在 window_seconds 内最多允许 max_calls 次调用。
    Each key (usually IP) is allowed max_calls within window_seconds.
    """

    def __init__(self, max_calls: int, window_seconds: int) -> None:
        self.max_calls = max_calls
        self.window_seconds = window_seconds
        # {key: [timestamp, timestamp, ...]}
        self._calls: dict[str, list[float]] = defaultdict(list)
        self._lock = Lock()

    def is_allowed(self, key: str) -> bool:
        now = time.monotonic()
        cutoff = now - self.window_seconds

        with self._lock:
            # 清除窗口之外的旧记录 / Remove records outside the window
            self._calls[key] = [t for t in self._calls[key] if t > cutoff]

            if len(self._calls[key]) >= self.max_calls:
                return False

            self._calls[key].append(now)
            return True


# 推理接口限流：每 IP 每分钟 20 次（ToT 推理本身耗时 10-60s，20次已够宽松）
# /reason rate limit: 20/min per IP (ToT takes 10-60s each, 20/min is generous)
_reason_limiter = _InMemoryRateLimiter(max_calls=20, window_seconds=60)


def check_rate_limit(request: Request, endpoint: str = "default") -> None:
    """
    检查请求是否超出限流阈值；超出时抛 429。
    Check if request exceeds rate limit; raises 429 if exceeded.

    用法 / Usage:
        @app.post("/reason")
        async def reason(request: Request, ...):
            check_rate_limit(request, "reason")
            ...
    """
    ip = request.client.host if request.client else "unknown"

    if endpoint == "reason" and not _reason_limiter.is_allowed(ip):
        logger.warning("限流触发 / Rate limit hit: ip=%s endpoint=%s", ip, endpoint)
        raise HTTPException(
            status_code=429,
            detail=(
                f"请求过于频繁，请稍后重试 / Too many requests. "
                f"Limit: {_reason_limiter.max_calls} requests per "
                f"{_reason_limiter.window_seconds}s"
            ),
            headers={"Retry-After": str(_reason_limiter.window_seconds)},
        )
