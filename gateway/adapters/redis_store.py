"""
Redis cache adapter / Redis 缓存适配器

Why cache verifier results? / 为什么要缓存验证器结果？
  The visual verifiers (Vv, Vt) only depend on the image, not on the reasoning
  branch. In a ToT search with beam_size=2 and num_candidates=3, the same image
  can trigger dozens of GPU verifier calls per request. Caching by
  (image_id, hypothesis) turns second-level GPU computation into millisecond
  Redis lookups.

  视觉验证器（Vv、Vt）的结果只依赖图像，与推理分支无关。
  在 beam_size=2、num_candidates=3 的搜索里，一张图片会触发大量重复的
  GPU 验证调用。以 (image_id, hypothesis) 为 key 缓存结果，
  可以把秒级 GPU 计算变成毫秒级 Redis 内存读取。

All cache values are stored as JSON strings with a 1-hour TTL.
所有缓存值以 JSON 字符串存储，默认 TTL（过期时间）为 1 小时。
"""
import json
import logging
from typing import Any, Optional

import redis.asyncio as redis

from common.config import settings

logger = logging.getLogger(__name__)


class RedisStore:
    """
    Thin async wrapper around redis-py.
    redis-py 的轻量级异步封装。

    Using async (redis.asyncio) ensures Redis I/O does not block the FastAPI
    event loop, which is critical for keeping the gateway responsive.
    使用异步版本确保 Redis I/O 不会阻塞 FastAPI 的事件循环，
    这对保持 gateway 的高并发响应能力至关重要。
    """

    def __init__(self) -> None:
        # Create a connection pool backed by the URL from config
        # 根据配置里的 REDIS_URL 建立连接池
        self._client = redis.from_url(settings.REDIS_URL, decode_responses=True)

    async def get_json(self, key: str) -> Optional[Any]:
        """
        Retrieve a JSON value by key. Returns None on cache miss or error.
        根据 key 读取缓存值（JSON 反序列化后返回）。缓存未命中或出错时返回 None。

        Errors are logged as warnings — a Redis failure should degrade
        gracefully (cache miss), not crash the whole request.
        Redis 出错只记警告日志，不抛异常——缓存失败应该优雅降级（当作未命中），
        而不是让整个请求崩溃。
        """
        try:
            raw = await self._client.get(key)
            if raw is None:
                return None  # Cache miss / 缓存未命中
            return json.loads(raw)
        except Exception as exc:
            logger.warning("Redis GET failed / Redis 读取失败 key=%s: %s", key, exc)
            return None

    async def set_json(self, key: str, value: Any, ttl_seconds: int = 3600) -> None:
        """
        Store a JSON-serializable value with a TTL (default: 1 hour).
        把一个可序列化的值存入 Redis，并设置过期时间（默认 1 小时）。

        :param key:         Cache key / 缓存键
        :param value:       Any JSON-serializable object / 任意可序列化的对象
        :param ttl_seconds: Time-to-live in seconds / 过期时间（秒）
        """
        try:
            payload = json.dumps(value)
            # setex = SET with EXpiry — atomically set value + TTL
            # setex = 原子地设置值并指定过期时间
            await self._client.setex(key, ttl_seconds, payload)
        except Exception as exc:
            logger.warning("Redis SET failed / Redis 写入失败 key=%s: %s", key, exc)
