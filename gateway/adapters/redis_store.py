import json
import logging
from typing import Any, Optional

import redis.asyncio as redis

from common.config import settings

logger = logging.getLogger(__name__)


class RedisStore:
    """Thin async wrapper around redis-py for caching."""

    def __init__(self) -> None:
        self._client = redis.from_url(settings.REDIS_URL, decode_responses=True)

    async def get_json(self, key: str) -> Optional[Any]:
        try:
            raw = await self._client.get(key)
            if raw is None:
                return None
            return json.loads(raw)
        except Exception as exc:
            logger.warning("Redis GET failed for key=%s: %s", key, exc)
            return None

    async def set_json(self, key: str, value: Any, ttl_seconds: int = 3600) -> None:
        try:
            payload = json.dumps(value)
            await self._client.setex(key, ttl_seconds, payload)
        except Exception as exc:
            logger.warning("Redis SET failed for key=%s: %s", key, exc)
