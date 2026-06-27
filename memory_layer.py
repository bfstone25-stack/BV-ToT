
import asyncio, time, json
from typing import Optional, Dict, Any
from config import settings

try:
    import redis.asyncio as redis  # type: ignore
except Exception:
    redis = None

class InMemoryTTLCache:
    def __init__(self):
        self.store: Dict[str, Any] = {}
        self.expiry: Dict[str, float] = {}

    async def get(self, key: str) -> Optional[str]:
        now = time.time()
        exp = self.expiry.get(key, 0)
        if exp and exp < now:
            self.store.pop(key, None)
            self.expiry.pop(key, None)
            return None
        return self.store.get(key)

    async def setex(self, key: str, ttl: int, value: str):
        self.store[key] = value
        self.expiry[key] = time.time() + ttl

class MemoryBank:
    def __init__(self):
        self._use_redis = bool(settings.REDIS_URL and redis is not None)
        if self._use_redis:
            self.client = redis.from_url(settings.REDIS_URL, decode_responses=True)
        else:
            self.client = InMemoryTTLCache()

    async def get_cached_visual_features(self, image_id: str) -> Optional[Dict]:
        key = f"bvtot:visual:{image_id}"
        data = await self.client.get(key)
        if data:
            try:
                return json.loads(data)
            except Exception:
                return None
        return None

    async def save_visual_features(self, image_id: str, data: Dict, ttl: int = 3600):
        key = f"bvtot:visual:{image_id}"
        await self.client.setex(key, ttl, json.dumps(data))

memory_bank = MemoryBank()
