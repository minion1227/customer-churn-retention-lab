"""Response cache: Redis when REDIS_URL is set, otherwise a small in-process TTL cache.

The weekly list changes once a week, so caching it removes repeated model/SHAP work when the
retention team's tools poll the API.
"""

from __future__ import annotations

import json
import os
import time
from typing import Any


class Cache:
    def __init__(self, url: str | None = None, ttl_seconds: int = 3600):
        self.ttl = ttl_seconds
        self._local: dict[str, tuple[float, str]] = {}
        self._redis = None
        url = url or os.environ.get("REDIS_URL")
        if url:
            try:
                import redis

                self._redis = redis.Redis.from_url(url, socket_connect_timeout=1)
                self._redis.ping()
            except Exception:  # Redis optional: fall back to local cache
                self._redis = None

    @property
    def backend(self) -> str:
        return "redis" if self._redis is not None else "memory"

    def get(self, key: str) -> Any | None:
        if self._redis is not None:
            raw = self._redis.get(key)
            return None if raw is None else json.loads(raw)
        hit = self._local.get(key)
        if hit and hit[0] > time.time():
            return json.loads(hit[1])
        return None

    def set(self, key: str, value: Any) -> None:
        raw = json.dumps(value, default=str)
        if self._redis is not None:
            self._redis.setex(key, self.ttl, raw)
        else:
            self._local[key] = (time.time() + self.ttl, raw)
