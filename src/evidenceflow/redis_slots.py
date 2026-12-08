"""用单个 Redis 有序集合协调多个 API 进程的在途问答名额。"""

from __future__ import annotations

import asyncio
import logging
import time
from typing import Any
from uuid import uuid4

from redis.asyncio import Redis
from redis.exceptions import RedisError

from evidenceflow.concurrency import AskRejected

logger = logging.getLogger(__name__)

# 成员是请求的随机所有者 ID，分数是 Redis 时钟下的到期毫秒数。
_NOW = """
local clock = redis.call('TIME')
local now = tonumber(clock[1]) * 1000 + math.floor(tonumber(clock[2]) / 1000)
"""
_ACQUIRE = _NOW + """
redis.call('ZREMRANGEBYSCORE', KEYS[1], '-inf', now)
if redis.call('ZCARD', KEYS[1]) >= tonumber(ARGV[1]) then
    return 0
end
redis.call('ZADD', KEYS[1], now + tonumber(ARGV[3]), ARGV[2])
redis.call('PEXPIRE', KEYS[1], ARGV[3])
return 1
"""
_RENEW = _NOW + """
local expiry = redis.call('ZSCORE', KEYS[1], ARGV[1])
if not expiry or tonumber(expiry) <= now then
    return 0
end
redis.call('ZADD', KEYS[1], now + tonumber(ARGV[2]), ARGV[1])
redis.call('PEXPIRE', KEYS[1], ARGV[2])
return 1
"""


class RedisAskSlots:
    """所有共用同一 key 的 API 进程须配置相同的全局上限和租期。"""

    def __init__(self, client: Redis, *, key: str, limit: int, lease_seconds: int) -> None:
        """limit 是全局执行数，lease_seconds 决定异常退出后最迟何时可重新取槽。"""
        self._client = client
        self._key = key
        self._limit = limit
        self._lease_ms = lease_seconds * 1000
        self._renew_interval = lease_seconds / 3
        # 失联时已有同步线程不能被强停；排空本进程旧工作前禁止再次准入。
        self._owners: set[str] = set()
        self._unhealthy = False
        self._ready_until = 0.0

    def _failed(self) -> None:
        """协调错误立即使能力缓存失效，避免 PING 成功掩盖租约失效。"""
        self._unhealthy = True
        self._ready_until = 0.0

    async def is_available(self) -> bool:
        """独立健康键验证申请、续租和释放权限，不占业务槽；成功缓存两秒。"""
        if self._unhealthy and self._owners:
            return False
        if time.monotonic() < self._ready_until:
            return True
        owner = uuid4().hex
        # 部署 ACL 须同时覆盖业务键和其 :health: 子键，TTL 回收中断的检查。
        key = f"{self._key}:health:{owner}"
        try:
            acquired = await self._client.eval(_ACQUIRE, 1, key, 1, owner, 3000)
            renewed = await self._client.eval(_RENEW, 1, key, owner, 3000)
            released = await self._client.zrem(key, owner)
            if not (acquired and renewed and released):
                self._failed()
                return False
        except RedisError:
            self._failed()
            return False
        # 能力检查让出事件循环期间，已有工作的续租可能刚刚失败。
        if self._unhealthy and self._owners:
            return False
        self._unhealthy = False
        self._ready_until = time.monotonic() + 2
        return True

    async def acquire(self) -> str:
        """原子清理过期成员并尝试入场，等待仍受本地执行池的容量与时限约束。"""
        owner = uuid4().hex
        if not await self.is_available():
            raise AskRejected("coordination_unavailable")
        try:
            while True:
                if self._unhealthy:
                    raise AskRejected("coordination_unavailable")
                if await self._client.eval(_ACQUIRE, 1, self._key, self._limit, owner, self._lease_ms):
                    # await 返回时可能已有续租任务标记故障，不能再提交同步工作。
                    if self._unhealthy:
                        await self.release(owner)
                        raise AskRejected("coordination_unavailable")
                    self._owners.add(owner)
                    return owner
                await asyncio.sleep(0.1)
        except RedisError:
            self._failed()
            # 执行结果不明时，服务端可能已发出的名额会到期回收。
            raise AskRejected("coordination_unavailable") from None

    async def hold_until_done(self, owner: str, work: asyncio.Future[Any]) -> None:
        """同步任务执行期间续租，过期后不重新占用名额或移除别人的租约。"""
        try:
            while not work.done():
                done, _ = await asyncio.wait((work,), timeout=self._renew_interval)
                if done:
                    break
                try:
                    renewed = await self._client.eval(_RENEW, 1, self._key, owner, self._lease_ms)
                except RedisError as exc:
                    self._failed()
                    logger.warning("问答名额续租暂不可用（%s）", type(exc).__name__)
                    continue
                if not renewed:
                    self._failed()
                    logger.warning("同步问答仍在执行时共享名额已过期")
                    await asyncio.wait((work,))
                    break
        finally:
            await self.release(owner)

    async def release(self, owner: str) -> None:
        """仅归还本请求的名额，连接失败时由到期清理接手。"""
        try:
            await self._client.zrem(self._key, owner)
        except RedisError as exc:
            self._failed()
            logger.warning("问答名额归还暂不可用（%s）", type(exc).__name__)
        finally:
            self._owners.discard(owner)

    async def close(self) -> None:
        """执行池排空后关闭 Redis 客户端和连接池。"""
        await self._client.aclose()
