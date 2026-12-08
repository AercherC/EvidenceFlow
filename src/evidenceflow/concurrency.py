"""管理问答执行与排队，隔离共享组件的线程级诊断。"""

from __future__ import annotations

import asyncio
import logging
import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from typing import TYPE_CHECKING, Any, Literal, TypeVar

if TYPE_CHECKING:
    from evidenceflow.config import Settings
    from evidenceflow.redis_slots import RedisAskSlots

_Result = TypeVar("_Result")

_STATE_ATTRIBUTE = "_evidenceflow_per_thread_state"
logger = logging.getLogger(__name__)


class AskRejected(Exception):
    """请求未开始执行，保留准入失败原因供 HTTP 响应区分。"""

    def __init__(self, reason: Literal["capacity_exceeded", "queue_timeout", "coordination_unavailable"]) -> None:
        super().__init__(reason)
        self.reason = reason


class AskExecutor:
    """在一个事件循环内限制并管理整个同步问答的执行与排队。"""

    def __init__(self, settings: Settings, *, shared_slots: RedisAskSlots | None = None) -> None:
        """可选共享名额仅参与开工准入，线程数和排队容量仍由本进程管理。"""
        workers = settings.api_max_concurrent_requests
        self._executor = ThreadPoolExecutor(max_workers=workers)
        self._slots = asyncio.Semaphore(workers)
        self._capacity = workers + settings.api_max_queued_requests
        self._queue_timeout = settings.api_queue_timeout_seconds
        self._admitted = 0
        self._shared_slots = shared_slots
        self._leases: set[asyncio.Task[None]] = set()

    async def coordination_ready(self) -> bool:
        """本地模式无需协调服务，共享模式的就绪与剩余槽位无关。"""
        return self._shared_slots is None or await self._shared_slots.is_available()

    async def submit(self, run: Callable[[], _Result]) -> asyncio.Future[_Result]:
        """在同一排队时限内取得所需执行槽，调用方取消等待不会中断同步问答。"""
        if self._admitted >= self._capacity:
            raise AskRejected("capacity_exceeded")
        queued_at = time.perf_counter()
        # 容量检查和记账之间不让出事件循环，避免重复接收同一个名额。
        self._admitted += 1
        local_slot = False
        owner = None
        shared = self._shared_slots
        try:
            async with asyncio.timeout(self._queue_timeout):
                await self._slots.acquire()
                local_slot = True
                if shared is not None:
                    owner = await shared.acquire()
            # 本地与 Redis 的准入等待单独计时，执行耗时由检索和生成阶段记录。
            queued_ms = (time.perf_counter() - queued_at) * 1000
            work = asyncio.get_running_loop().run_in_executor(self._executor, run)
        except BaseException as exc:
            if local_slot:
                self._slots.release()
            self._admitted -= 1
            if shared is not None and owner is not None:
                await shared.release(owner)
            if isinstance(exc, TimeoutError):
                raise AskRejected("queue_timeout") from None
            raise
        # 只有内部 Future 的任务真实完成后才归还名额，HTTP 取消只影响外层等待。
        work.add_done_callback(self._finish)
        if shared is not None and owner is not None:
            keeper = asyncio.create_task(shared.hold_until_done(owner, work))
            self._leases.add(keeper)
            keeper.add_done_callback(self._leases.discard)
        logger.info("问答排队耗时 %.1f ms", queued_ms)
        return asyncio.shield(work)

    def _finish(self, work: asyncio.Future[Any]) -> None:
        """归还执行名额，接收客户端已经离开时仍可能产生的异常。"""
        self._slots.release()
        self._admitted -= 1
        if not work.cancelled():
            work.exception()

    async def close(self) -> None:
        """停服时先等同步步骤退出，再完成共享名额释放和连接关闭。"""
        await asyncio.to_thread(self._executor.shutdown)
        if self._shared_slots is not None:
            await asyncio.gather(*self._leases)
            await self._shared_slots.close()


class PerThread:
    """Instance-attribute descriptor that gives every thread its own value, without clobbering.

    The runtime shares the Generator, LLM client and reranker as process-wide singletons; their
    ``last_*`` diagnostics only describe "the most recent call on this thread". A plain instance
    attribute would let concurrent requests overwrite each other's values. With this descriptor the
    existing ``self.x = ...`` code stays unchanged, but each thread only sees its own value. On the
    first read of a thread that never wrote, ``default_factory()`` produces the initial value.
    """

    def __init__(self, default_factory: Callable[[], Any]) -> None:
        self._default_factory = default_factory
        self._name = ""

    def __set_name__(self, owner: type, name: str) -> None:
        self._name = name

    def _local(self, instance: Any) -> threading.local:
        # dict.setdefault is atomic in CPython, so two threads touching this attribute for the first
        # time cannot each create their own threading.local().
        return instance.__dict__.setdefault(_STATE_ATTRIBUTE, threading.local())

    def __get__(self, instance: Any, owner: type | None = None) -> Any:
        if instance is None:
            return self
        local = self._local(instance)
        try:
            return getattr(local, self._name)
        except AttributeError:
            value = self._default_factory()
            setattr(local, self._name, value)
            return value

    def __set__(self, instance: Any, value: Any) -> None:
        setattr(self._local(instance), self._name, value)
