"""让已具备可交付首答的请求能在截止时放弃同步模型传输。"""

from collections.abc import Callable, Iterator
from concurrent.futures import Future, wait
from contextlib import contextmanager
from contextvars import Context, ContextVar
from threading import BoundedSemaphore, Thread
from time import monotonic
from typing import TypeVar

from evidenceflow.llm.base import LLMDeadlineExceeded, LLMRequestError, llm_deadline, remaining_llm_time

_Result = TypeVar("_Result")
_OPTIONAL = ContextVar("optional_llm_transport", default=False)
# 限制整个进程内仍在执行的可选传输；慢连接占满时立即交付已有答案。
_SLOTS = BoundedSemaphore(4)


@contextmanager
def optional_llm_deadline(remaining_time: Callable[[], float | None]) -> Iterator[None]:
    """启用可选传输的墙钟等待上限，两次调用及重试继续共用原请求的剩余额度。"""
    token = _OPTIONAL.set(True)
    try:
        with llm_deadline(remaining_time):
            yield
    finally:
        _OPTIONAL.reset(token)


def send_transport(send: Callable[[], _Result]) -> _Result:
    """只隔离单次 SDK 发送；回复解析、重试、计费和引用均留在原请求线程。"""
    if not _OPTIONAL.get():
        return send()
    remaining = remaining_llm_time()
    if remaining is None:
        return send()
    cutoff = monotonic() + remaining
    if not _SLOTS.acquire(blocking=False):
        raise LLMRequestError("optional LLM transport capacity exhausted")
    result: Future[_Result] = Future()

    def transmit() -> None:
        try:
            if monotonic() >= cutoff:
                raise LLMDeadlineExceeded("optional LLM deadline exceeded")
            result.set_result(send())
        except BaseException as exc:
            result.set_exception(exc)
        finally:
            _SLOTS.release()

    try:
        # 不继承请求上下文，迟到线程只能完成当前 SDK 发送并释放自己的名额。
        Thread(target=Context().run, args=(transmit,), name="optional-llm-transport", daemon=True).start()
    except BaseException:
        _SLOTS.release()
        raise
    # 用 wait 区分 Future 的等待超时与传输函数自身抛出的 TimeoutError。
    done, _ = wait([result], timeout=max(0.0, cutoff - monotonic()))
    if not done or monotonic() >= cutoff:
        raise LLMDeadlineExceeded("optional LLM deadline exceeded")
    return result.result()
