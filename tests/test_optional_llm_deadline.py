"""同步上游忽略超时时，检查真实等待时间、迟到回复和后续请求的隔离。"""

from contextvars import ContextVar
from threading import BoundedSemaphore, Event
from time import monotonic
from types import SimpleNamespace

import pytest

from evidenceflow.domain.generation import LLMMessage
from evidenceflow.llm import optional_deadline
from evidenceflow.llm.base import LLMDeadlineExceeded, LLMRequestError
from evidenceflow.llm.openai_compatible import OpenAICompatibleLLMClient


def test_streamed_json_keeps_visible_text_usage_and_completion_status():
    """上游推理片段不进入预览，终止帧和用量保留给完整答文校验。"""
    previews = []

    def event(content=None, reasoning_content=None, finish_reason=None):
        delta = SimpleNamespace(content=content, reasoning_content=reasoning_content)
        return SimpleNamespace(choices=[SimpleNamespace(delta=delta, finish_reason=finish_reason)])

    class Stream:
        def __enter__(self):
            return iter((event(reasoning_content="内部推理"), event(content='{"answer":"答'),
                         event(content='案"}'), event(finish_reason="stop"),
                         SimpleNamespace(choices=[], usage=SimpleNamespace(prompt_tokens=12, completion_tokens=7))))

        def __exit__(self, *exc):
            return None

    def create(**params):
        assert params["stream"] and params["stream_options"] == {"include_usage": True}
        return Stream()

    sdk = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    client = OpenAICompatibleLLMClient(api_key="test-only", base_url="https://example.test/v1", model="test", _client=sdk)
    messages = [LLMMessage(role="user", content="Return JSON")]
    result = client.generate_json_stream(messages, schema_name="answer", json_schema={}, on_text=previews.append)
    assert previews[0] == '{"answer":"答' and previews[-1] == result == '{"answer":"答案"}'
    assert client.last_usage == {"prompt_tokens": 12, "completion_tokens": 7}
    assert client.last_response_info["finish_reason"] == "stop"


def test_noncooperative_optional_transport_cannot_overrun_or_overwrite(monkeypatch):
    """阻塞真实工作线程，并在下一次常规调用返回后才允许旧传输退出。"""
    only_slot = BoundedSemaphore(1)
    monkeypatch.setattr(optional_deadline, "_SLOTS", only_slot)
    request_identity = ContextVar("request_identity", default=None)
    release = Event()
    callers = []

    def complete(**params):
        label = params["messages"][0]["content"]
        callers.append((label, request_identity.get()))
        if label == "old":
            # 故意忽略 SDK 传入的传输时限。
            assert release.wait(3)
        usage = SimpleNamespace(prompt_tokens=1 if label == "old" else 7, completion_tokens=1)
        choice = SimpleNamespace(message=SimpleNamespace(content=label), finish_reason=label)
        return SimpleNamespace(choices=[choice], usage=usage)

    sdk = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=complete)))
    client = OpenAICompatibleLLMClient(api_key="test-only", base_url="https://example.test/v1",
                                       model="test", _client=sdk)
    def ask(label):
        return client.generate([LLMMessage(role="user", content=label)])

    token = request_identity.set("foreground")
    try:
        start = monotonic()
        with optional_deadline.optional_llm_deadline(lambda: start + 0.20 - monotonic()):
            with pytest.raises(LLMDeadlineExceeded):
                ask("old")
        assert 0.15 < monotonic() - start < 1
        assert client.last_usage is None
        with optional_deadline.optional_llm_deadline(lambda: 1.0):
            with pytest.raises(LLMRequestError, match="capacity exhausted"):
                ask("no-slot")
        assert ask("new") == "new"
    finally:
        release.set()
        request_identity.reset(token)
    # 取得名额说明旧传输已退出。检查其回复没有回填到新请求的诊断或触发重试。
    assert only_slot.acquire(timeout=2)
    only_slot.release()
    assert callers == [("old", None), ("new", "foreground")]
    assert client.last_usage["prompt_tokens"] == 7
    assert client.last_response_info["finish_reason"] == "new"
