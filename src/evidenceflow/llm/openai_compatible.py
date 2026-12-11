"""A general Chat Completions adapter built on the official OpenAI SDK."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from functools import partial
from math import isfinite
from time import monotonic
from types import SimpleNamespace
from typing import Any

import httpx
from openai import OpenAI

from evidenceflow.concurrency import PerThread
from evidenceflow.domain.generation import LLMMessage
from evidenceflow.llm.base import LLMConfigurationError, LLMOutputLimitError, LLMRequestError, remaining_llm_time
from evidenceflow.llm.diagnostics import classify_llm_failure
from evidenceflow.llm.optional_deadline import send_transport

# 默认保留阶段 A 验证过的 DeepSeek JSON Object 协议；支持严格模式的服务可在装配时选用 JSON Schema。
# 服务拒绝当前协议时直接报错，由调用方显式配置受支持的协议。
STRUCTURED_OUTPUT_MODE = "json_object"
STRUCTURED_OUTPUT_MODES = ("json_schema", "json_object", "prompt_only")

# thinking switch (DeepSeek etc.): auto = do not send it, keep the server default; enabled/disabled
# explicitly turn it on or off.
THINKING_MODES = ("auto", "enabled", "disabled")
REASONING_EFFORTS = ("none", "minimal", "low", "medium", "high", "xhigh")


@dataclass(frozen=True)
class TurnModelOptions:
    """一轮工具决策和生成共用的模型与思考强度。"""

    model: str
    effort: str | None = None


_TURN_MODEL: ContextVar[TurnModelOptions | None] = ContextVar("evidenceflow_turn_model", default=None)


@contextmanager
def turn_model_options(options: TurnModelOptions | None) -> Iterator[None]:
    """在请求作用域内覆盖传输参数，共享客户端及并发会话仍保留各自配置。"""
    token = _TURN_MODEL.set(options)
    try:
        yield
    finally:
        _TURN_MODEL.reset(token)


def build_structured_request_params(
    mode: str,
    *,
    schema_name: str,
    json_schema: dict,
    messages: Sequence[LLMMessage],
) -> dict[str, Any]:
    """Build the parameters added to a Chat Completions request for the given mode (pure; no network).

    - json_schema: ``response_format`` carries a strict JSON Schema;
    - json_object: declares a JSON object only; the OpenAI protocol requires the word "JSON" to
      appear in the Prompt, otherwise the server rejects the request, so it is validated here up
      front to produce a clear error;
    - prompt_only: no ``response_format`` is sent and the Prompt alone constrains the output.
    """

    if mode not in STRUCTURED_OUTPUT_MODES:
        raise LLMConfigurationError(f"unknown structured output mode: {mode}")
    if mode == "json_schema":
        return {
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": schema_name, "strict": True, "schema": json_schema},
            }
        }
    if mode == "json_object":
        if not any("json" in message.content.lower() for message in messages):
            raise LLMConfigurationError('json_object mode requires the word "JSON" in the prompt')
        return {"response_format": {"type": "json_object"}}
    return {}


class OpenAICompatibleLLMClient:
    """Turn internal messages into OpenAI-compatible Chat Completions requests."""

    # usage and response diagnostics only describe "the most recent call on this thread"; they are
    # isolated per thread so concurrent requests do not overwrite each other.
    _last_usage = PerThread(lambda: None)
    last_response_info = PerThread(dict)

    def __init__(
        self,
        *,
        api_key: str | None,
        base_url: str,
        model: str,
        temperature: float = 0.0,
        timeout_seconds: float | None = None,
        max_attempts: int = 2,
        structured_output_mode: str = STRUCTURED_OUTPUT_MODE,
        thinking: str = "auto",
        reasoning_effort: str | None = None,
        presence_penalty: float | None = None,
        trust_env: bool = False,
        _client: Any | None = None,
    ) -> None:
        """创建同步客户端；结构化协议在构造时确定，可选思考强度与重复惩罚按配置发送。"""

        if api_key is None or not api_key.strip():
            raise LLMConfigurationError("LLM API key is required")
        if not base_url.strip():
            raise LLMConfigurationError("LLM base URL must not be blank")
        if not model.strip():
            raise LLMConfigurationError("LLM model must not be blank")
        if (
            isinstance(temperature, bool)
            or not isinstance(temperature, (int, float))
            or not isfinite(temperature)
            or not 0 <= temperature <= 2
        ):
            raise LLMConfigurationError("LLM temperature must be between 0 and 2")
        if timeout_seconds is not None and (
            isinstance(timeout_seconds, bool)
            or not isinstance(timeout_seconds, (int, float))
            or not isfinite(timeout_seconds)
            or timeout_seconds <= 0
        ):
            raise LLMConfigurationError("LLM timeout must be positive")
        if isinstance(max_attempts, bool) or max_attempts not in {1, 2}:
            raise LLMConfigurationError("LLM max attempts must be 1 or 2")

        if structured_output_mode not in STRUCTURED_OUTPUT_MODES:
            raise LLMConfigurationError("unknown structured output mode")
        if thinking not in THINKING_MODES:
            raise LLMConfigurationError("unknown thinking mode")
        if reasoning_effort is not None:
            if reasoning_effort not in REASONING_EFFORTS:
                raise LLMConfigurationError("unknown reasoning effort")
            if thinking != "auto":
                raise LLMConfigurationError("thinking must be auto when reasoning_effort is set")
        if presence_penalty is not None and (
            isinstance(presence_penalty, bool)
            or not isinstance(presence_penalty, (int, float))
            or not isfinite(presence_penalty)
            or not -2 <= presence_penalty <= 2
        ):
            raise LLMConfigurationError("presence penalty must be between -2 and 2")
        self._structured_output_mode = structured_output_mode
        self._thinking = thinking
        # 未配置时不发字段，保留既有服务默认；本地运行无需在评测脚本中替换 SDK 方法。
        self._reasoning_effort = reasoning_effort
        self._presence_penalty = presence_penalty
        # Refers to the most recent call only; reset when a call starts, and the layer above
        # (Generator) is responsible for aggregating multiple calls.
        self._last_usage: dict | None = None
        # Diagnostics: whether the latest response carried reasoning_content, plus the finish
        # reason; these do not enter the business contract.
        self.last_response_info: dict[str, Any] = {}
        self._model = model
        self._temperature = float(temperature)
        self._max_attempts = max_attempts
        self._timeout_seconds = timeout_seconds
        # 同步请求在推理期间可能没有响应体，读取时限由部署方选择。连接和写入仍有传输边界。
        timeout = timeout_seconds if timeout_seconds is not None else httpx.Timeout(None, connect=10, write=10, pool=10)
        self._client = _client or OpenAI(
            api_key=api_key,
            base_url=base_url,
            # System proxies are ignored by default: when a local proxy such as Clash is not
            # running, the TLS handshake used to be truncated. Set LLM_TRUST_ENV=true to opt in
            # when outbound traffic must go through a proxy.
            http_client=httpx.Client(trust_env=bool(trust_env), timeout=timeout),
            # Errors are reported upwards directly at this stage, with no hidden SDK automatic
            # retries or extra waiting.
            max_retries=0,
        )

    @property
    def max_attempts(self) -> int:
        """Maximum attempts for a single call (online scripts require 1, with retry handled by the script policy)."""

        return self._max_attempts

    def close(self) -> None:
        """关闭短生命周期任务使用的 HTTP 连接。"""
        self._client.close()

    @property
    def last_usage(self) -> dict | None:
        """Token usage of the current thread's most recent call; None when the service returned no usage."""

        return self._last_usage

    @property
    def structured_output_mode(self) -> str:
        """说明完整响应 Schema 是否随请求发送，供缺少服务端用量时估算。"""
        return self._structured_output_mode

    def generate(self, messages: Sequence[LLMMessage]) -> str:
        """Call Chat Completions, normalising every provider/transport failure into LLMRequestError."""

        return self._complete(messages, {})

    def generate_json(
        self,
        messages: Sequence[LLMMessage],
        *,
        schema_name: str,
        json_schema: dict,
    ) -> str:
        """Request JSON using the structured output mode fixed at construction time and return the model text verbatim (parsing is the caller's job)."""

        extra = build_structured_request_params(
            self._structured_output_mode,
            schema_name=schema_name,
            json_schema=json_schema,
            messages=messages,
        )
        return self._complete(messages, extra)

    def generate_json_stream(
        self, messages: Sequence[LLMMessage], *, schema_name: str, json_schema: dict,
        on_text: Callable[[str], None],
    ) -> str:
        """发布已收到的正文 JSON 前缀，同时返回完整响应供既有合同校验。"""
        extra = build_structured_request_params(
            self._structured_output_mode, schema_name=schema_name, json_schema=json_schema, messages=messages,
        )
        # 显式时限的同步传输沿用已有的中止机制。
        if remaining_llm_time() is not None:
            return self._complete(messages, extra)
        return self._complete(messages, extra, on_text=on_text)

    def _complete(self, messages: Sequence[LLMMessage], extra: dict[str, Any], *,
                  on_text: Callable[[str], None] | None = None) -> str:
        """Shared request and transient-retry logic; records the latest call's usage and response diagnostics."""

        if not messages:
            raise LLMRequestError("LLM messages must not be empty")
        request_messages = [message.model_dump() for message in messages]
        request_extra = dict(extra)
        selection = _TURN_MODEL.get()
        if selection is not None and selection.effort is not None:
            # DeepSeek 的 effort 本身决定是否启用思考，避免沿用连接默认的关闭开关。
            request_extra["reasoning_effort"] = selection.effort
        elif self._thinking != "auto":
            # DeepSeek's thinking switch (OpenAI format) must be passed through extra_body.
            request_extra["extra_body"] = {"thinking": {"type": self._thinking}}
        elif self._reasoning_effort is not None:
            request_extra["reasoning_effort"] = self._reasoning_effort
        if self._presence_penalty is not None:
            request_extra["presence_penalty"] = self._presence_penalty
        if on_text is not None:
            request_extra.update(stream=True, stream_options={"include_usage": True})
        self._last_usage = None
        self.last_response_info = {}
        content: Any = None
        for attempt in range(1, self._max_attempts + 1):
            # 每次传输重算剩余时间，网络重试不能借用一份新的完整预算。
            remaining = remaining_llm_time()
            if remaining is not None:
                request_extra["timeout"] = (remaining if self._timeout_seconds is None
                                            else min(remaining, self._timeout_seconds))
            try:
                response = send_transport(partial(
                    self._client.chat.completions.create,
                    model=selection.model if selection is not None else self._model,
                    messages=request_messages,
                    temperature=self._temperature,
                    **request_extra,
                ))
                if on_text is not None:
                    response = self._collect_stream(response, on_text)
            except LLMRequestError:
                raise
            except Exception as exc:
                remaining_llm_time()
                classification = classify_llm_failure(exc)
                retryable = classification in {
                    "timeout",
                    "network_connection",
                    "rate_limit",
                    "provider_5xx",
                }
                # Retry once only for categories proven to be potentially transient; configuration
                # errors and ordinary 4xx fail immediately.
                if attempt >= self._max_attempts or not retryable:
                    raise LLMRequestError("OpenAI-compatible LLM request failed") from exc
                continue
            remaining_llm_time()
            try:
                choice = response.choices[0]
                content = choice.message.content
                self._record_response(response, choice)
            except (AttributeError, IndexError, TypeError) as exc:
                raise LLMRequestError("OpenAI-compatible LLM returned an invalid completion") from exc
            break
        if self.last_response_info["finish_reason"] == "length":
            raise LLMOutputLimitError("Model service stopped at its output or context limit")
        if not isinstance(content, str) or not content.strip():
            raise LLMRequestError("OpenAI-compatible LLM returned empty text")
        return content

    @staticmethod
    def _collect_stream(stream: Any, on_text: Callable[[str], None]) -> Any:
        """只传递可见 delta，保留终止原因和用量供完整响应校验。"""
        pieces = []
        usage = finish_reason = reasoning = None
        last_update = 0.0
        with stream as events:
            for event in events:
                remaining_llm_time()
                usage = getattr(event, "usage", None) or usage
                if not event.choices:
                    continue
                choice = event.choices[0]
                finish_reason = choice.finish_reason or finish_reason
                delta = choice.delta
                thought = getattr(delta, "reasoning_content", None)
                if thought is not None:
                    reasoning = bool(reasoning or thought)
                if delta.content:
                    pieces.append(delta.content)
                    now = monotonic()
                    if now - last_update >= 0.05:
                        on_text("".join(pieces))
                        last_update = now
        content = "".join(pieces)
        if content:
            on_text(content)
        if finish_reason is None:
            raise LLMRequestError("OpenAI-compatible LLM stream ended without a final choice")
        message = SimpleNamespace(content=content, reasoning_content=reasoning)
        return SimpleNamespace(choices=[SimpleNamespace(message=message, finish_reason=finish_reason)], usage=usage)

    def _record_response(self, response: Any, choice: Any) -> None:
        """Extract usage and reasoning_content diagnostics; any missing field is treated as "absent"."""

        usage = getattr(response, "usage", None)
        prompt_tokens = getattr(usage, "prompt_tokens", None)
        completion_tokens = getattr(usage, "completion_tokens", None)
        self._last_usage = (
            {"prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens}
            if usage is not None
            else None
        )
        message = choice.message
        reasoning = getattr(message, "reasoning_content", None)
        extra_fields = getattr(message, "model_extra", None)
        if reasoning is None and isinstance(extra_fields, dict):
            reasoning = extra_fields.get("reasoning_content")
        self.last_response_info = {
            "finish_reason": getattr(choice, "finish_reason", None),
            "reasoning_content_present": reasoning is not None,
            "reasoning_content_non_empty": bool(reasoning),
        }
