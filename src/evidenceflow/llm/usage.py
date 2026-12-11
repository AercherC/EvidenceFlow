"""按单次模型请求采集用量，复用请求级 trace 隔离各轮统计。"""

import json
from time import perf_counter
from collections.abc import Callable, Sequence
from typing import Literal

from evidenceflow.domain.generation import LLMMessage
from evidenceflow.llm.base import LLMClient, LLMOutputLimitError
from evidenceflow.llm.diagnostics import classify_llm_failure, exception_chain
from evidenceflow.tracing import TraceRecorder, resolve_recorder, safe_record

UsageStage = Literal["intent", "decision", "generation"]
USAGE_EVENT = "llm.usage"


def estimate_text_tokens(text: str) -> int:
    """沿用规划窗口的字符估算。非 ASCII 字符按一个 token 估算。"""
    ascii_count = len(text.encode("ascii", errors="ignore"))
    return (ascii_count + 3) // 4 + len(text) - ascii_count


def evidence_message(content: str, evidence: str) -> LLMMessage:
    """标记已经拼入用户消息的原文或工具结果，只保留这部分的估算用量。"""
    message = LLMMessage(role="user", content=content)
    message._evidence_tokens = estimate_text_tokens(evidence)
    return message


def _reported_tokens(usage: dict | None, field: str) -> int | None:
    tokens = usage.get(field) if usage is not None else None
    return tokens if type(tokens) is int and tokens >= 0 else None


def call_json_with_usage(
    client: LLMClient, messages: Sequence[LLMMessage], *, stage: UsageStage, schema_name: str,
    json_schema: dict, on_text: Callable[[str], None] | None = None, recorder: TraceRecorder | None = None,
) -> str:
    """结构化动作与答文使用既有 schema，必要时流式产生预览。"""
    stream = getattr(client, "generate_json_stream", None) if on_text is not None else None
    generate = (lambda: stream(messages, schema_name=schema_name, json_schema=json_schema, on_text=on_text)
                if stream is not None else client.generate_json(messages, schema_name=schema_name, json_schema=json_schema))
    schema = json_schema if getattr(client, "structured_output_mode", None) == "json_schema" else None
    return _call_with_usage(client, messages, generate, stage=stage, schema=schema, recorder=recorder)


def call_text_with_usage(client: LLMClient, messages: Sequence[LLMMessage], *, stage: UsageStage) -> str:
    """普通助手消息和工具请求共用一次文本传输。"""
    return _call_with_usage(client, messages, lambda: client.generate(messages), stage=stage)


def _call_with_usage(
    client: LLMClient, messages: Sequence[LLMMessage], generate: Callable[[], str], *, stage: UsageStage,
    schema: dict | None = None, recorder: TraceRecorder | None = None,
) -> str:
    """缺报且已取得答文时估算用量，失败无回执时保留未知。"""
    active = resolve_recorder(recorder)
    collect = getattr(active, "tool_details", False)
    raw = None
    reported = None
    error_type = None
    http_status = None
    failure_category = None
    started = perf_counter()
    try:
        raw = generate()
        if collect:
            reported = getattr(client, "last_usage", None)
        return raw
    except LLMOutputLimitError as exc:
        error_type = type(exc).__name__
        # 长度截断虽没有可用答文，客户端仍可能已经收到服务端用量。
        if collect:
            reported = getattr(client, "last_usage", None)
        raise
    except Exception as exc:
        error_type = type(exc).__name__
        if collect:
            failure_category = classify_llm_failure(exc)
            http_status = next((item["status_code"] for item in exception_chain(exc)
                                if item["status_code"] is not None), None)
        raise
    finally:
        if collect:
            input_tokens = _reported_tokens(reported, "prompt_tokens")
            output_tokens = _reported_tokens(reported, "completion_tokens")
            estimated = isinstance(raw, str) and (input_tokens is None or output_tokens is None)
            if isinstance(raw, str):
                if input_tokens is None:
                    input_tokens = sum(estimate_text_tokens(message.content) + 4 for message in messages) + 2
                    if schema is not None:
                        input_tokens += estimate_text_tokens(json.dumps(schema, ensure_ascii=False))
                if output_tokens is None:
                    output_tokens = estimate_text_tokens(raw)
            evidence = sum(message._evidence_tokens for message in messages)
            finish = ((getattr(client, "last_response_info", None) or {}).get("finish_reason")
                      if raw is not None or error_type == "LLMOutputLimitError" else None)
            safe_record(active, USAGE_EVENT, stage=stage, input_tokens=input_tokens, output_tokens=output_tokens,
                        evidence_tokens=min(input_tokens, evidence) if input_tokens is not None else None,
                        estimated=estimated, elapsed_ms=(perf_counter() - started) * 1000,
                        finish_reason=finish if finish in {"stop", "length", "content_filter", "tool_calls"} else None,
                        error_type=error_type, http_status=http_status, failure_category=failure_category)
