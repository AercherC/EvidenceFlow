"""从答文生成的 JSON 增量中提取可预览正文。"""

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
import re

from pydantic_core import from_json


_PREVIEW: ContextVar[Callable[[str], None] | None] = ContextVar("answer_preview", default=None)
_PART: ContextVar[int | None] = ContextVar("answer_preview_part", default=None)
_CITATIONS = re.compile(r"\s*\[S\d+(?:\s*,\s*S\d+)*\]|\s*\[S?\d*$")
_TEXT_FIELDS = {
    "generator_output": ("answer",),
    "bilingual_rewrite": ("answer", "english"),
    "rewrite_text": ("paragraph", "english"),
}


@contextmanager
def answer_preview(publish: Callable[[str], None] | None) -> Iterator[None]:
    """发布请求内的正文快照，可用于刷新页面或重连。"""
    if publish is None:
        yield
        return
    snapshots: dict[int, str] = {}

    def update(text: str) -> None:
        part = _PART.get()
        if part is None:
            snapshots.clear()
            publish(text)
        else:
            snapshots[part] = text
            publish("\n\n".join(f"{index + 1}. {value}" for index, value in sorted(snapshots.items())))

    token = _PREVIEW.set(update)
    try:
        yield
    finally:
        _PREVIEW.reset(token)


@contextmanager
def answer_preview_part(index: int) -> Iterator[Callable[[str], None] | None]:
    """逐项生成时按题序合成预览，格式修复覆盖原题项。"""
    token = _PART.set(index)
    try:
        publish = _PREVIEW.get()
        yield None if publish is None else lambda text: publish(_CITATIONS.sub("", text).strip())
    finally:
        _PART.reset(token)


def answer_stream_callback(schema: str) -> Callable[[str], None] | None:
    """只流式显示答文协议中的正文，证据摘录、推理和审查不进入预览。"""
    publish = _PREVIEW.get()
    if publish is None or schema not in {*_TEXT_FIELDS, "grounded_parts", "grounded_procedure"}:
        return None
    last = ""

    def show(raw: str) -> None:
        nonlocal last
        text = raw.lstrip()
        if text.startswith("```"):
            text = text.partition("\n")[2]
        try:
            payload = from_json(text, allow_partial="trailing-strings")
        except ValueError:
            return
        if not isinstance(payload, dict):
            return
        if schema in _TEXT_FIELDS:
            values = [payload.get(field) for field in _TEXT_FIELDS[schema]]
        else:
            key, fields = ("parts", ("answer", "purpose")) if schema == "grounded_parts" else (
                "steps", ("operation", "qualification")
            )
            values = []
            rows = payload.get(key)
            if not isinstance(rows, list):
                return
            for row in rows:
                if isinstance(row, dict):
                    claims = [row.get(field) for field in fields]
                    values.append(" ".join(claim["text"] for claim in claims
                                           if isinstance(claim, dict) and isinstance(claim.get("text"), str)))
        paragraphs = [_CITATIONS.sub("", value).strip() for value in values if isinstance(value, str)]
        preview = "\n\n".join(value for value in paragraphs if value)
        if preview and preview != last:
            last = preview
            publish(preview)

    return show
