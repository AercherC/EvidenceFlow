"""模型回复的 JSON 合同与面向用户的缺证文案，供生成和复核共用。"""

import json
import re
from typing import Any

from pydantic import ValidationError

from evidenceflow.domain.generation import BilingualRewriteOutput, GeneratorOutput

INSUFFICIENT_CONTEXT_ANSWER = "当前提供的原文片段不足以回答这个问题。"
INSUFFICIENT_CONTEXT_ANSWER_EN = (
    "The supplied passages do not provide enough evidence to answer this question."
)
# 汉字范围涵盖扩展 A 和兼容字形，混合语言问题与既有答文选择保持同口径。
_HAN_CHARACTER = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]")


def is_chinese_query(query: str) -> bool:
    """有中文字符时使用中文提示，供生成和结构化查表共用。"""
    return bool(_HAN_CHARACTER.search(query))


# 思考前缀须位于开头，止于第一个闭合标签。
_THINK_BLOCK = re.compile(r"\A<think>.*?</think>", re.DOTALL)
# 代码围栏须包住整段回复，语言标记可省略。
_CODE_FENCE = re.compile(r"\A```(?:json)?[ \t]*\n?(.*?)\n?[ \t]*```\Z", re.DOTALL)


def insufficient_context_answer(query: str, *, unresolved_source: bool = False) -> str:
    """按问题语言说明本轮的证据缺口，区分原文不足与来源本身无法定位。"""

    chinese = is_chinese_query(query)
    if unresolved_source:
        return "根据当前问题和会话线索，无法确定所指论文。" if chinese else (
            "The available context does not identify which paper the question refers to."
        )
    return INSUFFICIENT_CONTEXT_ANSWER if chinese else INSUFFICIENT_CONTEXT_ANSWER_EN


class GenerationContractError(ValueError):
    """模型输出违反本次请求的结构或证据合同。"""


def extract_json_text(raw_text: str) -> str:
    """按顺序清理边缘空白、闭合的思考前缀和整段代码围栏，供 JSON 解析使用。"""

    text = raw_text.strip()
    if text.startswith("<think>"):
        match = _THINK_BLOCK.match(text)
        if match is None:
            raise GenerationContractError("generated output has an unclosed <think> block")
        text = text[match.end() :].strip()
    fence = _CODE_FENCE.match(text)
    if fence is not None:
        text = fence.group(1).strip()
    return text


def parse_generator_output(raw_text: str, *, query: str | None = None,
                           bilingual_rewrite: bool = False) -> GeneratorOutput:
    """解析并校验模型回复；提供原问题时可补全面向用户的空澄清答文。"""

    text = extract_json_text(raw_text)
    try:
        payload: Any = json.loads(text)
    except ValueError as exc:
        raise GenerationContractError("generated output is not valid JSON") from exc
    if (query is not None and isinstance(payload, dict)
            and payload.get("status") == "insufficient_context" and payload.get("clarification_required") is True
            and isinstance(payload.get("answer"), str) and payload["answer"].strip().lower() in {"", "clarification_required"}):
        # 模型已明确请求澄清，仅将空正文或协议占位词替换为可回答的问题。
        if re.search(r"表|\btable\b", query, re.I):
            payload["answer"] = ("你指的是哪篇论文的哪张表、哪种实验设定？" if is_chinese_query(query)
                                 else "Which paper, table and experimental setting do you mean?")
        else:
            payload["answer"] = ("你指的是哪个对象或哪种设定？" if is_chinese_query(query)
                                 else "Which item or setting do you mean?")
    try:
        model = BilingualRewriteOutput if bilingual_rewrite else GeneratorOutput
        return model.model_validate(payload)
    except ValidationError as exc:
        # 只保留字段位置和校验类型，避免异常回显模型答文。
        detail = "; ".join(
            f"{'.'.join(str(part) for part in error['loc']) or '<root>'}: {error['type']}"
            for error in exc.errors()
        )
        raise GenerationContractError(
            f"generated output does not match the JSON schema ({detail})"
        ) from exc
