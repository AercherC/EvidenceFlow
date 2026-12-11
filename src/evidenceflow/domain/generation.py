"""LLM messages plus the generation-result model that carries a structured answer status and has not yet parsed Citations."""

from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, PrivateAttr, field_validator, model_validator


class LLMMessage(BaseModel):
    """A single vendor-neutral text Chat message."""

    # 只用于本地用量分项，不进入模型请求体或消息 JSON Schema。
    _evidence_tokens: int = PrivateAttr(default=0)

    role: Literal["system", "user", "assistant"] = Field(
        description="消息在 Chat 指令层级中的角色。"
    )
    content: str = Field(min_length=1, description="发送给 LLM 的非空文本内容。")

    @field_validator("content")
    @classmethod
    def validate_content(cls, value: str) -> str:
        """Reject messages that are blank and therefore meaningless, without rewriting the original message text."""

        if not value.strip():
            raise ValueError("LLM message content must not be blank")
        return value


class AnswerStatus(StrEnum):
    """区分至少提供一项有证据的所求信息与整题无可答信息，完整程度独立评估。"""

    ANSWERED = "answered"
    INSUFFICIENT_CONTEXT = "insufficient_context"


class ClarificationOption(BaseModel):
    """给用户选择的具体答案，附带区分相近论文或条件的说明。"""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True, frozen=True)
    label: str = Field(min_length=1, max_length=120)
    description: str = Field(default="", max_length=240)


class GeneratedAnswer(BaseModel):
    """Holds the status parsed by the Generator and the answer body that has not yet passed the Citation Parser."""

    status: AnswerStatus = Field(description="决定 Citation 必填语义的结构化回答状态。")

    answer_text: str = Field(min_length=1, description="LLM 原样返回或空 Context 的确定性答案。")
    clarification_required: bool = Field(default=False, description="程序或生成合同要求用户补充所指对象或实验条件；不代表语义已独立核验。")
    clarification_options: tuple[ClarificationOption, ...] = ()
    missing_parts: tuple[int, ...] | None = Field(default=None, description="逐项渲染时缺少必填内容的题号，从 1 开始。")
    unverified_parts: tuple[int, ...] = Field(
        default=(), description="已有候选摘录但尚未完成语义核验的题号，从 1 开始；独立于缺证项。",
    )
    part_answers: tuple[str | None, ...] | None = Field(
        default=None, exclude=True,
        description="各题项已校验的渲染正文；仅供同次请求补证保留完整答项，不进入对外序列化。",
    )

    evidence_query: str | None = Field(
        default=None, exclude=True, max_length=300,
        description="语义审查针对必要证据缺口提出的篇内补搜词；仅供 Agent 控制流使用，不进入答复序列化。",
    )
    evidence_sections: tuple[str, ...] = Field(
        default=(), exclude=True,
        description="审查从同版目录选择的补读章节身份，仅供 Agent 使用，标题不构成回答证据。",
    )
    table_anchor: str | None = Field(default=None, exclude=True, description="待补读的入模 PDF 表题块。")
    evidence_status: Literal["sufficient", "partial", "none"] | None = Field(
        default=None, exclude=True, description="步骤审查的完整性结论；普通生成未评估时保持为空。",
    )
    evidence_gaps: tuple[str, ...] = Field(
        default=(), exclude=True, description="尚未解决的必要证据缺口，独立于模型是否提出工具动作。",
    )

    @field_validator("answer_text")
    @classmethod
    def validate_answer_text(cls, value: str) -> str:
        """A blank response must never masquerade as a successful generation."""

        if not value.strip():
            raise ValueError("generated answer must not be blank")
        return value


class GeneratorOutput(BaseModel):
    """自由文本生成路径的模型输出合同，额外字段视为格式错误。"""

    model_config = ConfigDict(extra="forbid")

    status: AnswerStatus = Field(description="含至少一项有证据的所求信息为 answered，整题无法作答为 insufficient_context。")
    answer: str = Field(min_length=1, description="面向用户的回答，含 [S1] 等来源标签。")
    clarification_required: bool = Field(
        default=False, strict=True, description="缺证状态下需要用户消除歧义时为真，answer仅提出澄清问题。",
    )
    evidence_gap: str | None = Field(default=None, min_length=1, max_length=300)

    @model_validator(mode="after")
    def validate_clarification(self):
        """兼容未提供标志的历史结果，但不接受作答与等待澄清同时成立。"""
        if self.clarification_required and self.status is not AnswerStatus.INSUFFICIENT_CONTEXT:
            raise ValueError("clarification requires insufficient_context status")
        return self

    @field_validator("answer")
    @classmethod
    def validate_answer(cls, value: str) -> str:
        """Consistent with GeneratedAnswer: a blank answer must never count as a successful generation."""

        if not value.strip():
            raise ValueError("generator output answer must not be blank")
        return value


class BilingualRewriteOutput(GeneratorOutput):
    """双语改写共用来源，answer 为中文正文，english 为对应英文正文。"""

    english: str | None = Field(description="与中文表达相同事实的英文正文，缺证时为 null。")
    source_labels: list[str] = Field(description="为两段共同事实提供依据的原文标签。")


def generator_output_json_schema(*, bilingual_rewrite: bool = False, report_evidence_gap: bool = False) -> dict:
    """Build the JSON Schema sent to the service, taking enum values straight from AnswerStatus so the two cannot drift apart.

    Hand-inlined instead of ``model_json_schema()``: the latter emits ``$defs`` references,
    which the strict mode of some OpenAI-compatible services does not support.
    """

    properties = {
        "status": {"type": "string", "enum": [item.value for item in AnswerStatus]},
        "answer": {"type": "string"},
        "clarification_required": {"type": "boolean"},
    }
    if bilingual_rewrite:
        properties.update(english={"type": ["string", "null"]}, source_labels={"type": "array", "items": {"type": "string"}})
    if report_evidence_gap:
        # 只在取证循环还能消费反馈的入口询问同一个必要事实缺口。
        properties["evidence_gap"] = {"type": ["string", "null"], "maxLength": 300}
    return {
        "type": "object",
        "properties": properties,
        "required": list(properties),
        "additionalProperties": False,
    }
