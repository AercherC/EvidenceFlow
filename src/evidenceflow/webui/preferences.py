"""工作台只开放可按会话安全调整的 Agent 预算。"""

from typing import Literal
from urllib.parse import urlsplit

from pydantic import BaseModel, ConfigDict, Field

from evidenceflow.agent.adaptive import GENERATION_CALL_RESERVE
from evidenceflow.config import Settings
from evidenceflow.llm.openai_compatible import TurnModelOptions

# 思考档位只映射服务端的推理强度，生成额度沿用模型服务默认值。
_THINKING = {"off": "none", "low": "low", "medium": "high", "high": "max"}


def model_catalog(settings: Settings) -> dict:
    """只公布已配置端点支持的模型与参数，浏览器不能提交其他端点。"""
    configured = settings.llm_model
    # 只展示工作台已经配置的模型，不根据端点推断账户还可调用哪些模型。
    supports_thinking = urlsplit(settings.llm_base_url).hostname == "api.deepseek.com" and configured == "deepseek-flash"
    return {
        "default": configured,
        "models": [{"id": configured, "thinking": dict(_THINKING)
                    if supports_thinking else {}}],
    }


class ModelPreferences(BaseModel):
    """输入框提交的本轮模型设置；省略思考强度时使用服务配置。"""

    model_config = ConfigDict(extra="forbid", strict=True)
    model: str
    thinking: Literal["off", "low", "medium", "high"] | None = None

    def resolve(self, settings: Settings) -> TurnModelOptions:
        """检查当前服务能否执行显式选择，并转换为提供方实际支持的档位。"""
        selected = next((row for row in model_catalog(settings)["models"] if row["id"] == self.model), None)
        if selected is None:
            raise ValueError("该模型未加入当前工作台的模型列表。")
        if self.thinking is None:
            return TurnModelOptions(self.model)
        if self.thinking not in selected["thinking"]:
            raise ValueError("当前模型未声明支持调整思考强度。")
        return TurnModelOptions(self.model, _THINKING[self.thinking])


class AgentPreferences(BaseModel):
    """浏览器传入的会话覆盖项，空值沿用服务端默认。"""

    model_config = ConfigDict(extra="forbid", strict=True)

    searches: int | None = Field(default=None, ge=1)
    opens: int | None = Field(default=None, ge=0)
    deadline_seconds: float | None = Field(default=None, gt=0, allow_inf_nan=False)
    llm_calls: int | None = Field(default=None, ge=GENERATION_CALL_RESERVE + 1)
    decisions: int | None = Field(default=None, ge=1, description="兼容已保存的会话决策上限。")
    reuse_evidence: bool = True

    def effective(self, settings: Settings) -> dict:
        """返回本轮预算。未设置模型上限时仅展示实际调用次数。"""

        searches = self.searches if self.searches is not None else settings.agent_adaptive_searches_max
        llm_calls = self.llm_calls if self.llm_calls is not None else settings.agent_adaptive_llm_calls_max
        decisions = self.decisions if self.decisions is not None else settings.agent_adaptive_decision_calls_max
        if llm_calls is not None:
            cap = llm_calls - GENERATION_CALL_RESERVE
            decisions = cap if decisions is None else min(cap, decisions)
        pair_limit = settings.reranker_input_k
        if settings.multi_doc_strategy == "clause_branch":
            pair_limit = max(pair_limit, settings.clause_branch_pair_budget)
        pairs = searches * pair_limit
        if settings.agent_adaptive_rerank_pairs_max is not None:
            pairs = min(pairs, settings.agent_adaptive_rerank_pairs_max)
        return {
            "searches": searches,
            "opens": self.opens if self.opens is not None else settings.agent_adaptive_opens_max,
            "deadline_seconds": self.deadline_seconds if self.deadline_seconds is not None
            else settings.agent_adaptive_deadline_seconds,
            "llm_calls": llm_calls,
            "decisions": decisions,
            "rerank_pairs": pairs,
            "reranker_input": settings.reranker_input_k,
            "evidence_tokens": settings.max_context_tokens,
            "reuse_evidence": self.reuse_evidence,
        }

    def run_limits(self) -> dict[str, int | float]:
        """仅传显式覆盖项，Agent 自身应用默认值和总调用预算。"""

        keys = {
            "searches": "searches_max", "opens": "opens_max", "deadline_seconds": "deadline_seconds",
            "decisions": "decision_calls_max", "llm_calls": "llm_calls_max",
        }
        return {target: value for source, target in keys.items() if (value := getattr(self, source)) is not None}
