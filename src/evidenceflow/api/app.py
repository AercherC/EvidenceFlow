"""把同步证据 Agent 暴露为只读 HTTP 服务，支持本地或跨进程执行准入。"""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from functools import partial
from typing import Annotated, Literal

from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_serializer

from evidenceflow.agent.adaptive import AdaptiveActionError, AdaptiveAgentAnswer, AdaptiveAgentService
from evidenceflow.agent.navigation import NavigationResultError
from evidenceflow.agent.policy import DeadlineExceeded
from evidenceflow.agent.result import TerminationReason
from evidenceflow.citation import CitationValidationError
from evidenceflow.concurrency import AskExecutor, AskRejected
from evidenceflow.config import Settings
from evidenceflow.domain.answer import SourceReference
from evidenceflow.domain.evidence import EvidenceIndexIdentity
from evidenceflow.domain.generation import AnswerStatus, ClarificationOption
from evidenceflow.generation import GenerationContractError
from evidenceflow.knowledge import ActiveCollectionError
from evidenceflow.llm import LLMRequestError
from evidenceflow.retrieval.evidence_navigation import UnknownChunkError
from evidenceflow.retrieval.exact_dense import ExactDenseIndexError
from evidenceflow.retrieval.milvus_dense import MilvusSnapshotError

logger = logging.getLogger(__name__)


class AskRequest(BaseModel):
    """接收非空问题，可显式指定当前发布索引中的文档 ID。"""

    model_config = ConfigDict(extra="forbid")
    query: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
    document_id: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)] | None = None


class CitedAnswer(BaseModel):
    """复用 RAGAnswer 的最终文本和实际引用，省略仅供调试的检索原文。"""

    model_config = ConfigDict(from_attributes=True)
    query: str
    status: AnswerStatus
    clarification_required: bool = Field(default=False, description="需用户澄清对象，兼容原有回答状态。")
    clarification_options: tuple[ClarificationOption, ...] = ()
    answer: str
    missing_parts: tuple[int, ...] | None = Field(
        default=None, description="缺证的题号从 1 开始。null 表示未逐项检查。",
    )
    unverified_parts: tuple[int, ...] = Field(default=(), description="本轮未完成核验的题号。")
    sources: list[SourceReference]

    @model_serializer(mode="wrap")
    def _serialize(self, handler):
        """仅在发生澄清或核验未完成时扩展旧版响应。"""
        payload = handler(self)
        if not self.clarification_required:
            payload.pop("clarification_required", None)
        if not self.clarification_options:
            payload.pop("clarification_options", None)
        if not self.unverified_parts:
            payload.pop("unverified_parts", None)
        return payload


class AskUsage(BaseModel):
    """复用 Agent 的运行计数，重排对数按其预算上界计。"""

    model_config = ConfigDict(from_attributes=True)
    llm_calls: int = Field(description="Agent 记账的模型调用次数，传输重试和计费 token 不在此字段内。")
    searches: int
    opens: int
    rerank_pairs: int = Field(description="按每次搜索的重排对数上限累计。")


class AskResponse(BaseModel):
    """最终答案、终止原因及本次使用的索引和预算计数。"""

    answer: CitedAnswer
    index: EvidenceIndexIdentity
    termination_reason: TerminationReason
    usage: AskUsage


class ReadyResponse(BaseModel):
    """索引已加载且配置的协调服务具备租约操作能力时，返回当前索引身份。"""

    status: Literal["ready"] = "ready"
    index: EvidenceIndexIdentity


class _AskPool(AskExecutor):
    """给 HTTP 入口的问答执行池绑定同一个只读快照。"""

    def __init__(self, settings: Settings, service: AdaptiveAgentService) -> None:
        shared_slots = None
        if settings.api_redis_url is not None:
            from evidenceflow.runtime import build_api_shared_slots

            shared_slots = build_api_shared_slots(settings)
        super().__init__(settings, shared_slots=shared_slots)
        self.service = service
        self.index = service.tools.identity

    async def run(self, query: str, *, document_id: str | None = None) -> AdaptiveAgentAnswer:
        """在同一线程内执行整轮问答，沿用显式选择的文档范围。"""
        run = (
            partial(self.service.run, query)
            if document_id is None
            else partial(self.service.run, query, document_id=document_id)
        )
        work = await self.submit(run)
        return await work


def create_app(
    settings: Settings | None = None,
    *,
    builder: Callable[[Settings], AdaptiveAgentService] | None = None,
) -> FastAPI:
    """创建 ASGI 应用；可注入装配函数用于离线测试，生产走 CLI 共用的组合根。"""

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        active_settings = settings if settings is not None else Settings()
        load_service = builder
        if load_service is None:
            from evidenceflow.runtime import build_agent_service

            load_service = build_agent_service
        try:
            service = load_service(active_settings)
        except (ActiveCollectionError, ExactDenseIndexError) as exc:
            logger.error("Active index unavailable during API startup (%s)", type(exc).__name__)
        else:
            if service.tools.identity.chunk_count:
                app.state.ask_pool = _AskPool(active_settings, service)
            else:
                logger.error("Active index is empty during API startup")
        try:
            yield
        finally:
            pool = app.state.ask_pool
            app.state.ask_pool = None
            if pool is not None:
                await pool.close()

    app = FastAPI(title="EvidenceFlow API", version="1", lifespan=lifespan)
    app.state.ask_pool = None

    def ready_pool(request: Request) -> _AskPool:
        """只有完成装配且绑定非空索引时才接收问答。"""

        pool = request.app.state.ask_pool
        if pool is None:
            raise HTTPException(status_code=503, detail="index_not_ready")
        return pool

    @app.get("/healthz")
    async def health() -> dict[str, str]:
        """确认进程能响应 HTTP。"""

        return {"status": "ok"}

    @app.get("/readyz", responses={503: {"description": "索引未就绪或 Redis 协调不可用"}})
    async def ready(request: Request) -> ReadyResponse:
        """检查索引与协调依赖，队列和执行容量由问答准入判断。"""

        pool = ready_pool(request)
        if not await pool.coordination_ready():
            raise HTTPException(status_code=503, detail="coordination_unavailable")
        return ReadyResponse(index=pool.index)

    @app.post(
        "/v1/ask",
        responses={
            404: {"description": "指定文档不在已发布版本中"},
            502: {"description": "模型请求或输出失败"},
            503: {"description": "索引、检索或协调服务不可用，或满载及排队超时"},
            504: {"description": "Agent 执行超时"},
        },
    )
    async def ask(question: AskRequest, request: Request) -> AskResponse:
        """运行现有引用校验，证据不足作为正常问答结果返回。"""

        pool = ready_pool(request)
        try:
            if question.document_id is None:
                result = await pool.run(question.query)
            else:
                # 选定范围在当前版本目录中校验，无需读取任何片段。
                try:
                    pool.service.tools.document(question.document_id)
                except UnknownChunkError:
                    raise HTTPException(status_code=404, detail="document_not_found") from None
                result = await pool.run(question.query, document_id=question.document_id)
        except AskRejected as exc:
            raise HTTPException(status_code=503, detail=exc.reason) from None
        except MilvusSnapshotError:
            raise HTTPException(status_code=503, detail="milvus_unavailable") from None
        except DeadlineExceeded:
            raise HTTPException(status_code=504, detail="agent_deadline_exceeded") from None
        except NavigationResultError:
            raise HTTPException(status_code=500, detail="tool_result_invalid") from None
        except LLMRequestError:
            raise HTTPException(status_code=502, detail="model_request_failed") from None
        except (AdaptiveActionError, GenerationContractError, CitationValidationError):
            raise HTTPException(status_code=502, detail="model_output_invalid") from None
        return AskResponse(
            answer=CitedAnswer.model_validate(result.answer),
            index=pool.index,
            termination_reason=result.termination_reason,
            usage=AskUsage.model_validate(result),
        )

    return app
