"""Compose the formal Retrieval, Context, Generation, and Citation layers into a single-turn RAG."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from evidenceflow.citation import CitationValidationError, assemble_rag_answer
from evidenceflow.domain.answer import RAGAnswer
from evidenceflow.domain.chunk import (
    RerankedRetrievedChunk,
    RetrievedChunk,
)
from evidenceflow.domain.context import BuiltContext
from evidenceflow.domain.generation import GeneratedAnswer
from evidenceflow.generation import Generator
from evidenceflow.retrieval.clause_branch import ClauseBranchRetriever
from evidenceflow.tracing import TraceRecorder, record_built_context, resolve_recorder, safe_record


class RetrieverProtocol(Protocol):
    """The minimal formal retrieval interface RAGService needs."""

    def retrieve(
        self, query: str
    ) -> list[RetrievedChunk | RerankedRetrievedChunk]: ...


class ContextBuilderProtocol(Protocol):
    """The minimal Context-building interface RAGService needs."""

    def build(
        self,
        retrieved_chunks: list[RetrievedChunk | RerankedRetrievedChunk],
    ) -> BuiltContext: ...


class GeneratorProtocol(Protocol):
    """The minimal Grounded Generation interface RAGService needs."""

    def generate(self, query: str, context: BuiltContext) -> GeneratedAnswer: ...


@dataclass(frozen=True)
class GroundedAnswerService:
    """单轮 RAG 与 Agent 共用的生答服务，仅消费调用方已装包的原文。"""

    generator: GeneratorProtocol

    def generate(self, query: str, context: BuiltContext, **options) -> GeneratedAnswer:
        """生产生成器接收来源范围、题项及预算回调，普通实现沿用最小接口。"""
        if isinstance(self.generator, Generator):
            return self.generator.generate(query, context, **options)
        return self.generator.generate(query, context)

    @staticmethod
    def finalize(
        query: str, generated: GeneratedAnswer, context: BuiltContext,
        retrieved_chunks: list[RetrievedChunk | RerankedRetrievedChunk], *, recorder: TraceRecorder | None = None,
    ) -> RAGAnswer:
        """按生答时的同一份标签映射校验和交付引用。"""
        return assemble_rag_answer(query=query, generated_answer=generated, built_context=context,
                                   retrieved_chunks=retrieved_chunks, trace_recorder=recorder)


class RAGService:
    """Orchestrate the existing components in the frozen order only, and return a Citation-validated RAGAnswer."""

    def __init__(
        self,
        retriever: RetrieverProtocol,
        context_builder: ContextBuilderProtocol,
        generator: GeneratorProtocol,
        *,
        trace_recorder: TraceRecorder | None = None,
    ) -> None:
        """Inject already-created components so the Service never implicitly loads expensive Runtime dependencies.

                ``trace_recorder`` is optional (default None): it records only run.*, context.*, and
                citation_validation.completed, and never changes answers or exceptions (PROJECT_SPEC §12.5).
                Retrieval and generation internal events are recorded by each component's own recorder.
        """

        self._retriever = retriever
        self._context_builder = context_builder
        self._grounded_answer = GroundedAnswerService(generator)
        self.trace_recorder = trace_recorder

    @property
    def _generator(self) -> GeneratorProtocol:
        return self._grounded_answer.generator

    @_generator.setter
    def _generator(self, generator: GeneratorProtocol) -> None:
        self._grounded_answer = GroundedAnswerService(generator)

    def answer(self, query: str) -> RAGAnswer:
        """Run Retrieve->Context->Generate->Citation, letting errors propagate unchanged."""

        # The blank-query check stays first: the run has not started yet, so no event is recorded.
        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must not be blank")
        recorder = resolve_recorder(self.trace_recorder)
        safe_record(recorder, "run.started")
        # Track the current stage name so a failure can write run.failed.stage.
        stage = "retrieval"
        try:
            # 普通 RAG 也复用带来源的题项计划，保留组装时设置的输出深度。
            plan = None
            if isinstance(self._retriever, ClauseBranchRetriever):
                plan = self._retriever.plan_query(query)
                retrieved_chunks = self._retriever.retrieve_plan(plan).hits
            else:
                retrieved_chunks = self._retriever.retrieve(query)
            stage = "context"
            safe_record(recorder, "context.started")
            built_context = self._context_builder.build(retrieved_chunks)
            record_built_context(recorder, built_context)
            stage = "generation"
            generated_answer = self._grounded_answer.generate(query, built_context, plan=plan)
            stage = "citation_validation"
            answer = self._grounded_answer.finalize(query, generated_answer, built_context,
                                                    retrieved_chunks, recorder=recorder)
        except Exception as exc:
            # 修复后的引用可能在生成器内被拒绝，监控仍归入原有的引用校验失败类别。
            if stage == "generation" and isinstance(exc, CitationValidationError):
                stage = "citation_validation"
            # Record run.failed first (only the exception class name and stage, never the message),
            # then re-raise as is:
            # no wrapping and no chain rewriting, so callers (CLI error-prefix mapping, etc.) see
            # exactly the same exception as without tracing.
            safe_record(recorder, "run.failed", error_type=type(exc).__name__, stage=stage)
            raise
        safe_record(recorder, "run.completed")
        return answer
