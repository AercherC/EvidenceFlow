"""用同源 HTTP 和 SSE 提供本地论文工作台，候选入库与已发布问答隔离。"""

import argparse
import asyncio
import json
import os
import sqlite3
from collections.abc import AsyncIterator, Sequence
from contextlib import asynccontextmanager
from dataclasses import asdict, dataclass, field
from pathlib import Path
from threading import Event
from typing import Annotated, Any
from uuid import UUID, uuid4

from pydantic import BaseModel, ConfigDict, StringConstraints

from evidenceflow.agent.adaptive import GENERATION_CALL_RESERVE
from evidenceflow.concurrency import AskExecutor, AskRejected
from evidenceflow.config import Settings
from evidenceflow.domain.answer import SourceReference
from evidenceflow.domain.chunk import DocumentChunk
from evidenceflow.domain.trace import TraceEvent
from evidenceflow.knowledge.staging import StagingBuildRefused
from evidenceflow.retrieval.evidence_navigation import UnknownChunkError
from evidenceflow.webui.history import ConversationHistory
from evidenceflow.webui.imports import ImportProblem, PDFImports, PDF_LIMIT
from evidenceflow.webui.memory import ConversationDocuments, ConversationMemory, RememberedTurn, ReplyLanguage
from evidenceflow.webui.preferences import AgentPreferences, ModelPreferences, model_catalog
from evidenceflow.webui.service import (
    RuntimeServices,
    RuntimeSnapshot,
    WebUIDependencyError,
    WebUIResult,
    ask_question,
    describe_error,
    evidence_actions,
    model_usage,
    progress_steps,
    render_evidence,
    render_trace,
)

_STATIC = Path(__file__).with_name("static")
_LOOPBACK = ("127.0.0.1", "localhost")
_MISSING = '请安装 WebUI 依赖后重试。运行 pip install -e ".[web]"'


class _Question(BaseModel):
    """会话标识用于加载服务端检查点，浏览器只提交本轮输入。"""

    model_config = ConfigDict(extra="forbid")
    query: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
    document_id: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)] | None = None
    thread_id: UUID | None = None
    turn_id: UUID | None = None
    clarification_turn_id: UUID | None = None
    settings: AgentPreferences | None = None
    force_search: bool = False
    model_options: ModelPreferences | None = None


class _Citation(BaseModel):
    """按回答使用的快照和完整来源身份定位引文。"""

    snapshot: str
    source: SourceReference
    context: bool = False


class _ContextDraft(BaseModel):
    """输入框草稿只参与上下文估算，等用户发送后才进入会话。"""

    draft: str = ""


class _ConversationTitle(BaseModel):
    """会话标题不参与提示词，在各端口的历史栏中共用。"""

    title: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=100)]


@dataclass
class _Run:
    """任务和事件流各有生命周期，退出页面不会发送取消信号。"""

    thread_id: UUID | None
    id: str = field(default_factory=lambda: uuid4().hex)
    stop: Event = field(default_factory=Event)
    changed: asyncio.Event = field(default_factory=asyncio.Event)
    events: list[TraceEvent] = field(default_factory=list)
    preview: str = ""
    result: WebUIResult | None = None
    saved: bool = False


def _passage(chunk: DocumentChunk) -> dict[str, Any]:
    """发送阅读需要的原文、位置和章节，内部索引元数据留在服务端。"""

    return {
        "content": chunk.content,
        "heading": chunk.metadata.get("heading_path"),
        "chunk_index": chunk.chunk_index,
        "page_start": chunk.page_start,
        "page_end": chunk.page_end,
    }


def _sse(name: str, data: object) -> str:
    """将一帧发送为单行 JSON，换行或引号由 JSON 编码。"""

    return f"event: {name}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


def _answer_payload(result: WebUIResult, *, saved: bool = False) -> dict[str, Any]:
    """返回公开运行明细。已保存的答文由浏览器从服务端恢复。"""

    answer = result.answer
    status = "cancelled" if result.cancelled else "failed"
    if answer is not None:
        status = answer.status.value
    evidence = render_evidence(result)
    trace = render_trace(result) if result.events else ""
    return {
        "status": status,
        "clarification_required": answer.clarification_required if answer is not None else False,
        **({"clarification_options": [option.model_dump() for option in answer.clarification_options]}
           if answer is not None and answer.clarification_options else {}),
        "missing_parts": answer.missing_parts if answer is not None else None,
        **({"unverified_parts": answer.unverified_parts} if answer is not None and answer.unverified_parts else {}),
        "answer": answer.answer if answer is not None else "",
        "sources": [source.model_dump(mode="json") for source in answer.sources] if answer is not None else [],
        "snapshot": result.snapshot,
        "error": result.error,
        "steps": [asdict(step) for step in progress_steps(result.events, status=result.trace_status)],
        "evidence_actions": evidence_actions(result.events, status=result.trace_status),
        "settings": dict(result.limits),
        "model_usage": model_usage(result.events),
        "trace": f"### 证据去向\n\n{evidence}\n\n{trace}" if evidence else trace,
        "searches": sum(event.name == "agent.search.completed" for event in result.events),
        "elapsed_ms": result.elapsed_ms,
        "termination_reason": result.agent.termination_reason if result.agent else None,
        **({"saved": True} if saved else {}),
        **({"model_options": result.model_selection} if result.model_selection else {}),
        **({"context_compaction": result.context_compaction} if result.context_compaction else {}),
    }


def build_app(services: RuntimeServices, *, imports: PDFImports | None = None) -> Any:
    """组装本地工作台，问答与入库端口均可在离线测试中替换。"""

    try:
        import python_multipart  # noqa: F401 - 提前检查 FastAPI 文件表单依赖
        from anyio import CancelScope
        from fastapi import BackgroundTasks, Depends, FastAPI, HTTPException, Query, Request, UploadFile
        from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
        from fastapi.staticfiles import StaticFiles
        from starlette.middleware.trustedhost import TrustedHostMiddleware
    except ImportError as exc:  # pragma: no cover - 取决于是否安装可选依赖
        raise WebUIDependencyError(_MISSING) from exc

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        # API 与工作台必须共享准入，否则同时运行两个入口会绕过全局上限。
        shared_slots = None
        if services.settings.api_redis_url is not None:
            from evidenceflow.runtime import build_api_shared_slots
            shared_slots = build_api_shared_slots(services.settings)
        pool = AskExecutor(services.settings, shared_slots=shared_slots)
        app.state.ask_pool = pool
        try:
            yield
        finally:
            await pool.close()
            memory.close()

    app = FastAPI(title="EvidenceFlow", openapi_url=None, lifespan=lifespan)
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=list(_LOOPBACK))
    app.mount("/assets", StaticFiles(directory=_STATIC), name="workspace-assets")
    runs: dict[str, _Run] = {}
    # 给刚断线的页面保留少量终态；成功会话仍沿用已有的 SQLite 检查点。
    finished: dict[str, _Run] = {}
    pdf_imports = imports if imports is not None else PDFImports(services.settings)
    memory = ConversationMemory(
        services.settings.index_state_path.resolve().with_suffix(".webui") / "conversations.sqlite3",
        context_window=services.settings.webui_intent_context_window_tokens,
    )
    history = ConversationHistory(memory.path, memory.recover_history)

    def conversation_busy(thread_id: UUID) -> bool:
        """同一会话只保留一轮排队或执行中的请求，保证检查点按顺序读写。"""
        return any(run.thread_id == thread_id for run in runs.values())

    def active_snapshot(token: str | None = None) -> RuntimeSnapshot:
        """同一请求固定读取一个已发布版本，并拒绝误读旧引文。"""

        try:
            snapshot = services.snapshot()
        except Exception as exc:
            raise HTTPException(status_code=503, detail=describe_error(exc)) from None
        if token is not None and token != snapshot.token:
            raise HTTPException(status_code=409, detail="索引版本已变更，请重新提问以定位当前原文。")
        return snapshot

    def workspace_write(request: Request) -> None:
        """写入请求需要工作台脚本标头，第三方网页的普通表单不能触发。"""

        if request.headers.get("X-EvidenceFlow-Workspace") != "1":
            raise HTTPException(status_code=403, detail="请从本地 EvidenceFlow 工作台提交。")

    @app.exception_handler(ImportProblem)
    async def import_problem(request: Request, exc: ImportProblem) -> JSONResponse:
        return JSONResponse({"detail": str(exc)}, status_code=exc.status_code)

    @app.exception_handler(AskRejected)
    async def ask_rejected(request: Request, exc: AskRejected) -> JSONResponse:
        return JSONResponse({"detail": exc.reason}, status_code=503)

    @app.exception_handler(sqlite3.OperationalError)
    async def conversation_storage_error(request: Request, exc: sqlite3.OperationalError) -> JSONResponse:
        """历史读取或落盘失败时向工作台返回安全的错误提示。"""
        return JSONResponse({"detail": describe_error(exc)}, status_code=503)

    @app.exception_handler(StagingBuildRefused)
    async def staging_refusal(request: Request, exc: StagingBuildRefused) -> JSONResponse:
        return JSONResponse({"detail": "索引正在更新或候选已变更，请刷新文档库。"}, status_code=409)

    @app.get("/healthz")
    async def health() -> dict[str, str]:
        """仅确认工作台进程存活，协调故障时仍可供运维判断。"""
        return {"status": "ok"}

    @app.get("/readyz")
    async def ready(request: Request) -> dict[str, str]:
        """验证当前快照和共享准入能力，槽位已满不影响就绪状态。"""
        # 首次就绪可能加载模型，移出事件循环以免阻塞租约续期。
        await asyncio.to_thread(active_snapshot)
        if not await request.app.state.ask_pool.coordination_ready():
            raise HTTPException(status_code=503, detail="coordination_unavailable")
        return {"status": "ready"}

    @app.get("/")
    async def workspace() -> Any:
        """工作台脚本、字体和样式均从当前进程加载。"""

        return FileResponse(
            _STATIC / "index.html",
            headers={
                "Cache-Control": "no-cache",
                "Content-Security-Policy": "default-src 'self'; object-src 'none'; base-uri 'none'; frame-ancestors 'none'",
            },
        )

    @app.get("/api/library")
    def library() -> dict[str, Any]:
        """列出索引内真实文档与覆盖页码，供列表和本地文件名筛选。"""

        snapshot = active_snapshot()
        tools = snapshot.agent.tools
        return {
            "index": tools.identity.model_dump(mode="json"),
            "snapshot": snapshot.token,
            "documents": [doc.model_dump(mode="json") for doc in tools.list_documents()],
        }

    @app.get("/api/agent/settings")
    def agent_settings() -> dict[str, Any]:
        """读取默认运行预算以及可编辑字段的范围，不装配检索模型。"""

        return {
            "defaults": services.budget_limits(),
            "bounds": {
                "searches": [1, None], "opens": [0, None], "deadline_seconds": [0, None],
                "llm_calls": [GENERATION_CALL_RESERVE + 1, None],
            },
        }

    @app.post("/api/agent/settings")
    def validate_agent_settings(body: AgentPreferences) -> dict[str, Any]:
        """提前校验会话设置。浏览器保存覆盖项，本轮请求仍会再校验一次。"""
        return body.effective(services.settings)

    @app.get("/api/agent/models")
    def agent_models() -> dict[str, Any]:
        """返回输入框可选模型及它们支持的思考档位。"""
        return model_catalog(services.settings)

    @app.get("/api/conversations")
    def list_conversations(response: Response) -> list[dict[str, Any]]:
        """从当前工作区的 SQLite 加载历史栏，与监听端口无关。"""
        response.headers["Cache-Control"] = "no-store"
        return history.list_threads()

    @app.get("/api/conversations/{thread_id}")
    def conversation_turns(thread_id: UUID, response: Response) -> list[dict[str, Any]]:
        """按会话读取已保存的答文、引文及公开运行过程。"""
        response.headers["Cache-Control"] = "no-store"
        return history.turns(str(thread_id))

    @app.patch("/api/conversations/{thread_id}", status_code=204, response_model=None,
               dependencies=[Depends(workspace_write)])
    def rename_conversation(thread_id: UUID, body: _ConversationTitle) -> Any:
        """更新显示标题，保留会话与原始问答的身份。"""
        history.rename(str(thread_id), body.title)
        return Response(status_code=204)

    @app.delete("/api/conversations/{thread_id}", status_code=204, response_model=None,
                dependencies=[Depends(workspace_write)])
    async def delete_conversation(thread_id: UUID) -> Any:
        """删除整个会话及其可重连的运行结果，拒绝删除仍在写入的会话。"""
        if conversation_busy(thread_id):
            raise HTTPException(status_code=409, detail="请在当前问答完成后删除对话。")
        history.delete(str(thread_id))
        for run_id, run in tuple(finished.items()):
            if run.thread_id == thread_id:
                del finished[run_id]
        return Response(status_code=204)

    @app.post("/api/conversations/{thread_id}/compact", dependencies=[Depends(workspace_write)])
    async def compact_conversation(thread_id: UUID) -> dict[str, int | bool]:
        """在问答空闲时压缩该会话的规划历史，使用相同 SQLite 检查点。"""
        if conversation_busy(thread_id):
            raise HTTPException(status_code=409, detail="请在当前问答完成后压缩对话。")
        return memory.compact(str(thread_id))

    @app.post("/api/conversations/{thread_id}/context")
    def conversation_context(thread_id: UUID, body: _ContextDraft) -> dict[str, int]:
        """返回当前会话的规划输入分项，读取状态时不装配检索或生成模型。"""
        return memory.context_usage(str(thread_id), body.draft) | {
            "evidence_budget_tokens": services.settings.max_context_tokens,
        }

    @app.get("/api/imports/current")
    def current_import() -> dict[str, Any]:
        """提供当前上传任务的真实阶段，供文档库轮询。"""

        return pdf_imports.status()

    @app.post("/api/imports", status_code=202, dependencies=[Depends(workspace_write)])
    def upload_pdf(file: UploadFile, background_tasks: BackgroundTasks) -> dict[str, Any]:
        """接受一个 PDF，后台写入并自动切换知识库索引。"""

        if file.size is not None and file.size > PDF_LIMIT:
            raise ImportProblem("PDF 大小超过 100 MiB。", 413)
        job = pdf_imports.submit(file.filename or "", file.file)
        background_tasks.add_task(pdf_imports.build, job["id"])
        return job

    @app.post("/api/imports/{job_id}/publish", dependencies=[Depends(workspace_write)])
    def publish_pdf(job_id: str, background_tasks: BackgroundTasks) -> dict[str, Any]:
        """恢复本地工作台一项写入已完成的入库任务。"""

        job = pdf_imports.publish(job_id)
        background_tasks.add_task(pdf_imports.refresh_wiki)
        return job

    @app.delete("/api/imports/{job_id}", dependencies=[Depends(workspace_write)])
    def discard_import(job_id: str) -> dict[str, Any]:
        """清理工作台创建的未发布任务。"""

        return pdf_imports.discard(job_id)

    @app.get("/api/passage")
    def passage(document_id: str, snapshot: str, offset: int = Query(0, ge=0)) -> dict[str, Any]:
        """按文档身份和已索引顺序读取一个片段，供翻页阅读。"""

        tools = active_snapshot(snapshot).agent.tools
        try:
            return _passage(tools.document_chunk(document_id, offset))
        except UnknownChunkError:
            raise HTTPException(status_code=404, detail="当前索引中找不到这个文档片段。") from None

    @app.post("/api/citation")
    def citation(body: _Citation) -> dict[str, Any]:
        """读取同版本、同页码的引文，按需附带前后各一个邻块。"""

        snapshot = active_snapshot(body.snapshot)
        match = snapshot.citation_context(body.source, radius=int(body.context))
        if match is None:
            raise HTTPException(status_code=404, detail="当前索引中找不到与该引文匹配的原文。")
        return {
            "anchor": _passage(match.anchor),
            "previous": [_passage(chunk) for chunk in match.previous],
            "following": [_passage(chunk) for chunk in match.following],
        }

    @app.post("/api/ask")
    async def ask(body: _Question, request: Request) -> Any:
        """通过每进程有界队列取得执行槽，再开启本轮 SSE。"""

        if body.thread_id is not None and conversation_busy(body.thread_id):
            raise HTTPException(status_code=409, detail="此对话已有问答在排队或运行，请等待结束后重试。")
        if body.clarification_turn_id is not None and body.thread_id is None:
            raise HTTPException(status_code=422, detail="回答澄清时需要提供原会话。")
        try:
            model_options = body.model_options.resolve(services.settings) if body.model_options else None
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from None

        loop = asyncio.get_running_loop()
        run = _Run(body.thread_id)

        def append_event(event: TraceEvent) -> None:
            run.events.append(event)
            run.changed.set()

        def on_event(event: TraceEvent) -> None:
            loop.call_soon_threadsafe(append_event, event)

        def update_preview(text: str) -> None:
            if run.result is None and not run.stop.is_set():
                run.preview = text
                run.changed.set()

        def on_preview(text: str) -> None:
            loop.call_soon_threadsafe(update_preview, text)

        def work() -> WebUIResult:
            clarification_context = ""

            def execute(recent: list[RememberedTurn], documents: ConversationDocuments | None = None,
                        history: str = "", reply_language: ReplyLanguage | None = None) -> WebUIResult:
                """在同一个 SSE 运行中恢复会话范围和可复用的已核验答案。"""
                return ask_question(
                    services, body.query, on_event=on_event, on_preview=on_preview,
                    cancelled=run.stop.is_set, document_id=body.document_id,
                    recent=recent, conversation_documents=documents, planning_history=history,
                    clarification_context=clarification_context,
                    preferences=body.settings, force_search=body.force_search,
                    model_options=model_options, reply_language=reply_language,
                )

            if body.thread_id is None:
                return execute([])
            thread_id, turn_id = str(body.thread_id), str(body.turn_id or UUID(hex=run.id))
            # 升级旧记录和提交回放均在工作线程完成，SSE 终态表示两份状态已经落盘。
            history.prepare()
            if body.clarification_turn_id is not None:
                pending_question = history.pending_clarification(thread_id, str(body.clarification_turn_id), turn_id)
                if pending_question is None:
                    return WebUIResult(question=body.query, trace_status="failed",
                                       error="这条澄清问题已不在当前等待状态。请在输入框继续提问。")
                original, prompt = pending_question
                # 回合编号由服务端验证。即使原问题被上下文压缩，也能按这次澄清恢复任务。
                clarification_context = f"原问题：{original}\n助手的澄清问题：{prompt['answer']}"
            result = memory.run(thread_id, turn_id, execute, query=body.query)
            history.save(thread_id, turn_id, body.query, body.document_id, _answer_payload(result, saved=True))
            run.saved = True
            return result

        def finish(task: asyncio.Future[WebUIResult]) -> None:
            del runs[run.id]
            try:
                result = task.result()
            except Exception as exc:
                result = WebUIResult(question=body.query, trace_status="failed", error=describe_error(exc))
            run.result = result
            run.preview = ""
            finished[run.id] = run
            if len(finished) > 16:
                finished.pop(next(iter(finished)))
            run.changed.set()

        async def watch_disconnect(waiting: CancelScope) -> None:
            """SSE 开始前由排队请求监听断开，释放等待名额。"""
            if (await request.receive())["type"] == "http.disconnect":
                waiting.cancel()

        # 排队期间也独占当前会话，拒绝或取消排队时归还会话。
        pending = None
        runs[run.id] = run
        try:
            with CancelScope() as waiting:
                disconnect = asyncio.create_task(watch_disconnect(waiting))
                try:
                    pending = await request.app.state.ask_pool.submit(work)
                finally:
                    # 已准入的任务独立运行，排队阶段的 HTTP 取消在这里结束。
                    disconnect.cancel()
        finally:
            if pending is None:
                del runs[run.id]
        if pending is None:
            return Response(status_code=204)
        pending.add_done_callback(finish)
        return stream_run(run)

    def stream_run(run: _Run) -> Any:
        """逐步发送快照，允许断线后按同一运行标识重新订阅。"""
        async def frames() -> AsyncIterator[str]:
            last_steps = []
            last_actions = []
            last_preview = ""
            cursor = 0
            yield _sse("start", {"run_id": run.id})
            while True:
                run.changed.clear()
                if cursor != len(run.events):
                    cursor = len(run.events)
                    events = run.events[:cursor]
                    steps = progress_steps(events)
                    if steps != last_steps:
                        last_steps = steps
                        yield _sse("progress", [asdict(step) for step in steps])
                    actions = evidence_actions(events)
                    if actions != last_actions:
                        last_actions = actions
                        yield _sse("evidence", actions)
                if run.result is not None:
                    yield _sse("result", _answer_payload(run.result, saved=run.saved))
                    return
                preview = run.preview
                if preview != last_preview:
                    last_preview = preview
                    yield _sse("answer_preview", {"text": preview})
                if cursor != len(run.events) or preview != run.preview or run.result is not None:
                    continue
                try:
                    await asyncio.wait_for(run.changed.wait(), timeout=10)
                except TimeoutError:
                    yield ": pulse\n\n"

        return StreamingResponse(
            frames(), media_type="text/event-stream",
            headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"},
        )

    @app.get("/api/runs/{run_id}/events")
    async def run_events(run_id: str) -> Any:
        """恢复仍在本进程中的任务订阅。"""
        run = runs.get(run_id) or finished.get(run_id)
        if run is None:
            raise HTTPException(status_code=404, detail="本轮任务已过期，请重新提问。")
        return stream_run(run)

    @app.post("/api/runs/{run_id}/stop", status_code=204, response_model=None)
    async def stop(run_id: str) -> Any:
        """只通知对应运行停止，SSE 在工作线程退出后报告终态。"""

        run = runs.get(run_id)
        if run is not None:
            run.stop.set()
        return Response(status_code=204)

    return app


def launch(
    settings: Settings | None = None,
    *,
    server_name: str = "127.0.0.1",
    server_port: int = 7860,
) -> Any:
    """启动复用当前项目设置的本地 WebUI，监听地址限制为回环。"""

    if server_name not in _LOOPBACK:
        raise ValueError("WebUI only accepts a loopback host")
    try:
        from langgraph.checkpoint.sqlite import SqliteSaver  # noqa: F401 - 检查旧环境是否装齐记忆依赖
    except ImportError as exc:
        raise WebUIDependencyError(_MISSING) from exc
    app = build_app(RuntimeServices(settings or Settings()))
    try:
        from uvicorn import run
    except ImportError as exc:  # pragma: no cover - 取决于是否安装可选依赖
        raise WebUIDependencyError(_MISSING) from exc
    run(app, host=server_name, port=server_port)
    return app


def main(argv: Sequence[str] | None = None, *, settings: Settings | None = None) -> int:
    """启动本地工作台，并在首次装配模型前关闭后台权重格式转换。"""

    parser = argparse.ArgumentParser(prog="python -m evidenceflow.webui", description="本地论文证据工作台")
    parser.add_argument("--host", choices=_LOOPBACK, default="127.0.0.1", help="本机回环地址")
    parser.add_argument("--port", type=int, default=7860, help="监听端口，默认 7860")
    parser.add_argument("--start-local-milvus", action="store_true", help="按配置启动本机 Milvus")
    args = parser.parse_args(argv)
    # BGE-M3 已可使用原版 PyTorch 权重。禁止后台转换下载，避免退出时被下载线程拖住。
    os.environ["DISABLE_SAFETENSORS_CONVERSION"] = "true"
    try:
        if args.start_local_milvus:
            from evidenceflow.webui.startup import start_local_milvus

            settings = settings or Settings()
            try:
                start_local_milvus(settings)
            except RuntimeError as exc:
                print(exc)
                return 1
        launch(settings, server_name=args.host, server_port=args.port)
    except WebUIDependencyError as exc:
        print(exc)
        return 1
    return 0


if __name__ == "__main__":  # pragma: no cover - 进程入口
    raise SystemExit(main())
