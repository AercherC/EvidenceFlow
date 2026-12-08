"""用三篇固定论文复现 EvidenceFlow 的本地问答与引用 Trace。"""

from __future__ import annotations

import argparse
import json
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path

if __name__ == "__main__":
    # Hugging Face 在导入时读取离线开关；先设置才能跳过缓存版本查询。
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"

import httpx
from pymilvus import MilvusClient

from evidenceflow.agent.adaptive import AdaptiveAgentAnswer
from evidenceflow.agent.tools import EvidenceTools
from evidenceflow.citation.parser import classify_citation_labels
from evidenceflow.config import Settings
from evidenceflow.domain.generation import AnswerStatus
from evidenceflow.domain.evidence import SourceCatalogText
from evidenceflow.embedding import BgeM3EmbeddingProvider
from evidenceflow.ingestion import BgeM3Tokenizer, IngestionService
from evidenceflow.knowledge.milvus_index import build_unmanaged_snapshot
from evidenceflow.runtime import _assemble_adaptive_service, _assemble_retriever, build_context_builder
from evidenceflow.storage.milvus import MilvusVectorStore
from evidenceflow.tracing import RunTraceRecorder, trace_scope


# 使用 PDF 物理页及实际文件名。标题和简称交给生产来源规划，子问不由演示脚本分流。
PAPERS: dict[str, SourceCatalogText] = {
    "transformer.pdf": ("Attention Is All You Need", ("Transformer",)),
    "resnet.pdf": ("Deep Residual Learning for Image Recognition", ("ResNet",)),
    "bahdanau_nmt.pdf": ("Neural Machine Translation by Jointly Learning to Align and Translate", ("Bahdanau NMT",)),
}
COLLECTION = "paper_demo"
DEADLINE_SECONDS = 20.0
MAX_LLM_CALLS = 5


@dataclass(frozen=True)
class DemoCase:
    """facts 中每项依次记录答案模式、PDF 文件名、物理页；空元组表示应停答。"""

    name: str
    question: str
    facts: tuple[tuple[str, str, int], ...] = ()


CASES = (
    DemoCase("body", "In Attention Is All You Need, how many parallel attention heads are used?",
             ((r"\b8\b", "transformer.pdf", 5),)),
    DemoCase("table", "In Deep Residual Learning for Image Recognition, "
                      "what is the ImageNet validation top-5 error of ResNet-101 in Table 3?",
             ((r"\b6\.05\s*%", "resnet.pdf", 6),)),
    DemoCase("cross_paper", "How many parallel attention heads does Attention Is All You Need use, "
                            "and how many billion FLOPs does the 50-layer ResNet use in Deep Residual Learning for Image Recognition?",
             ((r"\b8\b", "transformer.pdf", 5), (r"\b3\.8 billion FLOPs\b", "resnet.pdf", 7))),
    DemoCase("same_paper", "In Attention Is All You Need, how many parallel attention heads are used, "
                           "and which optimizer is used for training?",
             ((r"\b8\b", "transformer.pdf", 5), (r"\bAdam\b", "transformer.pdf", 7))),
    DemoCase("source_ambiguous", "What dataset did the authors use?"),
    DemoCase("missing", "According to Attention Is All You Need, what is the Transformer's ImageNet top-1 error?"),
)


def demo_settings(database: str, milvus_port: int, llm_port: int, device: str) -> Settings:
    """单独构造回环配置，避免从工程 .env 继承正式索引或远端生成服务。"""
    return Settings.model_construct(
        milvus_uri=f"http://localhost:{milvus_port}", milvus_db_name=database,
        llm_api_key="loopback", llm_base_url=f"http://127.0.0.1:{llm_port}/v1",
        llm_model="evidenceflow-qwen", llm_structured_output_mode="json_schema",
        llm_thinking="auto", llm_reasoning_effort="none", llm_temperature=0.0,
        llm_max_attempts=1, llm_timeout_seconds=DEADLINE_SECONDS, llm_trust_env=False,
        model_device="cpu", reranker_device=device, multi_doc_strategy="clause_branch",
        agent_navigation_policy="adaptive", agent_adaptive_deadline_seconds=DEADLINE_SECONDS,
        agent_adaptive_llm_calls_max=MAX_LLM_CALLS, agent_adaptive_searches_max=2, agent_adaptive_opens_max=2,
        generation_verify_value_bindings=True,
    )


def build_demo_index(settings: Settings, pdf_dir: Path) -> None:
    """只在新建演示数据库写入指定 PDF；跑过的集合可直接只读复用。"""
    pdf_dir = pdf_dir.resolve()
    files = [pdf_dir / name for name in PAPERS]
    missing = [path.name for path in files if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"缺少演示 PDF {', '.join(missing)}")

    client = MilvusClient(uri=settings.milvus_uri)
    try:
        if settings.milvus_db_name in client.list_databases():
            raise ValueError("演示数据库已存在，可直接复跑或为新建选择另一个 --database")
        client.create_database(settings.milvus_db_name)
    finally:
        client.close()

    store = MilvusVectorStore(settings, COLLECTION)
    try:
        ingest = IngestionService(
            pdf_dir, BgeM3Tokenizer(settings.embedding_model),
            BgeM3EmbeddingProvider(settings.embedding_model, device=settings.model_device), store,
            chunk_size=settings.chunk_size, chunk_overlap=settings.chunk_overlap,
            chunk_strategy=settings.chunk_strategy,
        )
        for path in files:
            item, = ingest.ingest(path).results
            if item.status != "inserted":
                raise RuntimeError(f"{path.name} 入库失败 {item.error_message}")
            print(f"{path.name}  {item.chunk_count} 块", flush=True)
        print(f"{settings.milvus_db_name}/{COLLECTION}  {store.count} 块", flush=True)
    finally:
        store.close()


def demo_retrieval(settings: Settings):
    """从同一只读快照装配正常的 Milvus、BGE 重排及标题范围解析。"""
    snapshot = build_unmanaged_snapshot(settings, COLLECTION)
    documents = snapshot.list_documents()
    if len(documents) != len(PAPERS) or {doc.file_name for doc in documents} != PAPERS.keys():
        raise ValueError("演示集合应恰好包含三篇指定论文")
    names = {doc.document_id: PAPERS[doc.file_name] for doc in documents}
    provider = BgeM3EmbeddingProvider(settings.embedding_model, device=settings.model_device)
    retriever = _assemble_retriever(
        settings, provider, snapshot, snapshot.chunk_count, documents,
        bounded_lexical=snapshot.search_lexical, source_names=names,
    )
    return retriever, snapshot


def warm_demo(settings: Settings, service) -> None:
    """先触发 llama.cpp 的冷 CUDA 路径，再用真题载入检索和生成链路。"""
    response = httpx.post(
        f"{settings.llm_base_url}/chat/completions", trust_env=False, timeout=90.0,
        json={"model": settings.llm_model, "messages": [{"role": "user", "content": "Reply OK."}],
              "max_tokens": 2, "temperature": 0, "reasoning_effort": "none"},
    )
    response.raise_for_status()
    service.run("In Attention Is All You Need, what optimizer is used for training?")


def check_answer(case: DemoCase, result: AdaptiveAgentAnswer, events: set[str]) -> bool:
    """只验收这组已知事实的值、逐行引用及物理页。完整语义可回读 PDF 核对。"""
    answer = result.answer
    if not case.facts:
        unresolved = "agent.scope.unresolved" in events
        return (
            answer.status == AnswerStatus.INSUFFICIENT_CONTEXT and not answer.sources
            and result.termination_reason == "insufficient_evidence"
            and unresolved == (case.name == "source_ambiguous")
        )
    if answer.status != AnswerStatus.ANSWERED or answer.missing_parts or answer.unverified_parts:
        return False
    sources = {source.source_label: source for source in answer.sources}
    lines = [line for line in answer.answer.splitlines() if line.strip()]
    if len(lines) != len(case.facts):
        return False
    for line, (value, file_name, page) in zip(lines, case.facts, strict=True):
        labels = classify_citation_labels(line, set(sources)).valid_labels
        if not re.search(value, line, re.I) or not labels:
            return False
        if any(sources[label].file_name != file_name for label in labels):
            return False
        if not any(sources[label].page_start is not None and sources[label].page_start <= page <= sources[label].page_end
                   for label in labels):
            return False
    return case.name != "table" or result.llm_calls == 0


def run_demo(settings: Settings, output: Path) -> int:
    """同一服务实例温机后逐题验收，JSONL 保留每题结果及可展开的 Trace。"""
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8", buffering=1) as log:
        retriever, snapshot = demo_retrieval(settings)
        service = _assemble_adaptive_service(settings, EvidenceTools(retriever, snapshot), build_context_builder(settings))
        warm_demo(settings, service)
        passed = 0
        for case in CASES:
            recorder = RunTraceRecorder(tool_details=True)
            recorder.start_run(case.question)
            start = time.monotonic()
            row = {"case": case.name, "question": case.question, "passed": False}
            try:
                with trace_scope(recorder):
                    result = service.run(case.question)
                seconds = time.monotonic() - start
                row.update(
                    seconds=seconds, result=result.model_dump(mode="json", exclude={"answer": {"retrieved_chunks"}}),
                    passed=seconds <= DEADLINE_SECONDS and result.llm_calls <= MAX_LLM_CALLS
                    and check_answer(case, result, {event.name for event in recorder.events}),
                )
            except Exception as exc:
                row.update(seconds=time.monotonic() - start, error_type=type(exc).__name__)
            row["trace"] = recorder.finish().model_dump(mode="json")
            log.write(json.dumps(row, ensure_ascii=False) + "\n")
            passed += row["passed"]
            print(f"{case.name:16} {'PASS' if row['passed'] else 'FAIL'}  {row['seconds']:.2f}s", flush=True)
    print(f"{passed}/{len(CASES)}  {output}", flush=True)
    return int(passed != len(CASES))


def main() -> int:
    """解析本机端口和独立库名，首次入库和后续复跑使用同一入口。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database", default="ef_local_demo", help="演示库名，须以 ef_local_demo 开头")
    parser.add_argument("--milvus-port", type=int, default=19530)
    parser.add_argument("--llm-port", type=int, default=18876)
    parser.add_argument("--reranker-device", choices=("cpu", "cuda"), default="cuda")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--build-from", type=Path, metavar="PDF_DIR", help="在新库中索引三篇 PDF")
    mode.add_argument("--out", type=Path, metavar="TRACE_JSONL", help="复跑问答并写入一个新 JSONL 文件")
    args = parser.parse_args()
    if not re.fullmatch(r"ef_local_demo(?:_[a-z0-9_]+)?", args.database):
        parser.error("--database 须为 ef_local_demo 或带下划线后缀的演示库名")
    settings = demo_settings(args.database, args.milvus_port, args.llm_port, args.reranker_device)
    if args.build_from is not None:
        build_demo_index(settings, args.build_from)
        return 0
    return run_demo(settings, args.out)


if __name__ == "__main__":
    raise SystemExit(main())
