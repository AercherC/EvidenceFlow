"""核对编译产物全部锚点后发布导航；复用原文，不调用模型或改动索引。"""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

from evidenceflow.config import Settings
from evidenceflow.knowledge.lifecycle import LifecycleState
from evidenceflow.knowledge.wiki import WikiNotebook, WikiPayload, WikiSource, wiki_path
from evidenceflow.runtime import build_evidence_navigator


def publish(payload: WikiPayload, settings: Settings) -> tuple[Path, int]:
    """校验后独占写入；允许调用方先给已知问题附审核备注，不改实验原产物。"""
    state = LifecycleState.model_validate_json(settings.index_state_path.read_bytes())
    pointer = state.active
    expected = WikiSource(knowledge_base_id=pointer.knowledge_base_id, database=settings.milvus_db_name,
                          collection_name=pointer.collection_name, index_signature=pointer.index_signature)
    navigator = build_evidence_navigator(settings)
    # 仅适配原文打开接口，无需为发布导航加载在线 Agent 或 LLM。
    reader = SimpleNamespace(identity=navigator.identity, open=navigator.neighborhood)
    notebook = WikiNotebook(payload, expected, reader)
    count = 0
    for card in payload.cards:
        for index in range(len(card.claims)):
            notebook.read_claim(card.document_id, index)
            count += 1
    current = LifecycleState.model_validate_json(settings.index_state_path.read_bytes())
    if current.active != pointer:
        raise ValueError("原文版本已变化，请重新发布导航")
    target = wiki_path(settings.wiki_dir, pointer.index_signature)
    target.parent.mkdir(parents=True, exist_ok=True)
    # 独占创建防止覆盖现有审核记录；浏览器只接受可完整解析的 JSON。
    with target.open("x", encoding="utf-8") as stream:
        stream.write(payload.model_dump_json(indent=2))
    return target, count


def main():
    """目标文件必须尚不存在；修改已有版本时先保留原产物再发布。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="已编译的 Wiki JSON")
    args = parser.parse_args()
    payload = WikiPayload.model_validate_json(args.source.read_bytes())
    target, count = publish(payload, Settings())
    print(json.dumps({"path": str(target), "cards": len(payload.cards), "anchors_checked": count}))


if __name__ == "__main__":
    main()
