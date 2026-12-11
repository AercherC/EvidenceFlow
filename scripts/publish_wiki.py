"""发布已编译且可回读的 Wiki，或为当前原文版本补齐缺失卡片。"""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

from evidenceflow.config import Settings
from evidenceflow.knowledge.lifecycle import LifecycleState, _write_json_atomic
from evidenceflow.knowledge.wiki import WikiNotebook, WikiPayload, WikiSource, published_wiki_path, wiki_path
from evidenceflow.knowledge.wiki_update import refresh_wiki, wiki_update_lock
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
    target = wiki_path(settings.wiki_dir, pointer.index_signature, pointer.collection_name)
    with wiki_update_lock(settings):
        current = LifecycleState.model_validate_json(settings.index_state_path.read_bytes())
        if current.active != pointer:
            raise ValueError("原文版本已变化，请重新发布导航")
        # 独占发布保留现有审核记录；原子写避免读取到部分卡片。
        existing = published_wiki_path(settings.wiki_dir, pointer.index_signature, pointer.collection_name)
        if existing.is_file() and WikiPayload.model_validate_json(existing.read_bytes()).source == expected:
            raise FileExistsError(existing)
        _write_json_atomic(target, payload.model_dump(mode="json"))
    return target, count


def main():
    """选择发布已审核的独立产物，或为当前发布版本补齐缺失卡片。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", nargs="?", type=Path, help="已编译的 Wiki JSON")
    parser.add_argument("--refresh", action="store_true", help="使用已配置的 LLM 补齐当前版缺失卡片")
    args = parser.parse_args()
    if args.refresh == (args.source is not None):
        parser.error("请指定 Wiki JSON 或 --refresh")
    if args.refresh:
        result = refresh_wiki(Settings())
        print(json.dumps(result))
        return int(result["failed"] > 0)
    payload = WikiPayload.model_validate_json(args.source.read_bytes())
    target, count = publish(payload, Settings())
    print(json.dumps({"path": str(target), "cards": len(payload.cards), "anchors_checked": count}))


if __name__ == "__main__":
    raise SystemExit(main())
