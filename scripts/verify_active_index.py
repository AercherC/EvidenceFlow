"""只读检查当前 Milvus 集合的正文恢复、向量查询与生命周期身份。"""
from __future__ import annotations
import argparse
import json
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / 'src') not in sys.path:
    sys.path.insert(0,str(ROOT/'src'))
from evidenceflow.config import Settings
from evidenceflow.storage import MilvusVectorStore

def inspect_active_index(settings: Settings | str, collection_name: str, *, expected_count: int | None = None,
                         expected_strategy: str = 'hybrid') -> dict:
    """检查不创建集合；显式报告失败，供 CLI 和部署验收共用。"""
    result = {'collection_name': collection_name, 'checks': {}}
    store = None
    try:
        store = MilvusVectorStore(settings, collection_name, create_if_missing=False)
        result['count'] = store.count
        result['collection_metadata'] = store.metadata
        records = list(store.iter_all_chunks_with_embeddings())
        result['checks'] = {
            'collection_exists': True,
            'count_positive': store.count > 0,
            'count_expected': expected_count is None or store.count == expected_count,
            'iter_all_chunks': len(records) == store.count,
            'collection_identity': store.metadata.get('chunk_strategy') == expected_strategy,
            'sample_query': bool(records) and len(store.search(records[0][1], 1)) == 1,
        }
    except Exception as exc:
        result['error'] = type(exc).__name__
        result['checks']['readable'] = False
    finally:
        if store is not None:
            store.close()
    result['pass'] = bool(result['checks']) and all(result['checks'].values())
    return result

def main(argv: list[str] | None = None) -> int:
    """默认跟随 active，仅显式 --output 才写报告。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--uri')
    parser.add_argument('--collection')
    parser.add_argument('--expected-count', type=int)
    parser.add_argument('--output', type=Path)
    args=parser.parse_args(argv)
    settings=Settings()
    if args.uri:
        settings=settings.model_copy(update={'milvus_uri':args.uri})
    from evidenceflow.runtime import resolve_active_collection
    result=inspect_active_index(settings,args.collection or resolve_active_collection(settings),expected_count=args.expected_count)
    if args.output:
        args.output.parent.mkdir(parents=True,exist_ok=True)
        args.output.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(result,ensure_ascii=False,indent=2))
    return 0 if result['pass'] else 2
if __name__=='__main__':
    raise SystemExit(main())
