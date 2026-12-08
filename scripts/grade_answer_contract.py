"""对保存的原始 JSONL 答案应用 v2 合同；不修改冻结数据及历史报告。"""
import argparse
import json
from pathlib import Path

from evidenceflow.eval.e2e.answer_contract import grade_contract


def main():
    """开发、SFT 对照和盲测共用入口；无复核时保留待核验状态。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--answers", type=Path, required=True)
    parser.add_argument("--contracts", type=Path, required=True)
    parser.add_argument("--reviews", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    contracts = {c["case_id"]: c for c in json.loads(args.contracts.read_text(encoding="utf8"))}
    reviews = json.loads(args.reviews.read_text(encoding="utf8")) if args.reviews else []
    with args.out.open("x", encoding="utf8") as stream:
        for line in args.answers.read_text(encoding="utf8").splitlines():
            row = json.loads(line)
            cid = row.get("id", row.get("case_id"))
            contract = contracts.get(cid)
            if contract is None:
                result = {"verdict": "review_required", "pending": ["missing_contract"]}
            else:
                review = next((r for r in reviews if r["contract"] == contract and r["record"]["answer"] == row["answer"]), None)
                result = grade_contract(contract, row, review)
            stream.write(json.dumps({"id": cid, "grade_v2": result}, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
