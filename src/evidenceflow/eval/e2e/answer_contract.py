"""答案合同 v2：确定性检查与语义复核分开，历史关键词成绩不变。"""

from __future__ import annotations

import re
from decimal import Decimal
from typing import Any, Mapping

VERSION = "answer-contract-v2"
SEMANTIC_DIMENSIONS = ("facts", "qualifications", "citation_support", "citation_coverage", "response_policy")


def _quantity(text: str, rule: Mapping[str, Any]) -> bool | None:
    """仅判定完整数量短答；单位换算由题目合同显式给出，复杂句留待复核。"""
    words = dict(zip("zero one two three four five six seven eight nine ten".split(), map(str, range(11))))
    clean = re.sub(r"\[S\d+\]", "", text).strip().lower()
    for word, value in words.items():
        clean = re.sub(rf"\b{word}\b", value, clean)
    match = re.fullmatch(r"([+-]?\d+(?:\.\d+)?)\s*([^\d]*)", clean)
    if not match:
        return None
    units = {name.lower(): scale for name, scale in rule.get("units", {"": "1"}).items()}
    unit = match[2].strip().rstrip(".")
    if unit not in units:
        return None
    return Decimal(match[1]) * Decimal(str(units[unit])) == Decimal(str(rule["value"]))


def grade_contract(contract: Mapping[str, Any], record: Mapping[str, Any], review=None) -> dict:
    """评估单次原始回答；复核必须绑定完整答案、状态、来源及合同，不能跨输出复用。

    contract 是独立的版本化人工金标；review 包含逐维结论和原文理由。
    未提供有效复核时即使全部机械检查通过，也只返回 review_required。
    """
    if contract.get("version") != VERSION:
        raise ValueError("unsupported answer contract")
    failures, pending, checks = [], [], {}
    if record.get("unverified_parts"):
        failures.append("unverified_parts")  # 暂未核验不能同时算作成功回答或正确拒答。
    status = record["status"]
    expected = contract.get("expected_status", "answered")
    checks["status"] = status == expected
    if not checks["status"]:
        failures.append("status")
    # 缺项与澄清独立于answered/insufficient_context；通用拒答不能替代所需澄清。
    if (
        sorted(record.get("missing_parts") or []) != sorted(contract.get("expected_missing_parts", []))
        or record.get("clarification_required", False) != contract.get("expected_clarification", False)
    ):
        failures.append("missing_parts_or_clarification")
    text = record["answer"]
    sources = {s["source_label"].strip("[]"): s for s in record.get("sources", [])}
    labels = re.findall(r"\[(S\d+)\]", text)
    if any(label not in sources for label in labels):
        failures.append("illegal_citation")
    # 编号只是定位题项；未能定位时不能把另一项的正确词算入本项。
    parts = {int(m[1]): m[2].strip() for m in re.finditer(r"(?ms)^\s*(\d+)\.\s+(.*?)(?=^\s*\d+\.\s+|\Z)", text)}
    for part in contract.get("parts", []):
        key = str(part["index"])
        answer = parts.get(part["index"], text if len(contract["parts"]) == 1 else None)
        if answer is None:
            pending.append(f"part:{key}:alignment")
            continue
        cited = re.findall(r"\[(S\d+)\]", answer)
        if not cited:
            failures.append(f"part:{key}:citation_missing")
        if any(sources.get(label, {}).get("document_id") != part["document_id"] for label in cited):
            failures.append(f"part:{key}:source_binding")
        if "quantity" in part:
            result = _quantity(answer, part["quantity"])
            checks[f"part:{key}:quantity"] = result
            if result is False:
                failures.append(f"part:{key}:quantity")
            elif result is None:
                pending.append(f"part:{key}:quantity")
        # 词面只产生诊断线索，否定、同义改写和额外错误均由语义复核确认。
        checks[f"part:{key}:fact_candidates"] = [any(re.search(r"(?<!\w)" + re.escape(alias) + r"(?!\w)", answer, re.I) for alias in group) for group in part.get("facts", [])]
        checks[f"part:{key}:excluded_mentions"] = [term for term in part.get("excluded", []) if re.search(r"(?<!\w)" + re.escape(term) + r"(?!\w)", answer, re.I)]
    binding = {k: record.get(k) for k in ("answer", "status", "sources", "missing_parts", "clarification_required")}
    valid_review = bool(review and review.get("contract") == contract and review.get("record") == binding and review.get("reviewer") and review.get("evidence"))
    resolutions = {}
    if valid_review:
        # 自由数量句和题项对齐可由复核逐项裁决；已确定的错值或非法标签不可被覆盖。
        for key in tuple(pending):
            decision = review.get("resolved_checks", {}).get(key, {})
            if decision.get("evidence") and type(decision.get("passed")) is bool:
                pending.remove(key)
                resolutions[key] = decision
                if not decision["passed"]:
                    failures.append(key)
    for dimension in SEMANTIC_DIMENSIONS:
        decision = review.get("dimensions", {}).get(dimension) if valid_review else None
        if decision is False:
            failures.append(dimension)
        elif decision is not True:
            pending.append(dimension)
    return {"version": VERSION, "verdict": "fail" if failures else "review_required" if pending else "pass", "checks": checks, "review_resolutions": resolutions, "failures": failures, "pending": pending}
