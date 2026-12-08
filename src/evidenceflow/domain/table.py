"""表格入库格式、行身份和列路径匹配，供入库及证据使用方共用。"""
import re
import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass

_TOP_K_ERROR_ABBREVIATION = re.compile(r"\b(top[\s-]+\d+\s+)err\b\.?", re.I)
# 编号表的题面定位与查值使用同一匹配，避免把 Table 10 当作 Table 1。
NUMBERED_TABLE_REF = re.compile(r"(?:\btable|表)\s*(\d+)(?![a-z\d])", re.I)


@dataclass(frozen=True)
class TableGrid:
    """入库表格的表头及原始单元格，保留空格和列宽以供调用方核验。"""

    columns: tuple[str, ...]
    rows: tuple[tuple[str, ...], ...]


def read_table_grid(content: str) -> TableGrid | None:
    """读取表号行之后的 TSV 表头和数据行，空行后的表注不参与取值。"""
    lines = content.partition("\n\n")[0].splitlines()
    if len(lines) < 3:
        return None
    return TableGrid(tuple(lines[1].split("\t")), tuple(tuple(line.split("\t")) for line in lines[2:]))


def label_match_score(query: str, label: str) -> int:
    """按原表名称匹配题面，保留数字边界；分组列路径允许组名和子列分开出现。"""
    def normalize(text):
        # 表头末尾的星号区分实验变体。PDF 的数学星号与键盘星号表示同一标记。
        folded = unicodedata.normalize("NFKC", text).lower().replace("∗", "*")
        return re.sub(r"[^\w*]+", " ", folded).strip()

    text = normalize(query)
    parts = [normalize(part) for part in label.split(" / ")]
    if not all(part and re.search(r"(?<![a-z0-9*])" + re.escape(part) + r"(?![a-z0-9*])", text) for part in parts):
        return 0
    return sum(len(part) for part in parts)


def row_forms(name: str) -> tuple[str, ...]:
    """完整行名优先；省略末尾括注只是候选别名，不保证唯一。"""
    return tuple(dict.fromkeys((name, re.sub(r"\s+\([^()]*\)$", "", name))))


def column_match_score(query: str, name: str) -> int:
    """只展开 top-k 指标中的 err.，保留 k、分组路径与其他指标的原义。"""
    query = _TOP_K_ERROR_ABBREVIATION.sub(r"\1error", query)
    name = _TOP_K_ERROR_ABBREVIATION.sub(r"\1error", name)
    return label_match_score(query, name)


def column_scores(query: str, names: Sequence[str]) -> list[int]:
    """优先完整列路径；只提子列时保留所有同名候选，让调用方澄清而非猜分组。"""
    scores = [column_match_score(query, name) for name in names]
    return scores if any(scores) else [column_match_score(query, name.split(" / ")[-1]) for name in names]


def row_key(name: str) -> str:
    """字母下标允许连写，数字版本号保留分隔符。"""
    return re.sub(r"(?<=[a-z])[- ](?=[a-z])", "", unicodedata.normalize("NFKC", name).strip().lower())


def row_keys(name: str, dimension: str) -> set[str]:
    """生成完整名称及可选简称；简称是否唯一由整表统计决定。"""
    short = re.sub(r"\s+\([^()]*\)$", "", name)
    return {row_key(name), row_key(short), row_key(f"{short} {dimension}")}
