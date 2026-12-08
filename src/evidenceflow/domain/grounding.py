"""证据摘录的连续原文匹配，供决策评估与生成合同复用。"""

import re
import unicodedata
from decimal import Decimal

# 数值身份按原有验证规则规范化，序号和引文标签不算请求的实值。
_NUMBER = re.compile(r"(?<![\w.])\d+(?:\.\d+)?(?![\w])")
_ENUMERATION = re.compile(r"(?:^|\s)\(?\d\)|^\s*\d\.(?=\s)")
_THOUSANDS_GROUPED = re.compile(r"(?<![\d.])(?<!\d,)\d{1,3}(?:,\d{3})+(?!,?\d)")
_CITATION = re.compile(r"\[S\d+\]")
_SPELLED_QUANTITY = re.compile(
    r"\b(?:zero|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|"
    r"thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|twenty|thirty|forty|"
    r"fifty|sixty|seventy|eighty|ninety|hundred|thousand|million|billion)\b|[〇零一二两三四五六七八九十百千万亿]",
    re.IGNORECASE,
)


def numbers_in(text: str) -> list[str]:
    """抽取去重后的数字，供答案核验与证据实值检查共用。"""
    text = unicodedata.normalize("NFKC", _CITATION.sub("", text))
    text = _ENUMERATION.sub(" ", text)
    text = _THOUSANDS_GROUPED.sub(lambda m: m.group(0).replace(",", ""), text)
    return list(dict.fromkeys(_NUMBER.findall(text)))


def contains_quantity(text: str) -> bool:
    """原文须给出数字或拼写数量；公式变量本身不能作为参数取值。"""
    return bool(numbers_in(text) or _SPELLED_QUANTITY.search(text))


# 只检查直接列出的表值，保留负号、指数与百分号；公式、推导和自然语言数量解释沿用原合同。
_LITERAL = r"(?<![A-Za-z0-9_.])[+-]?(?:\d+(?:\.\d+)?|\.\d+)(?:[eE][+-]?\d+)?%?(?![A-Za-z0-9_]|\.\d)"
_VALUE_LIST = re.compile(rf"{_LITERAL}(?:\s*(?:,\s*(?:and\b)?|、|和|及|\band\b)\s*{_LITERAL})+", re.I)
_VALUE_TOKEN = re.compile(_LITERAL)


def uncovered_list_values(text: str, excerpts: list[str]) -> list[str]:
    """逐个绑定陈述中直接枚举的数值；不同连续摘录可共同支持同一陈述。"""
    def normalize(value: str) -> str:
        value = unicodedata.normalize("NFKC", value).replace("−", "-")
        value = re.sub(r"\[(?:S?\d+(?:,\s*\d+)*)\]", " ", value)
        return _THOUSANDS_GROUPED.sub(lambda m: m[0].replace(",", ""), value)

    def identity(value: str) -> tuple[Decimal, bool]:
        return Decimal(value.rstrip("%")), value.endswith("%")

    values = [v for group in _VALUE_LIST.finditer(normalize(text)) for v in _VALUE_TOKEN.findall(group[0])]
    if not values:
        return []
    supported = {identity(v) for quote in excerpts for v in _VALUE_TOKEN.findall(normalize(quote))}
    return list(dict.fromkeys(v for v in values if identity(v) not in supported))


def quote_in_source(quote: str, source: str) -> bool:
    """容许 PDF 排版及英文词内撇号差异，保留词边界、连字符和数值符号。"""
    # 只统一英文字母之间的撇号；单位、公式及包围词语的引号不能按此规则改写。
    quote, source = (
        re.sub(r"(?<=[A-Za-z])[‘’](?=[A-Za-z])", "'", unicodedata.normalize("NFKC", value))
        for value in (quote, source)
    )
    compact = " ".join(quote.split())
    if not compact:
        return False
    # 不从更长词或数值中截取，尤其不能把 -0.75 的尾部当成 +0.75。
    prefix = r"(?<![\w.+\-−])" if compact[0].isdigit() else r"(?<!\w)" if compact[0].isalnum() else ""
    suffix = r"(?!\w|\.\d)" if compact[-1].isdigit() else r"(?!\w)" if compact[-1].isalnum() else ""
    if re.search(prefix + re.escape(compact) + suffix, " ".join(source.split())):
        return True
    # 只在真实行尾允许省掉连字符。正文中的 x-y 不能被匹配为 xy。
    quote = re.sub(r"(?<=[^\W\d_])-[ \t]*\r?\n\s*(?=[^\W\d_])", "", quote)
    compact = " ".join(quote.split())
    pattern = []
    for index, character in enumerate(compact):
        if character == " " and index and index + 1 < len(compact) and compact[index - 1].isalpha() and compact[index + 1].isalpha():
            pattern.append(r"(?:\s+|-[ \t]*\r?\n\s*)")
        else:
            pattern.append(r"\s+" if character == " " else r"-\s*" if character == "-" else re.escape(character))
        if character.isalpha() and index + 1 < len(compact) and compact[index + 1].isalpha():
            pattern.append(r"(?:-[ \t]*\r?\n\s*)?")
    return re.search(prefix + "".join(pattern) + suffix, source) is not None
