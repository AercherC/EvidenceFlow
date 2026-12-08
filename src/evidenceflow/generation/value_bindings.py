"""对已复核的单值答文，识别原文明确写出的顺序对应冲突。"""

import re
import unicodedata
from collections.abc import Mapping, Sequence
from decimal import Decimal

from evidenceflow.domain.grounding import quote_in_source

_DIGITS = r"[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?"
_WORDS = (
    "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
    "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen", "twenty",
)
_WORD_VALUES = {word: Decimal(index) for index, word in enumerate(_WORDS)}
_QUANTITY = rf"(?:{_DIGITS}|{'|'.join(_WORDS)})"
_VALUE_TOKEN = re.compile(rf"(?<![\w.]){_QUANTITY}(?![\w.]|-[A-Za-z])", re.I)
_ADJACENT_UNIT = r"(?P<unit>[A-Za-z]+(?:\(s\))?(?:[ -][A-Za-z]+(?:\(s\))?)*)"
_SEPARATOR = r"(?:\s*,\s*(?:and\s+|or\s+)?|\s+(?:and|or)\s+)"
_LINK = r"when|under|with|at|for"
_LABEL = re.compile(r"\[S[1-9]\d*\]")
_CONDITION = re.compile(rf"(?P<scope>[A-Za-z -]*?)(?P<value>{_QUANTITY})\s+{_ADJACENT_UNIT}", re.I)
_CONDITION_LIST = re.compile(
    rf"(?P<scope>[A-Za-z -]*?)(?P<values>{_QUANTITY}(?:{_SEPARATOR}{_QUANTITY})+)\s+{_ADJACENT_UNIT}", re.I,
)
_RELATION = re.compile(rf"(?P<before>.+?)\s+(?P<link>{_LINK})\s+(?P<after>.+?)\s*,?\s+respectively\b", re.I)
_SENTENCE_BREAK = re.compile(r"(?<=[.!?])\s+|\n\s*\n")
# 保留大小写及单位拼写差异。隐含单位只在同一要求动词和明确指标同时出现时解释。
_CAPACITY_UNIT = r"[kKMGT]i?B|bytes?"
_TIME_UNIT = r"ms|s|µs|microseconds?|milliseconds?|seconds?"
_LONG_TIME_UNIT = _TIME_UNIT + r"|minutes?|hours?"
_OUTPUT_UNITS = {
    "storage": _CAPACITY_UNIT,
    "storage space": _CAPACITY_UNIT,
    "disk space": _CAPACITY_UNIT,
    "memory": _CAPACITY_UNIT,
    "memory usage": _CAPACITY_UNIT,
    "latency": _TIME_UNIT,
    "time": _LONG_TIME_UNIT,
    "duration": _LONG_TIME_UNIT,
    "execution time": _LONG_TIME_UNIT,
    "runtime": _LONG_TIME_UNIT,
}
_KNOWN_METRICS = "|".join(map(re.escape, _OUTPUT_UNITS))
# 指标可在主体前后；主体前置时指标须直接匹配词表，不能从单位反推。
_QUESTION = re.compile(
    rf"(?:how (?:much|many) (?P<amount_metric>[a-z ]+) does (?P<actor>.+?) "
    rf"(?P<verb>require|use|take|consume|occupy)|what (?:is|was) the "
    rf"(?:(?P<metric>{_KNOWN_METRICS}) (?:of|for) (?P<subject>.+?)|"
    rf"(?P<leading_subject>.+?) (?P<trailing_metric>{_KNOWN_METRICS}))) (?P<link>{_LINK}) (?P<condition>.+)", re.I,
)
_ANSWER_QUALIFIER = re.compile(
    r"\b(?:about|approximately|at least|at most|average|converted|equivalent|maximum|mean|median|minimum|"
    r"peak|ratio|range|roughly|total|sum|up to|versus)\b|[≈±/%]|\d\s*[-–—]\s*\d", re.I,
)
# 主体并列只接受同一名称范围内的成员，保留题面指标的统计修饰词。
_SUBJECT = r"[a-z][a-z-]*(?: [a-z][a-z-]*)*"
_SCOPE_NAME = r"[a-z][\w.-]*"
_PARALLEL_SEPARATOR = r"(?:\s*,\s*(?:and\s+)?|\s+and\s+)"
_SUBJECT_QUESTION = re.compile(
    rf"what (?:is|was) the (?P<metric>{_SUBJECT}) of (?:a|an|the) "
    rf"(?P<scope>{_SCOPE_NAME}) (?P<subject>{_SUBJECT})", re.I,
)
_SUBJECT_RELATION = re.compile(
    rf"(?:the )?(?P<metric>{_SUBJECT}) of (?P<scope>{_SCOPE_NAME})['’]s "
    rf"(?P<subjects>{_SUBJECT}(?:{_PARALLEL_SEPARATOR}{_SUBJECT})+) (?:are|were) "
    rf"(?P<values>{_DIGITS}(?:{_PARALLEL_SEPARATOR}{_DIGITS})+),? respectively", re.I,
)


def scalar_text(text: str) -> str:
    """统一 Unicode 数字排版、负号和引用标签，保留数值与单位。"""
    return " ".join(unicodedata.normalize("NFKC", _LABEL.sub("", text)).replace("−", "-").split()).rstrip(".?!")


def _decimal(value: str) -> Decimal:
    """比较精确实值，同时接受词表中单词形式的数量。"""
    key = value.lower()
    return _WORD_VALUES[key] if key in _WORD_VALUES else Decimal(key.replace(",", ""))


def _condition_scope(text: str) -> str:
    """统一压缩语态和长度短语的单复数，保留条件对象和相对词序。"""
    scope = text.lower().strip()
    if passive := re.fullmatch(r"([a-z -]+?) (?:are|is|were|was) compressed(.*)", scope):
        return f"compress {passive[1]}{passive[2]}"
    if length := re.fullmatch(r"(?:(?:a|an|the) )?([a-z]+ )?lengths? of", scope):
        return f"{length[1] or ''}length of"
    return re.sub(r"^compressing\b", "compress", scope)


def _condition_unit(text: str) -> str:
    """只统一一个条件单位的单复数和 PDF 的括号复数写法。"""
    unit, _, qualifier = text.lower().partition(" ")
    singular = unit.removesuffix("(s)") if unit.endswith("(s)") else unit.removesuffix("s")
    return f"{singular} {qualifier}".strip()


def _metric_subject(question: re.Match[str]) -> tuple[str, str]:
    """抽取显式指标和文字主体，表格、公式或复合主体不进入顺序复核。"""
    metric = (question["amount_metric"] or question["metric"] or question["trailing_metric"]).lower()
    subject = re.sub(r"^the ", "", question["actor"] or question["subject"] or question["leading_subject"], flags=re.I)
    if question["leading_subject"] and _ANSWER_QUALIFIER.search(subject):
        return metric, ""  # 主体末尾的统计修饰词不能并入名称后当作原指标。
    if not re.fullmatch(r"[\w.-]+(?: [\w.-]+)*", subject) or re.search(r"\b(?:or|and|vs)\b", subject, re.I):
        return metric, ""
    return metric, subject


def _source_values(
    before: str, question: re.Match[str], metric: str, subject: str, unit: str,
) -> tuple[list[Decimal], int] | None:
    """整段谓词必须对应同一主体和指标，数值列表中的显式单位须一致。"""
    subject_pattern = re.escape(subject)
    metric_pattern = re.escape(metric)
    prefixes = [rf"(?:the )?{metric_pattern} (?:of|for) (?:the )?{subject_pattern} (?:is|was|are|were)",
                rf"(?:the )?{subject_pattern}(?:['’]s)? {metric_pattern} (?:is|was|are|were)"]
    # 存储容量和内存容量共享计量单位。省略指标时，只接纳题面明确限定了压缩对象的容量问法。
    implicit_metric = _OUTPUT_UNITS[metric] != _CAPACITY_UNIT or (
        metric in {"storage", "storage space"} and _condition_scope(question["condition"]).startswith("compress ")
    )
    if implicit_metric and (verb := question["verb"]):
        present = {"require": "requires", "use": "uses", "take": "takes", "consume": "consumes", "occupy": "occupies"}
        prefixes.append(rf"(?:the )?{subject_pattern} (?:only )?{present[verb.lower()]}")
    amount = rf"{_QUANTITY}(?:\s+{re.escape(unit)})?"
    body = rf"(?P<values>{amount}(?:{_SEPARATOR}{amount})+)"
    match = re.fullmatch(rf"(?i:{'|'.join(prefixes)}) {body}", before)
    if not match or not match["values"].endswith(f" {unit}"):
        return None  # 允许列表末项共享单位，拒绝跨单位比较或猜测未标注单位。
    values = re.split(_SEPARATOR, match["values"])
    return [_decimal(value.removesuffix(f" {unit}")) for value in values], match.start("values")


def _answer_quantity(answer: str, unit_pattern: str, condition: re.Match[str]) -> tuple[Decimal, str] | None:
    """只读取一种单位的单一答值，允许答文重复题面的一个已知条件。"""
    if _ANSWER_QUALIFIER.search(answer):
        return None
    quantities = list(re.finditer(rf"(?<![\w.])(?P<value>{_QUANTITY})\s+(?P<unit>{unit_pattern})(?![\w.])", answer))
    if len(quantities) != 1:
        return None
    selected = quantities[0]
    remainder = answer[:selected.start()] + " " + answer[selected.end():]
    other = list(_VALUE_TOKEN.finditer(remainder))
    if other:
        repeated = re.match(rf"{_QUANTITY}\s+{_ADJACENT_UNIT}", remainder[other[0].start():], re.I)
        if len(other) != 1 or repeated is None or _decimal(other[0][0]) != _decimal(condition["value"]):
            return None
        repeated_unit = _condition_unit(repeated["unit"])
        requested_unit = _condition_unit(condition["unit"])
        if repeated_unit != requested_unit and not repeated_unit.startswith(requested_unit + " "):
            return None
    return _decimal(selected["value"]), selected["unit"]


def ordered_value_conflicts(
    question: str, answer: str, passages: Mapping[str, str],
    evidence: Sequence[tuple[str, str]], related_evidence: Sequence[tuple[str, str]],
) -> bool:
    """仅在唯一有序关系由复核引文定位、候选取自另一条件时返回冲突。

    passages 只含候选实际引用的来源。evidence 定位主要复核证据，related_evidence
    用于检查是否还有其他证据主张支持候选值。
    """
    request = _QUESTION.fullmatch(scalar_text(question))
    if request is None or (condition := _CONDITION.fullmatch(request["condition"])) is None:
        return False
    metric, subject = _metric_subject(request)
    # 隐含谓词须与题面动词一致且通过局部条件比对，明确写出的指标还须和题面同名。
    unit_pattern = _OUTPUT_UNITS.get(metric)
    if not subject or unit_pattern is None or (quantity := _answer_quantity(scalar_text(answer), unit_pattern, condition)) is None:
        return False
    proposed, unit = quantity
    if _condition_unit(condition["unit"]) == unit.lower():
        return False
    target = _decimal(condition["value"])
    relations = []
    for label, passage in passages.items():
        for original in _SENTENCE_BREAK.split(passage):
            sentence = scalar_text(original)
            relation = _RELATION.fullmatch(sentence)
            if not relation or relation["link"].lower() != request["link"].lower():
                continue
            settings = _CONDITION_LIST.fullmatch(relation["after"])
            if (settings is None or _condition_unit(settings["unit"]) != _condition_unit(condition["unit"])
                    or _condition_scope(settings["scope"]) != _condition_scope(condition["scope"])):
                continue
            conditions = [_decimal(value) for value in re.split(_SEPARATOR, settings["values"])]
            parsed = _source_values(relation["before"], request, metric, subject, unit)
            if parsed and target in conditions:
                values, start = parsed
                relations.append((label, original, relation[0][start:], values, conditions))
    if len(relations) != 1:
        return False
    label, original, ordered_span, values, conditions = relations[0]
    if (len(values) != len(conditions) or len(set(conditions)) != len(conditions)
            or proposed not in values or proposed == values[conditions.index(target)]):
        return False
    # 摘录可以省掉已核对的主语，但必须同时涵盖两组完整列表，而非只摘错位的数字。
    if not any(source == label and quote_in_source(ordered_span, scalar_text(quote)) for source, quote in evidence):
        return False
    # 若见证还援引其他句子中的同一指标值，不用一处顺序关系推翻该题项。
    value_pattern = re.compile(rf"(?<![\w.])({_QUANTITY})\s+{re.escape(unit)}(?![\w.])", re.I)
    for source, quote in (*evidence, *related_evidence):
        if source == label and quote_in_source(quote, original):
            continue
        if source == label:
            quote = scalar_text(quote).replace(scalar_text(original), "").replace(ordered_span, "")
        if any(_decimal(match[1]) == proposed for match in value_pattern.finditer(quote)):
            return False
    return True


def parallel_subject_value_conflicts(
    question: str, answer: str, passages: Mapping[str, str],
    evidence: Sequence[tuple[str, str]], related_evidence: Sequence[tuple[str, str]],
) -> bool:
    """核对同一范围内显式并列的主体和值；只拦截候选错取另一主体的值。"""
    request = _SUBJECT_QUESTION.fullmatch(scalar_text(question))
    if request is None or re.search(r"\b(?:and|or|or both)\b", request["subject"], re.I):
        return False
    metric, scope, subject = (request[key].casefold() for key in ("metric", "scope", "subject"))
    statement = rf"(?:the )?{re.escape(metric)} of (?:a |an |the )?{re.escape(scope)} {re.escape(subject)}"
    predicate = rf"{statement} (?:is|was) (?P<value>{_DIGITS})"
    quantity = re.fullmatch(rf"(?:{predicate}|(?P<bare>{_DIGITS}))", scalar_text(answer), re.I)
    if quantity is None:
        return False
    proposed = _decimal(quantity["value"] or quantity["bare"])

    relations = []
    for label, passage in passages.items():
        for original in _SENTENCE_BREAK.split(passage):
            sentence = scalar_text(original)
            # 即使直接支持未被模型选为证词，同范围的独立陈述也使本规则无法裁决。
            direct = re.fullmatch(predicate, sentence, re.I)
            if direct and _decimal(direct["value"]) == proposed:
                return False
            relation = _SUBJECT_RELATION.fullmatch(sentence)
            if (relation is None or relation["scope"].casefold() != scope
                    or relation["metric"].casefold() not in {metric, metric + "s"}):
                continue
            subjects = re.split(_PARALLEL_SEPARATOR, relation["subjects"].casefold())
            if subject in subjects:
                values = [_decimal(value) for value in re.split(_PARALLEL_SEPARATOR, relation["values"], flags=re.I)]
                relations.append((label, sentence, subjects, values))
    if len(relations) != 1:
        return False
    label, sentence, subjects, values = relations[0]
    if (len(subjects) != len(values) or len(subjects) != len(set(subjects))
            or proposed not in values or proposed == values[subjects.index(subject)]):
        return False
    if not any(source == label and quote_in_source(quote, passages[label]) and quote_in_source(sentence, quote)
               for source, quote in (*evidence, *related_evidence)):
        return False
    # 其他支持摘录包含候选值时，让原复核处理可能的同义写法和补充条件。
    for source, quote in (*evidence, *related_evidence):
        if source == label and quote_in_source(scalar_text(quote), sentence):
            continue
        remaining = scalar_text(quote)
        if source == label:
            remaining = remaining.replace(sentence, "")
        if any(_decimal(match[0]) == proposed for match in _VALUE_TOKEN.finditer(remaining)):
            return False
    return True
