"""从已入库的表格定位原值和来源，供回答渲染与数值复核共用。"""

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from decimal import Decimal

from evidenceflow.domain.context import BuiltContext, ContextEntry
from evidenceflow.domain.generation import AnswerStatus, GeneratedAnswer
from evidenceflow.domain.grounding import quote_in_source
from evidenceflow.domain.question import QuestionPlan
from evidenceflow.domain.table import (
    NUMBERED_TABLE_REF as _TABLE,
    column_match_score, column_scores, label_match_score, read_table_grid, row_forms, row_key, row_keys,
)
from evidenceflow.generation.contracts import insufficient_context_answer, is_chinese_query
from evidenceflow.generation.value_bindings import scalar_text

_CAPTION = re.compile(r"^(?:table|表)\s*(\d+)(?=[:.：]|$)", re.I | re.M)
_TABLE_SCORE = re.compile(
    r"what (?:is|was) (?:the )?(.+?) (?:score|value) (?:of|for) (?:the )?(.+?) (?:in|from) table \d+\??", re.I
)
_SCALAR_REQUEST = re.compile(r"\bwhat\b|\bhow (?:many|much)\b|\b(?:give|report)\b|多少|数值|得分|分数", re.I)
_NON_SCALAR_REQUEST = re.compile(r"\b(?:why|explain|compare|difference|average|sum)\b|比较|对比|解释|原因|平均|总和", re.I)
_NUMBER = r"[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?:[eE][+-]?\d+)?"
_CELL = re.compile(rf"{_NUMBER}(?:\s*/\s*{_NUMBER})?%?")
_SCALE_REQUEST = re.compile(r"尺度|单位|量纲|\b(?:scale|units?)\b", re.I)
_METRIC_SCALE = re.compile(r"\b([A-Za-z][\w-]*)\s*\(\s*(?:[×x]\s*)?10(?:\^[+−-]?\d+|[+−-]\d+|[⁺⁻]?[⁰¹²³⁴⁵⁶⁷⁸⁹]+)\s*\)")
_TOP_K_ERROR = re.compile(r"top[\s-]+\d+\s+(?:err\.?|error(?:\s+rate)?)", re.I)
_ERROR_PERCENT_CAPTION = re.compile(r"^\s*error rates?\s*\(\s*[%％]\s*[,)]", re.I)
_PERCENT_HEADER = re.compile(r"\(\s*[%％]\s*\)|\s+[%％]\s*$")
_COMPOSITE_TABLE_REQUEST = re.compile(
    r"\b(?:and|or|also|both|respectively|fraction|convert|relative|round\w*|change|versus)\b|"
    r"\bwhat (?:are|were)\b|分别|各自|与|和|及|或|同时|换算|折合|另一个|[;；]", re.I,
)


@dataclass(frozen=True)
class _SelectedCells:
    """已唯一绑定的原行、列名和原值，用于定位表体引文。尺度可能来自同表的另一块。"""

    entry: ContextEntry
    values: tuple[tuple[str, str], ...]
    row: tuple[str, ...]
    scale: tuple[str, str] | None = None
    percent_in_label: bool = False


@dataclass(frozen=True)
class _UnnumberedCell:
    """无表号题必须明确行名、列路径及题面指定的维度或行组。"""

    row: str
    column: tuple[str, ...]
    dimension: str = ""
    row_group: str = ""
    count: bool = False


def _table_scale(query: str, headers: Sequence[str], entries: Sequence[ContextEntry], table_id: str | None,
                 row_label: str) -> tuple[str, str] | None:
    """按题面指标读取选中列头或同表表注的尺度，附上实际承载尺度的来源。"""
    sources = [(header, row_label) for header in headers]
    sources.extend((entry.content.partition("\n\n")[2], entry.source_label)
                   for entry in entries if entry.table_id == table_id)
    scales = {}
    for source, label in sources:
        for match in _METRIC_SCALE.finditer(source):
            if label_match_score(query, match[1]):
                scales.setdefault(match[0].casefold(), (match[0], label))
    return next(iter(scales.values())) if len(scales) == 1 else None


def _select_named_cells(
    query: str, columns: tuple[str, ...], rows: Sequence[tuple[tuple[str, ...], ContextEntry]],
    ambiguous: set[str], missing: GeneratedAnswer,
) -> _SelectedCells | GeneratedAnswer | None:
    """按题面匹配明确提及的行和列；同名子列或行别名不唯一时要求澄清。"""
    names = columns[1:]
    scores = column_scores(query, names)
    best_column = max(scores, default=0)
    if not best_column:
        return missing if any(label_match_score(query, form) for row, _ in rows for form in row_forms(row[0])) else None
    column_clarification = "请指定完整列名及分组。" if is_chinese_query(query) else "Please specify the full column and group."
    # 多列请求保留每个明确完整列名；同名子列跨分组仍需澄清，不能取最长列漏答。
    metric_query = _TABLE.sub("", query)
    explicit = [i + 1 for i, name in enumerate(names) if column_match_score(metric_query, name)]
    if not explicit:
        leaves = [name.split(" / ")[-1] for name in names]
        explicit = [i + 1 for i, name in enumerate(leaves) if column_match_score(metric_query, name)]
        if any(sum(bool(column_match_score(leaves[i - 1], leaf) and column_match_score(leaf, leaves[i - 1]))
                   for leaf in leaves) > 1 for i in explicit):
            return missing.model_copy(update={"clarification_required": True, "answer_text": column_clarification})
    if len(explicit) <= 1 and scores.count(best_column) != 1:
        return missing.model_copy(update={"clarification_required": True, "answer_text": column_clarification})
    selected_columns = explicit or [scores.index(best_column) + 1]

    choices = [(label_match_score(query, form), form, row, entry)
               for row, entry in rows for form in row_forms(row[0])]
    best_row = max((item[0] for item in choices), default=0)
    if not best_row:
        return None
    selected = [item for item in choices if item[0] == best_row]
    if len(selected) != 1 or row_key(selected[0][1]) in ambiguous:
        return missing.model_copy(update={"clarification_required": True,
            "answer_text": "请指定包含版本或括注的完整行名。" if is_chinese_query(query) else "Please specify the full row name, including its variant."})
    _, _, row, entry = selected[0]
    if not all(_CELL.fullmatch(row[i]) for i in selected_columns):
        return missing
    return _SelectedCells(entry, tuple((columns[i], row[i]) for i in selected_columns), row)


def _select_table_cells(
    query: str, entries: Sequence[ContextEntry], *, refused: bool, unnumbered: _UnnumberedCell | None = None,
) -> _SelectedCells | GeneratedAnswer | None:
    """定位属于同一表的单元格；未定位时沿用既有澄清或邻读处理。"""
    if _NON_SCALAR_REQUEST.search(query):
        return None  # 比较、聚合和解释不是单元格读取，仍由原问答链路处理。
    lookup = _TABLE_SCORE.fullmatch(query.strip())
    numbers = set(_TABLE.findall(query))
    baseline = re.search(r"\bbaseline\b|基线", query, re.I)
    schema_lookup = len(numbers) == 1 and bool(_SCALAR_REQUEST.search(query))
    if not lookup and not schema_lookup and unnumbered is None and not (refused and (numbers or baseline)):
        return None
    missing = GeneratedAnswer(status=AnswerStatus.INSUFFICIENT_CONTEXT,
                              answer_text=insufficient_context_answer(query))
    # 歧义由目标表的来源决定，无关背景文档不参与表格身份判断。
    candidates = [(entry, title[1]) for entry in entries
                  if (title := _CAPTION.match(entry.content.lstrip())) and (not numbers or title[1] in numbers)]
    documents = {entry.source_reference.document_id for entry, _ in candidates}
    if len(documents) > 1:
        choices = ", ".join(dict.fromkeys(f"{e.source_reference.file_name} {e.source_label}" for e, _ in candidates))
        text = (f"多个来源包含候选表：{choices}。你指的是哪篇文档？" if is_chinese_query(query) else
                f"Multiple sources contain candidate tables: {choices}. Which document do you mean?")
        return missing.model_copy(update={"answer_text": text, "clarification_required": True})

    anchors, rows = [], []
    ambiguous = {key for entry, _ in candidates for key in entry.table_ambiguous_rows}
    identity = None
    for entry, number in candidates:
        if not entry.table_id:
            if entry.source_reference.file_name.lower().endswith(".pdf"):
                anchors.append(entry.chunk_id)
            continue
        # 入库格式固定为表号、制表符表头、完整行；空行后的表注不参与取值。
        grid = read_table_grid(entry.content)
        if grid is None:
            return missing
        columns = tuple(column.lower() for column in grid.columns)
        if not numbers and unnumbered is None and not any(col in query.lower() for col in columns[1:]):
            continue
        key = (entry.table_id, number, columns)
        if identity is not None and key != identity:
            return missing
        identity = key
        for cells in grid.rows:
            if len(cells) == 1 or not cells[0]:
                continue  # 段内说明或次级表头。
            if len(cells) != len(columns):
                return missing
            rows.append((cells, entry))
    if not rows:
        if not lookup and not refused:
            return None  # 表格尚未结构化时沿用原文生成和拒答后的邻读，不冒充已完成查表。
        if len(numbers) == len(anchors) == 1:
            return missing.model_copy(update={"table_anchor": anchors[0]})
        return missing if lookup else None

    table_id, number, columns = identity
    if unnumbered is not None:
        return _select_unnumbered_cell(unnumbered, columns, rows, ambiguous, missing)
    if not lookup and schema_lookup:
        selected = _select_named_cells(query, columns, rows, ambiguous, missing)
        if not isinstance(selected, _SelectedCells) or not _SCALE_REQUEST.search(query):
            return selected
        scale = _table_scale(query, [column for column, _ in selected.values], [entry for entry, _ in candidates],
                             table_id, selected.entry.source_label)
        # 明确要求尺度时，只有同表提供唯一尺度才能直接交付表值。
        return _SelectedCells(selected.entry, selected.values, selected.row, scale) if scale is not None else None
    if lookup:
        metric, target = lookup[1].lower(), lookup[2].lower()
        scores = column_scores(metric, columns[1:])
        best = max(scores, default=0)
        if not best:
            return missing
        if scores.count(best) != 1:
            return missing.model_copy(update={"clarification_required": True,
                "answer_text": "Please specify the full column and group."})
        col = scores.index(best) + 1
        if row_key(target) in ambiguous:
            return missing.model_copy(update={"clarification_required": True,
                "answer_text": "Please specify the full row name, including its variant."})
        matches = [(r, entry) for r, entry in rows if row_key(target) in row_keys(r[0], columns[0])]
        if len(matches) == 1:
            row, entry = matches[0]
            if _CELL.fullmatch(row[col]):
                return _SelectedCells(entry, ((columns[col], row[col]),), row)
        if matches:
            return missing
        if target not in {"baseline", "baseline model", "baseline method"}:
            rows = [(r, entry) for r, entry in rows if r[0].lower().endswith("-" + target)]
    elif not baseline or any(r[0].lower() in query.lower() for r, _ in rows):
        return None
    if len(rows) < 2:
        return missing
    choices = ", ".join(r[0] for r, _ in rows[:10])
    labels = " ".join(dict.fromkeys(entry.source_label for _, entry in rows[:10]))
    text = (f"表 {number} 列有 {choices} {labels}。你指的是哪一项？" if is_chinese_query(query) else
            f"Table {number} lists {choices} {labels}. Which model do you mean?")
    return GeneratedAnswer(status=AnswerStatus.INSUFFICIENT_CONTEXT, answer_text=text, clarification_required=True)


def is_numbered_single_cell_request(query: str) -> bool:
    """前置查表只尝试显式编号表的直接单值问法，组合与换算继续导航。"""
    return (len(_TABLE.findall(query)) == 1 and bool(_SCALAR_REQUEST.search(query))
            and not (_NON_SCALAR_REQUEST.search(query) or _SCALE_REQUEST.search(query)
                     or _COMPOSITE_TABLE_REQUEST.search(query)))


def _percent_source(column: str, entry: ContextEntry, entries: Sequence[ContextEntry]) -> str | None:
    """百分比来自目标列的单位，或同一原生表明确标注的错误率表注。"""
    leaf = column.split(" / ")[-1]
    if _PERCENT_HEADER.search(leaf):
        return entry.source_label
    if not _TOP_K_ERROR.fullmatch(leaf):
        return None
    number = _CAPTION.match(entry.content.lstrip())[1]
    for other in entries:
        if (other.table_id != entry.table_id
                or other.source_reference.document_id != entry.source_reference.document_id):
            continue
        caption = other.content.partition("\n\n")[2].lstrip()
        if ((title := _CAPTION.match(caption)) and title[1] == number
                and _ERROR_PERCENT_CAPTION.match(caption[title.end() + 1:])):
            return other.source_label
    return None


def table_result(
    query: str, entries: Sequence[ContextEntry], *, refused: bool, single_cell_only: bool = False,
) -> GeneratedAnswer | None:
    """渲染已确定表值；前置检查只接受单个原值，常规调用保留澄清和邻读提示。"""
    selected = _select_table_cells(query, entries, refused=refused)
    if not isinstance(selected, _SelectedCells):
        return None if single_cell_only else selected
    if single_cell_only and (len(selected.values) != 1 or selected.scale is not None
                             or not re.fullmatch(rf"{_NUMBER}%?", selected.values[0][1])):
        return None
    label = selected.entry.source_label
    sources = dict.fromkeys([label])
    values = []
    for column, value in selected.values:
        if re.fullmatch(_NUMBER, value) and (source := _percent_source(column, selected.entry, entries)):
            value += "%"
            sources[source] = None
        values.append(value if len(selected.values) == 1 else f"{column}: {value}")
    text = "; ".join(values)
    if selected.scale is not None:
        notation, source = selected.scale
        prior_sources = [label for label in sources if label != source]
        if prior_sources:
            text += f" {' '.join(prior_sources)}"
        text, sources = f"{text} · {notation}", {source: None}
    return GeneratedAnswer(status=AnswerStatus.ANSWERED, answer_text=f"{text} {' '.join(sources)}")


_REVIEW_TABLE_SCALAR = re.compile(r"([+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)(%?)")
_REVIEW_TABLE_LOCATION = re.compile(r"(?:in|from)\s+(table\s+\d+)\s*,\s*", re.I)
_REVIEW_TABLE_DERIVATION = re.compile(
    r"\b(?:and|or|change|combine|convert|count|delta|divid\w*|gain|gap|higher|lower|maximum|mean|median|minimum|"
    r"ratio|relative|round\w*|standard deviation|total|versus)\b|[÷±/]", re.I,
)
_UNNUMBERED_COUNT = re.compile(r"how many (.+?) does (.+?) (?:contain|have|include)", re.I)
_UNNUMBERED_AXIS = re.compile(r"what (.+?) (?:score|value) is (?:listed|reported) under ([\w.-]+)\s*=\s*(.+)", re.I)
_UNNUMBERED_GROUP = re.compile(rf"at ({_NUMBER}) samples?, what (.+?) does (.+?) report on (.+)", re.I)
_ANSWER_VALUE = re.compile(r"\b(?:is|was|contains?|has|reports?)\s+(\S+)(?:\s+(.+))?\Z", re.I)
_COMBINED_ANSWER = re.compile(r"[;!?]|\.\s|\b(?:and|or|respectively)\b", re.I)


def _unnumbered_request(question: str) -> _UnnumberedCell | None:
    """只接收明确指定行和列的单值表问，聚合、尺度和近似值沿用语义复核。"""
    question = question.strip().removesuffix("?").strip()
    if match := _UNNUMBERED_COUNT.fullmatch(question):
        return _UnnumberedCell(match[2], (match[1],), count=True)
    if match := _UNNUMBERED_AXIS.fullmatch(question):
        return _UnnumberedCell(match[1], (match[3],), dimension=match[2])
    if match := _UNNUMBERED_GROUP.fullmatch(question):
        return _UnnumberedCell(match[3], (match[4], match[1]), dimension="samples", row_group=match[2])
    return None


def _same_cell_label(expected: str, actual: str) -> bool:
    """列名需完整相符；纯数字列允许等价的小数写法及分位逗号。"""
    first, second = _REVIEW_TABLE_SCALAR.fullmatch(expected), _REVIEW_TABLE_SCALAR.fullmatch(actual)
    if first and second:
        return first[2] == second[2] and Decimal(first[1].replace(",", "")) == Decimal(second[1].replace(",", ""))
    return bool(label_match_score(expected, actual) and label_match_score(actual, expected))


def _select_unnumbered_cell(
    target: _UnnumberedCell, columns: tuple[str, ...], rows: Sequence[tuple[tuple[str, ...], ContextEntry]],
    ambiguous: set[str], missing: GeneratedAnswer,
) -> _SelectedCells | GeneratedAnswer | None:
    """在唯一已引用表中按完整列路径和行别名定位；缺组或跨块重名都不猜测。"""
    if target.dimension and not _same_cell_label(target.dimension, columns[0]):
        return None
    indices = []
    for index, name in enumerate(columns[1:], 1):
        path = name.split(" / ")
        if len(path) == len(target.column) and all(
            _same_cell_label(wanted, actual) for wanted, actual in zip(target.column, path, strict=True)
        ):
            indices.append(index)
    if not indices:
        return None
    matches = []
    for row, entry in rows:
        group, _, name = row[0].rpartition(" / ")
        if bool(group) != bool(target.row_group) or (group and not _same_cell_label(target.row_group, group)):
            continue
        forms = row_forms(name)
        if row_key(target.row) not in {row_key(form) for form in forms}:
            continue
        selected_name = name if row_key(target.row) == row_key(name) else forms[-1]
        identity = f"{group} / {selected_name}" if group else selected_name
        if row_key(identity) in ambiguous or len(indices) != 1:
            return missing
        col = indices[0]
        # 轴问的列名是条件值（例如 p = 0.5%），它的单位不属于答值。
        matches.append(_SelectedCells(entry, ((columns[col], row[col]),), row, percent_in_label="%" in group))
    if len(matches) > 1 or (matches and not _REVIEW_TABLE_SCALAR.fullmatch(matches[0].values[0][1])):
        return missing
    return matches[0] if matches else None


def _unique_unnumbered_cell(
    query: str, entries: Sequence[ContextEntry], target: _UnnumberedCell,
) -> _SelectedCells | None:
    """在获准原文中按表身份查格；没有匹配的表可略过，有多个候选时交回原链路。"""
    tables: dict[tuple[str, str], list[ContextEntry]] = {}
    for entry in entries:
        if entry.table_id:
            identity = (entry.source_reference.document_id, entry.table_id)
            tables.setdefault(identity, []).append(entry)
    match = None
    for table in tables.values():
        selected = _select_table_cells(query, table, refused=False, unnumbered=target)
        if isinstance(selected, GeneratedAnswer) or (selected is not None and match is not None):
            return None
        if selected is not None:
            match = selected
    return match


def unnumbered_table_result(query: str, entries: Sequence[ContextEntry]) -> GeneratedAnswer | None:
    """直接渲染唯一匹配的原表值，页码由单元格所在块的引用映射提供。"""
    target = _unnumbered_request(query)
    if target is None or _TABLE.search(query) or _SCALE_REQUEST.search(query):
        return None
    selected = _unique_unnumbered_cell(query, entries, target)
    if selected is None:
        return None
    value = selected.values[0][1]
    if target.count:
        if not re.fullmatch(r"(?:\d{1,3}(?:,\d{3})+|\d+)", value):
            return None
        value = f"{value} {target.column[0]}"
    elif selected.percent_in_label and not value.endswith("%"):
        value += "%"
    return GeneratedAnswer(status=AnswerStatus.ANSWERED, answer_text=f"{value} {selected.entry.source_label}")


def _proposed_scalar(answer: str, unnumbered: _UnnumberedCell | None) -> re.Match[str] | None:
    """只读取裸值或一个断言的谓词数值，题面复述中的条件数字不作为候选。"""
    text = scalar_text(answer)
    bare = _REVIEW_TABLE_SCALAR.fullmatch(text)
    if bare or unnumbered is None or _COMBINED_ANSWER.search(text):
        return bare
    statement = _ANSWER_VALUE.search(text)
    if statement is None:
        return None
    suffix = statement[2]
    if suffix and not (unnumbered.count and _same_cell_label(unnumbered.column[0], suffix)):
        return None
    return _REVIEW_TABLE_SCALAR.fullmatch(statement[1])


def _quote_matches_table_value(quote: str, row: str, value: str, *, allow_row_excerpt: bool) -> bool:
    """先由调用方定位表体行，再判断引文是否覆盖该值或其所在整行。"""
    return (
        scalar_text(quote) == value or quote_in_source(row, quote)
        or (allow_row_excerpt and quote_in_source(quote, row) and quote_in_source(value, quote))
    )


def review_table_value_conflicts(
    question: str, answer: str, sources: Sequence[ContextEntry], evidence: Sequence[tuple[str, str]],
) -> bool:
    """对照唯一查定的原生表格单值。evidence 是已核实可定位的复核引文。"""
    lookup_question = question.strip()
    if location := _REVIEW_TABLE_LOCATION.match(lookup_question):
        # 前置表号与后置表号走同一套完整行别名及列校验。
        request = lookup_question[location.end():].removesuffix("?")
        lookup_question = f"{request} in {location[1]}"
    numbers = _TABLE.findall(question)
    unnumbered = None if numbers else _unnumbered_request(question)
    numbered_lookup = (len(numbers) == 1 and _TABLE_SCORE.fullmatch(lookup_question)
                       and not _REVIEW_TABLE_DERIVATION.search(question))
    # 有明确行组时 ratio 可是表里已定义的度量名，仍排除比较和聚合问法。
    if (not (numbered_lookup or unnumbered) or _SCALE_REQUEST.search(question)
            or _NON_SCALAR_REQUEST.search(question)):
        return False
    proposed = _proposed_scalar(answer, unnumbered)
    if proposed is None or not any(source.table_id for source in sources):
        return False
    selected = (_unique_unnumbered_cell(lookup_question, sources, unnumbered) if unnumbered is not None
                else _select_table_cells(lookup_question, sources, refused=False))
    if not isinstance(selected, _SelectedCells) or len(selected.values) != 1 or selected.scale is not None:
        return False
    # 与查表使用同一个原始单元格，显示格式及引文渲染不参与数值比较。
    expected = _REVIEW_TABLE_SCALAR.fullmatch(selected.values[0][1])
    if expected is None or (expected[2] or ("%" if selected.percent_in_label else "")) != proposed[2]:
        return False
    if Decimal(expected[1].replace(",", "")) == Decimal(proposed[1].replace(",", "")):
        return False

    # 复核证据必须来自同一结构化表。数字还须出现在表体列中，不能只来自题注或行名。
    entry = selected.entry
    table_sources = {source.source_label: source for source in sources if source.table_id == entry.table_id
                     and source.source_reference.document_id == entry.source_reference.document_id}
    # 当百分号来自行组或表头时，表体单元格仍可能只保存数字。
    raw_value = proposed[1] if selected.percent_in_label and not expected[2] else proposed[0]
    if any(label not in table_sources and quote_in_source(raw_value, quote) for label, quote in evidence):
        return False
    selected_line = "\t".join(selected.row)
    for source_label, quote in evidence:
        # 复核可能只摘出正确格值。仅按选中块的原行确认，避免把同值的其他行或表注当作实引。
        if source_label == entry.source_label and _quote_matches_table_value(
            quote, selected_line, expected[0], allow_row_excerpt=True
        ):
            return True
        cited = table_sources.get(source_label)
        if cited is None:
            continue
        grid = read_table_grid(cited.content)
        if grid is None or len(grid.columns) < 2:
            continue
        for cells in grid.rows:
            if len(cells) != len(grid.columns) or not cells[0] or raw_value not in cells[1:]:
                continue
            if _quote_matches_table_value(quote, "\t".join(cells), raw_value, allow_row_excerpt=unnumbered is not None):
                return True
    return False


def table_parts_result(
    plan: QuestionPlan, context: BuiltContext, part_chunks: Mapping[int, tuple[str, ...]] | None,
) -> GeneratedAnswer | None:
    """逐项读取明确来源的结构化表，交集约束文档范围、入模证据和调用方白名单。"""
    if len(plan.parts) < 2 or any(
        len(set(_TABLE.findall(part))) != 1 or not _SCALAR_REQUEST.search(part)
        or _NON_SCALAR_REQUEST.search(part) for part in plan.parts
    ):
        return None
    scopes = ((plan.document_id,) * len(plan.parts) if plan.document_id is not None else plan.part_documents)
    if len(scopes) != len(plan.parts) or any(scope is None for scope in scopes):
        return None  # 来源未被正式查询规划唯一绑定时，不根据表内的同名行猜论文。
    answers = []
    for index, (part, scope) in enumerate(zip(plan.parts, scopes, strict=True)):
        allowed = set(part_chunks.get(index, ())) if part_chunks is not None else None
        entries = [entry for entry in context.entries if entry.source_reference.document_id == scope
                   and (allowed is None or entry.chunk_id in allowed)]
        answer = table_result(part, entries, refused=False)
        if answer is None or (answer.status == AnswerStatus.INSUFFICIENT_CONTEXT and not answer.clarification_required):
            number = next(iter(_TABLE.findall(part)))
            targets = [e for e in entries if (caption := _CAPTION.match(e.content.lstrip())) and caption[1] == number]
            if (answer is None and targets) or (
                not any(e.table_id for e in targets) and any(not e.table_id for e in entries)
            ):
                # 扁平表体可能与表注分块；原文仍在白名单内时，沿用同范围的模型取证。
                return None
        if answer is None:
            answer = GeneratedAnswer(status=AnswerStatus.INSUFFICIENT_CONTEXT,
                                     answer_text=insufficient_context_answer(part))
        answers.append(answer)
    missing = tuple(index for index, answer in enumerate(answers, 1) if answer.status != AnswerStatus.ANSWERED)
    lines = []
    for index, (part, answer) in enumerate(zip(plan.parts, answers, strict=True), 1):
        target = re.sub(r"\s*(?:是|为)?多少[?？]?\s*$", "", part).rstrip('？?')
        lines.append(f"{index}. {target}：{answer.answer_text}")
    return GeneratedAnswer(
        status=AnswerStatus.ANSWERED if len(missing) < len(answers) else AnswerStatus.INSUFFICIENT_CONTEXT,
        answer_text='\n'.join(lines), missing_parts=missing,
        clarification_required=any(answer.clarification_required for answer in answers),
    )
