"""从题面提取检索目标，供检索、决策和生成复用同一顺序。"""

from __future__ import annotations

import re
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Literal

_SENTENCE = re.compile(r"(?<=[?？；;。])|(?<=\.)(?=\s+[A-Z])")
# “又”承接当前主体，不能把来源描述与所问属性拆成独立检索目标。
_ZH_MARKER = re.compile(r"(?<=[，,])\s*(?=另外|还有|另一篇|另一个)")
_EN_MARKER = re.compile(
    r"(?<=,)\s*(?=(?i:also,|another\b|a different\b|and what about\b"
    r"|and (?:how|what|which|where|when|why|at how|does)\b))"
)
# 独立成句的答复格式不产生待检索事实，带额外内容要求的句子仍按原规则处理。
_ANSWER_LAYOUT_POSTSCRIPT = re.compile(
    r"(?<=[?？;；。])\s*(?:请\s*)?(?:分\s*[一二两三四五六七八九十\d]+\s*项|分项|逐项)\s*(?:回答|作答)"
    r"(?:[，,]\s*(?:并\s*)?(?:每项|逐项|分别)\s*(?:引用|标注)\s*"
    r"(?:实际提供(?:该|此)?证据的论文|对应的?(?:论文|原文|出处)|(?:论文|原文|证据)(?:出处|来源)?))?"
    r"[。.!！]?\s*$"
)
MIN_CLAUSE_CHARS = 6
MAX_CLAUSES = 3


def has_cjk(text: str) -> bool:
    """识别中文及全角符号，供跨语言召回和排序策略共用。"""
    return any(0x3000 <= ord(ch) <= 0x9FFF or 0xFF00 <= ord(ch) <= 0xFFEF for ch in text)


_NAME_LOOKUP = re.compile(r"what (?:is|was) the name of (.+?)[?？]?$", re.IGNORECASE)
_EACH_COMPOSITION = re.compile(r"what (?:does|do) each\b.+\bconsist of[?？]?$", re.IGNORECASE)
_COORDINATE = re.compile(r",\s+and\s+", re.IGNORECASE)
# 只拆显式给出两个表、各自的行列并要求分别查值的问法，不推断共享属性。
_EACH_TABLE_VALUES = re.compile(
    r"(?:比较|对比)?\s*(?P<left>.+?)(?:与|和)(?P<right>.+?)[，,]\s*"
    r"(?:分别|各自)(?:是|为)?多少[?？]?\s*$"
)
_TABLE_VALUE_TARGET = re.compile(r"(?:\btable|表)\s*\d+\s*中.+的.+$", re.IGNORECASE)
# 英文只拆两个各自以来源及编号表结尾的值目标，不补齐省略的第二个出处。
_EN_TABLE_NUMBER = re.compile(r"\btable\s+\d+\b", re.IGNORECASE)
_EN_TABLE_LOCATION = rf"(?:[^?？;；]+?\s+)?{_EN_TABLE_NUMBER.pattern}"
_EN_TABLE_VALUE_PAIR = re.compile(
    rf"\s*what are\s+(?P<left>[^?？;；]+?\s+in\s+(?P<left_table>{_EN_TABLE_LOCATION}))\s+and\s+"
    rf"(?P<right>[^?？;；]+?\s+in\s+(?P<right_table>{_EN_TABLE_LOCATION}))\s*[?？]\s*$", re.IGNORECASE,
)
_EN_NON_INDEPENDENT_TABLE_TARGET = re.compile(
    r"\b(?:and|or|averages?|sums?|totals?|means?|medians?|differences?|another|same|also)\b", re.IGNORECASE,
)
_TRAINING_TASK = re.compile(
    r"(?P<paper>[\w+.-]+(?:\s+[\w+.-]+){0,3})\s+(?:adds|introduces)\s+"
    r"an?\s+(?:extra|additional)\s+training\s+task\s+for\s+(?:its|the)\s+"
    r"(?P<component>[\w-]+(?:\s+[\w-]+){0,3})",
    re.IGNORECASE,
)
_QUANTITY_REQUEST = re.compile(
    r"多少|几(?:个|层|次|项|维)|具体数值|\bhow (?:many|much)\b|"
    r"\bwhat (?:(?:are|is) (?:the )?)?(?:numeric(?:al)? )?values?\b",
    re.IGNORECASE,
)
# 步骤题常需要连续原文。简单查值、模型部件名称仍走原有检索与邻读。
_PROCEDURE_REQUEST = re.compile(
    r"\b(?:steps?|stages?|pseudocode|workflow|procedure)\b|\bhow does\b[^?]{1,100}\b(?:work|operate)\b"
    r"|步骤|流程|伪代码|如何(?:工作|运行|执行)", re.IGNORECASE,
)
# 审查优先的步骤路径要求明确的流程请求；泛化的“如何工作”可能只是机制解释或条件问答。
_EXPLICIT_PROCEDURE_REQUEST = re.compile(
    r"\b(?:steps|stages|pseudocode|workflow)\b|"
    r"\b(?:what is|what was|describe|explain|outline) (?:the |their |its )?procedure\b|步骤|流程|伪代码",
    re.IGNORECASE,
)
_DATASET_PROPERTY = re.compile(
    r"\b(?:size|how (?:big|large|many)|splits?|number of)\b|规模|大小|样本量|划分|多少|几(?:条|段|个)",
    re.IGNORECASE,
)
_RESULT_REQUEST = re.compile(
    r"\b(?:outperform\w*|benchmark results?|performance comparison)\b"
    r"|\b(?:achiev\w*|attain\w*|reach\w*)\b[^?]{0,60}\b(?:state[- ]of[- ]the[- ]art|SOTA)\b"
    r"|\b(?:state[- ]of[- ]the[- ]art|SOTA) (?:results?|performance|accuracy)\b"
    r"|最先进(?:水平|结果|性能)|达到最佳|优于|超过基线|性能对比结果", re.IGNORECASE,
)
# 识别依赖前文的指代。带独立方法名的普通检索仍可由论文范围解析处理。
_DOCUMENT_REFERENCE = re.compile(
    r"\b(?:they|their|(?:(?:this|that|the)\s+(?:paper|study|authors)|(?:this|that)\s+dataset))\b"
    r"|这篇|那篇|该(?:文|论文|研究|方法|模型|实验|数据集)|这项研究|他们|她们|它们|那它|^(?:它|作者)",
    re.IGNORECASE,
)
# 工作台支持在题首明确给出 PDF 文件名作为整题的原文范围。
PDF_QUESTION_PREFIX = re.compile(r"^(?P<file>[^\r\n]+?\.pdf)\s*(?:后问|问)\s*[:：]\s*", re.I)
_COMPARISON = re.compile(
    r"\b(?:versus|vs\.?|compar(?:e|ing|ed\s+(?:with|to))|(?:comparisons?|differences?)\s+between)\b"
    # 表名中的“对比表”指篇内证据；同句另有对比动作时仍会识别为比较请求。
    r"|(?:比较|对比)(?!\s*(?:结果\s*)?表)|相比", re.IGNORECASE,
)
_GENERIC_BASELINES = r"(?:existing|previous|prior|other) (?:approaches|methods|models|systems)"
# 识别缺少比较主体的泛问。技术名称、数据集或任务等独立线索仍可触发检索。
_UNBOUND_COMPARISON = re.compile(
    rf"(?:(?:do|did|can) they (?:[a-z]+ly )?outperform {_GENERIC_BASELINES}"
    r"(?: in terms of (?:accuracy|speed|performance|efficiency))?"
    r"|which (?:part|component) of their (?:architecture|approach|method|model|system) "
    r"(?:gives?|provides?|accounts for) (?:the )?(?:most|largest|greatest) (?:speedup|improvement|gain) "
    rf"(?:in comparison|compared) (?:to|with) {_GENERIC_BASELINES})\s*[?.!？。]?",
    re.IGNORECASE,
)
_GENERIC_REFERENCE_WORDS = re.compile(
    r"\b(?:what|which|where|when|why|how|does|do|did|is|are|was|were|has|have|the|a|an|this|that|"
    r"it|its|their|of|from|in|on|to|for|and|about|many|much|used?|get|come|collect(?:ed)?|"
    r"crowdsource(?:d)?|authors?|datasets?|data|annotations?|experiments?|models?|methods?|"
    r"tools?|parameters?|loss|functions?|performance|results?)\b"
    r"|那|它|作者|实验|论文|模型|方法|训练|数据集|数据|标注|工具|参数|损失函数|损失|样本|结果"
    r"|用了|使用|采用|来自|收集|取得|什么|多少|哪个|哪些|哪里|怎么|是|的|呢|了|用|有",
    re.IGNORECASE,
)
_GENERIC_DOCUMENT_REQUEST = re.compile(
    r"\b(?:can|could|would|you|please|me|tell|show|give|explain|describe|summari[sz]e|briefly|"
    r"papers?|stud(?:y|ies)|documents?|overview|details?|who)\b"
    r"|请|帮我|介绍|总结|概括|解释|文档|研究|一下",
    re.IGNORECASE,
)
# 将明确的出处附句与正文待答事实分开。小写的普通描述继续由语义复核解释。
_ATTRIBUTION_NAME = r"[A-Z0-9][\w.\-:]*(?:[ ]+[\w.\-:]+)*"
_SOURCE_ATTRIBUTION = re.compile(
    rf"(?:(?i:according to) (?P<prefix>{_ATTRIBUTION_NAME}),\s*(?P<fact_after>.+)|"
    rf"(?P<fact_before>.+?),\s*(?i:according to) (?P<suffix>{_ATTRIBUTION_NAME}))[?？]?"
)


@dataclass(frozen=True)
class RewriteRequest:
    """把用户的写作要求与待改写材料分开，二者都不能充当论文证据。"""

    instruction: str
    draft: str
    source_request: str = ""
    additions: tuple[str, ...] = ()
    bilingual_requested: bool | None = None

    @property
    def reference_page(self) -> int | None:
        """单页定位以用户指令为准，草稿里的页码及多页请求仍由普通取证处理。"""
        pages = {int(left or right) for left, right in _REWRITE_PAGE.findall(self.source_request or self.instruction)}
        return next(iter(pages)) if len(pages) == 1 else None

    @property
    def bilingual(self) -> bool:
        """识别显式英中双语要求，普通单语仍由用户写作指令决定。"""
        if self.bilingual_requested is not None:
            return self.bilingual_requested
        return bool(_REWRITE_BILINGUAL.search(self.instruction))


_REWRITE_COMMAND = re.compile(r"改写|重写|润色|\b(?:rewrite|paraphrase)\b", re.I)
_REWRITE_SOURCE = re.compile(r"文献|论文|原文|证据|引文|引用|\b(?:papers?|literature|evidence|sources?|citations?)\b", re.I)
_REWRITE_PAGE = re.compile(
    r"\b(?:pdf\s+)?page\s+([1-9]\d{0,5})\b(?!\s*(?:[–—,-]|to\b|and\b)\s*\d)|"
    r"第\s*([1-9]\d{0,5})\s*页(?!\s*(?:[–—-]|至|到|和|、)\s*\d)", re.I,
)
_REWRITE_BILINGUAL = re.compile(r"中英文|中英双语|英中双语|\bbilingual\b|\bEnglish\s+and\s+Chinese\b|\bChinese\s+and\s+English\b", re.I)
# 句号或空白后的末尾输出要求属于指令，正文里的语言描述仍留在草稿中。
_BILINGUAL_POSTSCRIPT = re.compile(
    r"(?:\s+|(?<=[。！？.!?]))(?:请\s*)?(?:(?:改写|润色|重写)(?:后的内容|的内容|结果|后)?\s*)?"
    r"(?:给我|另附|同时给出|用|以)?\s*(?:中英文|中英双语|英中双语)\s*(?:回答|输出|版本|对照)[。！.!]*\s*$"
)


def _rewrite_request(query: str) -> RewriteRequest | None:
    """识别用冒号或换行分开的文献改写要求，保留草稿内部的段落和标点。"""
    instruction, *rest = re.split(r"[:：\n]", query.strip(), maxsplit=1)
    instruction = instruction.strip()
    if not _REWRITE_COMMAND.search(instruction) or not _REWRITE_SOURCE.search(instruction):
        return None
    if instruction.endswith(("?", "？")) or re.match(r"^(?:如何|怎么|怎样|(?:what|why|how)\b)", instruction, re.I):
        return None
    draft = rest[0].strip() if rest else ""
    if (postscript := _BILINGUAL_POSTSCRIPT.search(draft)) is not None:
        instruction += "\n" + postscript[0].strip()
        draft = draft[:postscript.start()].rstrip()
    return RewriteRequest(instruction, draft)


@dataclass(frozen=True)
class QuestionPlan:
    """保留查什么、在哪篇查及按什么顺序答，原问题仍由入口持有。"""

    parts: tuple[str, ...]
    search_query: str
    name_description: str | None = None
    coordinated: bool = False
    comparison: bool = False
    # 文档范围由当前快照装配，语法解析本身不访问目录。
    document_id: str | None = None
    part_documents: tuple[str | None, ...] = ()
    # 记录整题范围的依据，题项范围仍由 part_documents 表示。
    scope_source: Literal["explicit", "catalog", "conversation", "entity"] | None = None
    # 实体选文时保存核验过的定义块，便于回看选文依据。
    scope_chunk_id: str | None = None
    # 按题项记录目录中已确认的题面出处；文件名召回或会话范围不能充当出处证明。
    part_attributions: tuple[tuple[str, str] | None, ...] = ()
    rewrite: RewriteRequest | None = None
    # None 表示兼容入口尚未做语义理解；空字符串表示没有额外答复要求。
    answer_requirements: str | None = None
    interpretation_calls: int = 0
    clarification: str | None = None
    # 已按当前快照核对的旧引文表题，用于旧索引缺少独立结构化表格时的同篇回读。
    table_followup_anchor: str | None = None

    def source_identity_for_part(self, index: int) -> tuple[str, str | None] | None:
        """返回复核所需的文档范围与已核实的名称，整题选定文档优先。"""
        attribution = self.part_attributions[index] if index < len(self.part_attributions) else None
        scope = self.document_id or (self.part_documents[index] if index < len(self.part_documents) else None)
        if scope is None:
            return None
        return attribution if attribution and attribution[0] == scope else (scope, None)


def source_attribution(part: str) -> tuple[str, str] | None:
    """返回明确的题面来源名和去掉出处后的待答问句。"""
    part = part.strip()
    match = _SOURCE_ATTRIBUTION.fullmatch(part)
    if match is None:
        return None
    if match["prefix"]:
        return match["prefix"], match["fact_after"]
    return match["suffix"], match["fact_before"] + (part[-1] if part.endswith(("?", "？")) else "")


def _split_span(text: str, span: tuple[int, int], marker: re.Pattern[str]) -> Iterator[tuple[int, int]]:
    """按同长度的句法视图取边界，返回可用于原文的偏移。"""
    start, end = span
    left = start
    for match in marker.finditer(text[start:end]):
        yield left, start + match.start()
        left = start + match.end()
    yield left, end


def _split_clauses(query: str, syntax: str) -> list[str] | None:
    spans = [(0, len(query))]
    for marker in (_SENTENCE, _ZH_MARKER, _EN_MARKER):
        spans = [part for span in spans for part in _split_span(syntax, span, marker)]
    pieces = [query[start:end].strip() for start, end in spans]
    pieces = [piece for piece in pieces if len(piece) >= MIN_CLAUSE_CHARS]
    if len(pieces) < 2:
        return None
    while True:
        index = next(
            (i for i in range(len(pieces) - 1) if pieces[i].endswith((";", "；"))), None
        )
        if index is None:
            break
        pieces[index : index + 2] = [pieces[index] + " " + pieces[index + 1]]
    if len(pieces) > MAX_CLAUSES:
        pieces = pieces[: MAX_CLAUSES - 1] + [" ".join(pieces[MAX_CLAUSES - 1 :])]
    return pieces if len(pieces) >= 2 else None


def split_clauses(query: str) -> list[str] | None:
    """不带来源目录的调用方也保留完整题项，与查询计划使用同一边界。"""
    query = _ANSWER_LAYOUT_POSTSCRIPT.sub("", query)
    return _split_clauses(query, query)


def plan_question(query: str, *, source_spans: tuple[tuple[int, int], ...] = ()) -> QuestionPlan:
    """来源目录可提供标题在原问中的位置，标题内标点不参与拆题。"""
    rewrite = _rewrite_request(query)
    if rewrite is not None:
        topic = rewrite.draft or rewrite.instruction
        return QuestionPlan((topic,), topic, rewrite=rewrite)
    syntax = query
    for start, end in reversed(source_spans):
        syntax = syntax[:start] + ("x" * (end - start)) + syntax[end:]
    if layout := _ANSWER_LAYOUT_POSTSCRIPT.search(syntax):
        # 只缩短计划的检索文本和题项，生成入口仍收到包含格式要求的原问题。
        query, syntax = query[:layout.start()], syntax[:layout.start()]
    comparison = asks_for_comparison(syntax)
    values = _EACH_TABLE_VALUES.fullmatch(syntax)
    if values and all(_TABLE_VALUE_TARGET.search(values[name]) for name in ('left', 'right')):
        # 位置来自已屏蔽目录标题的句法视图，实际查值目标保留原始名称和属性。
        parts = tuple(query[slice(*values.span(name))].strip() + '是多少？' for name in ('left', 'right'))
        return QuestionPlan(parts, query, comparison=comparison)
    english_values = (_EN_TABLE_VALUE_PAIR.fullmatch(syntax)
                      if not comparison and len(_EN_TABLE_NUMBER.findall(syntax)) == 2 else None)
    if english_values and not any(_EN_NON_INDEPENDENT_TABLE_TARGET.search(english_values[name])
                                  for name in ('left', 'right')):
        left_table, right_table = (
            ' '.join(query[slice(*english_values.span(name))].casefold().split()).removeprefix('the ')
            for name in ('left_table', 'right_table')
        )
        if left_table != right_table:
            parts = tuple(f"What is {query[slice(*english_values.span(name))]}?" for name in ('left', 'right'))
            return QuestionPlan(parts, query)
    clauses = _split_clauses(query, syntax)
    if clauses is None:
        match = _NAME_LOOKUP.fullmatch(query.strip())
        return QuestionPlan((query,), query, name_description=match[1] if match else None, comparison=comparison)
    if len(clauses) == 2 and _EACH_COMPOSITION.fullmatch(clauses[1]):
        parts = tuple(_COORDINATE.split(clauses[0].rstrip("."), maxsplit=1))
        if len(parts) == 2 and all(len(part) >= MIN_CLAUSE_CHARS for part in parts):
            return QuestionPlan(parts, query, coordinated=True, comparison=comparison)
    return QuestionPlan(tuple(clauses), query, comparison=comparison)


def scoped_training_question(part: str) -> tuple[str, str] | None:
    """把明确点名的额外训练任务改为范围内待答问题，返回题面论文名和重排查询。"""
    match = _TRAINING_TASK.fullmatch(part)
    if match is None:
        return None
    return match["paper"], f"What is the additional task used when training the {match['component']}?"


def asks_for_quantity(part: str) -> bool:
    """识别明确要求具体数值或数目的题项，供原文覆盖检查使用。"""
    return bool(_QUANTITY_REQUEST.search(part))


def asks_for_procedure(part: str) -> bool:
    """识别可能需要跨段查看的操作步骤或算法流程。"""
    return bool(_PROCEDURE_REQUEST.search(part))


def explicitly_asks_for_procedure(part: str) -> bool:
    """已启用逐项审查时选择步骤专用路径，不把普通机制解释改为步骤清单。"""
    return bool(_EXPLICIT_PROCEDURE_REQUEST.search(part))


def asks_for_dataset_property(part: str) -> bool:
    """限定可从数据集定义查证的请求，例如规模和数据划分。"""
    return bool(_DATASET_PROPERTY.search(part))


def asks_for_comparative_result(part: str) -> bool:
    """识别明确询问实测比较结果的题项。"""
    return bool(_RESULT_REQUEST.search(part))


def refers_to_document(query: str) -> bool:
    """识别需要已有论文身份才能消解的指代，供问答和会话复用。"""
    return bool(_DOCUMENT_REFERENCE.search(query))


def refers_to_unnamed_comparison(query: str) -> bool:
    """识别只有泛称主体和比较对象的问法。"""
    return bool(_UNBOUND_COMPARISON.fullmatch(query.strip()))


def lacks_document_topic(query: str) -> bool:
    """只有论文指代和通用提问槽时无法选文，保留能独立检索的术语和数值。"""
    return refers_to_document(query) and (
        refers_to_unnamed_comparison(query) or not any(character.isalnum() for character in _topic_remainder(query))
    )


def has_document_topic(query: str) -> bool:
    """目录语义召回需要独立主题，泛问和只有提问指令的句子不选文。"""
    remaining = _GENERIC_DOCUMENT_REQUEST.sub("", _topic_remainder(query))
    return any(character.isalnum() for character in remaining)


def _topic_remainder(query: str) -> str:
    """从题面剥离论文指代和常见的通用提问槽。"""
    return _GENERIC_REFERENCE_WORDS.sub("", _DOCUMENT_REFERENCE.sub("", query))


def asks_for_comparison(query: str) -> bool:
    """比较问法保留题面中的对象范围，由检索器处理各个来源。"""
    return bool(_COMPARISON.search(query))
