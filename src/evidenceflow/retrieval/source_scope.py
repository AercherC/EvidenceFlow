"""识别论文名称在题目中的角色；来源规划不依赖召回结果或存储后端。"""

from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal

from evidenceflow.domain.question import scoped_training_question, source_attribution

_TOKEN = re.compile(r"[A-Za-z](?:[A-Za-z0-9_.-]*[A-Za-z0-9])?")
_DATASET_BEFORE = re.compile(r"""(?:\b(?:datasets?|benchmarks?|corpora)\s+|数据集\s*)["'“‘]?$""", re.I)
_DATASET_AFTER = re.compile(r"""^["'”’]?\s*(?:\b(?:datasets?|benchmarks?|corpus)\b|数据集)""", re.I)
_BENCHMARK_BEFORE = re.compile(r"""在\s*["“《]?$""")
_BENCHMARK_AFTER = re.compile(r"""^["'”’》]?\s*(?:数据集\s*)?上""")
_SOURCE_BEFORE = re.compile(
    r"""(?:\b(?:in|from|according\s+to|(?:used|described|reported|proposed)\s+by)\s+"""
    r"""(?:(?:the\s+)?paper\s+)?(?:arxiv:\s*)?["'“‘]?|(?:根据|按照|在)\s*["“《]?)$""", re.I,
)
_SOURCE_AFTER = re.compile(
    r"""^["'”’》]?\s*(?:['’]s\b|的|原?论文|一文|参考文献|各(?:个)?(?:部件|组件|模块)|\bpaper\b)""", re.I,
)
_QUESTION_SUBJECT = re.compile(r"\b(?:does|do|did|is|are|was|were|can|could|has|have)\s+(?P<article>the\s+)?$", re.I)
# “does the X baseline ...”的主语是 X 的方法；“the X score of Y”仍可能是在问 Y。
_METHOD_HEAD = re.compile(
    r"\s+(?:baseline|model|method|system|architecture|supplementary\s+(?:document|materials?|appendix))\b", re.I,
)
_CLAUSE_START = re.compile(r"\s*(?:(?:when|while|if)\s+|那(?:么)?[，,\s]*)?", re.I)
_TOPIC_BEFORE = re.compile(r"\s*(?:(?:what|how)\s+about\s+|那(?:么)?[，,\s]*)", re.I)
_TOPIC_AFTER = re.compile(r"\s*(?:呢\s*)?[.?？。!！]?\s*")
_LIST_NEXT = re.compile(r"\s*(?:[,，、/&]|和|与|及|以及|\b(?:and|or|versus|vs)\b)", re.I)
_SOURCE_PREFIX = re.compile(r"""\s*(?:in\s+(?:(?:the\s+)?paper\s+)?(?:arxiv:\s*)?["'“‘]?|在\s*["“《]?)""", re.I)
_SOURCE_SEPARATOR = re.compile(r"""["'”’》]?\s*(?:(?:一文)?(?:中|里)\s*)?[,，]\s*""")
# 引文条目中的论文是被查对象；宿主论文才决定在哪份参考文献中查。
_REFERENCE_BEFORE = re.compile(
    r"(?:参考文献|文献)\s*(?:[\[［]\d+[\]］]\s*)?(?:中|里)?\s*"
    r"(?:所列|列出|引用|提到|收录)?\s*的\s*$|"
    r"\b(?:references?|bibliography)\s*(?:\[\d+\]\s*)?(?:lists?|cites?|mentions?)\s+$", re.I,
)
_REFERENCE_AFTER = re.compile(
    r"\s*(?:(?:paper|论文)\s*)?(?:(?:listed|cited|mentioned)\s+)?"
    r"in\s+(?:the\s+)?(?:references?|bibliography)\b", re.I,
)
_REFERENCE_HOST = re.compile(r"\b(?:references?|bibliography)\s+of\s+$", re.I)
_COMPARISON_BEFORE = re.compile(r"(?:\b(?:like|the\s+way)\s+|像\s*)$", re.I)
_PAIR_JOIN = re.compile(r"\s*(?:和|与|及|\band\b)\s*", re.I)
_DISTRIBUTIVE = re.compile(r"\s*(?:各自|分别|\beach\b)\s*", re.I)
_DELAYED_DISTRIBUTIVE = re.compile(r"^[^。！？.!?；;\r\n]{1,120}?(?:时候|时|过程中)[，,\s]*(?P<marker>各自|分别)")
_PAIR_COMPARISON = re.compile(r"^\s*(?:(?:please\s+)?compare\b|(?:请\s*)?(?:比较|对比))\s*", re.I)
_SHARED_QUESTION = re.compile(r"^\s*(?:how|what|where|which)\b[^.?!]+\b(?:in|for)\s+$", re.I)
_OWNED_PAIR_JOIN = re.compile(r"^(?P<first>['’]s\s+[^?!,;]+?)\s+and\s+(?:in|for)\s*$", re.I)
# 比较表中的方法是行对象。带明确属主的结果表仍在一篇论文内查找。
_TABLE_POSSESSIVE = re.compile(r"^\s*(?:['’]s\s+|in\s+its\s+)[^.!?\r\n]{0,100}?\btable\b", re.I)
_TABLE_BEFORE_OWNER = re.compile(r"\b(?:in|from)\s+(?:the\s+)?[^.!?\r\n]{0,100}\btable\s+of\s*$", re.I)
_ZH_TABLE_POSSESSIVE = re.compile(
    r"^\s*(?:一文\s*)?的\s*(?:[a-z][\w.-]*\s*)?(?:数据集\s*)?"
    r"(?:实验|评测)?(?:结果表|对照表|对比表|表格|表\s*\d+)", re.I,
)
_NAMED_LOOKUP = re.compile(
    r"""(?:请\s*)?(?:定位|查找|打开)\s*《([^》]+)》(?:\s*(?:这篇)?论文)?[。.!！]?"""
    r"""|(?:please\s+)?(?:find|locate|open)\s+(?:the\s+)?paper\s+titled\s+["“]([^"”]+)["”][.!]?""",
    re.I,
)
SourceRole = Literal['source', 'comparison', 'reference', 'dataset', 'mention']


@dataclass(frozen=True)
class SourceMention:
    """名称的原题位置、全部可能身份和句法角色；歧义身份不能提前丢弃。"""

    start: int
    end: int
    documents: frozenset[str]
    role: SourceRole
    catalog: bool = False


def source_name_key(name: str) -> str:
    """文件名分隔符不区分论文，例如 Hyper-PCN 和 hyper_pcn。"""
    return re.sub(r"[\s_-]+", "", name.casefold())


class SourceScopeResolver:
    """统一目录、文件名与显式别名的身份冲突，再按名称角色确定硬范围。"""

    def __init__(
        self, paper_aliases: Mapping[str, str], exact_paper_names: Mapping[str, str],
        catalog_names: Mapping[str, set[str]],
    ) -> None:
        """目录保留重名身份；文件全名及首词、显式别名参与同一身份冲突判断。"""
        owners: dict[str, set[str]] = defaultdict(set)
        for name, document_id in exact_paper_names.items():
            for alias in (name, name.partition(' ')[0]):
                owners[source_name_key(alias)].add(document_id)
        for name, document_id in paper_aliases.items():
            owners[source_name_key(name)].add(document_id)
        catalog = {' '.join(name.casefold().split()): set(ids) for name, ids in catalog_names.items()}
        for name, ids in catalog.items():
            owners[source_name_key(name)].update(ids)
        self._owners = owners
        self._exact_keys = {source_name_key(name) for name in (*catalog, *paper_aliases, *exact_paper_names)}
        self._catalog_names = frozenset(catalog)
        names = self._catalog_names.union(name.casefold() for name in (*exact_paper_names, *paper_aliases))
        labels = '|'.join(r'\s+'.join(map(re.escape, name.split()))
                          for name in sorted(names, key=len, reverse=True))
        self._name_pattern = re.compile(r'(?<![A-Za-z0-9_-])(?:' + labels + r')(?![A-Za-z0-9_-])', re.I) if labels else None
        self._aliases = {name.casefold(): document_id for name, document_id in paper_aliases.items()}
        aliases = '|'.join(re.escape(name) for name in sorted(self._aliases, key=len, reverse=True))
        self._alias_pattern = re.compile(r'(?<![A-Za-z0-9_-])(?:' + aliases + r')(?![A-Za-z0-9_-])', re.I) if aliases else None

    @staticmethod
    def _role(query: str, start: int, end: int) -> SourceRole:
        """先区分数据集和被引对象，再判断来源、所属或主语，避免“论文”后缀抢先绑定。"""
        before, after = query[:start], query[end:]
        # “在 PCN 上”的 PCN 是评测环境，即使目录里也有名为 PCN 的论文。
        if (_DATASET_BEFORE.search(before) or _DATASET_AFTER.match(after)
                or (_BENCHMARK_BEFORE.search(before) and _BENCHMARK_AFTER.match(after))):
            return 'dataset'
        if _REFERENCE_BEFORE.search(before) or _REFERENCE_AFTER.match(after):
            return 'reference'
        if _COMPARISON_BEFORE.search(before):
            # 类比真假需要查主体和比较对象，不能把第二篇当作无关背景排除。
            return 'comparison'
        training = scoped_training_question(query)
        subject = _QUESTION_SUBJECT.search(before)
        if (_SOURCE_BEFORE.search(before) or _SOURCE_AFTER.match(after) or _REFERENCE_HOST.search(before)
                or (subject and (not subject["article"] or _METHOD_HEAD.match(after)))
                or (_CLAUSE_START.fullmatch(before) and bool(after.strip()) and not _LIST_NEXT.match(after))
                or (_TOPIC_BEFORE.fullmatch(before) and _TOPIC_AFTER.fullmatch(after))
                or (training and source_name_key(query[start:end]) == source_name_key(training[0]))):
            return 'source'
        return 'mention'

    def mentions(self, query: str) -> tuple[SourceMention, ...]:
        """长名称优先；归一化文件名词补足未覆盖位置，所有身份碰撞都保留。"""
        found = []
        if self._name_pattern is not None:
            for match in self._name_pattern.finditer(query):
                catalog = ' '.join(match.group().casefold().split()) in self._catalog_names
                found.append(SourceMention(*match.span(), frozenset(self._owners[source_name_key(match.group())]),
                                           self._role(query, *match.span()), catalog=catalog))
        for match in _TOKEN.finditer(query):
            if any(m.start < match.end() and match.start() < m.end for m in found):
                continue
            if owners := self._owners.get(source_name_key(match.group())):
                found.append(SourceMention(*match.span(), frozenset(owners), self._role(query, *match.span())))
        return tuple(sorted(found, key=lambda m: m.start))

    def catalog_scope(self, query: str) -> tuple[set[str], tuple[tuple[int, int], ...]]:
        """标题位置只保护拆句，出现过的目录身份不等同于硬来源。"""
        mentions = [m for m in self.mentions(query) if m.catalog and m.role != 'dataset']
        return {doc for m in mentions for doc in m.documents}, tuple((m.start, m.end) for m in mentions)

    def lookup(self, query: str) -> str | None:
        """单独输入登记名称或点名查找指令时，只接受唯一的论文身份。"""
        name = query.strip()
        match = _NAMED_LOOKUP.fullmatch(name)
        if match:
            name = match[1] or match[2]
        key = source_name_key(name)
        documents = self._owners.get(key, ()) if key and key in self._exact_keys else ()
        return next(iter(documents)) if len(documents) == 1 else None

    def resolve(self, query: str) -> str | None:
        """来源与需核对的类比对象共同确定范围，被引论文和普通提及不参与绑定。"""
        if document_id := self.lookup(query):
            return document_id
        mentions = self.mentions(query)
        if not any(m.role == 'source' for m in mentions):
            return None
        documents = {doc for m in mentions if m.role in {'source', 'comparison'} for doc in m.documents}
        return next(iter(documents)) if len(documents) == 1 else None

    def attribution_identity(self, part: str, document_id: str | None) -> tuple[str, str] | None:
        """仅用目录名称或已登记别名认证完整出处，且不能与已选文档冲突。"""
        attribution = source_attribution(part)
        if attribution is None or document_id is None:
            return None
        name, _ = attribution
        if any(m.role == 'source' and m.documents == {document_id} and part[m.start:m.end] == name
               and (m.catalog or self._aliases.get(name.casefold()) == document_id) for m in self.mentions(part)):
            return document_id, name
        return None

    def table_host(self, query: str) -> str | None:
        """仅在中英文表格属主唯一时绑定文档，表中的对比方法不参与选文。"""
        owners = {document for mention in self.mentions(query)
                  if mention.role not in {"dataset", "reference"}
                  and (_TABLE_POSSESSIVE.match(query[mention.end:])
                       or _ZH_TABLE_POSSESSIVE.match(query[mention.end:])
                       or _TABLE_BEFORE_OWNER.search(query[:mention.start]))
                  for document in mention.documents}
        return next(iter(owners)) if len(owners) == 1 else None

    def preamble(self, query: str) -> tuple[str, int] | None:
        """明确的整题来源前缀可剥离；同时返回其身份，避免显式范围不一致时误删。"""
        mentions = self.mentions(query)
        if not mentions:
            return None
        first = mentions[0]
        separator = _SOURCE_SEPARATOR.match(query, first.end)
        if (first.role == 'source' and len(first.documents) == 1 and _SOURCE_PREFIX.fullmatch(query[:first.start])
                and separator and query[separator.end():].strip()):
            return next(iter(first.documents)), separator.end()
        return None

    def distributed_parts(self, query: str) -> tuple[tuple[str, ...], tuple[str, ...]] | None:
        """相邻的两个明确来源可各查共享属性，最终仍按原题要求作比较。"""
        mentions = self.mentions(query)
        if len(mentions) != 2 or any(m.role in {'dataset', 'reference'} or len(m.documents) != 1 for m in mentions):
            return None
        left, right = mentions
        documents = tuple(next(iter(m.documents)) for m in mentions)
        if len(set(documents)) != 2:
            return None
        prefix = query[:left.start]
        shared = query[right.end:]
        join = query[left.end:right.start]
        if (owned := _OWNED_PAIR_JOIN.fullmatch(join)) and _SHARED_QUESTION.fullmatch(prefix):
            # 同一个疑问句分别限定两篇论文的模块，两条查询各保留自己的文档和部件。
            if re.fullmatch(r"['’]s\s+[^?!,;]+\?\s*", shared, re.I):
                return (query[:left.end] + owned["first"] + "?", prefix + query[right.start:]), documents
        if not _PAIR_JOIN.fullmatch(join):
            return None
        marker = _DISTRIBUTIVE.match(shared)
        if marker:
            suffix = " " + shared[marker.end():].strip()
        elif delayed := _DELAYED_DISTRIBUTIVE.match(shared):
            # “A 和 B 提取特征时，各自用哪个模块”需要保留分配词前的共同条件。
            suffix = shared[:delayed.start("marker")] + shared[delayed.end("marker"):]
        elif comparison := _PAIR_COMPARISON.match(prefix):
            prefix = prefix[comparison.end():]
            suffix = shared
        else:
            return None
        if not any(char.isalnum() for char in prefix + suffix):
            return None
        parts = tuple(prefix + query[m.start:m.end] + suffix for m in mentions)
        return parts, documents

    def soft_document(self, query: str) -> str | None:
        """旧显式别名只用于少量候选补充；不把被引对象或目录命中另作软范围。"""
        mentions = self.mentions(query)
        if self._alias_pattern is None or any(m.catalog and m.role != 'dataset' for m in mentions):
            return None
        documents = {self._aliases[m.group().casefold()] for m in self._alias_pattern.finditer(query)
                     if self._role(query, *m.span()) not in {'dataset', 'reference'}}
        return next(iter(documents)) if len(documents) == 1 else None
