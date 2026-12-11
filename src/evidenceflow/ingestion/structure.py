"""PDF structural parsing: block-level elementization, section attribution and page-furniture removal.

结构解析沿用块坐标与文本分类；先拆开合块的数值表尾及下方表题，再按空间区域关联表题。
历史脚本可从 Git 标签 ``stage-a-start`` 查阅。

- ``detect_headings`` / ``resolve_section`` / ``detect_document_furniture`` /
  ``page_level_furniture_spans``: from ``experiments/run_phase13_kb_chunk_audit.py``
  (Phase 13A audit; the rules include the four-layer exclusion derived from observed false positives);
- ``parse_page_blocks`` / ``_classify_block_text`` / ``_is_table_body`` /
  ``build_structured_document`` and element-level furniture removal: from
  ``experiments/run_phase13b_controlled_rebuild.py`` (Phase 13B controlled rebuild Step 1/2).

Why parse at block level rather than on whole-page text: ``"".join(block_text)`` is strictly equal to
``page.get_text()`` on 144 of the 145 controlled-corpus pages, so block elements share the same character coordinate
system as the official extracted text and additionally carry a bbox (information plain text extraction lacks).
"""

from __future__ import annotations

import hashlib
import math
import re
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import pymupdf

from evidenceflow.domain.document import Document, DocumentSegment
from evidenceflow.ingestion.ruled_group_grid import grouped_numeric_rows
from evidenceflow.ingestion.ruled_text_grid import mixed_text_rows
from evidenceflow.ingestion.tables import follows_table_columns, has_numeric_cells

# --------------------------------------------------------------------------------------
# Text-structure recognition rules (the same definition as 13A; its regexes are ported directly
# to avoid a second definition).
#
# Key constraint (a Phase 13 measurement): PyMuPDF flattens a two-column page into one text
# stream, so captions often share a line with body text; and the BGE-M3 (XLM-R SentencePiece)
# decode collapses newlines into spaces.
# 文本诊断保留行内图表引用。初步分类只检查块首；数值表尾的独立表题行由后续坐标拆分处理。
# --------------------------------------------------------------------------------------

_FIGURE_ANY = re.compile(r"(?:Figure|Fig\.)\s*(\d{1,2})\b")
_FIGURE_CAPTION_FORM = re.compile(r"(?:Figure|Fig\.)\s*(\d{1,2})\s*[:.]\s*[A-Z]")
_TABLE_ANY = re.compile(r"\b(?:Table|Tab\.)\s*(\d{1,2})\b(?![.-]\d)", re.I)
# 表号与分隔符定义题注；正文首字可以是引号、小写字母或数字。
_TABLE_CAPTION_FORM = re.compile(r"(?:Table|Tab\.)\s*(\d{1,2})\s*[:.]\s*\S")
# 续页常只写表号与 continued；限定整块，避免误收正文中的表格引用。
_TABLE_CONTINUED = re.compile(r"(?:Table|Tab\.)\s*\d{1,2}\s*\(\s*continued\s*\)\s*\.?", re.I)
_ALGORITHM_BLOCK = re.compile(r"Algorithm\s*(\d{1,2})\b")
# Raw LaTeX command leakage: some PDFs store the LaTeX source directly in the formula text layer,
# which cannot be made semantic after extraction.
LATEX_COMMAND = re.compile(r"\\[a-zA-Z]{2,}")
# Reference entry: the "[N]" form at line start (used by 13B when matching line by line during
# classification).
_REFERENCE_ENTRY = re.compile(r"(?m)^[ \t]*\[\d{1,3}\]")
_EQUATION_NUMBER = re.compile(r"(?m)^[ \t]*\(\d{1,3}\)[ \t]*$")
_ARXIV_HEADER = re.compile(r"(?im)^\s*arXiv:\d{4}\.\d{4,5}v\d+")
_DOI = re.compile(r"(?i)\bdoi:\s*10\.\d{4,9}/\S+")
_COPYRIGHT = re.compile(r"(?i)(copyright|©|all rights reserved|permission to make digital)")
_CONFERENCE_HEADER = re.compile(
    r"(?i)(proceedings of|conference on|international conference|"
    r"computer vision and pattern recognition|neural information processing)"
)

# Section headings: numbered ("1" / "2.1" / "3.2.1") and unnumbered named ones.
_NUMBERED_HEADING = re.compile(
    r"(?m)^[ \t]*(\d{1,2}(?:\.\d{1,2}){0,3})[ \t]*\.?[ \t]+([A-Z][^\n]{1,80}?)[ \t]*$"
)
# PDF 可能将编号和标题写成同一文本块的两行。整数行只有接全大写标题时才采用。
_SPLIT_NUMBERED_HEADING = re.compile(
    r"(?m)^[ \t]*(\d{1,2}(?:\.\d{1,2}){0,3})\.?[ \t]*\n[ \t]*([A-Z][^\n]{1,80}?)[ \t]*$"
)
_APPENDIX_HEADING = re.compile(
    r"[ \t]*(?:(?P<prefix>(?i:appendix))[ \t]+)?(?P<number>[A-Z](?:\.\d{1,2}){0,3})[.:]?"
    r"(?:(?P<separator>[ \t]*\n[ \t]*|[ \t]+)(?P<title>[A-Z][^\n]{1,80}?))?[ \t]*"
)
_APPENDIX_ROOTS = {"appendix", "supplementary material"}
_REFERENCE_ROOTS = {"references", "bibliography"}
_APPENDIX_INTRO = re.compile(r"(?im)^[ \t]*in (?:this|the) (?:appendix|supplementary material),")
_NAMED_HEADINGS = [
    "abstract",
    "introduction",
    "related work",
    "background",
    "preliminaries",
    "method",
    "methods",
    "methodology",
    "approach",
    "experiments",
    "experimental results",
    "experiment",
    "results",
    "results and analysis",
    "ablation study",
    "ablation",
    "discussion",
    "conclusion",
    "conclusions",
    "conclusion and future work",
    "limitations",
    "references",
    "bibliography",
    "acknowledgements",
    "acknowledgments",
    "appendix",
    "supplementary material",
]
_NAMED_HEADING = re.compile(
    r"(?m)^[ \t]*(" + "|".join(_NAMED_HEADINGS) + r")[ \t]*$",
    re.IGNORECASE,
)

# An "N. Title" form inside a section may also be a list item; these patterns exclude lines that
# are obviously not headings.
# Citation features and math symbols: used to exclude "reference entries / table numeric rows"
# being misjudged as section headings.
_CITATION_LIKE = re.compile(r"(?i)\bet al\b|,\s*[A-Z]\.|\(\d{4}\)|\b(?:19|20)\d{2}\b")
_HEADING_MATH = re.compile(r"[×≤≥↑↓≈∈∑∏±]")

_HEADING_REJECT = re.compile(
    r"(?i)(^|[,\s])(?:table|figure|fig\.|eq\.|equation|algorithm)\s*\d"
    r"|[;=<>]|\b(?:is|are|was|were|can|we|our|the)\b"
)

# Exact patterns for page-level furniture (complementary to the "string repeated across pages"
# definition; a page number that changes page by page must be located separately).
_PAGE_NUMBER_LINE = re.compile(r"^[ \t]*\d{1,5}[ \t]*$")
_OPEN_ACCESS_WATERMARK = re.compile(
    r"(?i)this\s+\w+\s+paper is the open access version"
    r"|provided by the computer vision foundation"
    r"|final published version of the proceedings"
    r"|is available on ieee xplore"
)

# --------------------------------------------------------------------------------------
# 13B element classification constants (regexes shared with 13A; thresholds calibrated on
# Phase 13A/13B measurements).
# --------------------------------------------------------------------------------------

# Controlled types of structural elements (13B definition; the hybrid Chunker consumes only the
# elements left after furniture removal).
ELEMENT_TYPES = (
    "title",
    "paragraph",
    "figure_caption",
    "table_caption",
    "table",
    "equation",
    "reference_entry",
    "furniture",
)
# Furniture types deleted by element-level cleaning.
FURNITURE_ELEMENT_TYPES = {"furniture"}

# Equation-number lines: the whole line is just "(N)".
_EQUATION_NUMBER_ONLY = re.compile(r"\(\d{1,3}\)")
# All-caps "TABLE N" caption style occupying the first line (adapointr and similar, with no colon).
_TABLE_ALLCAPS_HEADING = re.compile(r"TABLE\s+\d{1,2}\b")

# Table-body detection: a block immediately following a caption counts as table body if it
# satisfies either "many short lines (<=2 words per line)" or "numeric density".
# A table header row (such as "Methods / Plane / Cabinet") is all labels with a low numeric
# share, so only the "many short lines" signal can detect it - this is the direct fix for the
# "table row/column relations are lost" finding already proven in Phase 13A.
TABLE_CELL_MAX_WORDS_PER_LINE = 2.5
TABLE_CELL_MIN_LINES = 3
TABLE_NUMERIC_RATIO = 0.30
TABLE_NUMERIC_MIN_TOKENS = 4


# --------------------------------------------------------------------------------------
# Section heading detection and attribution (ported from 13A)
# --------------------------------------------------------------------------------------


def _heading_title_is_valid(title: str) -> bool:
    """编号标题沿用同一套短标题约束，排除引用、图表正文和公式。"""
    return (3 <= len(title) and len(title.split()) <= 8 and title[-1] not in ",.;:"
            and not (_HEADING_REJECT.search(title) or _CITATION_LIKE.search(title) or _HEADING_MATH.search(title)))


def _appendix_candidates(
    segment: DocumentSegment, segment_index: int, blocks: Sequence[dict[str, Any]] | None,
) -> list[dict[str, Any]]:
    """只识别完整标题块；没有块坐标时使用单行，禁止跨块拼接字母和正文。"""
    if blocks is None:
        texts = ((m.start(), m[0]) for m in re.finditer(r"(?m)^.+$", segment.content))
    else:
        texts = ((block["char_start"], block["raw_text"].rstrip("\n")) for block in blocks if block["is_text"])
    candidates = []
    for offset, text in texts:
        match = _APPENDIX_HEADING.fullmatch(text)
        if match is None:
            continue
        title, number, prefix = (match["title"] or "").strip(), match["number"], match["prefix"]
        level = number.count(".") + 1
        if not (_heading_title_is_valid(title) or not title and prefix and level == 1):
            continue
        label = f"Appendix {number}" if level == 1 else number
        candidates.append({
            "segment_index": segment_index, "char_offset": offset, "page_number": segment.page_number,
            "level": level, "number": number, "title": f"{label} {title}" if title else label, "kind": "appendix",
            "explicit": prefix is not None, "split": "\n" in (match["separator"] or ""),
        })
    return candidates


def _ordered_headings(headings: list[dict[str, Any]], segments: Sequence[DocumentSegment]) -> list[dict[str, Any]]:
    """裸字母需要已确认的附录范围，或在文献之后用同块分行、同页 A/B 或显式前言开启。"""
    headings.sort(key=lambda item: (item["segment_index"], item["char_offset"], item["kind"] == "named"))
    following_b = {h["segment_index"]: h["char_offset"] for h in headings
                   if h["kind"] == "appendix" and h["number"] == "B"}
    kept: list[dict[str, Any]] = []
    top = None
    for heading in headings:
        page, offset = heading["segment_index"], heading["char_offset"]
        if (kept and kept[-1]["segment_index"] == page and offset - kept[-1]["char_offset"] <= 2
                and kept[-1]["kind"] in {"numbered", "appendix"}):
            continue
        if heading["kind"] == "appendix":
            previous = top["title"].casefold() if top else ""
            parent_letter = top["number"] if top and top["kind"] == "appendix" else None
            letter = heading["number"][0]
            after_references = previous in _REFERENCE_ROOTS
            intro = None
            if after_references:
                start = top["char_offset"] if top["segment_index"] == page else 0
                intro = _APPENDIX_INTRO.search(segments[page].content, start, offset)
            if heading["level"] > 1:
                accepted = letter == parent_letter
            else:
                following_parent = parent_letter is not None and ord(letter) == ord(parent_letter) + 1
                starts_after_references = after_references and letter == "A" and (
                    heading["split"] or intro is not None or following_b.get(page, -1) > offset
                )
                accepted = letter != parent_letter and (
                    heading["explicit"] or previous in _APPENDIX_ROOTS or following_parent or starts_after_references
                )
            if not accepted:
                continue
            if intro is not None:
                # 明示的附录前言结束文献范围；同页更早的文献条目仍归参考文献。
                top["section_end"] = (page, intro.start())
            heading = {key: value for key, value in heading.items() if key not in {"split", "explicit"}}
        kept.append(heading)
        if heading["level"] == 1:
            top = heading
    return kept


def detect_headings(
    segments: Sequence[DocumentSegment], *, page_blocks: dict[int, list[dict[str, Any]]] | None = None,
) -> list[dict[str, Any]]:
    """Locate section headings in the text and return them in document order.

    常规识别按行进行。传入 `page_blocks` 时，也识别同一个 PDF 文本块内分行的章节编号与标题；
    返回原始文本偏移，用于后续章节归属。过滤规则用于避免将正文、表格和引用误识别成章节：

    1. Numbered headings: major number <= 20, at most 8 words in the title, no year/citation feature/math symbol, and no
       trailing punctuation; within one document a level-1 number must not repeat (a table cell was actually read as
       "4 Note that, ...").
    2. Named headings: must not be all lowercase, and must occur only once in the whole document
       ("Methods" was actually a Table column header appearing 7 times, all excluded).
    3. When the numbered and named rules hit the same position, keep only the numbered heading.
    4. 标题坐标保持在原页，章节范围可延续到下一个标题或明确的范围边界。
    """

    numbered: list[dict[str, Any]] = []
    named: list[dict[str, Any]] = []
    appendices: list[dict[str, Any]] = []
    for segment_index, segment in enumerate(segments):
        content = segment.content
        blocks = page_blocks.get(segment.page_number) if page_blocks is not None else None
        appendices.extend(_appendix_candidates(segment, segment_index, blocks))
        matches = [(m.start(), m[1], m[2]) for m in _NUMBERED_HEADING.finditer(content)]
        # 只补识别完整同块标题，避免把上一块的表格数字与下一块正文拼成标题。
        for block in blocks or ():
            if not block["is_text"]:
                continue
            match = _SPLIT_NUMBERED_HEADING.fullmatch(block["raw_text"].rstrip("\n"))
            if match and ("." in match[1] or match[2].isupper()):
                matches.append((block["char_start"] + match.start(), match[1], match[2]))
        for offset, number, title in sorted(matches):
            title = title.strip()
            major = int(number.split(".")[0])
            # Rule 1: filter on numbering and title shape.
            if major > 20 or not _heading_title_is_valid(title):
                continue
            numbered.append(
                {
                    "segment_index": segment_index,
                    "char_offset": offset,
                    "page_number": segment.page_number,
                    "level": number.count(".") + 1,
                    "number": number,
                    "title": f"{number} {title}",
                    "kind": "numbered",
                }
            )
        for match in _NAMED_HEADING.finditer(content):
            raw = match.group(1)
            # Rule 2: an all-lowercase line is almost never a section heading.
            if raw.islower():
                continue
            named.append(
                {
                    "segment_index": segment_index,
                    "char_offset": match.start(),
                    "page_number": segment.page_number,
                    "level": 1,
                    "number": None,
                    "title": raw.title() if raw.isupper() else raw,
                    "kind": "named",
                }
            )

    # Rule 1b: within one document a level-1 number must not repeat.
    seen_major: set[str] = set()
    kept_numbered: list[dict[str, Any]] = []
    for heading in numbered:
        if heading["level"] == 1:
            if heading["number"] in seen_major:
                continue
            seen_major.add(heading["number"])
        kept_numbered.append(heading)

    # Rule 2b: a named heading must occur uniquely in the whole document, otherwise it is treated
    # as a table column
    # header or header noise.
    title_counts = Counter(heading["title"].lower() for heading in named)
    kept_named = [heading for heading in named if title_counts[heading["title"].lower()] == 1]

    return _ordered_headings(kept_numbered + kept_named + appendices, segments)


def resolve_section(
    headings: Sequence[dict[str, Any]], segment_index: int, char_offset: int
) -> dict[str, Any]:
    """按原文位置解析章和最近的小节，保留跨页延续并遵守显式结束边界。"""
    section, _ = _section_at(headings, segment_index, char_offset)
    return section


def _section_at(
    headings: Sequence[dict[str, Any]], segment_index: int, char_offset: int,
) -> tuple[dict[str, Any], int | None]:
    """章节名称和主标题 ID 共享一次归属判定。"""
    position = (segment_index, char_offset)
    top_index = None
    subsection = None
    for index, heading in enumerate(headings):
        if (heading["segment_index"], heading["char_offset"]) > position:
            continue
        if heading["level"] <= 1:
            top_index, subsection = index, None
        else:
            subsection = heading["title"]
    top = headings[top_index] if top_index is not None else None
    if top is not None and (end := top.get("section_end")) is not None and position >= end:
        top, top_index, subsection = None, None, None
    section = top["title"] if top is not None else None
    path = [title for title in (section, subsection) if title is not None]
    return {"section": section, "subsection": subsection, "section_path": path}, top_index


# --------------------------------------------------------------------------------------
# Page furniture detection (ported from 13A)
# --------------------------------------------------------------------------------------


def detect_document_furniture(documents: Sequence[dict[str, Any]]) -> dict[str, list[str]]:
    """Detect the repeated page furniture of each PDF (header/footer/arXiv/DOI/copyright/conference banner/page number).

    Method: count the lines that, after normalization (digits folded to ``#``), appear on at least 3 pages and on no less
    than 30% of the total pages; those become "repeated furniture lines", used later for the header/footer contamination
    check.
    """

    furniture: dict[str, list[str]] = {}
    for document in documents:
        cleaned_lines: list[Counter[str]] = []
        for segment in document["segments"]:
            counter: Counter[str] = Counter()
            for line in segment.content.split("\n"):
                stripped = line.strip()
                if not stripped or len(stripped) > 160:
                    continue
                normalized = re.sub(r"\d+", "#", stripped).lower()
                counter[normalized] += 1
            cleaned_lines.append(counter)
        page_count = max(len(cleaned_lines), 1)
        threshold = max(3, math.ceil(page_count * 0.30))
        overall: Counter[str] = Counter()
        for counter in cleaned_lines:
            overall.update(counter.keys())
        repeated = {
            line
            for line, pages in overall.items()
            if pages >= threshold and len(line) >= 3
        }
        # Also add pattern-based furniture (arXiv banner / DOI / copyright / conference banner /
        # bare page number).
        for segment in document["segments"]:
            for line in segment.content.split("\n"):
                stripped = line.strip()
                if not stripped:
                    continue
                if (
                    _ARXIV_HEADER.search(stripped)
                    or _DOI.search(stripped)
                    or _COPYRIGHT.search(stripped)
                    or _CONFERENCE_HEADER.search(stripped)
                    or re.fullmatch(r"\d{1,3}", stripped)
                ):
                    repeated.add(re.sub(r"\d+", "#", stripped).lower())
        furniture[document["document_id"]] = sorted(repeated)
    return furniture


def page_level_furniture_spans(
    document: dict[str, Any], repeated_furniture: Sequence[str] = ()
) -> list[dict[str, Any]]:
    """Return the exact character spans of page-level furniture elements: page number / repeated header-footer / arXiv sidebar / copyright / watermark.

    Decision rules (deterministic and recomputable):
      - Page number: the first non-empty line or the last non-empty line of the page, consisting only of 1-5 digits.
        Only these two lines are examined, so that a table numeric row adjacent to the footer is not misjudged as a page number.
      - Repeated header/footer: the whole line, normalized (digits -> #), hits the result set of
        ``detect_document_furniture``. Strings shaped like reference entries / table rows (containing a year, "pp.",
        "et al", etc.) are excluded first.
      - arXiv sidebar / copyright / open-access watermark: matched by pattern, and the exact span is recorded.
    """

    spans: list[dict[str, Any]] = []
    # Keep only repeated strings containing letters: digit folding would normalize page numbers or
    # section numbers such as "1"/"3.1" into "#"/"#.#", which are not headers/footers, and page
    # numbers are already covered more precisely by the PAGE_NUMBER rule.
    furniture_set = {
        entry for entry in repeated_furniture if re.search(r"[a-z]", entry)
    }

    def record(
        kind: str,
        segment_index: int,
        page_number: int | None,
        start: int,
        end: int,
        text: str,
        line_position: str | None = None,
    ) -> None:
        entry = {
            "kind": kind,
            "document_id": document["document_id"],
            "segment_index": segment_index,
            "page_number": page_number,
            "char_start": start,
            "char_end": end,
            "text": text.strip()[:120],
        }
        if line_position:
            entry["line_position"] = line_position
        spans.append(entry)

    for segment_index, segment in enumerate(document["segments"]):
        content = segment.content
        # Record the absolute character offset of every line, so the spans can be intersected
        # directly with block spans.
        line_offsets: list[tuple[int, int, str]] = []
        cursor = 0
        for line in content.split("\n"):
            line_offsets.append((cursor, cursor + len(line), line))
            cursor += len(line) + 1
        non_empty = [item for item in line_offsets if item[2].strip()]
        if not non_empty:
            continue

        candidates: list[tuple[int, int, str]] = [non_empty[0]]
        if non_empty[-1] is not non_empty[0]:
            candidates.append(non_empty[-1])
        page_number_lines: set[tuple[int, int]] = set()
        for start, end, line in candidates:
            if _PAGE_NUMBER_LINE.match(line):
                page_number_lines.add((start, end))
                record(
                    "PAGE_NUMBER",
                    segment_index,
                    segment.page_number,
                    start,
                    end,
                    line,
                    "first" if (start, end, line) == non_empty[0] else "last",
                )

        # Repeated header/footer: match per line at page level and record the exact span on a hit.
        if furniture_set:
            for start, end, line in line_offsets:
                stripped = line.strip()
                if not stripped or len(stripped) > 160 or (start, end) in page_number_lines:
                    continue
                if _CITATION_LIKE.search(stripped) or _REFERENCE_ENTRY.match(stripped):
                    continue
                if re.sub(r"\d+", "#", stripped).lower() in furniture_set:
                    record(
                        "REPEATED_FURNITURE",
                        segment_index,
                        segment.page_number,
                        start,
                        end,
                        line,
                    )

        for kind, pattern in (
            ("ARXIV_SIDEBAR", _ARXIV_HEADER),
            ("COPYRIGHT", _COPYRIGHT),
            ("OPEN_ACCESS_WATERMARK", _OPEN_ACCESS_WATERMARK),
        ):
            for match in pattern.finditer(content):
                record(
                    kind,
                    segment_index,
                    segment.page_number,
                    match.start(),
                    match.end(),
                    match.group(0),
                )

    # Deduplicate: keep only one category per character span (in record order, page number/header
    # first).
    deduped: list[dict[str, Any]] = []
    seen: set[tuple[int, int, int]] = set()
    for element in spans:
        key = (element["segment_index"], element["char_start"], element["char_end"])
        if key in seen:
            continue
        seen.add(key)
        deduped.append(element)
    return deduped


# --------------------------------------------------------------------------------------
# Block-level elementization and element construction (ported from 13B)
# --------------------------------------------------------------------------------------


def _normalize_block_text(raw: str) -> str:
    """Apply conservative normalization to a single block's text: only unify Unicode/newlines and strip trailing
    whitespace.

    Deliberately no cross-line folding and no removal of leading/trailing blank lines - the line structure of a block is
    exactly what must be preserved.
    """

    text = unicodedata.normalize("NFC", raw).replace("\r\n", "\n").replace("\r", "\n")
    if text.startswith("\ufeff"):
        text = text[1:]
    return re.sub(r"[ \t]+(?=\n)", "", text)


def parse_page_blocks(page: Any) -> list[dict[str, Any]]:
    """Parse one PDF page into block-level elements (keeping bbox, line structure and in-page character spans)."""

    blocks: list[dict[str, Any]] = []
    cursor = 0
    for block_index, block in enumerate(page.get_text("blocks")):
        x0, y0, x1, y1, raw_text, _block_no, block_type = block
        text = _normalize_block_text(str(raw_text))
        start = cursor
        cursor += len(text)
        blocks.append(
            {
                "block_index": block_index,
                "char_start": start,
                "char_end": cursor,
                "bbox": [
                    round(float(x0), 2),
                    round(float(y0), 2),
                    round(float(x1), 2),
                    round(float(y1), 2),
                ],
                "raw_text": text,
                # Image blocks (block_type=1) produce no text element, but placeholder information
                # is kept for auditing.
                "is_text": block_type == 0,
            }
        )
    return blocks


def _block_lines(text: str) -> list[str]:
    """Return the raw lines inside the block (keeping newline boundaries; only empty lines are dropped for pattern matching)."""

    return [line for line in text.split("\n") if line.strip()]


def _digit_ratio(text: str) -> float:
    """按数字占比识别表体，计算量等科学计数法也计入。"""

    tokens = [tok for tok in re.split(r"\s+", text) if tok]
    if not tokens:
        return 0.0
    numeric = sum(
        1
        for tok in tokens
        if re.fullmatch(r"[+-]?(?:\d+(?:\.\d+)?|\.\d+)(?:[eE][+-]?\d+)?%?", tok.strip("()[],;"))
    )
    return numeric / len(tokens)


def _line_stats(text: str) -> tuple[int, float]:
    """Return (non-empty line count, average words per line); used to identify "many short lines" table-body blocks."""

    lines = [line for line in text.split("\n") if line.strip()]
    if not lines:
        return 0, 0.0
    words = [len(line.split()) for line in lines]
    return len(lines), sum(words) / len(lines)


def _is_table_body(text: str, *, before_caption: bool = False) -> bool:
    """表题后的短行可作表头；表题前要求多行且数字密集，避免把前段末尾当成表格。"""

    line_count, avg_words = _line_stats(text)
    if before_caption and line_count < TABLE_CELL_MIN_LINES:
        return False
    if not before_caption and line_count >= TABLE_CELL_MIN_LINES and avg_words <= TABLE_CELL_MAX_WORDS_PER_LINE:
        return True
    tokens = [tok for tok in re.split(r"\s+", text) if tok]
    if len(tokens) >= TABLE_NUMERIC_MIN_TOKENS and _digit_ratio(text) >= TABLE_NUMERIC_RATIO:
        return True
    return False


def _looks_like_equation(text: str) -> bool:
    """符号密度只作弱判断，大写缩写内部的连字符不计作减号。"""
    if len(text.strip()) > 200:
        return False
    symbols = re.sub(r"(?m)^[A-Z]{2,}-[\w/]+$", "", text)
    return len(re.findall(r"[=+\-×÷∑∈≤≥]", symbols)) >= 3


def _classify_block_text(text: str, *, infer_equations: bool = True) -> str:
    """Decide the element type from a single block's text (excluding the table-body continuation rule, which needs context).

    Priority: caption > reference entry > equation > body text. The "caption shape" check is deliberately given priority
    over "whether it contains an equation number", because captions were actually observed to contain numbers such as
    ``(1)``.
    """

    lines = _block_lines(text)
    if not lines:
        return "paragraph"
    # 只有块首的图表标签才表示图注，段落中出现图号不改变正文类型。
    if _FIGURE_CAPTION_FORM.match(lines[0].lstrip()):
        return "figure_caption"
    if _TABLE_CAPTION_FORM.match(text.lstrip()) or _TABLE_CONTINUED.fullmatch(text.strip()):
        return "table_caption"
    # An all-caps "TABLE N" occupying the first line (the caption style of papers such as
    # adapointr, with no colon):
    # this must be intercepted before the reference/equation checks, otherwise it is misjudged as
    # equation or furniture.
    if _TABLE_ALLCAPS_HEADING.match(lines[0].strip()):
        return "table_caption"
    if any(_REFERENCE_ENTRY.match(line) for line in lines):
        return "reference_entry"
    joined = " ".join(lines)
    if LATEX_COMMAND.search(joined):
        # The formula text layer stores the LaTeX source directly and cannot be made semantic; keep
        # it in its own class
        # for auditing.
        return "equation"
    if any(_EQUATION_NUMBER_ONLY.fullmatch(line.strip()) for line in lines):
        return "equation"
    if infer_equations and _looks_like_equation(text):
        return "equation"
    return "paragraph"


def _heading_lookup(headings: Sequence[dict[str, Any]]) -> dict[tuple[int, int], dict[str, Any]]:
    """Index the headings by (segment_index, char_offset) so block elements can inherit heading identity."""

    return {(h["segment_index"], h["char_offset"]): h for h in headings}


def _element_id(document_id: str, page_number: int, block_index: int) -> str:
    """Build a stable element ID: the first 24 hex chars of the SHA-256 of document + page + block ordinal."""

    payload = f"{document_id}|p{page_number}|b{block_index}"
    return "el-" + hashlib.sha256(payload.encode("utf-8")).hexdigest()[:24]


def _extend_caption(caption: dict, block: dict) -> bool:
    """按连续字符、相同行宽与行距恢复被 PDF 拆开的表题段落。"""
    if caption["element_type"] != "table_caption" or caption["char_end"] != block["char_start"]:
        return False
    x, top, right, bottom = caption["bbox"]
    bx, by, br, end = block["bbox"]
    height = (bottom - top) / len(caption["text"].splitlines())
    if max(abs(bx - x), abs(br - right), abs(by - bottom)) > height / 2:
        return False
    if end <= bottom or _is_table_body(block["raw_text"]):
        return False
    caption["text"] += block["raw_text"]
    caption["char_end"] = block["char_end"]
    caption["bbox"] = [min(x, bx), top, max(right, br), end]
    return True


def _split_trailing_table_captions(blocks: list[dict]) -> list[dict]:
    """拆开PDF合并的数值表尾与下方表题，让表格归属先于页眉页脚过滤。

    沿用已提取的词坐标划界，字符偏移仍指向原文；新表题使用本页未占用的块号。
    只有表题之前确有数值表体才拆分，正文里提及表号不会触发。
    """
    result = []
    next_index = max((b["block_index"] for b in blocks), default=-1) + 1
    for block in blocks:
        lines = block["text"].splitlines(keepends=True)
        split = next((i for i, line in enumerate(lines) if i > 0 and
                      _TABLE_CAPTION_FORM.match(line.lstrip())), None)
        if split is None:
            result.append(block)
            continue
        prefix, caption = "".join(lines[:split]), "".join(lines[split:])
        words = block.get("table_words", [])
        body_words = [w for w in words if w[6] < split]
        caption_words = [w for w in words if w[6] >= split]
        numeric = has_numeric_cells(body_words) or _digit_ratio(prefix) >= TABLE_NUMERIC_RATIO
        if not (_is_table_body(prefix) and numeric and body_words and caption_words):
            result.append(block)
            continue
        boundary = block["char_start"] + len(prefix)
        for text, selected, kind, index, start, end in (
            (prefix, body_words, "paragraph", block["block_index"], block["char_start"], boundary),
            (caption, caption_words, "table_caption", next_index, boundary, block["char_end"]),
        ):
            bbox = [min(w[0] for w in selected), min(w[1] for w in selected),
                    max(w[2] for w in selected), max(w[3] for w in selected)]
            result.append({**block, "text": text, "table_words": selected, "bbox": bbox,
                           "element_type": kind, "block_index": index, "char_start": start,
                           "char_end": end, "heading": None})
        next_index += 1
    return result


def _bind_ruled_tables(page, blocks: list[dict], words: list[tuple], document_id: str, page_number: int) -> None:
    """以最近的同宽横线确定表题在表体哪一侧，另一张表题截断横线族。"""
    captions = [b for b in blocks if b["element_type"] == "table_caption"]
    if not captions:
        return
    lines = []
    for drawing in page.get_drawings():
        for item in drawing["items"]:
            if item[0] != "l":
                continue
            a, b = item[1:3]
            if abs(a.y - b.y) <= 0.5 and abs(a.x - b.x) >= 40:
                lines.append((min(a.x, b.x), max(a.x, b.x), (a.y + b.y) / 2))
    if not lines:
        return
    for caption in captions:
        x, top, right, end = caption["bbox"]
        height = max((w[3] - w[1] for w in words if w[5] == caption["block_index"]), default=10)
        candidates = []
        for line in lines:
            y = line[2]
            if min(right, line[1]) - max(x, line[0]) <= .5 * (right - x):
                continue
            if 0 <= y - end <= 3 * height:
                candidates.append((y - end, 1, line))
            elif 0 <= top - y <= 3 * height:
                candidates.append((top - y, -1, line))
        if not candidates:
            continue
        candidates.sort()
        distance, direction, (left, edge, boundary) = candidates[0]
        if len(candidates) > 1 and abs(candidates[1][0] - distance) < 0.5:
            continue
        width = edge - left
        outside_y = 1 if direction == -1 else 3
        if any(other is not caption and 0 <= (boundary - other["bbox"][outside_y]) * direction <= 3 * height
               and min(edge, other["bbox"][2]) - max(left, other["bbox"][0]) > .5 * width
               for other in captions):
            continue  # 一个区域邻接多个候选表题时不猜归属。
        peers = sorted((line for line in lines if (line[2] - boundary) * direction >= 0 and
                        abs(line[0] - left) <= .02 * width and abs(line[1] - edge) <= .02 * width),
                       key=lambda line: (line[2] - boundary) * direction)
        family = [peers[0]]
        for line in peers[1:]:
            # 相同栏宽的邻表必须以题注为界，不能跨题注并表。
            low, high = sorted((line[2], family[-1][2]))
            if any(other is not caption and low < other["bbox"][1] < high
                   and min(edge, other["bbox"][2]) > max(left, other["bbox"][0]) for other in captions):
                break
            family.append(line)
        if len(family) < 3:
            continue
        upper, bottom = sorted((boundary, family[-1][2]))
        selected = [w for w in words if left <= (w[0] + w[2]) / 2 <= edge
                    and upper <= (w[1] + w[3]) / 2 <= bottom]
        if not selected:
            continue
        if any(w[0] < left - 1 or w[2] > edge + 1 or w[1] < upper - 1 or w[3] > bottom + 1
               for w in selected):
            continue  # 横线只截断了部分文字，不能把邻栏或标题当作表体。
        selected_set = set(selected)
        ids = {w[5] for w in selected}
        owners = [b for b in blocks if b["block_index"] in ids]
        if ids != {b["block_index"] for b in owners}:
            continue  # 每个参与重建的词都必须能回溯到独立原文块。
        # 一个文本块跨越区域边界时无法提供干净的原文来源，放弃绑定。
        if any(w[5] in ids and w not in selected_set for w in words):
            continue
        if any(owner.get("parent_id") or owner["element_type"] == "table_caption" for owner in owners):
            continue
        rows = grouped_numeric_rows(selected) or mixed_text_rows(selected)
        identity = _element_id(document_id, page_number, caption["block_index"])
        if (len(rows) >= 2 and all(len(row) == len(rows[0]) for row in rows)
                and all(isinstance(cell, str) and "\t" not in cell and "\n" not in cell for row in rows for cell in row)):
            caption["table_rows"] = rows
        elif direction == 1 and has_numeric_cells(selected):
            # 可唯一确认表体但多行表头无法安全还原成列，只保存原文块的归属。
            caption["ruled_table_body"] = True
        else:
            continue
        for owner in owners:
            owner.update(element_type="table", on_furniture=False, parent_id=identity)


def _bind_table_regions(blocks: list[dict], document_id: str, page: int) -> None:
    """先按空间邻接形成完整区域，再双向选择表题；原文流顺序不决定表格归属。"""
    def overlaps(a, b):
        return min(a[2], b[2]) > max(a[0], b[0])

    def bounds(items):
        return [min(x["bbox"][0] for x in items), min(x["bbox"][1] for x in items),
                max(x["bbox"][2] for x in items), max(x["bbox"][3] for x in items)]

    def line_height(item):
        words = item.get("table_words", [])
        return max((w[3] - w[1] for w in words), default=12.0)

    # 表头首格可能与章节名重名；空间区域证据优先于暂定的标题分类。
    candidates = [b for b in blocks if b["element_type"] in {"paragraph", "title"} and _is_table_body(b["text"])]
    captions = [b for b in blocks if b["element_type"] == "table_caption"
                and not (b.get("table_rows") or b.get("ruled_table_body"))]
    regions = []
    # 块间空白及夹在中间的正文/表题形成边界，避免两张表因共享列坐标而串联。
    for item in sorted(candidates, key=lambda b: (b["bbox"][1], b["bbox"][0])):
        related = []
        for region in regions:
            box = bounds(region)
            gap = item["bbox"][1] - box[3]
            if not overlaps(box, item["bbox"]) or gap > 2 * max(line_height(item), *(line_height(r) for r in region)):
                continue
            # 数值表尾后的纯文字区域必须延续原列；图像标签往往很近，但列布局不同。
            if (gap >= 0 and not has_numeric_cells(item.get("table_words", []))
                    and any(has_numeric_cells(r.get("table_words", [])) for r in region)
                    and not follows_table_columns(item.get("table_words", []), region)):
                continue
            if any(b not in candidates and overlaps(box, b["bbox"]) and
                   box[3] <= b["bbox"][1] < b["bbox"][3] <= item["bbox"][1] for b in blocks):
                continue
            related.append(region)
        merged = [item]
        for region in related:
            merged.extend(region)
            regions.remove(region)
        regions.append(merged)

    for region in regions:
        # 仅短行不是表格证据：至少应包含数值，防止把三行正文吸入表题。
        if not any(has_numeric_cells(b.get("table_words", [])) or
                   _digit_ratio(b["text"]) >= TABLE_NUMERIC_RATIO for b in region):
            continue
        box = bounds(region)
        choices = []
        for caption in captions:
            cb = caption["bbox"]
            if not overlaps(box, cb):
                continue
            if cb[3] <= box[1]:
                start, end = cb[3], box[1]
            elif box[3] <= cb[1]:
                start, end = box[3], cb[1]
            else:
                continue
            if any(b is not caption and b not in region and overlaps(box, b["bbox"]) and
                   start <= b["bbox"][1] < b["bbox"][3] <= end for b in blocks):
                continue
            choices.append((end - start, caption))
        choices.sort(key=lambda pair: pair[0])
        if not choices or (len(choices) > 1 and abs(choices[0][0] - choices[1][0]) < 1):
            continue  # 两侧同样近时不猜归属。
        caption = choices[0][1]
        identity = _element_id(document_id, page, caption["block_index"])
        for row in region:
            row.update(element_type="table", on_furniture=False, parent_id=identity)
        # 侧边组名可以跨多行、多块。只接受覆盖到行中心且位于表题范围内的唯一组名。
        for row in region:
            x, top, right, bottom = row["bbox"]
            labels = [b for b in blocks if b["element_type"] == "paragraph" and b not in candidates
                      and _line_stats(b["text"])[1] <= TABLE_CELL_MAX_WORDS_PER_LINE
                      and caption["bbox"][0] <= b["bbox"][0] and 0 <= x-b["bbox"][2] <= 3*line_height(row)
                      and b["bbox"][1]-1 <= (top+bottom)/2 <= b["bbox"][3]+1]
            if len(labels) == 1:
                label = labels[0]
                row["table_group"] = " ".join(label["text"].split())
                label.update(on_furniture=False, parent_id=identity)
                # 组名独立保留，但不参加矩形列投影。
                label["table_group_label"] = True
        for label in blocks:
            if label.get("table_group_label"):
                label["element_type"] = "table"


def _column_of(bbox: Sequence[float], page_width: float) -> str:
    """Decide the column from the block's horizontal position: L / R / F (full-width)."""

    x0, _y0, x1, _y1 = bbox
    if x0 / page_width >= 0.42 and x1 / page_width <= 1.0 and x0 / page_width > 0.45:
        return "R" if x1 / page_width > 0.75 else "F"
    if x1 / page_width <= 0.58:
        return "L"
    return "F"


def _vertical_band(bbox: Sequence[float], page_height: float) -> str:
    """Decide the in-page region from the block's vertical position: top / body / bottom."""

    _x0, y0, _x1, y1 = bbox
    if y1 / page_height <= 0.12:
        return "top"
    if y0 / page_height >= 0.88:
        return "bottom"
    return "body"


def _place_appendix_tables(
    page_elements: list[dict[str, Any]], headings: Sequence[dict[str, Any]], segment_index: int,
) -> list[dict[str, Any]]:
    """将同页浮表归到唯一引用节，在表的原位置保留正文断点。"""
    if not any(heading["segment_index"] == segment_index and heading["kind"] == "appendix" for heading in headings):
        return page_elements

    captions, bodies, references = defaultdict(list), defaultdict(list), defaultdict(list)
    for element in page_elements:
        kind = element["element_type"]
        if kind == "table_caption" and (label := _TABLE_ANY.match(element["text"].lstrip())):
            captions[label[1]].append(element)
        elif kind == "table" and element.get("parent_id") is not None:
            bodies[element["parent_id"]].append(element)
        elif kind == "paragraph":
            for number in set(_TABLE_ANY.findall(element["text"])):
                references[number].append(element)

    before = defaultdict(list)
    moved = set()
    for number, candidates in captions.items():
        uses = references[number]
        if len(candidates) != 1 or not uses or len({tuple(item["section_path"]) for item in uses}) != 1:
            continue
        caption = candidates[0]
        if _TABLE_CONTINUED.fullmatch(caption["text"].strip()):
            continue
        anchor = uses[0]
        heading_id = anchor["section_heading_id"]
        if heading_id is None or anchor["section_path"] == caption["section_path"]:
            continue
        heading = headings[heading_id]
        rows = bodies[caption["element_id"]]
        if not rows or heading["kind"] != "appendix" or heading["segment_index"] != segment_index:
            continue
        group = [caption, *rows]
        if any(item["char_end"] > heading["char_offset"] for item in group):
            continue
        # 章节阅读按逻辑顺序收录该表，原页、字符偏移、表体到表题的身份绑定沿用原值。
        for item in group:
            item.update({key: anchor[key] for key in ("section", "subsection", "section_path", "section_heading_id")})
            moved.add(item["element_id"])
        caption["parent_id"] = anchor["parent_id"]
        before[anchor["element_id"]].extend(group)

    if not moved:
        return page_elements

    ordered = []
    source_break_pending = False
    for element in page_elements:
        element_id = element["element_id"]
        if element_id in moved:
            source_break_pending |= bool(element["text"].strip())
            continue
        # 断点跟随原表后的第一个仍会入库的元素，避免随后被过滤的家具或空块吞掉断点。
        if (source_break_pending and element["element_type"] not in FURNITURE_ELEMENT_TYPES
                and element["text"].strip()):
            element["source_break_before"] = True
            source_break_pending = False
        ordered.extend(before.get(element_id, ()))
        ordered.append(element)
    return ordered


def build_structured_document(
    document_id: str,
    file_name: str,
    pdf_path: Path,
    canonical_segments: Sequence[DocumentSegment],
    heading_records: Sequence[dict[str, Any]],
    furniture_spans: Sequence[dict[str, Any]],
    page_blocks: dict[int, list[dict[str, Any]]] | None = None,
) -> dict[str, Any]:
    """Parse one PDF into a list of DocumentElement entries (the structured intermediate representation).

    Every element carries: page / bbox (layout identity), char_start/char_end (in-page character span),
    section / subsection / section_path / section_heading_id (section attribution), and
    parent_id (body elements point at their heading element; a table body points at its table caption).

    page_blocks 可复用标题检测时的页面块，确保字符坐标一致并避免重复提取。

    Three passes:
      1. type classification + furniture candidate marking + heading alignment;
      2. 按页内空间区域关联表题、表体及侧边组名，表格内容优先于页眉和公式弱分类。
      3. 分配章节和元素身份，再将有明确同页引用的附录浮表纳入对应章节的阅读顺序。
    """

    heading_index = _heading_lookup(heading_records)
    # Index the page-level furniture spans by segment_index, so blocks can be marked as furniture.
    furniture_by_segment: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for span in furniture_spans:
        furniture_by_segment[span["segment_index"]].append(span)

    page_segments = {segment.page_number: index for index, segment in enumerate(canonical_segments)}
    elements: list[dict[str, Any]] = []

    with pymupdf.open(pdf_path) as pdf:
        for page_index in range(pdf.page_count):
            page_number = page_index + 1
            segment_index = page_segments.get(page_number)
            if segment_index is None:
                # No elements for an empty page (consistent with how canonical_segments is built).
                continue
            page = pdf[page_index]
            blocks = page_blocks[page_number] if page_blocks is not None else parse_page_blocks(page)
            page_width = float(page.rect.width) or 1.0
            page_height = float(page.rect.height) or 1.0
            page_furniture = furniture_by_segment.get(segment_index, [])

            # First pass: types and furniture marking.
            staged: list[dict[str, Any]] = []
            for ordinal, block in enumerate(blocks):
                if not block["is_text"]:
                    continue
                text = block["raw_text"]
                element_type = _classify_block_text(text, infer_equations=False)
                # Furniture check: intersect the exact character span with the page-level furniture
                # spans. Only a
                # "candidate" is marked here; the final decision waits until after table-body
                # upgrade, because a table
                # header row right after a table_caption would otherwise be misjudged as a page
                # header when method names
                # repeat across tables - the table-body rule must take priority.
                on_furniture = any(
                    block["char_start"] < span["char_end"] and span["char_start"] < block["char_end"]
                    for span in page_furniture
                )
                # Heading check: the block as a whole aligns with the character start of an already
                # detected heading.
                heading = heading_index.get((segment_index, block["char_start"]))
                if heading is not None and element_type == "paragraph":
                    element_type = "title"
                if staged and element_type == "paragraph" and _extend_caption(staged[-1], block):
                    continue
                staged.append(
                    {
                        "block_index": block["block_index"],
                        "ordinal": ordinal,
                        "text": text,
                        "char_start": block["char_start"],
                        "char_end": block["char_end"],
                        "bbox": block["bbox"],
                        "element_type": element_type,
                        "on_furniture": on_furniture,
                        "heading": heading,
                        "column": _column_of(block["bbox"], page_width),
                        "vertical": _vertical_band(block["bbox"], page_height),
                    }
                )

            # 坐标用于区域归属及单元格恢复，不在向量索引中保存副本。
            by_block = {item["block_index"]: item for item in staged}
            page_words = page.get_text("words", flags=pymupdf.TEXTFLAGS_BLOCKS)
            for word in page_words:
                if word[5] in by_block:
                    by_block[word[5]].setdefault("table_words", []).append(word)
            staged = _split_trailing_table_captions(staged)
            _bind_ruled_tables(page, staged, page_words, document_id, page_number)
            _bind_table_regions(staged, document_id, page_number)

            # Preparation for the third pass: blocks still marked as furniture candidates and not
            # covered by
            # table/heading are finally judged furniture.
            for item in staged:
                # 表格的缺值符号和重复表头不能提前被判成公式或页眉。
                if item["element_type"] == "paragraph":
                    if _looks_like_equation(item["text"]):
                        item["element_type"] = "equation"
                    elif item["on_furniture"]:
                        item["element_type"] = "furniture"

            # Third pass: section attribution + parent_id + stable element ID.
            for item in staged:
                if item["element_type"] != "table":
                    item.pop("table_words", None)
            caption_stack: dict[str, str] = {}
            section_element_id: str | None = None
            for item in staged:
                resolved, heading_id = _section_at(heading_records, segment_index, item["char_start"])
                item.update(resolved)
                item["section_heading_id"] = heading_id
                element_id = _element_id(document_id, page_number, item["block_index"])
                item["element_id"] = element_id
                item["page"] = page_number
                item["document_id"] = document_id
                item["file_name"] = file_name

                if not item["section_path"]:
                    section_element_id = None  # 明确结束前一节后，前言也不再挂到旧标题元素。
                if item["element_type"] == "title":
                    section_element_id = element_id
                    item["parent_id"] = None
                elif item["element_type"] == "table":
                    item.setdefault("parent_id", caption_stack.get("table"))
                elif item["element_type"] in {"figure_caption", "table_caption"}:
                    item["parent_id"] = section_element_id
                    caption_stack[item["element_type"].split("_")[0]] = element_id
                else:
                    item["parent_id"] = section_element_id
            elements.extend(_place_appendix_tables(staged, heading_records, segment_index))

    return {
        "document_id": document_id,
        "file_name": file_name,
        "element_count": len(elements),
        "elements": elements,
    }


def remove_furniture_elements(elements: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Element-level furniture removal (13B Step 2 definition): delete furniture and keep section/caption/table/equation.

    The chunking input stream therefore no longer contains page numbers, arXiv sidebars, copyright lines or watermarks.
    """

    return [element for element in elements if element["element_type"] not in FURNITURE_ELEMENT_TYPES]


# --------------------------------------------------------------------------------------
# Production entry point: Document -> structured elements (the direct input of the hybrid Chunker)
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class StructuredParseResult:
    """Structural parse result of a single PDF plus auditable statistics."""

    document_id: str
    file_name: str
    # Indexed elements after furniture removal (13B element dicts; fields documented on
    # build_structured_document).
    elements: list[dict[str, Any]] = field(default_factory=list)
    heading_count: int = 0
    removed_element_count: int = 0
    section_attribution_rate: float = 0.0


def parse_structured_document(document: Document, pdf_path: Path) -> StructuredParseResult:
    """Run the full structural parse on one already loaded PDF (the production definition of 13B Step 1 + Step 2).

    Parsing runs on the block view of the raw page text (canonical segments = each block normalized then concatenated in
    order, whose heading list was measured to match the one produced from the officially extracted text item by item); it
    does not depend on Cleaner output.
    """

    # Our own canonical text: each block normalized then concatenated in order, serving as the
    # coordinate system for
    # heading/furniture detection.
    canonical_segments: list[DocumentSegment] = []
    page_blocks: dict[int, list[dict[str, Any]]] = {}
    with pymupdf.open(pdf_path) as pdf:
        for page_index in range(pdf.page_count):
            blocks = parse_page_blocks(pdf[page_index])
            page_blocks[page_index + 1] = blocks
            text = "".join(block["raw_text"] for block in blocks)
            if text.strip():
                canonical_segments.append(
                    DocumentSegment(content=text, page_number=page_index + 1, metadata={})
                )

    headings = detect_headings(canonical_segments, page_blocks=page_blocks)
    repeated = detect_document_furniture(
        [{"document_id": document.document_id, "segments": canonical_segments}]
    )[document.document_id]
    furniture_spans = page_level_furniture_spans(
        {"document_id": document.document_id, "segments": canonical_segments}, repeated
    )
    structured = build_structured_document(
        document_id=document.document_id,
        file_name=document.file_name,
        pdf_path=pdf_path,
        canonical_segments=canonical_segments,
        heading_records=headings,
        furniture_spans=furniture_spans,
        page_blocks=page_blocks,
    )
    kept = remove_furniture_elements(structured["elements"])

    # The statistics feed the Gate audit (the section attribution rate should be of the same order
    # as the frozen 13B value).
    attributed = sum(1 for element in kept if element["section"] is not None)
    return StructuredParseResult(
        document_id=document.document_id,
        file_name=document.file_name,
        elements=kept,
        heading_count=len(headings),
        removed_element_count=structured["element_count"] - len(kept),
        section_attribution_rate=round(attributed / max(1, len(kept)), 6),
    )
