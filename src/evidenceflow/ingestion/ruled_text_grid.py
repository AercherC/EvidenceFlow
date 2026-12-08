"""从已裁出的横线表中恢复文本列与数值列，不确定时保留原文。"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from statistics import median


# 词记录与 PyMuPDF 的 words 输出一致；块号和行号不代表表格的逻辑行。
Word = tuple[float, float, float, float, str, int, int, int]
_NUMBER = re.compile(r"[+-]?(?:\d[\d,.]*|\.\d+)(?:[eE][+-]?\d+)?%?\Z")


@dataclass(frozen=True)
class _Fragment:
    """一个视觉行中水平连续的文本片段。"""

    left: float
    right: float
    text: str


@dataclass(frozen=True)
class _Band:
    """由词框中心组成的视觉行，可能只是多行单元格的一部分。"""

    center: float
    fragments: list[_Fragment]


def _visual_bands(words: Sequence[Word], height: float) -> list[_Band]:
    """按词框中心而非 PDF 块号聚合同一视觉行。"""
    ordered = sorted(words, key=lambda w: ((w[1] + w[3]) / 2, w[0]))
    groups: list[list[Word]] = []
    for word in ordered:
        center = (word[1] + word[3]) / 2
        if groups and center - median((w[1] + w[3]) / 2 for w in groups[-1]) <= 0.2 * height:
            groups[-1].append(word)
        else:
            groups.append([word])

    bands = []
    for group in groups:
        pieces: list[list[Word]] = []
        for word in sorted(group, key=lambda w: w[0]):
            if pieces and word[0] - max(w[2] for w in pieces[-1]) <= 0.6 * height:
                pieces[-1].append(word)
            else:
                pieces.append([word])
        fragments = [
            _Fragment(min(w[0] for w in piece), max(w[2] for w in piece),
                      " ".join(w[4] for w in piece))
            for piece in pieces
        ]
        bands.append(_Band(median((w[1] + w[3]) / 2 for w in group), fragments))
    return bands


def _column_spans(bands: Sequence[_Band], height: float) -> list[tuple[float, float]]:
    """只采用整张表的共同竖向空隙，避免把作者括注切入相邻文本列。"""
    intervals = sorted((f.left, f.right) for band in bands for f in band.fragments)
    spans: list[tuple[float, float]] = []
    for left, right in intervals:
        if spans and left - spans[-1][1] <= 0.6 * height:
            spans[-1] = (spans[-1][0], max(spans[-1][1], right))
        else:
            spans.append((left, right))
    return spans


def _aligned_count(values: Sequence[float], tolerance: float) -> int:
    """统计同一位置附近最大的支持数，允许少量坐标舍入误差。"""
    return max((sum(abs(value - reference) <= tolerance for value in values)
                for reference in values), default=0)


def mixed_text_rows(words: Sequence[Word]) -> list[list[str]]:
    """返回文本列后接数值列的完整矩形；缺格保留空串，证据不足返回空列表。

    输入必须已经按真实表格的横线边界裁剪。表头为首个视觉行；行首左对齐、
    全表共同列间空隙和多行数值右缘需同时成立，才能恢复跨视觉行的文本单元格。
    """
    if not words:
        return []
    height = median(w[3] - w[1] for w in words)
    if height <= 0:
        return []
    bands = _visual_bands(words, height)
    spans = _column_spans(bands, height)
    if len(bands) < 4 or len(spans) < 4:
        return []

    # 所有词框须落入唯一列，首行须给出每列的独立表头。
    columns: list[list[tuple[int, _Fragment]]] = []
    for band in bands:
        assigned = []
        for fragment in band.fragments:
            matches = [i for i, (left, right) in enumerate(spans)
                       if left <= fragment.left and fragment.right <= right]
            if len(matches) != 1:
                return []
            assigned.append((matches[0], fragment))
        columns.append(assigned)
    width = len(spans)
    headers = [[fragment.text for col, fragment in columns[0] if col == i]
               for i in range(width)]
    if any(len(header) != 1 or not any(c.isalpha() for c in header[0]) for header in headers):
        return []

    # 最左列重复出现的左边缘是逻辑行首；其它视觉行可成为其续行。
    starts = [(index, min(fragment.left for col, fragment in row if col == 0))
              for index, row in enumerate(columns[1:], 1) if any(col == 0 for col, _ in row)]
    clusters: list[list[tuple[int, float]]] = []
    for start in sorted(starts, key=lambda item: item[1]):
        if clusters and start[1] - median(item[1] for item in clusters[-1]) <= 0.2 * height:
            clusters[-1].append(start)
        else:
            clusters.append([start])
    clusters.sort(key=len, reverse=True)
    if (not clusters or len(clusters[0]) < 3 or len(clusters[0]) * 4 < len(starts) * 3
            or len(clusters) > 1 and len(clusters[0]) == len(clusters[1])):
        return []
    anchor_indices = sorted(index for index, _ in clusters[0])
    if anchor_indices[0] != 1:
        return []  # 首行下的文字可能是分行表头，不能猜测它属于首条数据。
    if any(index not in anchor_indices for index, _ in starts):
        return []  # 非行首的首列片段可能跨列，无法唯一确认归属。
    anchors = [bands[index].center for index in anchor_indices]
    if any(b - a < 0.8 * height for a, b in zip(anchors, anchors[1:])):
        return []

    cells: list[list[list[tuple[float, _Fragment]]]] = [
        [[] for _ in range(width)] for _ in anchors
    ]
    for index in range(1, len(bands)):
        distances = sorted((abs(bands[index].center - center), row)
                           for row, center in enumerate(anchors))
        distance, row = distances[0]
        if distance > 0.6 * height or distances[1][0] - distance <= 0.2 * height:
            return []  # 续行须离唯一行首足够近，等距时不能猜测。
        for col, fragment in columns[index]:
            cells[row][col].append((bands[index].center, fragment))

    if any(not row[0] or sum(bool(cell) for cell in row) < 2 for row in cells):
        return []

    # 每个数值列须有多条独立数据在同一右缘；不足以证明的网格不输出。
    numeric = []
    required = max(3, (len(anchors) + 1) // 2)
    for col in range(width):
        examples = [cell[0][1].right for row in cells
                    if len(cell := row[col]) == 1 and _NUMBER.fullmatch(cell[0][1].text)]
        numeric.append(len(examples) >= required
                       and _aligned_count(examples, 0.2 * height) * 4 >= len(examples) * 3)
    numeric_start = next((i for i, flag in enumerate(numeric) if flag), width)
    if numeric_start < 2 or width - numeric_start < 2 or not all(numeric[numeric_start:]):
        return []
    for index, row in enumerate(cells):
        for cell in row[numeric_start:]:
            if len(cell) > 1 or cell and abs(cell[0][0] - anchors[index]) > 0.2 * height:
                return []  # 数值不能从邻行或多行片段推测，原始空格也不能继承。

    result = [[header[0] for header in headers]]
    for row in cells:
        result.append([" ".join(fragment.text for _, fragment in sorted(cell, key=lambda p: (p[0], p[1].left)))
                       for cell in row])
    return result
