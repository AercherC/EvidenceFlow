"""在已绑定表题的 PDF 原文块内恢复矩形表。坐标不支持唯一列划分时保留原文。"""
from itertools import groupby
import re
from typing import NamedTuple


class Cell(NamedTuple):
    """一个原文单元格的水平范围和文字。"""

    left: float
    right: float
    text: str


def _cell(words):
    return Cell(words[0][0], words[-1][2], " ".join(w[4] for w in words))


def _bands(words):
    """PyMuPDF 词记录前四项是字框，索引 6 是行号；按竖向交集合并同行。"""
    band = []
    # 区间取同行字框的交集，只在已有同行片段时用于后续合并。
    top = bottom = 0.0
    for _, items in groupby(words, key=lambda w: w[6]):
        line = list(items)
        low, high = min(w[1] for w in line), max(w[3] for w in line)
        if band and (line[0][0] < band[-1][-1][2] or low >= bottom or high <= top):
            yield band
            band = []
        top, bottom = (max(top, low), min(bottom, high)) if band else (low, high)
        band.append(line)
    if band:
        yield band


def _grouped_header(upper, lower, reference):
    """用叶列的实际位置划分分组表头；路径保留组名，不能把同名子列合并。"""
    leaves = [_cell(line) for line in lower]
    anchors = [_cell(line) for line in reference]
    parents = [_cell(line) for line in upper]
    assigned = {}
    for leaf in leaves:
        matches = [i for i, a in enumerate(anchors) if leaf.left < a.right and leaf.right > a.left]
        if len(matches) != 1 or matches[0] in assigned:
            return None
        assigned[matches[0]] = leaf
    start = min(assigned, default=0)
    if set(assigned) != set(range(start, len(anchors))):
        return None
    # 叶列左侧的顶层字段是行维度；其余顶层字段按水平中点分隔子列组。
    dimensions = [p for p in parents if p.right <= leaves[0].left]
    groups = [p for p in parents if p not in dimensions]
    if len(dimensions) != start or not groups:
        return None
    header = list(dimensions)
    counts = [0] * len(groups)
    for index in range(start, len(anchors)):
        leaf = assigned[index]
        center = (leaf.left + leaf.right) / 2
        distances = [abs(center - (p.left + p.right) / 2) for p in groups]
        nearest = min(distances)
        if distances.count(nearest) != 1:
            return None
        group = distances.index(nearest)
        counts[group] += 1
        header.append(Cell(leaf.left, leaf.right, groups[group].text + " / " + leaf.text))
    if any(count < 2 for count in counts):
        return None  # 单列的上下两行可能是换行名称，不能据此猜测分组。
    return header, max(1, start)


def _horizontal_continuation(bands):
    """合并两行一组的横向续列表；每组须有相同维度、指标及逐列坐标证据。"""
    if len(bands) < 4 or len(bands) % 2:
        return []
    header, values = [], []
    dimension = metric = None
    for index in range(0, len(bands), 2):
        upper = [_cell(line) for line in bands[index][1]]
        lower = [_cell(line) for line in bands[index + 1][1]]
        if len(upper) < 3 or len(upper) != len(lower):
            return []
        if dimension is None:
            dimension, metric = upper[0].text, lower[0].text
        if upper[0].text != dimension or lower[0].text != metric or not any(c.isalpha() for c in metric):
            return []
        # 同组中每个列头只允许对应同列数值；相邻列的水平范围不能重叠。
        if any(a.left >= b.right or a.right <= b.left for a, b in zip(upper, lower)):
            return []
        if any(max(a.right, b.right) > min(c.left, d.left)
               for a, b, c, d in zip(upper, lower, upper[1:], lower[1:])):
            return []
        if not all(re.fullmatch(r"[+-]?\d+(?:\.\d+)?%?", cell.text) for cell in lower[1:]):
            return []
        header.extend(cell.text for cell in upper[1:])
        values.extend(cell.text for cell in lower[1:])
    if len(set(header)) != len(header):
        return []
    return [[dimension, *header], [metric, *values]]


def table_rows(elements: list[dict]) -> list[list[str]]:
    """返回表头和完整行。组名使用原文，附属表头和段内说明不作为数据行。"""
    bands = []
    elements = sorted(elements, key=lambda e: tuple(e["bbox"][i] for i in (1, 0))) if all("bbox" in e for e in elements) else elements
    for element in elements:
        if element.get("table_group_label"):
            continue
        words = element.get("table_words")
        if not words:
            return []
        group = element.get("table_group")
        bands.extend((group, band, element["block_index"]) for band in _bands(words))
    if len(bands) < 2:
        return []
    if continued := _horizontal_continuation(bands):
        return continued
    reference = max((band for _, band, _ in bands), key=len)
    width = len(reference)
    _, labels, _ = bands[0]
    header = [_cell(line) for line in labels]
    first = _cell(reference[0])
    blank_corner = header[0].left > first.right
    if len(header) + blank_corner < width:
        # PDF 可能合写相邻列名，只有逐词与数据列一一对应才拆开。
        header = [_cell([w]) for line in labels for w in line]
    if blank_corner:
        header.insert(0, Cell(first.left, first.right, ""))
    dimensions, header_rows = 1, 1
    if len(header) != width and len(bands) > 2:
        grouped = _grouped_header(labels, bands[1][1], reference)
        if grouped is not None:
            header, dimensions = grouped
            header_rows = 2
    if width < 2 or len(header) != width or not all(any(c.isalpha() for c in h.text) for h in header[1:]):
        return []
    rows = [[h.text for h in header]]
    left, right = [h.left for h in header], [h.right for h in header]
    previous_block, previous_dimensions = None, []
    for group, band, block in bands[header_rows:]:
        cells = [_cell(line) for line in band]
        if len(cells) == 1:
            label = cells[0]
            if label.text.endswith((":", "：")):
                rows.append([label.text])
                continue
            return []
        # 每格独立投到唯一列。缺格保留为空，绝不能把后续分数左移。
        values = [""] * width
        for cell in cells:
            columns = [i for i, h in enumerate(header) if cell.left < h.right and cell.right > h.left]
            if len(columns) != 1 or values[columns[0]]:
                return []
            i = columns[0]
            left[i], right[i] = min(left[i], cell.left), max(right[i], cell.right)
            values[i] = cell.text
        if dimensions > 1:
            # 合并的行组只在同一个 PDF 原文块内继承；不跨块猜测缺失值。
            if block == previous_block:
                for i in range(dimensions - 1):
                    values[i] = values[i] or previous_dimensions[i]
            if not all(values[:dimensions]):
                return []
            previous_block, previous_dimensions = block, values[:dimensions]
        if not values[0] and len(rows) > 1:
            return []  # 仅次级表头允许缺行名。
        if group and values[0]:
            values[0] = f"{group}-{values[0]}"
        rows.append(values)
    # 所有行必须共享列间空隙，防止跨列和错位。
    if any(r > l for r, l in zip(right, left[1:])):
        return []
    if dimensions > 1:
        rows = [[" / ".join(rows[0][:dimensions]), *rows[0][dimensions:]],
                *[["-".join(row[:dimensions]), *row[dimensions:]] for row in rows[1:]]]
    return rows


def has_numeric_cells(words) -> bool:
    """数值单元格是区域证据，长方法名或单位文本不应稀释掉整张表。"""
    return sum(bool(re.fullmatch(r"[+-]?\d[\d,.]*(?:[eE][+-]?\d+)?%?", _cell(line).text))
               for band in _bands(words) if len(band) > 1 for line in band) >= 2


def follows_table_columns(words, elements: list[dict]) -> bool:
    """表尾纯文字行须与既有数值行逐列对齐，避免把邻接图像的标签吸入表体。"""
    reference = max((band for e in elements if has_numeric_cells(e.get("table_words", []))
                     for band in _bands(e["table_words"])), key=len, default=[])
    anchors = [_cell(line) for line in reference]
    bands = list(_bands(words))
    if not anchors or not bands:
        return False
    for band in bands:
        cells = [_cell(line) for line in band]
        if len(cells) != len(anchors):
            return False
        for i, cell in enumerate(cells):
            matches = [j for j, anchor in enumerate(anchors) if cell.left < anchor.right and cell.right > anchor.left]
            if matches != [i]:
                return False
    return True
