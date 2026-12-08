"""从已确定边界的 PDF 词框中恢复分组数值表。"""

from bisect import bisect_right
from collections.abc import Sequence
from math import isfinite
import re
from statistics import median


_NUMBER = re.compile(r"[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?:[eE][+-]?\d+)?%?")


def _visual_lines(words: Sequence[tuple]) -> tuple[list[list[tuple]], float]:
    """忽略 PDF 原行号，用词框纵向中心合并视觉上同一行的词。"""
    if not words:
        return [], 0.0
    for word in words:
        if (len(word) < 5 or not isinstance(word[4], str) or not word[4].strip()
                or any(c in word[4] for c in "\t\r\n")
                or not all(isinstance(v, (int, float)) and isfinite(v) for v in word[:4])
                or word[0] >= word[2] or word[1] >= word[3]):
            return [], 0.0
    height = median(word[3] - word[1] for word in words)
    tolerance = height * 0.35
    ordered = sorted(words, key=lambda w: ((w[1] + w[3]) / 2, w[0]))
    bands: list[list[tuple]] = []
    for word in ordered:
        center = (word[1] + word[3]) / 2
        # 同一视觉行的所有词都要接近，避免链式合并相邻行。
        if bands and center - (bands[-1][0][1] + bands[-1][0][3]) / 2 <= tolerance:
            bands[-1].append(word)
        else:
            bands.append([word])
    return [sorted(band, key=lambda w: w[0]) for band in bands], height


def _group_headers(words: list[tuple], height: float) -> list[list[tuple]]:
    """按组名间的明显空白切分第一层表头，保留组名内部词序。"""
    groups: list[list[tuple]] = []
    for word in words:
        if not groups or word[0] - groups[-1][-1][2] > height:
            groups.append([word])
        else:
            groups[-1].append(word)
    return groups


def _header_paths(groups: list[list[tuple]], leaves: list[tuple], height: float) -> list[str]:
    """只接受组名中心与连续叶列范围唯一对应的表头划分。"""
    if len(groups) < 2 or len(leaves) < 2 * len(groups):
        return []
    if any(left[2] >= right[0] for left, right in zip(leaves, leaves[1:])):
        return []
    centers = [(word[0] + word[2]) / 2 for word in leaves]
    pitch = median(b - a for a, b in zip(centers, centers[1:]))
    tolerance = max(height * 0.5, pitch * 0.35)
    solutions: list[list[tuple[int, int]]] = []

    def visit(group_index: int, start: int, chosen: list[tuple[int, int]]) -> None:
        if len(solutions) > 1:
            return
        remaining = len(groups) - group_index - 1
        ends = [len(leaves)] if not remaining else range(start + 2, len(leaves) - 2 * remaining + 1)
        for end in ends:
            if end - start < 2:
                continue
            group = groups[group_index]
            left, right = group[0][0], group[-1][2]
            center = (left + right) / 2
            leaf_center = (centers[start] + centers[end - 1]) / 2
            if (abs(center - leaf_center) > tolerance or left < leaves[start][0] - tolerance
                    or right > leaves[end - 1][2] + tolerance):
                continue
            selection = [*chosen, (start, end)]
            if remaining:
                visit(group_index + 1, end, selection)
            else:
                solutions.append(selection)

    visit(0, 0, [])
    if len(solutions) != 1:
        return []
    paths = []
    for group, (start, end) in zip(groups, solutions[0]):
        name = " ".join(word[4] for word in group)
        labels = [word[4] for word in leaves[start:end]]
        if not any(char.isalpha() for char in name) or len(set(labels)) != len(labels):
            return []
        paths.extend(f"{name} / {label}" for label in labels)
    return paths if len(set(paths)) == len(paths) else []


def grouped_numeric_rows(words: Sequence[tuple]) -> list[list[str]]:
    """恢复多级列头和横向指标分组；证据不足时返回空列表。

    ``words`` 必须是已裁定的整张表的原始 PyMuPDF 词框。每个指标分组须有相同的
    方法集合，且每行各数值列均有唯一对应；空值、残缺区域或跨列词均不推测。
    """
    bands, height = _visual_lines(words)
    if len(bands) < 7:
        return []

    # 数值叶列可在 PDF 的同一文本行里，不能把原 line 编号当单元格。
    upper, lower = bands[:2]
    split = len(lower)
    while split and _NUMBER.fullmatch(lower[split - 1][4]):
        split -= 1
    dimension, leaves = lower[:split], lower[split:]
    if not dimension or not any(c.isalpha() for w in dimension for c in w[4]):
        return []
    groups = _group_headers(upper, height)
    paths = _header_paths(groups, leaves, height)
    if not paths or dimension[-1][2] >= leaves[0][0]:
        return []

    edges = [(a[2] + b[0]) / 2 for a, b in zip(leaves, leaves[1:])]
    centers = [(word[0] + word[2]) / 2 for word in leaves]
    pitch = median(b - a for a, b in zip(centers, centers[1:]))
    table_center = (dimension[0][0] + leaves[-1][2]) / 2
    output = [[" ".join(w[4] for w in dimension), *paths]]
    metric = None
    metrics: dict[str, set[str]] = {}

    for band in bands[2:]:
        label_words = [w for w in band if w[2] < leaves[0][0]]
        value_words = [w for w in band if w[0] >= leaves[0][0] - height * 0.2]
        # 任何无法确定方法列或数值列的跨界词都使整个表不可查。
        if len(label_words) + len(value_words) != len(band):
            return []
        if not label_words:
            text = " ".join(w[4] for w in band)
            center = (band[0][0] + band[-1][2]) / 2
            if (not any(c.isalpha() for c in text) or abs(center - table_center) > pitch * 0.75
                    or any(_NUMBER.fullmatch(w[4]) for w in band) or text in metrics):
                return []
            metric = text
            metrics[metric] = set()
            continue
        if metric is None or len(value_words) != len(leaves):
            return []
        name = " ".join(w[4] for w in label_words)
        if not any(c.isalpha() for c in name) or name in metrics[metric]:
            return []
        values = [""] * len(leaves)
        for word in value_words:
            if not _NUMBER.fullmatch(word[4]):
                return []
            index = bisect_right(edges, (word[0] + word[2]) / 2)
            if (values[index] or (index and word[0] < edges[index - 1])
                    or (index < len(edges) and word[2] > edges[index])
                    or min(word[2], leaves[index][2]) <= max(word[0], leaves[index][0])):
                return []
            values[index] = word[4]
        if not all(values):
            return []
        metrics[metric].add(name)
        output.append([f"{metric} / {name}", *values])

    # 相同方法集合验证了各横栏的完整性，缺失指标组行时不能把剩余值当完整表。
    groups_of_names = list(metrics.values())
    if (len(groups_of_names) < 2 or len(groups_of_names[0]) < 2
            or any(names != groups_of_names[0] for names in groups_of_names[1:])):
        return []
    return output
