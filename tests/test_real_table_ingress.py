"""真实论文表格版式的入库回归，不访问模型或正式索引。"""

from types import SimpleNamespace

import pymupdf
import pytest

from evidenceflow.ingestion.service import chunk_document_structured, load_document, parse_structured_document
from evidenceflow.context.builder import ContextBuilder
from evidenceflow.domain.context import ContextEvidence


@pytest.mark.parametrize("competing_reference", [False, True])
def test_appendix_floating_table_keeps_physical_citation_and_section_navigation(tmp_path, competing_reference):
    """同页浮表由唯一引用节定位，跨节引用有歧义时留在原排版节。"""
    from evidenceflow.citation import assemble_rag_answer
    from evidenceflow.domain.evidence import EvidenceIndexIdentity
    from evidenceflow.generation.table_lookup import table_result
    from evidenceflow.retrieval.evidence_navigation import EvidenceNavigator

    path = tmp_path / "appendix.pdf"
    with pymupdf.open() as pdf:
        first = pdf.new_page()
        first.insert_text((72, 72), "Appendix B: Ablation Studies")
        earlier = "This earlier paragraph introduces the ablation experiments."
        first.insert_text((72, 120), earlier)
        page = pdf.new_page()
        page.insert_text((72, 74), "Table 9: Complexity results with parameters, FLOPs and average distances for all methods.",
                         fontsize=10)
        for y, cells in ((105, ("Model", "Params (M)", "FLOPs (G)", "CD-Avg")),
                         (123, ("Base", "2.0", "27.0", "8.25")),
                         (141, ("AnchorModel", "3.0", "29.0", "6.74"))):
            for x, value in zip((72, 200, 300, 400), cells, strict=True):
                page.insert_text((x, y), value)
        previous = "See Table 9 for these variants." if competing_reference else "We also study other variants."
        page.insert_text((72, 190), previous)
        page.insert_text((72, 250), "C\nComplexity Analysis")
        page.insert_text((72, 305), "Tab. 9 reports the complexity for each model.")
        pdf.save(path)
    doc = load_document(path, tmp_path)
    tokenizer = SimpleNamespace(encode=lambda text: list(range(len(text.split()))))
    elements = parse_structured_document(doc, path).elements
    chunks = chunk_document_structured(doc, elements, tokenizer, 512)
    table, = [chunk for chunk in chunks if chunk.metadata.get("table_id")]
    snapshot = EvidenceNavigator(chunks, EvidenceIndexIdentity(
        collection_name="appendix-fixture", chunk_count=len(chunks), governance="settings_fallback",
    ))
    section_b, section_c = snapshot.list_sections(doc.document_id)
    assert section_b.heading_path == "Appendix B Ablation Studies"
    assert section_c.heading_path == "Appendix C Complexity Analysis"
    owner = section_b if competing_reference else section_c
    assert table.chunk_id in {chunk.chunk_id for chunk in snapshot.section(owner.chunk_id)}
    before, = [chunk for chunk in chunks if earlier in chunk.content]
    after, = [chunk for chunk in chunks if previous in chunk.content]
    assert before.chunk_id != after.chunk_id
    assert (before.page_start, before.page_end, after.page_start, after.page_end) == (1, 1, 2, 2)

    context = ContextBuilder(tokenizer, 1000).build_evidence([ContextEvidence(chunk=table, origin="opened_neighborhood")])
    question = "What is the CD-Avg score of AnchorModel in Table 9?"
    generated = table_result(question, context.entries, refused=False, single_cell_only=True)
    assert generated is not None and generated.answer_text == "6.74 [S1]"
    answer = assemble_rag_answer(query=question, generated_answer=generated, built_context=context, retrieved_chunks=[])
    assert [(source.chunk_id, source.page_start) for source in answer.sources] == [(table.chunk_id, 2)]


@pytest.mark.parametrize("duplicate", [False, True])
def test_horizontally_continued_numeric_columns_are_one_table(tmp_path, duplicate):
    """横向续列须保留同一行及各参数，不能把固定掩码混入普通参数。"""
    path = tmp_path / "dropout.pdf"
    pdf = pymupdf.open()
    page = pdf.new_page()
    for y, values in ((100, ("p", "0.0", "0.1", "0.5", "Fixed 0.1")),
                      (116, ("STS-B", "71.1", "82.5", "71.0", "43.6")),
                      (140, ("p", "0.15", "0.2", "0.5" if duplicate else "0.3", "0.4")),
                      (156, ("STS-B", "81.4", "80.5", "79.0", "75.0"))):
        for x, value in zip((70, 140, 210, 280, 350), values):
            page.insert_text((x, y), value, fontsize=10)
    page.insert_text((70, 185), "Table 3: Effects of dropout probability", fontsize=10)
    pdf.save(path)
    pdf.close()
    doc = load_document(path, tmp_path)
    tokenizer = SimpleNamespace(encode=lambda text: list(range(len(text.split()))))
    elements = parse_structured_document(doc, path).elements
    chunks = chunk_document_structured(doc, elements, tokenizer, 512)
    tables = [chunk for chunk in chunks if chunk.metadata.get("table_id")]
    if duplicate:
        assert not tables  # 两组同一参数的身份不唯一，不能任取一个数值。
        return
    assert len(tables) == 1
    assert "p\t0.0\t0.1\t0.5\tFixed 0.1\t0.15\t0.2\t0.3\t0.4" in tables[0].content
    assert "STS-B\t71.1\t82.5\t71.0\t43.6\t81.4\t80.5\t79.0\t75.0" in tables[0].content
    context = ContextBuilder(tokenizer, 1000).build_evidence([
        ContextEvidence(chunk=tables[0], origin="opened_neighborhood")
    ])
    assert context.entries[0].table_id == tables[0].metadata["table_id"]


def test_ruled_regions_do_not_cross_adjacent_captions(tmp_path, monkeypatch):
    """同宽邻表分别绑定真实块，上一表的横线不能扩展到下一表。"""
    from evidenceflow.ingestion import structure

    path = tmp_path / "adjacent.pdf"
    pdf = pymupdf.open()
    page = pdf.new_page()
    for offset, name, value, number in ((0, "Alpha", "12.5", 1), (100, "Beta", "99.0", 2)):
        for y in (100, 116, 140):
            page.draw_line((60, y + offset), (220, y + offset))
        page.insert_text((70, 111 + offset), "Model")
        page.insert_text((160, 111 + offset), "Score")
        page.insert_text((70, 130 + offset), name)
        page.insert_text((160, 130 + offset), value)
        page.insert_text((60, 165 + offset), f"Table {number}: Measurements")
    pdf.save(path)
    pdf.close()
    observed = []

    def decode(words):
        text = {word[4] for word in words}
        observed.append(text)
        if {"Alpha", "12.5"} <= text and "Beta" not in text:
            return [["Model", "Score"], ["Alpha", "12.5"]]
        if {"Beta", "99.0"} <= text and "Alpha" not in text:
            return [["Model", "Score"], ["Beta", "99.0"]]
        return []

    monkeypatch.setattr(structure, "grouped_numeric_rows", decode)
    monkeypatch.setattr(structure, "mixed_text_rows", lambda words: [])
    doc = load_document(path, tmp_path)
    tokenizer = SimpleNamespace(encode=lambda text: list(range(len(text.split()))))
    elements = parse_structured_document(doc, path).elements
    tables = [chunk for chunk in chunk_document_structured(doc, elements, tokenizer, 512)
              if chunk.metadata.get("table_id")]
    assert len(tables) == 2
    assert any("Alpha\t12.5" in chunk.content and "Beta" not in chunk.content for chunk in tables)
    assert any("Beta\t99.0" in chunk.content and "Alpha" not in chunk.content for chunk in tables)
    assert all(not ({"Alpha", "Beta"} <= words) for words in observed)
    for chunk in tables:
        owners = [element for element in elements if element["element_id"] in chunk.metadata["element_ids"]]
        original = " ".join(element["text"] for element in owners)
        assert ("Alpha" in original) != ("Beta" in original)
