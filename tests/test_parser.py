from collections import Counter

from parser import HtmlParser

FIXTURE = "arxiv_data/1706.03762/ms.html"


def _parse():
    return HtmlParser(paper_id="1706.03762").parse(FIXTURE)


def test_chunk_type_counts():
    chunks = _parse()
    counts = Counter(c.chunk_type for c in chunks)
    assert counts == Counter(text=63, equation=7, image=5)


def test_no_duplicate_text_content():
    chunks = _parse()
    texts = [c.content for c in chunks if c.chunk_type == "text"]
    duplicates = [content for content, n in Counter(texts).items() if n > 1]
    assert duplicates == []


def test_no_duplicate_equation_latex():
    chunks = _parse()
    equations = [c.raw_latex for c in chunks if c.chunk_type == "equation"]
    duplicates = [latex for latex, n in Counter(equations).items() if n > 1]
    assert duplicates == []


def test_equation_section_path_reflects_real_nesting():
    chunks = _parse()
    target = next(
        c
        for c in chunks
        if c.chunk_type == "equation"
        and r"\mathrm{Attention}(Q,K,V)=\mathrm{softmax}" in c.raw_latex
    )
    assert target.section_path == [
        "3Model Architecture",
        "3.2Attention",
        "3.2.1Scaled Dot-Product Attention",
    ]


def test_multiline_equation_captures_both_sides_of_alignment():
    chunks = _parse()
    target = next(
        c for c in chunks if c.chunk_type == "equation" and "MultiHead" in c.raw_latex
    )
    assert "Concat" in target.raw_latex


def test_list_item_paragraphs_are_captured():
    chunks = _parse()
    texts = [c.content for c in chunks if c.chunk_type == "text"]
    assert any("encoder-decoder attention" in t for t in texts)
    assert any("encoder contains self-attention layers" in t for t in texts)
    assert any("self-attention layers in the decoder" in t for t in texts)


def test_top_level_section_has_no_nested_path():
    chunks = _parse()
    intro_chunks = [c for c in chunks if c.section_path == ["1Introduction"]]
    assert len(intro_chunks) > 0


def test_paragraph_lead_in_text_before_list_is_captured():
    chunks = _parse()
    texts = [c.content for c in chunks if c.chunk_type == "text"]
    assert any("three different ways" in t for t in texts)
