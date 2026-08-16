from typing import List

from bs4 import BeautifulSoup
import uuid

from models import BaseChunk, EquationChunk, ImageChunk, TextChunk


class HtmlParser:
    """Parses LaTeXML-generated HTML into typed, section-aware chunks.

    LaTeXML represents document structure as nested <section> elements
    with classes ltx_section > ltx_subsection > ltx_subsubsection >
    ltx_paragraph. Equations are wrapped in a table carrying the shared
    class ltx_eqn_table (true for both single equations and multi-line
    ltx_equationgroup blocks) -- this is the anchor used to avoid the
    class-token collision where both an equation's outer <table> and its
    inner <tr> carry the class "ltx_equation".
    """

    SECTION_CLASSES = ["ltx_section", "ltx_subsection", "ltx_subsubsection", "ltx_paragraph"]
    LIST_CLASSES = ["ltx_itemize", "ltx_enumerate"]

    def __init__(self, paper_id: str):
        self.paper_id = paper_id

    def parse(self, html_path: str) -> List[BaseChunk]:
        with open(html_path, "r", encoding="utf-8") as f:
            soup = BeautifulSoup(f.read(), "html.parser")

        chunks: List[BaseChunk] = []
        for section in soup.find_all(class_="ltx_section"):
            self._walk_section(section, [], chunks)
        return chunks

    def _section_title(self, container) -> str:
        title_tag = container.find(class_="ltx_title", recursive=False)
        return title_tag.get_text(strip=True) if title_tag else "Unknown Section"

    def _walk_section(self, container, path: List[str], chunks: List[BaseChunk]) -> None:
        current_path = path + [self._section_title(container)]
        self._process_content(container, current_path, chunks)
        for cls in self.SECTION_CLASSES:
            for child in container.find_all(class_=cls, recursive=False):
                self._walk_section(child, current_path, chunks)

    def _process_content(self, container, path: List[str], chunks: List[BaseChunk]) -> None:
        for para in container.find_all(class_="ltx_para", recursive=False):
            self._process_paragraph(para, path, chunks)
        for fig in container.find_all(class_="ltx_figure", recursive=False):
            self._process_figure(fig, path, chunks)

    def _process_paragraph(self, para, path: List[str], chunks: List[BaseChunk]) -> None:
        # Process direct text first (if present)
        p_tag = para.find("p", class_="ltx_p", recursive=False)
        if p_tag is not None:
            text_content = p_tag.get_text(strip=True)
            if text_content:
                chunks.append(
                    TextChunk(
                        chunk_id=str(uuid.uuid4()),
                        paper_id=self.paper_id,
                        section_path=path,
                        content=text_content,
                        embedding_text=text_content,
                    )
                )

        # Process equation container if present (independent of text/list)
        eq_container = para.find(class_="ltx_eqn_table", recursive=False)
        if eq_container is not None:
            self._process_equation(eq_container, path, chunks)

        # Process list wrapper if present (independent of text/equation)
        for cls in self.LIST_CLASSES:
            wrapper = para.find(class_=cls, recursive=False)
            if wrapper is not None:
                for item in wrapper.find_all(class_="ltx_item", recursive=False):
                    self._process_content(item, path, chunks)
                break

    def _process_equation(self, eq_container, path: List[str], chunks: List[BaseChunk]) -> None:
        # Each row is one line of the equation (a group has several aligned
        # lines; a standalone equation has exactly one row).
        rows = eq_container.find_all(class_="ltx_equation") or [eq_container]
        for row in rows:
            math_tags = row.find_all("math")
            alttexts = [m["alttext"] for m in math_tags if m.has_attr("alttext")]
            raw_tex = " ".join(alttexts) if alttexts else row.get_text(strip=True)
            if raw_tex:
                chunks.append(
                    EquationChunk(
                        chunk_id=str(uuid.uuid4()),
                        paper_id=self.paper_id,
                        section_path=path,
                        raw_latex=raw_tex,
                        semantic_shadow="PENDING_GENERATION",
                        embedding_text="PENDING_GENERATION",
                    )
                )

    def _process_figure(self, fig, path: List[str], chunks: List[BaseChunk]) -> None:
        img = fig.find("img")
        caption_tag = fig.find(class_="ltx_caption")
        caption = caption_tag.get_text(strip=True) if caption_tag else ""

        if img and img.has_attr("src"):
            chunks.append(
                ImageChunk(
                    chunk_id=str(uuid.uuid4()),
                    paper_id=self.paper_id,
                    section_path=path,
                    image_path=img["src"],
                    original_caption=caption,
                    semantic_shadow="PENDING_GENERATION",
                    embedding_text=f"Caption: {caption}\nDescription: PENDING_GENERATION",
                )
            )


if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1:
        parser = HtmlParser(paper_id="test_paper")
        extracted_chunks = parser.parse(sys.argv[1])
        for c in extracted_chunks:
            print(f"[{c.chunk_type.upper()}] Path: {c.section_path} | Length: {len(c.embedding_text)}")
