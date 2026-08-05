from bs4 import BeautifulSoup
import uuid
from typing import List, Union
from models import BaseChunk, TextChunk, EquationChunk, ImageChunk

class HtmlParser:
    def __init__(self, paper_id: str):
        self.paper_id = paper_id
        
    def parse(self, html_path: str) -> List[BaseChunk]:
        """
        Parses LaTeXML generated HTML and extracts chunks.
        """
        with open(html_path, 'r', encoding='utf-8') as f:
            soup = BeautifulSoup(f.read(), 'html.parser')
            
        chunks = []
        # LaTeXML typically wraps main content in a div with class 'ltx_document'
        # and sections in divs with class 'ltx_section'
        
        # We will do a linear walk of the DOM, tracking the current section hierarchy.
        # This is a simplified approach tailored for LaTeXML structural tags.
        
        # Track current section path. Since we are doing a DFS, we can maintain it via recursion,
        # but a simple tag-based state machine might be easier given BeautifulSoup's structure.
        
        for section in soup.find_all(class_='ltx_section'):
            section_title_tag = section.find(class_='ltx_title')
            section_name = section_title_tag.get_text(strip=True) if section_title_tag else "Unknown Section"
            
            # Find paragraphs in this section (but avoid deep nesting into subsections)
            for p in section.find_all(class_='ltx_p', recursive=False):
                # Is there a math block inside?
                math_blocks = p.find_all('math')
                if math_blocks:
                    # Very simple fallback: we'll treat the paragraph as TextChunk, but if it's purely math, EquationChunk.
                    # Ideally, LaTeXML emits <div class="ltx_equation">.
                    pass 
            
            # Let's search properly for LaTeXML specific blocks within this section
            # 1. Text blocks
            for p in section.find_all(class_='ltx_p'):
                text_content = p.get_text(strip=True)
                if text_content and not p.find_parent(class_='ltx_equation'):
                    chunks.append(TextChunk(
                        chunk_id=str(uuid.uuid4()),
                        paper_id=self.paper_id,
                        section_path=[section_name],
                        content=text_content,
                        embedding_text=text_content
                    ))
            
            # 2. Equation blocks
            for eq in section.find_all(class_='ltx_equation'):
                # In LaTeXML, math is often rendered as MathML or has an alt text with raw tex
                math_tag = eq.find('math')
                raw_tex = ""
                if math_tag and math_tag.has_attr('alttext'):
                    raw_tex = math_tag['alttext']
                else:
                    raw_tex = eq.get_text(strip=True)
                
                if raw_tex:
                    chunks.append(EquationChunk(
                        chunk_id=str(uuid.uuid4()),
                        paper_id=self.paper_id,
                        section_path=[section_name],
                        raw_latex=raw_tex,
                        semantic_shadow="PENDING_GENERATION", # Will be filled by shadowing step
                        embedding_text="PENDING_GENERATION"
                    ))
            
            # 3. Figure/Image blocks
            for fig in section.find_all(class_='ltx_figure'):
                img = fig.find('img')
                caption_tag = fig.find(class_='ltx_caption')
                caption = caption_tag.get_text(strip=True) if caption_tag else ""
                
                if img and img.has_attr('src'):
                    chunks.append(ImageChunk(
                        chunk_id=str(uuid.uuid4()),
                        paper_id=self.paper_id,
                        section_path=[section_name],
                        image_path=img['src'],
                        original_caption=caption,
                        semantic_shadow="PENDING_GENERATION", # Will be filled by shadowing step
                        embedding_text=f"Caption: {caption}\nDescription: PENDING_GENERATION"
                    ))

        return chunks

if __name__ == "__main__":
    # Test script if called directly
    import sys
    if len(sys.argv) > 1:
        parser = HtmlParser(paper_id="test_paper")
        extracted_chunks = parser.parse(sys.argv[1])
        for c in extracted_chunks:
            print(f"[{c.chunk_type.upper()}] Path: {c.section_path} | Length: {len(c.embedding_text)}")
