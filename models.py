from typing import Literal
from pydantic import BaseModel, Field

class BaseChunk(BaseModel):
    chunk_id: str
    paper_id: str
    # Keeps track of where we are structurally, e.g., ["Introduction", "Methodology"]
    section_path: list[str]
    chunk_type: Literal["text", "equation", "image", "table"]
    
    # This is the string we actually embed. For Text, it's just the text.
    # For Equation/Image, it's the generated shadow.
    embedding_text: str = Field(..., description="Text used for dense vector embedding")

class TextChunk(BaseChunk):
    chunk_type: Literal["text"] = "text"
    content: str
    
    @property
    def display_content(self) -> str:
        return self.content

class EquationChunk(BaseChunk):
    chunk_type: Literal["equation"] = "equation"
    raw_latex: str
    semantic_shadow: str
    
    @property
    def display_content(self) -> str:
        return f"[Equation: {self.semantic_shadow}]\n{self.raw_latex}"

class ImageChunk(BaseChunk):
    chunk_type: Literal["image"] = "image"
    image_path: str
    original_caption: str
    semantic_shadow: str
    
    @property
    def display_content(self) -> str:
        return f"[Image at {self.image_path}]\nCaption: {self.original_caption}\nDescription: {self.semantic_shadow}"
