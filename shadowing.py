import os
import requests
import json
import logging
from typing import List

# Using standard LangChain components as per examples/ directory patterns
from langchain_core.prompts import PromptTemplate
from langchain_chroma import Chroma
from langchain_community.embeddings import OllamaEmbeddings
from langchain_google_genai import GoogleGenerativeAIEmbeddings

# Local imports
from models import BaseChunk, EquationChunk, ImageChunk, TextChunk

logger = logging.getLogger(__name__)

class SemanticShadowGenerator:
    def __init__(self, ollama_url: str = "http://localhost:11434", gemini_api_key: str = None):
        self.ollama_url = ollama_url
        
        # Configure Gemini if available
        if gemini_api_key:
            import google.generativeai as genai
            genai.configure(api_key=gemini_api_key)
            self.vision_model = genai.GenerativeModel('gemini-1.5-flash-8b')
        else:
            self.vision_model = None
            logger.warning("No Gemini API key provided. Image shadowing will fail or return placeholders.")

        # Prompt for equations
        self.eq_prompt = PromptTemplate.from_template(
            "You are an expert mathematician and computer scientist. "
            "Please describe the following LaTeX equation in plain English. "
            "Explain what the equation calculates, its purpose, and briefly define any obvious variables.\n\n"
            "LaTeX: {latex}\n\nDescription:"
        )
        
        # Prompt for images
        self.img_prompt = PromptTemplate.from_template(
            "You are an expert academic researcher. Please analyze this figure from a research paper. "
            "The original caption provided by the authors is: '{caption}'.\n"
            "Describe the visual contents of the image in detail, ensuring your description is highly searchable "
            "for someone querying a vector database."
        )

    def generate_equation_shadow(self, chunk: EquationChunk) -> str:
        """Uses local Ollama LLM to generate equation description."""
        prompt = self.eq_prompt.format(latex=chunk.raw_latex)
        
        payload = {
            "model": "llama3.2", # Assuming a standard fast local model
            "prompt": prompt,
            "stream": False
        }
        
        try:
            response = requests.post(f"{self.ollama_url}/api/generate", json=payload)
            response.raise_for_status()
            result = response.json().get("response", "")
            return result.strip()
        except Exception as e:
            logger.error(f"Failed to generate equation shadow: {e}")
            return "Equation shadow generation failed."

    def generate_image_shadow(self, chunk: ImageChunk) -> str:
        """Uses Gemini Vision API to generate image description."""
        if not self.vision_model:
            return "Gemini Vision model not configured."
            
        if not chunk.image_path or not os.path.isfile(chunk.image_path):
            return "Image file not found."
            
        import PIL.Image
        try:
            img = PIL.Image.open(chunk.image_path)
            prompt = self.img_prompt.format(caption=chunk.original_caption)
            response = self.vision_model.generate_content([prompt, img])
            return response.text.strip()
        except Exception as e:
            logger.error(f"Failed to generate image shadow: {e}")
            return "Image shadow generation failed."

    def process_chunks(self, chunks: List[BaseChunk]) -> List[BaseChunk]:
        """Iterates over chunks and generates shadows where needed."""
        for chunk in chunks:
            if isinstance(chunk, EquationChunk):
                logger.info(f"Generating shadow for Equation {chunk.chunk_id}")
                shadow = self.generate_equation_shadow(chunk)
                chunk.semantic_shadow = shadow
                chunk.embedding_text = shadow
            
            elif isinstance(chunk, ImageChunk):
                logger.info(f"Generating shadow for Image {chunk.chunk_id}")
                shadow = self.generate_image_shadow(chunk)
                chunk.semantic_shadow = shadow
                chunk.embedding_text = f"Caption: {chunk.original_caption}\nDescription: {shadow}"
                
        return chunks

class VectorDBIndexer:
    def __init__(self, persist_directory: str = "chroma_db"):
        # We use a fully local embedding model
        self.embeddings = OllamaEmbeddings(model='nomic-embed-text')
        #self.embeddings = GoogleGenerativeAIEmbeddings(model="gemini-embedding-001")

        self.vectorstore = Chroma(
            collection_name="rag_collection",
            embedding_function=self.embeddings,
            persist_directory=persist_directory
        )

    def index_chunks(self, chunks: List[BaseChunk]):
        """
        Inserts typed chunks into the vector database.
        Metadata is strictly preserved for routing and structural expansion.
        """
        texts = [chunk.embedding_text for chunk in chunks]
        
        # Serialize metadata for ChromaDB (must be strings, ints, or floats)
        metadatas = [
            {
                "chunk_id": chunk.chunk_id,
                "paper_id": chunk.paper_id,
                "chunk_type": chunk.chunk_type,
                "section_path": " > ".join(chunk.section_path) # Join list into string
            }
            for chunk in chunks
        ]
        
        logger.info(f"Indexing {len(chunks)} chunks into Vector DB...")
        self.vectorstore.add_texts(texts=texts, metadatas=metadatas)
        logger.info("Indexing complete.")
