import logging
from typing import List, Dict, Any

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_ollama import ChatOllama
from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)

# --- 4.1 Semantic Routing (from notebook 10 & 11) ---

class RouteQuery(BaseModel):
    """Route a user query to the most relevant chunk types."""
    chunk_types: List[str] = Field(
        description="Given a user question choose which chunk types would be most relevant to retrieve. "
                    "Options are: 'text', 'equation', 'image'."
    )

class SemanticRouter:
    def __init__(self, llm=None):
        # We use a fast LLM for routing
        self.llm = llm or ChatOllama(model="llama3.2", temperature=0,  num_predict=1024,
        num_ctx=4096)
        
        system = """You are an expert at routing a user question to the appropriate data sources.
        Based on the question, choose the relevant chunk types to search in our vector database.
        - If asking about math, formulas, or loss functions: include 'equation'
        - If asking about charts, plots, figures, or diagrams: include 'image'
        - For general concepts, explanations, and text: include 'text'
        Return a list of the required types."""
        
        self.route_prompt = ChatPromptTemplate.from_messages([
            ("system", system),
            ("human", "{question}"),
        ])
        
        self.router = self.route_prompt | self.llm.with_structured_output(RouteQuery)

    def route(self, question: str) -> List[str]:
        result = self.router.invoke({"question": question})
        return result.chunk_types

# --- 4.2 Query Decomposition (from notebook 5-9) ---

class QueryDecomposer:
    def __init__(self, llm=None):
        self.llm = llm or ChatOllama(model="llama3.2", temperature=0,  num_predict=1024,
        num_ctx=4096)
        
        # Directly adapted from rag_from_scratch_5_to_9.ipynb
        template = """You are a helpful assistant that generates multiple sub-questions related to an input question. \n
        The goal is to break down the input into a set of sub-problems / sub-questions that can be answers in isolation. \n
        Generate multiple search queries related to: {question} \n
        Output (3 queries):"""
        
        self.prompt_decomposition = ChatPromptTemplate.from_template(template)
        
        self.generate_queries_decomposition = (
            self.prompt_decomposition 
            | self.llm 
            | StrOutputParser() 
            | (lambda x: x.split("\n"))
        )

    def decompose(self, question: str) -> List[str]:
        queries = self.generate_queries_decomposition.invoke({"question": question})
        # Clean up bullet points from LLM output
        return [q.strip().lstrip('1234567890.- ') for q in queries if q.strip()]

# --- 4.3 & 4.4 Retriever & Context Expansion ---

class HybridRetriever:
    def __init__(self, vectorstore):
        self.vectorstore = vectorstore

    def retrieve_with_filter(self, query: str, allowed_types: List[str], k: int = 3) -> List[Any]:
        """4.3 Execute sub-query against Vector DB with chunk_type filter."""
        # Note: ChromaDB supports $in for list filtering
        search_kwargs = {"k": k}
        if allowed_types:
            search_kwargs["filter"] = {"chunk_type": {"$in": allowed_types}}
            
        return self.vectorstore.similarity_search(query, **search_kwargs)

    def structural_context_expansion(self, doc, all_docs_in_memory: List[Dict]) -> str:
        """
        4.4 Structural Context Expansion.
        In a real database, we would query: SELECT * WHERE section_path == doc.metadata.section_path
        Here, we mock the expansion by returning the metadata explicitly.
        """
        # If this is an equation, we ideally want the surrounding text.
        section = doc.metadata.get('section_path', 'Unknown Section')
        chunk_type = doc.metadata.get('chunk_type', 'text')
        
        # Return the raw text, but framed by its structure
        expanded_context = f"[Section: {section}] [Type: {chunk_type}]\n{doc.page_content}\n"
        return expanded_context

# --- 4.5 Final Synthesis ---

class SynthesisChain:
    def __init__(self, llm=None):
        self.llm = llm or ChatOllama(model="llama3.2", temperature=0,  num_predict=1024,
        num_ctx=4096) # Use local model for synthesis
        
        template = """Here is the question you need to answer:
        \n --- \n {question} \n --- \n
        Here is the structurally retrieved context from the academic paper:
        \n --- \n {context} \n --- \n
        Answer the question comprehensively using only the context provided. If equations or figures are referenced, explain them clearly using the context only."""
        
        self.prompt = ChatPromptTemplate.from_template(template)
        self.chain = self.prompt | self.llm | StrOutputParser()

    def synthesize(self, question: str, context: str) -> str:
        return self.chain.invoke({"question": question, "context": context})

# --- Full Pipeline ---

class AdvancedRagPipeline:
    def __init__(self, vectorstore, llm=None):
        self.router = SemanticRouter(llm=llm)
        self.decomposer = QueryDecomposer(llm=llm)
        self.retriever = HybridRetriever(vectorstore)
        self.synthesizer = SynthesisChain(llm=llm)

    def run(self, question: str) -> str:
        logger.info(f"Original Query: {question}")
        
        # 1. Route
        allowed_types = self.router.route(question)
        logger.info(f"Routed chunk types: {allowed_types}")
        
        # 2. Decompose
        sub_queries = self.decomposer.decompose(question)
        logger.info(f"Decomposed sub-queries: {sub_queries}")
        
        # 3 & 4. Retrieve and Expand
        all_expanded_contexts = []
        for sq in sub_queries:
            docs = self.retriever.retrieve_with_filter(sq, allowed_types)
            for d in docs:
                expanded = self.retriever.structural_context_expansion(d, [])
                if expanded not in all_expanded_contexts:
                    all_expanded_contexts.append(expanded)
                    
        full_context = "\n".join(all_expanded_contexts)
        logger.info("Context assembled. Synthesizing answer...")
        
        # 5. Synthesize
        answer = self.synthesizer.synthesize(question, full_context)
        return answer
