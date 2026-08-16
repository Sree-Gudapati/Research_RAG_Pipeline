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
    def __init__(self, vectorstore_manager, registry):
        self.vectorstore_manager = vectorstore_manager
        self.registry = registry

    def _resolve_vectorstore(self, paper_id: str):
        record = self.registry.get(paper_id)
        if record is None or record["status"] != "complete":
            raise ValueError(f"paper {paper_id!r} is not ingested yet — run ingest first")
        return self.vectorstore_manager.get_collection(record["collection_name"])

    def retrieve_with_filter(
        self, query: str, allowed_types: List[str], paper_id: str = None, k: int = 3
    ) -> List[Any]:
        """Search a single paper's collection, or scatter-gather across every
        completed paper's collection when paper_id is None."""
        search_kwargs = {"k": k}
        if allowed_types:
            search_kwargs["filter"] = {"chunk_type": {"$in": allowed_types}}

        if paper_id is not None:
            vectorstore = self._resolve_vectorstore(paper_id)
            return vectorstore.similarity_search(query, **search_kwargs)

        complete_papers = self.registry.list_complete()
        if not complete_papers:
            raise ValueError("no papers have been ingested yet — run ingest first")

        scored_docs = []
        for pid in complete_papers:
            vectorstore = self._resolve_vectorstore(pid)
            scored_docs.extend(vectorstore.similarity_search_with_score(query, **search_kwargs))

        scored_docs.sort(key=lambda pair: pair[1])
        return [doc for doc, _score in scored_docs[:k]]

    def structural_context_expansion(self, doc, all_docs_in_memory: List[Dict]) -> str:
        """
        4.4 Structural Context Expansion.
        In a real database, we would query: SELECT * WHERE section_path == doc.metadata.section_path
        Here, we mock the expansion by returning the metadata explicitly.
        """
        paper_id = doc.metadata.get('paper_id', 'unknown_paper')
        section = doc.metadata.get('section_path', 'Unknown Section')
        chunk_type = doc.metadata.get('chunk_type', 'text')

        expanded_context = f"[Paper: {paper_id}] [Section: {section}] [Type: {chunk_type}]\n{doc.page_content}\n"
        return expanded_context

# --- 4.5 Final Synthesis ---

class SynthesisChain:
    def __init__(self, llm=None):
        self.llm = llm or ChatOllama(model="llama3.2", temperature=0,  num_predict=1024,
        num_ctx=4096) # Use local model for synthesis
        
        template = """Here is the question you need to answer:
        \n --- \n {question} \n --- \n
        Here is the structurally retrieved context. It may span one or more academic papers;
        each passage below is tagged with its source paper as [Paper: <arxiv_id>]:
        \n --- \n {context} \n --- \n
        Answer the question comprehensively using only the context provided. If equations or figures are referenced, explain them clearly using the context only.
        If the context includes passages from more than one paper, be clear about which paper each part of your answer draws from."""
        
        self.prompt = ChatPromptTemplate.from_template(template)
        self.chain = self.prompt | self.llm | StrOutputParser()

    def synthesize(self, question: str, context: str) -> str:
        return self.chain.invoke({"question": question, "context": context})

# --- Full Pipeline ---

class AdvancedRagPipeline:
    def __init__(self, vectorstore_manager, registry, llm=None):
        self.registry = registry
        self.router = SemanticRouter(llm=llm)
        self.decomposer = QueryDecomposer(llm=llm)
        self.retriever = HybridRetriever(vectorstore_manager, registry)
        self.synthesizer = SynthesisChain(llm=llm)

    def run(self, question: str, paper_id: str = None) -> str:
        if paper_id is not None:
            record = self.registry.get(paper_id)
            if record is None or record["status"] != "complete":
                raise ValueError(f"paper {paper_id!r} is not ingested yet — run ingest first")

        logger.info(f"Original Query: {question}")

        allowed_types = self.router.route(question)
        logger.info(f"Routed chunk types: {allowed_types}")

        sub_queries = self.decomposer.decompose(question)
        logger.info(f"Decomposed sub-queries: {sub_queries}")

        all_expanded_contexts = []
        for sq in sub_queries:
            docs = self.retriever.retrieve_with_filter(sq, allowed_types, paper_id=paper_id)
            for d in docs:
                expanded = self.retriever.structural_context_expansion(d, [])
                if expanded not in all_expanded_contexts:
                    all_expanded_contexts.append(expanded)

        full_context = "\n".join(all_expanded_contexts)
        logger.info("Context assembled. Synthesizing answer...")

        answer = self.synthesizer.synthesize(question, full_context)
        return answer
