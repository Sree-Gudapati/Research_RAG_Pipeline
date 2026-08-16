import sys
import os
import time
import json
import logging
from dotenv import load_dotenv

# Add parent dir to path so we can import from the main pipeline
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from registry import PaperRegistry
from vectorstore import VectorStoreManager
from shadowing import VectorDBIndexer
from retrieval import AdvancedRagPipeline

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class NaiveRagPipeline:
    def __init__(self, vectorstore, llm=None):
        self.vectorstore = vectorstore
        
        # Simple synthesis without structural expansion
        from langchain_core.prompts import ChatPromptTemplate
        from langchain_core.output_parsers import StrOutputParser
        from langchain_ollama import ChatOllama
        
        self.llm = llm or ChatOllama(model="llama3.2", temperature=0)
        template = """Here is the question you need to answer:
        \n --- \n {question} \n --- \n
        Here is the retrieved context from the academic paper:
        \n --- \n {context} \n --- \n
        Answer the question comprehensively based on the context above."""
        
        self.prompt = ChatPromptTemplate.from_template(template)
        self.chain = self.prompt | self.llm | StrOutputParser()

    def run(self, question: str) -> dict:
        """Runs the naive RAG (no router, no typed filters, no expansion)"""
        start_time = time.time()
        
        # Simple similarity search (k=3 to match Advanced Pipeline's per-query default)
        docs = self.vectorstore.similarity_search(question, k=3)
        
        contexts = [doc.page_content for doc in docs]
        full_context = "\n".join(contexts)
        
        answer = self.chain.invoke({"question": question, "context": full_context})
        
        latency = time.time() - start_time
        context_volume = sum(len(c) for c in contexts)
        
        # Determine which chunk types were ACTUALLY retrieved by baseline
        retrieved_types = [doc.metadata.get('chunk_type', 'unknown') for doc in docs]
        
        return {
            "answer": answer,
            "latency": latency,
            "context_volume": context_volume,
            "retrieved_types": retrieved_types
        }

def run_evaluation():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    parent_dir = os.path.dirname(script_dir)
    db_path = os.environ.get("RAG_CHROMA_DIR", os.path.join(parent_dir, "chroma_db"))
    registry_db_path = os.environ.get("RAG_REGISTRY_DB", os.path.join(parent_dir, "registry.db"))
    eval_set_path = os.path.join(script_dir, "eval_set.json")
    results_path = os.path.join(script_dir, "results.md")

    logger.info("Loading Vector DB...")
    registry = PaperRegistry(db_path=registry_db_path)
    vsm = VectorStoreManager(persist_directory=db_path)

    record = registry.get("1706.03762")
    if record is None or record["status"] != "complete":
        logger.error("Paper 1706.03762 is not ingested yet. Please run: python cli.py ingest 1706.03762")
        return

    indexer = VectorDBIndexer(vsm.get_collection(record["collection_name"]))

    logger.info("Initializing Pipelines...")
    naive_pipeline = NaiveRagPipeline(vectorstore=indexer.vectorstore)
    advanced_pipeline = AdvancedRagPipeline(vectorstore_manager=vsm, registry=registry)
    
    with open(eval_set_path, 'r') as f:
        queries = json.load(f)
        
    logger.info(f"Loaded {len(queries)} evaluation queries.")
    
    with open(results_path, 'w') as f:
        f.write("# RAG Pipeline Evaluation Results\n\n")
        f.write("Please grade the Pipeline Output vs Baseline Output from 1-5 for accuracy and groundedness against the Attention Is All You Need paper.\n\n")

    for i, q in enumerate(queries):
        query = q["query"]
        expected_types = q["expected_chunk_types"]
        
        logger.info(f"\n[{i+1}/{len(queries)}] Evaluating: {query}")
        
        # Run Baseline
        baseline_res = naive_pipeline.run(query)
        
        # Run Advanced Pipeline - Manually tracing to get metrics without refactoring retrieval.py
        start_time = time.time()
        
        # 1. Route
        allowed_types = advanced_pipeline.router.route(query)
        router_success = set(expected_types).issubset(set(allowed_types))
        
        # 2. Decompose
        sub_queries = advanced_pipeline.decomposer.decompose(query)
        
        # 3 & 4. Retrieve and Expand
        all_expanded_contexts = []
        raw_docs = []
        for sq in sub_queries:
            docs = advanced_pipeline.retriever.retrieve_with_filter(sq, allowed_types, paper_id="1706.03762")
            for d in docs:
                raw_docs.append(d)
                expanded = advanced_pipeline.retriever.structural_context_expansion(d, [])
                if expanded not in all_expanded_contexts:
                    all_expanded_contexts.append(expanded)
                    
        full_context = "\n".join(all_expanded_contexts)
        
        # 5. Synthesize
        pipeline_answer = advanced_pipeline.synthesizer.synthesize(query, full_context)
        
        pipeline_latency = time.time() - start_time
        pipeline_context_volume = sum(len(c) for c in all_expanded_contexts)
        
        # Calculate Delta
        volume_delta = pipeline_context_volume - baseline_res['context_volume']
        
        # Write to Markdown
        with open(results_path, 'a') as f:
            f.write(f"## Query {i+1}: {query}\n")
            f.write(f"**Expected Chunk Types:** {expected_types}\n")
            f.write(f"**Router Predicted Types:** {allowed_types} (Success: {router_success})\n")
            f.write(f"**Baseline Latency:** {baseline_res['latency']:.2f}s | **Pipeline Latency:** {pipeline_latency:.2f}s\n")
            f.write(f"**Baseline Context Vol:** {baseline_res['context_volume']} chars | **Pipeline Context Vol:** {pipeline_context_volume} chars (Delta: {volume_delta})\n\n")
            
            f.write("### Baseline Output\n")
            f.write(f"{baseline_res['answer']}\n\n")
            
            f.write("### Pipeline Output\n")
            f.write(f"{pipeline_answer}\n\n")
            f.write("---\n\n")

    logger.info(f"Evaluation complete. Results saved to {results_path}")

if __name__ == "__main__":
    run_evaluation()
