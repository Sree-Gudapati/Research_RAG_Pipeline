import argparse
import logging
import os
import sys

from dotenv import load_dotenv

from ingestion import ArxivIngestor
from orchestrator import ingest_paper
from registry import PaperRegistry
from retrieval import AdvancedRagPipeline
from shadowing import SemanticShadowGenerator
from vectorstore import VectorStoreManager


def _build_dependencies():
    registry = PaperRegistry(db_path=os.environ.get("RAG_REGISTRY_DB", "registry.db"))
    vectorstore_manager = VectorStoreManager(
        persist_directory=os.environ.get("RAG_CHROMA_DIR", "chroma_db")
    )
    return registry, vectorstore_manager


def _cmd_ingest(args, registry, vectorstore_manager):
    ingestor = ArxivIngestor()
    shadow_generator = SemanticShadowGenerator(
        gemini_api_key=os.environ.get("GEMINI_API_KEY")
    )
    ingest_paper(
        args.arxiv_id,
        registry,
        vectorstore_manager,
        ingestor,
        shadow_generator,
        force=args.force,
    )
    print(f"Ingested {args.arxiv_id}.")


def _cmd_query(args, registry, vectorstore_manager):
    pipeline = AdvancedRagPipeline(vectorstore_manager=vectorstore_manager, registry=registry)
    answer = pipeline.run(args.question, paper_id=args.paper)
    print(answer)


def _cmd_list(args, registry, vectorstore_manager):
    records = registry.list_all()
    if not records:
        print("No papers ingested yet.")
        return
    for record in records:
        print(f"{record['paper_id']:20s} {record['status']:10s} {record['chunk_counts']}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Multi-document RAG pipeline for arXiv papers.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    ingest_p = subparsers.add_parser("ingest", help="Ingest an arXiv paper.")
    ingest_p.add_argument("arxiv_id")
    ingest_p.add_argument("--force", action="store_true")
    ingest_p.set_defaults(handler=_cmd_ingest)

    query_p = subparsers.add_parser("query", help="Query ingested papers.")
    query_p.add_argument("question")
    query_p.add_argument(
        "--paper", default=None, help="Restrict to one arXiv id; omit for cross-paper search."
    )
    query_p.set_defaults(handler=_cmd_query)

    list_p = subparsers.add_parser("list", help="List ingested papers and their status.")
    list_p.set_defaults(handler=_cmd_list)

    return parser


def main():
    logging.basicConfig(level=logging.INFO)
    load_dotenv()
    args = build_parser().parse_args()
    registry, vectorstore_manager = _build_dependencies()
    try:
        args.handler(args, registry, vectorstore_manager)
    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
