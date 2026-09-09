import argparse
import logging
import os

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


def _handle_ingest(registry, vectorstore_manager, ingestor, shadow_generator):
    arxiv_id = input("Enter arXiv id to ingest: ").strip()
    if not arxiv_id:
        print("No arXiv id entered.")
        return
    try:
        print("Ingestion in progress...")
        ingest_paper(arxiv_id, registry, vectorstore_manager, ingestor, shadow_generator)
        print(f"Ingested {arxiv_id}.")
    except Exception as e:
        print(f"Error ingesting {arxiv_id}: {e}")


def _handle_list(registry):
    records = registry.list_all()
    if not records:
        print("No papers ingested yet.")
        return
    for record in records:
        print(f"{record['paper_id']:20s} {record['status']:10s} {record['chunk_counts']}")


def _handle_ask(pipeline):
    paper_id = input("Paper id (blank to search across all papers): ").strip() or None
    print("Enter an empty question or 'back' to return to the menu.")
    while True:
        question = input("Question: ").strip()
        if not question or question.lower() == "back":
            return
        try:
            print("Thinking...")
            answer = pipeline.run(question, paper_id=paper_id)
            print(f"\nAnswer:\n{answer}\n")
        except Exception as e:
            print(f"Error: {e}")


def _print_menu():
    print("\n=== Interactive RAG CLI ===")
    print("1. Ingest a paper")
    print("2. List papers")
    print("3. Ask a question")
    print("4. Exit")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--debug", action="store_true", help="show pipeline log output")
    args = parser.parse_args()

    if args.debug:
        logging.basicConfig(level=logging.INFO)
    else:
        logging.disable(logging.CRITICAL)

    load_dotenv()

    registry, vectorstore_manager = _build_dependencies()
    ingestor = ArxivIngestor()
    shadow_generator = SemanticShadowGenerator(gemini_api_key=os.environ.get("GEMINI_API_KEY"))
    pipeline = AdvancedRagPipeline(vectorstore_manager=vectorstore_manager, registry=registry)

    while True:
        _print_menu()
        choice = input("Select an option: ").strip()

        if choice == "1":
            _handle_ingest(registry, vectorstore_manager, ingestor, shadow_generator)
        elif choice == "2":
            _handle_list(registry)
        elif choice == "3":
            _handle_ask(pipeline)
        elif choice == "4":
            print("Goodbye.")
            break
        else:
            print("Invalid option, try again.")


if __name__ == "__main__":
    main()
