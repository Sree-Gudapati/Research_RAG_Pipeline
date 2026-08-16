import pytest
from langchain_core.embeddings import DeterministicFakeEmbedding

from registry import PaperRegistry
from retrieval import HybridRetriever
from vectorstore import VectorStoreManager


def _seed_paper(manager, registry, paper_id, texts):
    registry.upsert_status(paper_id, "complete")
    record = registry.get(paper_id)
    collection = manager.get_collection(record["collection_name"])
    collection.add_texts(
        texts=texts, metadatas=[{"chunk_type": "text", "paper_id": paper_id} for _ in texts]
    )


@pytest.fixture
def setup(tmp_path):
    manager = VectorStoreManager(
        persist_directory=str(tmp_path / "chroma"),
        embedding_function=DeterministicFakeEmbedding(size=16),
    )
    registry = PaperRegistry(db_path=str(tmp_path / "registry.db"))
    return manager, registry


def test_single_paper_query_only_returns_that_papers_chunks(setup):
    manager, registry = setup
    _seed_paper(manager, registry, "paper_a", ["alpha content"])
    _seed_paper(manager, registry, "paper_b", ["beta content"])
    retriever = HybridRetriever(manager, registry)

    results = retriever.retrieve_with_filter("content", allowed_types=[], paper_id="paper_a", k=5)

    assert len(results) == 1
    assert results[0].page_content == "alpha content"


def test_single_paper_query_for_unknown_paper_raises(setup):
    manager, registry = setup
    retriever = HybridRetriever(manager, registry)

    with pytest.raises(ValueError, match="not ingested"):
        retriever.retrieve_with_filter("content", allowed_types=[], paper_id="does-not-exist")


def test_single_paper_query_for_incomplete_paper_raises(setup):
    manager, registry = setup
    registry.upsert_status("paper_a", "parsed")  # not yet complete
    retriever = HybridRetriever(manager, registry)

    with pytest.raises(ValueError, match="not ingested"):
        retriever.retrieve_with_filter("content", allowed_types=[], paper_id="paper_a")


def test_cross_paper_query_returns_results_from_multiple_papers(setup):
    manager, registry = setup
    _seed_paper(manager, registry, "paper_a", ["alpha content"])
    _seed_paper(manager, registry, "paper_b", ["beta content"])
    retriever = HybridRetriever(manager, registry)

    results = retriever.retrieve_with_filter("content", allowed_types=[], paper_id=None, k=5)

    contents = {doc.page_content for doc in results}
    assert contents == {"alpha content", "beta content"}


def test_cross_paper_query_with_no_ingested_papers_raises(setup):
    manager, registry = setup
    retriever = HybridRetriever(manager, registry)

    with pytest.raises(ValueError, match="no papers"):
        retriever.retrieve_with_filter("content", allowed_types=[], paper_id=None)


def test_cross_paper_query_respects_k(setup):
    manager, registry = setup
    _seed_paper(manager, registry, "paper_a", ["a1", "a2", "a3"])
    _seed_paper(manager, registry, "paper_b", ["b1", "b2", "b3"])
    retriever = HybridRetriever(manager, registry)

    results = retriever.retrieve_with_filter("content", allowed_types=[], paper_id=None, k=2)

    assert len(results) == 2
