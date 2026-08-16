from langchain_core.embeddings import DeterministicFakeEmbedding

from models import TextChunk, EquationChunk
from shadowing import VectorDBIndexer
from vectorstore import VectorStoreManager


def _chunks():
    return [
        TextChunk(
            chunk_id="t1",
            paper_id="1706.03762",
            section_path=["Introduction"],
            content="hello",
            embedding_text="hello",
        ),
        EquationChunk(
            chunk_id="e1",
            paper_id="1706.03762",
            section_path=["Model"],
            raw_latex="x=y",
            semantic_shadow="x equals y",
            embedding_text="x equals y",
        ),
    ]


def test_index_chunks_adds_texts_and_metadata_to_vectorstore(tmp_path):
    manager = VectorStoreManager(
        persist_directory=str(tmp_path),
        embedding_function=DeterministicFakeEmbedding(size=16),
    )
    vectorstore = manager.get_collection("paper_1706.03762")
    indexer = VectorDBIndexer(vectorstore)

    indexer.index_chunks(_chunks())

    assert vectorstore._collection.count() == 2
    results = vectorstore.similarity_search("hello", k=1, filter={"chunk_type": {"$in": ["text"]}})
    assert results[0].page_content == "hello"


def test_index_chunks_returns_counts_by_type(tmp_path):
    manager = VectorStoreManager(
        persist_directory=str(tmp_path),
        embedding_function=DeterministicFakeEmbedding(size=16),
    )
    indexer = VectorDBIndexer(manager.get_collection("paper_1706.03762"))

    counts = indexer.index_chunks(_chunks())

    assert counts == {"text": 1, "equation": 1}
