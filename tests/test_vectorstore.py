from langchain_core.embeddings import DeterministicFakeEmbedding

from vectorstore import VectorStoreManager


def _manager(persist_directory: str) -> VectorStoreManager:
    return VectorStoreManager(
        persist_directory=persist_directory,
        embedding_function=DeterministicFakeEmbedding(size=32),
    )


def test_get_collection_returns_usable_chroma_instance(tmp_path):
    manager = _manager(str(tmp_path))
    collection = manager.get_collection("paper_1706.03762")

    collection.add_texts(texts=["hello world"], metadatas=[{"chunk_type": "text"}])

    results = collection.similarity_search("hello", k=1)
    assert results[0].page_content == "hello world"


def test_different_collection_names_are_isolated(tmp_path):
    manager = _manager(str(tmp_path))
    paper_a = manager.get_collection("paper_a")
    paper_b = manager.get_collection("paper_b")

    paper_a.add_texts(texts=["from paper a"], metadatas=[{"chunk_type": "text"}])

    assert paper_a._collection.count() == 1
    assert paper_b._collection.count() == 0


def test_same_collection_name_reconnects_to_existing_data(tmp_path):
    manager = _manager(str(tmp_path))
    first_handle = manager.get_collection("paper_1706.03762")
    first_handle.add_texts(texts=["persisted text"], metadatas=[{"chunk_type": "text"}])

    second_handle = manager.get_collection("paper_1706.03762")
    assert second_handle._collection.count() == 1
