from langchain_chroma import Chroma
from langchain_ollama import OllamaEmbeddings


class VectorStoreManager:
    """Centralizes Chroma collection construction and embedding config.

    Every paper gets its own collection (structural isolation), all under
    one shared persist_directory and one shared embedding function.
    """

    def __init__(self, persist_directory: str = "chroma_db", embedding_function=None):
        self.persist_directory = persist_directory
        self.embedding_function = embedding_function or OllamaEmbeddings(
            model="nomic-embed-text"
        )

    def get_collection(self, collection_name: str) -> Chroma:
        return Chroma(
            collection_name=collection_name,
            embedding_function=self.embedding_function,
            persist_directory=self.persist_directory,
        )
