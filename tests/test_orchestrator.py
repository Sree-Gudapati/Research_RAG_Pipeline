from langchain_core.embeddings import DeterministicFakeEmbedding

from orchestrator import ingest_paper
from registry import PaperRegistry
from vectorstore import VectorStoreManager


class FakeIngestor:
    def __init__(self, extract_dir, html_path):
        self.extract_dir = extract_dir
        self.html_path = html_path
        self.download_calls = 0
        self.latexml_calls = 0

    def download_source(self, arxiv_id):
        self.download_calls += 1
        return self.extract_dir

    def run_latexml(self, extract_dir):
        self.latexml_calls += 1
        return self.html_path


class FakeShadowGenerator:
    def __init__(self):
        self.calls = 0

    def process_chunks(self, chunks):
        self.calls += 1
        for c in chunks:
            if c.chunk_type in ("equation", "image"):
                c.semantic_shadow = "fake shadow"
                c.embedding_text = "fake shadow"
        return chunks


class FailingIngestor(FakeIngestor):
    def run_latexml(self, extract_dir):
        raise RuntimeError("LaTeXML crashed")


def _setup(tmp_path):
    registry = PaperRegistry(db_path=str(tmp_path / "registry.db"))
    manager = VectorStoreManager(
        persist_directory=str(tmp_path / "chroma"),
        embedding_function=DeterministicFakeEmbedding(size=16),
    )
    return registry, manager


def test_ingest_paper_completes_and_indexes_chunks(tmp_path):
    registry, manager = _setup(tmp_path)
    ingestor = FakeIngestor(str(tmp_path), "tests/fixtures/minimal_paper.html")
    shadow_gen = FakeShadowGenerator()

    ingest_paper("test-paper", registry, manager, ingestor, shadow_gen)

    record = registry.get("test-paper")
    assert record["status"] == "complete"
    assert record["chunk_counts"] == {"text": 1}

    collection = manager.get_collection(record["collection_name"])
    assert collection._collection.count() == 1


def test_ingest_paper_skips_if_already_complete(tmp_path):
    registry, manager = _setup(tmp_path)
    ingestor = FakeIngestor(str(tmp_path), "tests/fixtures/minimal_paper.html")
    shadow_gen = FakeShadowGenerator()

    ingest_paper("test-paper", registry, manager, ingestor, shadow_gen)
    ingest_paper("test-paper", registry, manager, ingestor, shadow_gen)

    assert ingestor.download_calls == 1
    assert shadow_gen.calls == 1


def test_ingest_paper_force_reingests(tmp_path):
    registry, manager = _setup(tmp_path)
    ingestor = FakeIngestor(str(tmp_path), "tests/fixtures/minimal_paper.html")
    shadow_gen = FakeShadowGenerator()

    ingest_paper("test-paper", registry, manager, ingestor, shadow_gen)
    ingest_paper("test-paper", registry, manager, ingestor, shadow_gen, force=True)

    assert shadow_gen.calls == 2


def test_ingest_paper_force_reingest_does_not_duplicate_chunks(tmp_path):
    registry, manager = _setup(tmp_path)
    ingestor = FakeIngestor(str(tmp_path), "tests/fixtures/minimal_paper.html")
    shadow_gen = FakeShadowGenerator()

    ingest_paper("test-paper", registry, manager, ingestor, shadow_gen)
    ingest_paper("test-paper", registry, manager, ingestor, shadow_gen, force=True)

    record = registry.get("test-paper")
    assert record["chunk_counts"] == {"text": 1}
    assert manager.get_collection(record["collection_name"])._collection.count() == 1


def test_ingest_paper_marks_failed_on_exception(tmp_path):
    registry, manager = _setup(tmp_path)
    ingestor = FailingIngestor(str(tmp_path), "tests/fixtures/minimal_paper.html")
    shadow_gen = FakeShadowGenerator()

    try:
        ingest_paper("test-paper", registry, manager, ingestor, shadow_gen)
    except RuntimeError:
        pass

    record = registry.get("test-paper")
    assert record["status"] == "failed"
    assert "LaTeXML crashed" in record["error_message"]
