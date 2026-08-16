import pytest

from registry import PaperRegistry, sanitize_collection_name


def test_sanitize_collection_name_replaces_invalid_characters():
    assert sanitize_collection_name("hep-th/9901001") == "paper_hep-th_9901001"


def test_sanitize_collection_name_keeps_valid_characters():
    assert sanitize_collection_name("1706.03762") == "paper_1706.03762"


def test_sanitize_collection_name_strips_trailing_non_alphanumeric():
    # Paper ID ending in characters that are invalid for Chroma collection names
    # After substitution, might end with _, -, or .
    assert sanitize_collection_name("paper_id/") == "paper_paper_id"
    assert sanitize_collection_name("paper_id?") == "paper_paper_id"
    assert sanitize_collection_name("paper_id-") == "paper_paper_id"
    assert sanitize_collection_name("paper_id.") == "paper_paper_id"
    # Ensure result always ends in alphanumeric
    result = sanitize_collection_name("arxiv/123/")
    assert result[-1].isalnum(), f"Result {result} should end with alphanumeric character"


def test_get_returns_none_for_unknown_paper(tmp_path):
    registry = PaperRegistry(db_path=str(tmp_path / "registry.db"))
    assert registry.get("1706.03762") is None


def test_upsert_status_creates_new_record(tmp_path):
    registry = PaperRegistry(db_path=str(tmp_path / "registry.db"))
    registry.upsert_status("1706.03762", "pending")

    record = registry.get("1706.03762")
    assert record["paper_id"] == "1706.03762"
    assert record["status"] == "pending"
    assert record["collection_name"] == "paper_1706.03762"
    assert record["chunk_counts"] is None
    assert record["error_message"] is None


def test_upsert_status_updates_existing_record_and_preserves_collection_name(tmp_path):
    registry = PaperRegistry(db_path=str(tmp_path / "registry.db"))
    registry.upsert_status("1706.03762", "pending")
    registry.upsert_status("1706.03762", "downloaded")

    record = registry.get("1706.03762")
    assert record["status"] == "downloaded"
    assert record["collection_name"] == "paper_1706.03762"


def test_upsert_status_stores_chunk_counts_as_dict(tmp_path):
    registry = PaperRegistry(db_path=str(tmp_path / "registry.db"))
    registry.upsert_status(
        "1706.03762", "complete", chunk_counts={"text": 62, "equation": 7, "image": 5}
    )

    record = registry.get("1706.03762")
    assert record["chunk_counts"] == {"text": 62, "equation": 7, "image": 5}


def test_upsert_status_stores_error_message(tmp_path):
    registry = PaperRegistry(db_path=str(tmp_path / "registry.db"))
    registry.upsert_status("1706.03762", "failed", error_message="LaTeXML crashed")

    record = registry.get("1706.03762")
    assert record["status"] == "failed"
    assert record["error_message"] == "LaTeXML crashed"


def test_upsert_status_rejects_invalid_status(tmp_path):
    registry = PaperRegistry(db_path=str(tmp_path / "registry.db"))
    with pytest.raises(ValueError):
        registry.upsert_status("1706.03762", "not_a_real_status")


def test_list_complete_returns_only_complete_papers(tmp_path):
    registry = PaperRegistry(db_path=str(tmp_path / "registry.db"))
    registry.upsert_status("1706.03762", "complete")
    registry.upsert_status("1810.04805", "parsed")

    assert registry.list_complete() == ["1706.03762"]


def test_list_all_returns_every_record(tmp_path):
    registry = PaperRegistry(db_path=str(tmp_path / "registry.db"))
    registry.upsert_status("1706.03762", "complete")
    registry.upsert_status("1810.04805", "parsed")

    all_records = registry.list_all()
    assert {r["paper_id"] for r in all_records} == {"1706.03762", "1810.04805"}


def test_registry_persists_across_instances(tmp_path):
    db_path = str(tmp_path / "registry.db")
    PaperRegistry(db_path=db_path).upsert_status("1706.03762", "complete")

    reopened = PaperRegistry(db_path=db_path)
    assert reopened.get("1706.03762")["status"] == "complete"
