import os
import subprocess
import sys

from registry import PaperRegistry


def _run_cli(*args, env_overrides):
    return subprocess.run(
        [sys.executable, "cli.py", *args],
        capture_output=True,
        text=True,
        cwd=".",
        env={**os.environ, **env_overrides},
    )


def test_list_command_prints_registry_contents(tmp_path):
    db_path = str(tmp_path / "registry.db")
    registry = PaperRegistry(db_path=db_path)
    registry.upsert_status("1706.03762", "complete", chunk_counts={"text": 62})

    result = _run_cli(
        "list",
        env_overrides={"RAG_REGISTRY_DB": db_path, "RAG_CHROMA_DIR": str(tmp_path / "chroma")},
    )

    assert result.returncode == 0
    assert "1706.03762" in result.stdout
    assert "complete" in result.stdout


def test_list_command_on_empty_registry_does_not_crash(tmp_path):
    db_path = str(tmp_path / "registry.db")

    result = _run_cli(
        "list",
        env_overrides={"RAG_REGISTRY_DB": db_path, "RAG_CHROMA_DIR": str(tmp_path / "chroma")},
    )

    assert result.returncode == 0
