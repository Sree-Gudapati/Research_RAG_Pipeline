import json
import logging
import os

from models import EquationChunk, ImageChunk, TextChunk
from shadowing import VectorDBIndexer

logger = logging.getLogger(__name__)

_CHUNK_TYPE_TO_MODEL = {
    "text": TextChunk,
    "equation": EquationChunk,
    "image": ImageChunk,
}


def _shadow_cache_path(extract_dir: str) -> str:
    return os.path.join(extract_dir, "shadows_cache.json")


def _save_chunks_cache(chunks, cache_path: str) -> None:
    with open(cache_path, "w") as f:
        json.dump([c.model_dump() for c in chunks], f, indent=2)


def _load_chunks_cache(cache_path: str):
    with open(cache_path, "r") as f:
        raw_chunks = json.load(f)
    return [_CHUNK_TYPE_TO_MODEL[c["chunk_type"]](**c) for c in raw_chunks]


def ingest_paper(
    arxiv_id: str,
    registry,
    vectorstore_manager,
    ingestor,
    shadow_generator,
    force: bool = False,
) -> None:
    """Idempotently ingest one arXiv paper: download, convert, parse, shadow,
    index. Skips entirely if already complete (unless force=True). The
    expensive shadow-generation step is cached to disk per paper so a retry
    after a later failure doesn't re-pay for Gemini calls.
    """
    from parser import HtmlParser  # local import avoids a hard dependency for callers that only need the cache helpers

    existing = registry.get(arxiv_id)
    if existing is not None and existing["status"] == "complete" and not force:
        logger.info(f"{arxiv_id} already ingested, skipping (pass force=True to re-ingest)")
        return

    try:
        extract_dir = ingestor.download_source(arxiv_id)
        registry.upsert_status(arxiv_id, "downloaded")

        html_path = ingestor.run_latexml(extract_dir)
        registry.upsert_status(arxiv_id, "converted")

        cache_path = _shadow_cache_path(extract_dir)
        if os.path.exists(cache_path) and not force:
            logger.info(f"Loading cached shadowed chunks from {cache_path}")
            chunks = _load_chunks_cache(cache_path)
        else:
            parser = HtmlParser(paper_id=arxiv_id)
            chunks = parser.parse(html_path)
            for c in chunks:
                if c.chunk_type == "image" and c.image_path:
                    c.image_path = os.path.join(extract_dir, c.image_path)
            registry.upsert_status(arxiv_id, "parsed")

            chunks = shadow_generator.process_chunks(chunks)
            _save_chunks_cache(chunks, cache_path)
            registry.upsert_status(arxiv_id, "shadowed")

        record = registry.get(arxiv_id)
        vectorstore = vectorstore_manager.get_collection(record["collection_name"])
        if force:
            vectorstore.reset_collection()
        indexer = VectorDBIndexer(vectorstore)
        chunk_counts = indexer.index_chunks(chunks)

        registry.upsert_status(arxiv_id, "complete", chunk_counts=chunk_counts)
        logger.info(f"Ingestion complete for {arxiv_id}: {chunk_counts}")

    except Exception as e:
        logger.error(f"Ingestion failed for {arxiv_id}: {e}")
        registry.upsert_status(arxiv_id, "failed", error_message=str(e))
        raise
