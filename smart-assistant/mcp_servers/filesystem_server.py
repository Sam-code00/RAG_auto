import sys
import os
import json
import base64
import tempfile

# Ensure project root is on sys.path so 'shared.*' imports resolve
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from mcp.server.fastmcp import FastMCP
from shared.config import MANUALS_DIR, IMAGES_DIR, setup_logger
from shared.ingest import PDFProcessor, VectorStore

logger = setup_logger("mcp.filesystem")

mcp = FastMCP("filesystem")

# Singleton instances (loaded once per process lifetime)
_processor: PDFProcessor | None = None
_store: VectorStore | None = None


def _get_processor() -> PDFProcessor:
    global _processor
    if _processor is None:
        logger.info("Initializing PDFProcessor (SigLIP2)...")
        _processor = PDFProcessor()
    return _processor


def _get_store() -> VectorStore:
    global _store
    if _store is None:
        _store = VectorStore()
        _store.load()
    return _store


@mcp.tool()
def ingest_pdf(filename: str, file_base64: str) -> str:
    """Ingest a PDF manual into the FAISS vector index. Returns a JSON summary of ingestion results."""
    try:
        pdf_bytes = base64.b64decode(file_base64)
    except Exception as e:
        return json.dumps({"error": f"Invalid base64: {e}"})

    save_path = MANUALS_DIR / filename
    with open(save_path, "wb") as f:
        f.write(pdf_bytes)

    processor = _get_processor()
    store = _get_store()

    text_chunks, images_meta = processor.process_pdf(str(save_path))
    text_emb = processor.embed_text(text_chunks)
    img_emb, valid_imgs = processor.embed_images(images_meta)

    store.build_index(text_chunks, valid_imgs, text_emb, img_emb)
    store.save()

    result = {
        "status": "ok",
        "filename": filename,
        "text_chunks": len(text_chunks),
        "images": len(valid_imgs),
        "text_only": sum(1 for c in text_chunks if c.get("chunk_type") == "text"),
        "tables": sum(1 for c in text_chunks if c.get("chunk_type") == "table"),
        "vector_diagrams": sum(1 for m in valid_imgs if m.get("image_kind") == "vector"),
    }
    logger.info(f"Ingested {filename}: {result}")
    return json.dumps(result)


@mcp.tool()
def list_manuals() -> str:
    """Returns a JSON array of all indexed manuals with their chunk and image counts."""
    store = _get_store()
    doc_ids = store.get_indexed_doc_ids()
    manuals = []
    for doc_id in doc_ids:
        chunks = sum(1 for c in store.text_metadata if isinstance(c, dict) and c.get("doc_id") == doc_id)
        imgs = sum(1 for m in store.image_metadata if isinstance(m, dict) and m.get("doc_id") == doc_id)
        manuals.append({"doc_id": doc_id, "text_chunks": chunks, "images": imgs})
    return json.dumps(manuals)


@mcp.tool()
def delete_manual(doc_id: str) -> str:
    """Remove a manual from the FAISS index and delete its extracted images."""
    store = _get_store()
    indexed = store.get_indexed_doc_ids()
    if doc_id not in indexed:
        return json.dumps({"error": f"Document '{doc_id}' not found in index."})

    store.remove_doc(doc_id)

    # Also remove the source PDF if it exists
    pdf_path = MANUALS_DIR / doc_id
    if pdf_path.exists():
        try:
            os.remove(pdf_path)
        except Exception:
            pass

    return json.dumps({"status": "ok", "deleted": doc_id})


@mcp.tool()
def get_index_stats() -> str:
    """Returns total text chunks, image embeddings, and indexed document IDs."""
    store = _get_store()
    text_total = store.text_index.ntotal if store.text_index else 0
    image_total = store.image_index.ntotal if store.image_index else 0
    doc_ids = store.get_indexed_doc_ids()
    return json.dumps({
        "text_chunks_total": text_total,
        "image_embeddings_total": image_total,
        "indexed_documents": doc_ids,
    })


if __name__ == "__main__":
    mcp.run(transport="stdio")
