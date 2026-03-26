import sys
import os
import json

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from mcp.server.fastmcp import FastMCP
from shared.config import setup_logger
from shared.rag import RAGSystem

logger = setup_logger("mcp.rag")

mcp = FastMCP("rag")

# Singleton RAG system
_rag: RAGSystem | None = None


def _get_rag() -> RAGSystem:
    global _rag
    if _rag is None:
        logger.info("Initializing RAG system...")
        _rag = RAGSystem()
        _rag.load_models()
    return _rag


def _serialize_retrieval(retrieval: dict) -> dict:
    """Make retrieval results JSON-serializable, including image paths."""
    text_items = []
    for chunk in retrieval.get("text", []):
        text_items.append({
            "doc_id": chunk.get("doc_id", ""),
            "page": chunk.get("page"),
            "text": chunk.get("text", ""),
            "chunk_type": chunk.get("chunk_type", "text"),
        })

    image_items = []
    for img in retrieval.get("images", []):
        image_items.append({
            "doc_id": img.get("doc_id", ""),
            "page": img.get("page"),
            "filepath": img.get("filepath", ""),
            "caption": img.get("caption", ""),
            "dimensions": img.get("dimensions", ""),
            "image_kind": img.get("image_kind", "raster"),
            "score_cosine": img.get("score_cosine"),
            "score_fused": img.get("score_fused"),
        })

    return {
        "text": text_items,
        "images": image_items,
        "source_docs": retrieval.get("source_docs", []),
    }


@mcp.tool()
def search_manual(query: str, doc_id: str = "") -> str:
    """Search indexed manuals for text and images relevant to the query. Pass doc_id to restrict to one manual."""
    rag = _get_rag()
    rag.refresh_index()
    retrieval = rag.retrieve(query, doc_id=doc_id if doc_id else None)
    return json.dumps(_serialize_retrieval(retrieval))


@mcp.tool()
def generate_answer(query: str, retrieval_json: str) -> str:
    """Generate an answer via Ollama from retrieval results returned by search_manual."""
    rag = _get_rag()
    try:
        retrieval = json.loads(retrieval_json)
    except json.JSONDecodeError as e:
        return json.dumps({"error": f"Invalid retrieval JSON: {e}"})

    answer = rag.generate_answer(query, retrieval)
    return json.dumps({"answer": answer})


@mcp.tool()
def search_and_answer(query: str, doc_id: str = "") -> str:
    """Retrieve relevant context and generate an answer in one shot. Pass doc_id to restrict to one manual."""
    rag = _get_rag()
    rag.refresh_index()
    retrieval = rag.retrieve(query, doc_id=doc_id if doc_id else None)
    answer = rag.generate_answer(query, retrieval)

    result = _serialize_retrieval(retrieval)
    result["answer"] = answer
    return json.dumps(result)


if __name__ == "__main__":
    mcp.run(transport="stdio")
