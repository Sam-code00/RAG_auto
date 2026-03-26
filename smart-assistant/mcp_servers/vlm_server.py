import sys
import os
import json
import base64
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from mcp.server.fastmcp import FastMCP
from shared.config import setup_logger
from shared.rag import RAGSystem

logger = setup_logger("mcp.vlm")

mcp = FastMCP("vlm")

# Singleton — we only need the RAGSystem for analyze_image_intent
_rag: RAGSystem | None = None


def _get_rag() -> RAGSystem:
    global _rag
    if _rag is None:
        logger.info("Initializing RAG system for VLM...")
        _rag = RAGSystem()
        _rag.load_models()
    return _rag


@mcp.tool()
def analyze_image(user_query: str, image_base64: str, image_format: str = "png") -> str:
    """Analyze a vehicle photo with Qwen3-VL and return a refined search query for the manual."""
    try:
        img_bytes = base64.b64decode(image_base64)
    except Exception as e:
        return json.dumps({"error": f"Invalid base64 image: {e}"})

    # Write to a temp file since Ollama VLM expects a file path
    suffix = f".{image_format}"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(img_bytes)
        tmp_path = tmp.name

    try:
        rag = _get_rag()
        refined_query = rag.analyze_image_intent(tmp_path, user_query)
        return json.dumps({
            "original_query": user_query,
            "refined_query": refined_query,
        })
    except Exception as e:
        logger.error(f"VLM analysis failed: {e}")
        return json.dumps({
            "original_query": user_query,
            "refined_query": user_query,
            "error": str(e),
        })
    finally:
        try:
            os.unlink(tmp_path)
        except Exception:
            pass


if __name__ == "__main__":
    mcp.run(transport="stdio")
