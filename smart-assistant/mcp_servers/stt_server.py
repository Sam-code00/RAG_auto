import sys
import os
import json
import base64

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from mcp.server.fastmcp import FastMCP
from shared.config import setup_logger
from shared import speech_to_text as stt

logger = setup_logger("mcp.stt")

mcp = FastMCP("stt")

# Pre-load model on first use
_loaded = False


def _ensure_model():
    global _loaded
    if not _loaded:
        logger.info("Loading Whisper model...")
        stt.load_model()
        _loaded = True


@mcp.tool()
def transcribe_audio(audio_base64: str) -> str:
    """Transcribe base64-encoded WAV audio to text using Whisper."""
    _ensure_model()

    try:
        audio_bytes = base64.b64decode(audio_base64)
    except Exception as e:
        return json.dumps({"error": f"Invalid base64 audio: {e}", "text": ""})

    text = stt.transcribe_audio(audio_bytes)
    return json.dumps({"text": text})


if __name__ == "__main__":
    mcp.run(transport="stdio")
