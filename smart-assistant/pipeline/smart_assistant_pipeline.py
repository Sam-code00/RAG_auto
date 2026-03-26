"""
title: SMART Assistant
author: SMART
version: 0.1.0
license: MIT
description: RAG pipeline for querying vehicle manuals with image and voice support.
requirements: requests
"""

import os, json, logging, requests
from typing import Optional, Union, Generator, Iterator
from pydantic import BaseModel, Field
from urllib.parse import quote

logger = logging.getLogger("pipeline.smart_assistant")

NO_INFO_PHRASES = [
    "couldn't find this information", "could not find this information",
    "not in the manual", "not found in the", "no information available",
    "couldn't find information", "could not find information",
    "i couldn't find", "i could not find",
]

MCP_BACKEND = os.environ.get("MCP_BACKEND_URL", "http://localhost:9100")


class Pipeline:
    class Valves(BaseModel):
        MCP_BACKEND_URL: str = Field(default=MCP_BACKEND, description="MCP backend API URL")
        ACTIVE_DOC_ID: str = Field(default="", description="Restrict to this manual (empty=all)")

    def __init__(self):
        self.name = "SMART Assistant"
        self.valves = self.Valves()
        self._disambiguation = {}

    async def on_startup(self):
        logger.info(f"SMART pipeline starting, backend: {self.valves.MCP_BACKEND_URL}")

    async def on_shutdown(self):
        pass

    def _api(self, path, payload=None):
        url = f"{self.valves.MCP_BACKEND_URL}{path}"
        try:
            r = requests.post(url, json=payload or {}, timeout=300)
            r.raise_for_status()
            return r.json()
        except requests.ConnectionError:
            return {"error": f"Backend unreachable at {url}"}
        except Exception as e:
            return {"error": str(e)}

    def _img_markdown(self, images, backend_url):
        if not images: return ""
        from urllib.parse import quote
        lines = ["\n\n**Supporting Visuals:**\n"]
        seen = set()
        for img in images[:3]:
            fp = img.get("filepath", "")
            if fp in seen or not fp: continue
            seen.add(fp)
            fname = os.path.basename(fp)
            doc = img.get("doc_id", "")
            page = img.get("page", "?")
            cap = f"{doc} -- Page {page}" if doc else f"Page {page}"
            url = f"http://localhost:9100/images/{quote(fname)}"
            lines.append(f'<img src="{url}" alt="{cap}" title="{cap}" width="250">')
        return "\n" + " ".join(lines[1:]) if len(lines) > 1 else ""

    def pipe(self, body: dict, __user__: Optional[dict] = None, **kwargs) -> Union[str, Generator, Iterator]:
        messages = body.get("messages", [])
        if not messages:
            return "Please send a message to get started."

        user_text = (messages[-1].get("content", "") or "").strip()
        if not user_text:
            return "Please type a question about your vehicle manual."

        # Disambiguation follow-up
        if self._disambiguation:
            picked = user_text.strip()
            source_docs = self._disambiguation.get("source_docs", [])
            if picked in source_docs:
                q = self._disambiguation.get("query", picked)
                self._disambiguation = {}
                result = self._api("/rag/search_and_answer", {"query": q, "doc_id": picked})
                if result.get("error"): return f"Error: {result['error']}"
                answer = result.get("answer", "")
                resp = answer
                if not any(p in answer.lower() for p in NO_INFO_PHRASES):
                    resp += self._img_markdown(result.get("images", []), self.valves.MCP_BACKEND_URL)
                return resp + f"\n\n📚 Source: `{picked}`"

        self._disambiguation = {}

        # Check index
        stats = self._api("/filesystem/get_index_stats")
        if stats.get("error"):
            return f"Error: {stats['error']}"
        if stats.get("text_chunks_total", 0) == 0:
            return ("No manuals indexed yet. Please upload a PDF manual using the "
                    f"[Manual Manager]({self.valves.MCP_BACKEND_URL}).")

        doc_id = self.valves.ACTIVE_DOC_ID or ""
        result = self._api("/rag/search_and_answer", {"query": user_text, "doc_id": doc_id})
        if result.get("error"):
            return f"Error: {result['error']}"

        answer = result.get("answer", "I couldn't find this information in the manual.")
        source_docs = result.get("source_docs", [])

        # Multi-manual disambiguation
        if not doc_id and len(source_docs) > 1:
            self._disambiguation = {"query": user_text, "source_docs": source_docs}
            docs = ", ".join(f"**{d}**" for d in source_docs)
            return f"I found info in multiple manuals: {docs}\n\nWhich manual? Reply with the name."

        resp = answer
        if not any(p in answer.lower() for p in NO_INFO_PHRASES):
            resp += self._img_markdown(result.get("images", []), self.valves.MCP_BACKEND_URL)

        if len(source_docs) == 1:
            resp += f"\n\n📚 Source: `{source_docs[0]}`"

        return resp