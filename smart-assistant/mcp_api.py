import os
import sys
import json
import base64
import tempfile
import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, UploadFile, File, Request
from fastapi.responses import HTMLResponse, FileResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from typing import Optional
import uvicorn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from shared.config import MANUALS_DIR, IMAGES_DIR, setup_logger
from shared.ingest import PDFProcessor, VectorStore

logger = setup_logger("mcp_api")

# Lazy-initialized singletons shared across requests

_processor: Optional[PDFProcessor] = None
_store: Optional[VectorStore] = None
_rag = None

def get_processor():
    global _processor
    if _processor is None:
        logger.info("Initializing PDFProcessor...")
        _processor = PDFProcessor()
    return _processor

def get_store():
    global _store
    if _store is None:
        _store = VectorStore()
        _store.load()
    return _store

def get_rag():
    global _rag
    if _rag is None:
        from shared.rag import RAGSystem
        logger.info("Initializing RAG system...")
        _rag = RAGSystem()
        _rag.load_models()
    return _rag

# App setup

@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("MCP Backend starting...")
    get_store()
    yield

app = FastAPI(title="SMART MCP Backend", lifespan=lifespan)

# Health

@app.get("/health")
def health():
    store = get_store()
    return {"status": "ok", "text_chunks": store.text_index.ntotal if store.text_index else 0}

# Image serving

@app.get("/images/{filename}")
def serve_image(filename: str):
    path = IMAGES_DIR / filename
    if not path.exists():
        raise HTTPException(404, "Image not found")
    return FileResponse(str(path))

# Filesystem endpoints — ingest, list, delete manuals

class IngestRequest(BaseModel):
    filename: str
    file_base64: str

@app.post("/filesystem/ingest_pdf")
def ingest_pdf_api(req: IngestRequest):
    try:
        pdf_bytes = base64.b64decode(req.file_base64)
    except Exception as e:
        raise HTTPException(400, f"Invalid base64: {e}")
    return _do_ingest(req.filename, pdf_bytes)

@app.post("/filesystem/upload_pdf")
async def upload_pdf(file: UploadFile = File(...)):
    """Multipart form upload for the management UI."""
    pdf_bytes = await file.read()
    return _do_ingest(file.filename or "upload.pdf", pdf_bytes)

def _do_ingest(filename: str, pdf_bytes: bytes):
    save_path = MANUALS_DIR / filename
    with open(save_path, "wb") as f:
        f.write(pdf_bytes)

    processor = get_processor()
    store = get_store()
    text_chunks, images_meta = processor.process_pdf(str(save_path))
    text_emb = processor.embed_text(text_chunks)
    img_emb, valid_imgs = processor.embed_images(images_meta)
    store.build_index(text_chunks, valid_imgs, text_emb, img_emb)
    store.save()

    global _rag
    if _rag is not None:
        _rag.refresh_index()

    return {
        "status": "ok", "filename": filename,
        "text_chunks": len(text_chunks), "images": len(valid_imgs),
        "text_only": sum(1 for c in text_chunks if c.get("chunk_type") == "text"),
        "tables": sum(1 for c in text_chunks if c.get("chunk_type") == "table"),
        "vector_diagrams": sum(1 for m in valid_imgs if m.get("image_kind") == "vector"),
    }

@app.post("/filesystem/list_manuals")
def list_manuals_api():
    store = get_store()
    doc_ids = store.get_indexed_doc_ids()
    return [
        {"doc_id": d,
         "text_chunks": sum(1 for c in store.text_metadata if isinstance(c,dict) and c.get("doc_id")==d),
         "images": sum(1 for m in store.image_metadata if isinstance(m,dict) and m.get("doc_id")==d)}
        for d in doc_ids
    ]

@app.get("/filesystem/list_manuals")
def list_manuals_get():
    return list_manuals_api()

class DeleteRequest(BaseModel):
    doc_id: str

@app.post("/filesystem/delete_manual")
def delete_manual_api(req: DeleteRequest):
    store = get_store()
    if req.doc_id not in store.get_indexed_doc_ids():
        raise HTTPException(404, f"'{req.doc_id}' not found")
    store.remove_doc(req.doc_id)
    pdf_path = MANUALS_DIR / req.doc_id
    if pdf_path.exists():
        try: os.remove(pdf_path)
        except: pass
    global _rag
    if _rag: _rag.refresh_index()
    return {"status": "ok", "deleted": req.doc_id}

@app.post("/filesystem/get_index_stats")
def get_index_stats():
    store = get_store()
    return {
        "text_chunks_total": store.text_index.ntotal if store.text_index else 0,
        "image_embeddings_total": store.image_index.ntotal if store.image_index else 0,
        "indexed_documents": store.get_indexed_doc_ids(),
    }

# RAG endpoints

class SearchRequest(BaseModel):
    query: str
    doc_id: str = ""

def _serialize(retrieval):
    text_items = [{"doc_id": c.get("doc_id",""), "page": c.get("page"),
                   "text": c.get("text",""), "chunk_type": c.get("chunk_type","text")}
                  for c in retrieval.get("text", [])]
    image_items = [{"doc_id": i.get("doc_id",""), "page": i.get("page"),
                    "filepath": i.get("filepath",""), "caption": i.get("caption",""),
                    "dimensions": i.get("dimensions",""), "image_kind": i.get("image_kind","raster"),
                    "score_cosine": i.get("score_cosine"), "score_fused": i.get("score_fused")}
                   for i in retrieval.get("images", [])]
    return {"text": text_items, "images": image_items, "source_docs": retrieval.get("source_docs", [])}

@app.post("/rag/search_and_answer")
def search_and_answer(req: SearchRequest):
    rag = get_rag()
    rag.refresh_index()
    retrieval = rag.retrieve(req.query, doc_id=req.doc_id if req.doc_id else None)
    answer = rag.generate_answer(req.query, retrieval)
    result = _serialize(retrieval)
    result["answer"] = answer
    return result

# VLM endpoint

class VLMRequest(BaseModel):
    user_query: str
    image_base64: str
    image_format: str = "png"

@app.post("/vlm/analyze_image")
def analyze_image(req: VLMRequest):
    try:
        img_bytes = base64.b64decode(req.image_base64)
    except Exception as e:
        raise HTTPException(400, str(e))
    with tempfile.NamedTemporaryFile(delete=False, suffix=f".{req.image_format}") as tmp:
        tmp.write(img_bytes)
        tmp_path = tmp.name
    try:
        refined = get_rag().analyze_image_intent(tmp_path, req.user_query)
        return {"original_query": req.user_query, "refined_query": refined}
    finally:
        try: os.unlink(tmp_path)
        except: pass

# STT endpoint

class STTRequest(BaseModel):
    audio_base64: str

@app.post("/stt/transcribe_audio")
def transcribe_audio(req: STTRequest):
    from shared import speech_to_text as stt
    stt.load_model()
    try:
        audio_bytes = base64.b64decode(req.audio_base64)
    except Exception as e:
        raise HTTPException(400, str(e))
    return {"text": stt.transcribe_audio(audio_bytes)}

# Management Web UI — served at /

MANAGEMENT_HTML = """
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>SMART Assistant — Manual Manager</title>
<style>
  * { margin: 0; padding: 0; box-sizing: border-box; }
  body { font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
         background: #0f0f0f; color: #e0e0e0; min-height: 100vh; }
  .container { max-width: 900px; margin: 0 auto; padding: 24px; }
  h1 { font-size: 28px; margin-bottom: 8px; color: #fff; }
  .subtitle { color: #888; margin-bottom: 32px; font-size: 14px; }
  .subtitle a { color: #6ca0dc; text-decoration: none; }
  .subtitle a:hover { text-decoration: underline; }

  /* Upload area */
  .upload-area { border: 2px dashed #444; border-radius: 12px; padding: 48px 24px;
                 text-align: center; cursor: pointer; transition: all 0.2s;
                 margin-bottom: 32px; background: #1a1a1a; }
  .upload-area:hover, .upload-area.dragover { border-color: #6ca0dc; background: #1a2a3a; }
  .upload-area h3 { margin-bottom: 8px; color: #ccc; }
  .upload-area p { color: #777; font-size: 13px; }
  .upload-area input { display: none; }

  /* Progress */
  .progress-bar { display: none; margin: 16px 0; background: #222; border-radius: 8px;
                  overflow: hidden; height: 8px; }
  .progress-fill { height: 100%; background: #4a9eff; width: 0%; transition: width 0.3s; }
  .status { color: #888; font-size: 13px; min-height: 20px; margin-bottom: 16px; }

  /* Manuals list */
  .section-title { font-size: 18px; margin-bottom: 16px; color: #fff; }
  .manual-card { background: #1a1a1a; border: 1px solid #2a2a2a; border-radius: 10px;
                 padding: 16px 20px; margin-bottom: 10px; display: flex;
                 justify-content: space-between; align-items: center; }
  .manual-info h4 { font-size: 15px; color: #e0e0e0; margin-bottom: 4px; }
  .manual-info span { font-size: 12px; color: #777; }
  .delete-btn { background: none; border: 1px solid #553333; color: #cc5555;
                border-radius: 6px; padding: 6px 14px; cursor: pointer; font-size: 13px; }
  .delete-btn:hover { background: #331a1a; border-color: #cc5555; }
  .empty { color: #555; font-style: italic; padding: 20px 0; }

  /* Stats bar */
  .stats { display: flex; gap: 24px; margin-bottom: 32px; }
  .stat { background: #1a1a1a; border: 1px solid #2a2a2a; border-radius: 10px;
          padding: 16px 20px; flex: 1; text-align: center; }
  .stat .num { font-size: 28px; font-weight: 700; color: #4a9eff; }
  .stat .label { font-size: 12px; color: #777; margin-top: 4px; }

  /* Toast */
  .toast { position: fixed; bottom: 24px; right: 24px; background: #1a3a1a;
           border: 1px solid #2a5a2a; color: #6c6; padding: 12px 20px;
           border-radius: 8px; display: none; font-size: 14px; z-index: 999; }
  .toast.error { background: #3a1a1a; border-color: #5a2a2a; color: #c66; }
</style>
</head>
<body>
<div class="container">
  <h1>SMART Assistant</h1>
  <p class="subtitle">Manual Manager &mdash; Upload and manage vehicle manuals
    &nbsp;|&nbsp; <a href="http://localhost:3030" target="_blank">Open Chat UI &rarr;</a></p>

  <div class="stats" id="stats">
    <div class="stat"><div class="num" id="stat-docs">-</div><div class="label">Manuals</div></div>
    <div class="stat"><div class="num" id="stat-chunks">-</div><div class="label">Text Chunks</div></div>
    <div class="stat"><div class="num" id="stat-images">-</div><div class="label">Image Embeddings</div></div>
  </div>

  <div class="upload-area" id="dropzone" onclick="document.getElementById('fileInput').click()">
    <h3>Drop PDF here or click to upload</h3>
    <p>Supports vehicle manuals in PDF format</p>
    <input type="file" id="fileInput" accept=".pdf" multiple>
  </div>
  <div class="progress-bar" id="progressBar"><div class="progress-fill" id="progressFill"></div></div>
  <div class="status" id="status"></div>

  <h2 class="section-title">Indexed Manuals</h2>
  <div id="manuals-list"><div class="empty">Loading...</div></div>
</div>
<div class="toast" id="toast"></div>

<script>
const API = '';  // same origin

async function loadManuals() {
  try {
    const [manuals, stats] = await Promise.all([
      fetch(API + '/filesystem/list_manuals').then(r => r.json()),
      fetch(API + '/filesystem/get_index_stats', {method:'POST'}).then(r => r.json())
    ]);
    document.getElementById('stat-docs').textContent = stats.indexed_documents?.length || 0;
    document.getElementById('stat-chunks').textContent = stats.text_chunks_total || 0;
    document.getElementById('stat-images').textContent = stats.image_embeddings_total || 0;

    const list = document.getElementById('manuals-list');
    if (!manuals.length) {
      list.innerHTML = '<div class="empty">No manuals indexed yet. Upload a PDF to get started.</div>';
      return;
    }
    list.innerHTML = manuals.map(m => `
      <div class="manual-card">
        <div class="manual-info">
          <h4>${m.doc_id}</h4>
          <span>${m.text_chunks} text chunks &middot; ${m.images} images</span>
        </div>
        <button class="delete-btn" onclick="deleteManual('${m.doc_id}')">Delete</button>
      </div>`).join('');
  } catch(e) { console.error(e); }
}

async function uploadFile(file) {
  const status = document.getElementById('status');
  const bar = document.getElementById('progressBar');
  const fill = document.getElementById('progressFill');
  status.textContent = `Processing ${file.name}...`;
  bar.style.display = 'block';
  fill.style.width = '30%';

  const form = new FormData();
  form.append('file', file);

  try {
    const resp = await fetch(API + '/filesystem/upload_pdf', { method: 'POST', body: form });
    fill.style.width = '100%';
    const data = await resp.json();
    if (data.status === 'ok') {
      showToast(`${file.name}: ${data.text_chunks} chunks, ${data.images} images`);
    } else {
      showToast('Error: ' + JSON.stringify(data), true);
    }
  } catch(e) {
    showToast('Upload failed: ' + e.message, true);
  }
  setTimeout(() => { bar.style.display='none'; fill.style.width='0%'; status.textContent=''; }, 2000);
  loadManuals();
}

async function deleteManual(docId) {
  if (!confirm(`Delete "${docId}" from the index?`)) return;
  try {
    await fetch(API + '/filesystem/delete_manual', {
      method: 'POST', headers: {'Content-Type':'application/json'},
      body: JSON.stringify({doc_id: docId})
    });
    showToast(`Deleted ${docId}`);
    loadManuals();
  } catch(e) { showToast('Delete failed: ' + e.message, true); }
}

function showToast(msg, error) {
  const t = document.getElementById('toast');
  t.textContent = msg;
  t.className = 'toast' + (error ? ' error' : '');
  t.style.display = 'block';
  setTimeout(() => t.style.display = 'none', 4000);
}

// Drag and drop
const dz = document.getElementById('dropzone');
dz.addEventListener('dragover', e => { e.preventDefault(); dz.classList.add('dragover'); });
dz.addEventListener('dragleave', () => dz.classList.remove('dragover'));
dz.addEventListener('drop', e => {
  e.preventDefault(); dz.classList.remove('dragover');
  [...e.dataTransfer.files].filter(f => f.name.endsWith('.pdf')).forEach(uploadFile);
});
document.getElementById('fileInput').addEventListener('change', e => {
  [...e.target.files].forEach(uploadFile);
  e.target.value = '';
});

loadManuals();
</script>
</body>
</html>
"""

@app.get("/", response_class=HTMLResponse)
def management_ui():
    return MANAGEMENT_HTML


if __name__ == "__main__":
    port = int(os.environ.get("MCP_API_PORT", "9100"))
    logger.info(f"Starting MCP Backend on port {port}...")
    uvicorn.run(app, host="0.0.0.0", port=port)