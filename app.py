# ai_supersite_single_file.py
import subprocess
import sys

# ===== Auto-install dependencies if missing =====
deps = ["fastapi", "uvicorn", "sentence-transformers", "faiss-cpu", "joblib", "numpy"]
for d in deps:
    try:
        __import__(d if d != "faiss-cpu" else "faiss")
    except ImportError:
        subprocess.check_call([sys.executable, "-m", "pip", "install", d])

# ===== All code starts here =====
from fastapi import FastAPI, Request, Form
from fastapi.responses import HTMLResponse
import uvicorn
import os, joblib, numpy as np
from sentence_transformers import SentenceTransformer
import faiss

app = FastAPI()

# Semantic Search setup
EMBED_MODEL = SentenceTransformer('all-MiniLM-L6-v2')
INDEX_PATH = "index.faiss"
META_PATH = "meta.joblib"

if os.path.exists(INDEX_PATH) and os.path.exists(META_PATH):
    index = faiss.read_index(INDEX_PATH)
    meta = joblib.load(META_PATH)
else:
    index = None
    meta = []

def normalize(vecs):
    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    norms[norms==0]=1e-9
    return vecs/norms

def save_index_meta():
    global index, meta
    if index is not None:
        faiss.write_index(index, INDEX_PATH)
    joblib.dump(meta, META_PATH)

# Chat placeholder
def chat_ai(prompt):
    return f"You said: {prompt} (replace with GPT4All for real AI)"

@app.get("/", response_class=HTMLResponse)
def home():
    return """
    <html>
    <head><title>AI SuperSite Free</title></head>
    <body>
    <h1>AI SuperSite Free Demo</h1>
    
    <form method="post" action="/chat">
    <h3>Chat</h3>
    <textarea name="prompt" rows=4 cols=50 placeholder="Ask AI..."></textarea><br>
    <button type="submit">Send</button>
    </form>
    
    <form method="post" action="/index">
    <h3>Index Document</h3>
    <input name="doc_id" placeholder="doc id"><br>
    <input name="title" placeholder="title"><br>
    <textarea name="text" rows=4 cols=50 placeholder="Document text"></textarea><br>
    <button type="submit">Index</button>
    </form>
    
    <form method="post" action="/search">
    <h3>Semantic Search</h3>
    <input name="q" placeholder="Search query">
    <button type="submit">Search</button>
    </form>
    
    </body>
    </html>
    """

@app.post("/chat", response_class=HTMLResponse)
def chat(request: Request, prompt: str = Form(...)):
    reply = chat_ai(prompt)
    return f"<p>AI Reply: {reply}</p><a href='/'>Go back</a>"

@app.post("/index", response_class=HTMLResponse)
def index_doc(doc_id: str = Form(...), title: str = Form(""), text: str = Form(...)):
    global index, meta
    vec = EMBED_MODEL.encode([text], convert_to_numpy=True)
    vec = normalize(vec)
    if index is None:
        index = faiss.IndexFlatIP(vec.shape[1])
        meta = []
    index.add(vec)
    meta.append({"id": doc_id, "title": title or doc_id, "text": text})
    save_index_meta()
    return f"<p>Document indexed</p><a href='/'>Go back</a>"

@app.post("/search", response_class=HTMLResponse)
def search(q: str = Form(...)):
    global index, meta
    if index is None or len(meta) == 0:
        return "<p>No documents indexed yet</p><a href='/'>Go back</a>"
    qvec = EMBED_MODEL.encode([q], convert_to_numpy=True)
    qvec = normalize(qvec)
    D, I = index.search(qvec, 5)
    results = []
    for score, idx in zip(D[0], I[0]):
        if idx < len(meta):
            results.append(f"<b>{meta[idx]['title']}</b>: {meta[idx]['text'][:200]}... (score={score:.3f})<br>")
    return "<br>".join(results) + "<br><a href='/'>Go back</a>"

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
