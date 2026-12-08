"""LogPulse HTTP API (the dashboard talks to this).

    uvicorn logpulse.server:app --port 8000          # docs at http://127.0.0.1:8000/docs

    GET  /health
    POST /logpulse/analyze   multipart .log upload -> all agents -> dashboard JSON (incidents with root-cause tree,
                             evidence, action cards, prediction; risk; fleet view). Returns an analysis_id.
    POST /logpulse/ask       {"analysis_id", "question"} -> Advisor answer with cited evidence (local LLM via Ollama,
                             template fallback when no model is available)
"""
import os
import shutil
import tempfile
import uuid
from collections import OrderedDict

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from .agents.advisor_agent import AdvisorAgent
from .frontend_adapter import MAX_LINES, to_frontend
from .run_pipeline import run

app = FastAPI(title="LogPulse", version="0.2",
              description="Multi-agent log intelligence: parse, detect, correlate, predict, recommend, advise.")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])
_STATES = OrderedDict()  # analysis_id -> pipeline state (kept for /ask), last few only
_KEEP = 3


class Ask(BaseModel):
    analysis_id: str
    question: str


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/logpulse/analyze")
def analyze(file: UploadFile = File(...), window: str = "1min", max_lines: int = MAX_LINES):
    """Upload a .log -> Parser, Detector, Correlator, Predictor, Recommender agents -> dashboard-ready JSON.
    Sync def: FastAPI runs it in a worker thread. Large files are streamed to disk, first `max_lines` analyzed."""
    name = file.filename or "upload.log"
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "upload" + (os.path.splitext(name)[1] or ".log"))
        with open(path, "wb") as f:
            shutil.copyfileobj(file.file, f, 8 << 20)
        state = run(path, fmt="auto", max_lines=max_lines or None, window=window, verbose=False,
                    state_dir=os.path.join(tmp, "state"))
    out = to_frontend(state, name, window)
    out["truncated"] = bool(max_lines) and out["totalLines"] >= max_lines
    aid = uuid.uuid4().hex[:12]
    _STATES[aid] = state
    while len(_STATES) > _KEEP:
        _STATES.popitem(last=False)
    out["analysisId"] = aid
    return out


@app.post("/logpulse/ask")
def ask(q: Ask):
    state = _STATES.get(q.analysis_id)
    if state is None:
        raise HTTPException(404, "unknown analysis_id: upload the log again")
    return AdvisorAgent().ask(state, q.question)
