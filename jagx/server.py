"""FastAPI inference server.

Endpoints
---------
GET  /health          liveness + loaded model info
GET  /v1/models       model metadata
POST /v1/completions  {"prompt": str, "max_new_tokens": int, "temperature": float, "top_k": int}
POST /v1/chat         {"messages": [{"role","content"}], ...}  (chat-shaped wrapper)

Run:
    uvicorn jagx.server:app --host 0.0.0.0 --port 8000
or: make serve
"""

from __future__ import annotations

import os
from contextlib import asynccontextmanager
from pathlib import Path

from .runtime import configure_threads

configure_threads()

import torch  # noqa: E402
from fastapi import FastAPI, HTTPException  # noqa: E402
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from .config import ModelConfig
from .model import JagXModel
from .tokenizer import BPETokenizer

CHECKPOINT = os.environ.get("JAGX_CHECKPOINT", "runs/jagx-nano-2.6m/checkpoint.pt")
TOKENIZER = os.environ.get("JAGX_TOKENIZER", "data/processed/tokenizer.json")
DEVICE = os.environ.get("JAGX_DEVICE", "cpu")

app = FastAPI(title="JagX AI 2.6", version="2.6.0")

_state: dict = {}


def load_model() -> None:
    if "model" in _state:
        return
    if not Path(CHECKPOINT).exists():
        raise FileNotFoundError(
            f"checkpoint not found at {CHECKPOINT}. Run `make pipeline` first."
        )
    ckpt = torch.load(CHECKPOINT, map_location=DEVICE)
    cfg = ModelConfig.from_dict(ckpt["model_config"])
    model = JagXModel(cfg)
    model.load_state_dict(ckpt["model"])
    model.to(DEVICE).eval()
    tok = BPETokenizer.load(TOKENIZER)
    _state.update(model=model, tok=tok, cfg=cfg, step=ckpt.get("step"))


class CompletionRequest(BaseModel):
    prompt: str
    max_new_tokens: int = Field(64, ge=1, le=512)
    temperature: float = Field(0.0, ge=0.0, le=2.0)
    top_k: int | None = Field(40, ge=1, le=1000)


class ChatMessage(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    messages: list[ChatMessage]
    max_new_tokens: int = Field(64, ge=1, le=512)
    temperature: float = Field(0.0, ge=0.0, le=2.0)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    try:
        load_model()
    except FileNotFoundError as exc:  # keep the server up; /health reports it
        _state["error"] = str(exc)
    yield


app.router.lifespan_context = lifespan


@app.get("/health")
def health() -> dict:
    if "error" in _state:
        return {"status": "degraded", "error": _state["error"]}
    return {
        "status": "ok",
        "model": "jagx-nano-2.6m",
        "params": _state["model"].num_params(),
        "step": _state.get("step"),
        "device": DEVICE,
    }


@app.get("/v1/models")
def models() -> dict:
    if "error" in _state:
        raise HTTPException(503, _state["error"])
    return {
        "object": "list",
        "data": [{
            "id": "jagx-nano-2.6m",
            "object": "model",
            "owned_by": "JagX / JRILICENSE",
            "params": _state["model"].num_params(),
        }],
    }


def _complete(prompt: str, max_new_tokens: int, temperature: float, top_k: int | None) -> dict:
    if "error" in _state:
        raise HTTPException(503, _state["error"])
    model: JagXModel = _state["model"]
    tok: BPETokenizer = _state["tok"]
    from .evaluate import format_prompt

    ids = tok.encode(format_prompt(prompt), add_bos=True)
    idx = torch.tensor([ids], dtype=torch.long, device=DEVICE)
    out = model.generate(
        idx, max_new_tokens=max_new_tokens, temperature=temperature,
        top_k=top_k, eos_id=tok.eos_id,
    )
    new_ids = out[0, len(ids):].tolist()
    text = tok.decode(new_ids)
    return {
        "text": text,
        "prompt_tokens": len(ids),
        "completion_tokens": len(new_ids),
        "finish_reason": "stop" if new_ids and new_ids[-1] == tok.eos_id else "length",
    }


@app.post("/v1/completions")
def completions(req: CompletionRequest) -> dict:
    return _complete(req.prompt, req.max_new_tokens, req.temperature, req.top_k)


@app.post("/v1/chat")
def chat(req: ChatRequest) -> dict:
    # Flatten the conversation into the training format.
    parts = []
    for m in req.messages:
        if m.role == "user":
            parts.append(f"Question: {m.content}")
        else:
            parts.append(f"Answer: {m.content}")
    prompt = "\n".join(parts) + "\nAnswer: "
    result = _complete(prompt, req.max_new_tokens, req.temperature, 40)
    return {"message": {"role": "assistant", "content": result["text"]}, **result}


@app.get("/", response_class=HTMLResponse)
def index() -> str:
    return (Path(__file__).parent / "static" / "index.html").read_text(encoding="utf-8")
