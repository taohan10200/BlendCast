#!/usr/bin/env python3
"""
Unified internal LLM proxy server (llm_api + llm_server merged version)

start: 
    python llm_server.py [--port 18080] [--host 0.0.0.0] [--log-level debug]

Access: 
    curl http://localhost:18080/v1/models
    curl http://localhost:18080/v1/chat/completions \
        -H "Content-Type: application/json" \
        -d '{"model":"minimax2.5","messages":[{"role":"user","content":"Hello"}]}'
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import logging
import time
import traceback
from typing import Any, Optional, Union

import httpx
import openai
import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel

# ── logging ─────────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.DEBUG,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("llm_server")

# ── model configuration ──────────────────────────────────────────────────────────────────
MODELS: dict[str, dict] = {
    "minimax2.5": {
        "base_url": os.environ.get("AGENTCAST_LLM_BASE_URL", "http://localhost:8000/v1"),
        "model":    "minimax2.5",
        "vision":   False,
    },
    "glm-5": {
        "base_url": os.environ.get("AGENTCAST_LLM_BASE_URL", "http://localhost:8000/v1"),
        "model":    "glm-5",
        "vision":   False,
    },
    "deepseek-v3.2": {
        "base_url": os.environ.get("AGENTCAST_LLM_BASE_URL", "http://localhost:8000/v1"),
        "model":    "deepseek-v3.2",
        "vision":   False,
    },
    "kimi-k2.5": {
        "base_url": os.environ.get("AGENTCAST_LLM_BASE_URL", "http://localhost:8000/v1"),
        "model":    "kimi-k2.5",
        "vision":   True,
    },
    "qwen3.5-397b": {
        "base_url": os.environ.get("AGENTCAST_LLM_BASE_URL", "http://localhost:8000/v1"),
        "model":    "qwen3.5-397b",
        "vision":   True,
    },
    "intern-s1": {
        "base_url": os.environ.get("AGENTCAST_LLM_BASE_URL", "http://localhost:8000/v1"),
        "model":    "intern-s1",
        "vision":   True,
    },
    "intern-s1-pro": {
        "base_url": os.environ.get("AGENTCAST_LLM_BASE_URL", "http://localhost:8000/v1"),
        "model":    "intern-s1-pro",
        "vision":   True,
    },
}

# per-model request timeout (seconds).large models plus vision content require longer time.
MODEL_TIMEOUT: dict[str, float] = {
    "qwen3.5-397b":  600.0,
    "kimi-k2.5":     600.0,
    "minimax2.5":    600.0,
    "glm-5":         600.0,
    "deepseek-v3.2": 300.0,
    "intern-s1":     300.0,
    "intern-s1-pro": 300.0,
}


def get_client(model_name: str) -> tuple[openai.OpenAI, str]:
    """Return (OpenAI client, model_id) , client has the correct base_url and timeout."""
    cfg = MODELS[model_name]
    timeout = MODEL_TIMEOUT.get(model_name, 300.0)
    http_client = httpx.Client(timeout=timeout)
    client = openai.OpenAI(
        base_url=cfg["base_url"],
        api_key=os.environ.get("AGENTCAST_LLM_API_KEY", "not-set"),
        http_client=http_client,
    )
    return client, cfg["model"]


# ── FastAPI app ───────────────────────────────────────────────────────────────
app = FastAPI(title="internal LLM proxy", version="2.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# global exception handler — prints full traceback , for debugging
@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    tb = traceback.format_exc()
    logger.error("Unhandled exception on %s %s\n%s", request.method, request.url.path, tb)
    return JSONResponse(
        status_code=500,
        content={"detail": str(exc), "traceback": tb},
    )


# ── Pydantic model ─────────────────────────────────────────────────────────────
class Message(BaseModel):
    role: str
    content: Union[str, list]   # str = text; list = multimodal (vision)


class ChatCompletionRequest(BaseModel):
    model: str
    messages: list[Message]
    stream: bool = False
    temperature: Optional[float] = None
    max_tokens: Optional[int] = None
    enable_thinking: Optional[bool] = None   # reasoning-model switch (kimi-k2.5 etc.)


# ── routes ──────────────────────────────────────────────────────────────────────
@app.get("/")
def root():
    return {"status": "ok", "models": list(MODELS.keys())}


@app.get("/v1/models")
def list_models():
    return {
        "object": "list",
        "data": [
            {
                "id":       name,
                "object":   "model",
                "created":  int(time.time()),
                "owned_by": "internal",
                "vision":   cfg["vision"],
            }
            for name, cfg in MODELS.items()
        ],
    }


@app.post("/v1/chat/completions")
async def chat_completions(req: ChatCompletionRequest):
    if req.model not in MODELS:
        raise HTTPException(
            status_code=404,
            detail=f"model '{req.model}' does not exist , available: {list(MODELS.keys())}",
        )

    model_cfg = MODELS[req.model]
    has_vision_content = any(isinstance(m.content, list) for m in req.messages)

    if has_vision_content and not model_cfg["vision"]:
        logger.warning(
            "model %s does not support vision , but received image content; will automatically extract text content and continue.",
            req.model,
        )
        # fallback: join text items in list content into a plain string
        def _strip_to_text(content: Any) -> str:
            if isinstance(content, str):
                return content
            return " ".join(
                block.get("text", "") for block in content
                if isinstance(block, dict) and block.get("type") == "text"
            )
        messages = [{"role": m.role, "content": _strip_to_text(m.content)} for m in req.messages]
    else:
        messages = [{"role": m.role, "content": m.content} for m in req.messages]

    # estimate payload size , useful for diagnosing oversized requests
    payload_kb = len(json.dumps(messages, ensure_ascii=False)) / 1024
    logger.info(
        "→ %s  vision=%s  msgs=%d  payload=%.0f KB",
        req.model, has_vision_content, len(messages), payload_kb,
    )

    client, model_id = get_client(req.model)
    kwargs: dict = {"model": model_id, "messages": messages}
    if req.temperature is not None:
        kwargs["temperature"] = req.temperature
    if req.max_tokens is not None:
        kwargs["max_tokens"] = req.max_tokens
    if req.enable_thinking is not None:
        kwargs["extra_body"] = {"enable_thinking": req.enable_thinking}

    try:
        if req.stream:
            return StreamingResponse(
                _stream(client, kwargs, req.model),
                media_type="text/event-stream",
            )

        t0 = time.time()
        resp = await asyncio.to_thread(client.chat.completions.create, **kwargs)
        elapsed = time.time() - t0
        logger.info("← %s  OK  %.1fs", req.model, elapsed)

        result = resp.model_dump()
        result["model"] = req.model
        return result

    except openai.APIStatusError as e:
        # backend model service returned an HTTP error — record the full response body
        logger.error(
            "backend API error  model=%s  status=%s  body=%s",
            req.model, e.status_code, e.response.text[:2000],
        )
        traceback.print_exc()
        raise HTTPException(
            status_code=e.status_code,
            detail={
                "backend_status": e.status_code,
                "backend_body":   e.response.text[:2000],
                "message":        str(e),
            },
        )

    except openai.APIConnectionError as e:
        logger.error("failed to connect to backend  model=%s  error=%s", req.model, e)
        traceback.print_exc()
        raise HTTPException(status_code=502, detail=f"Cannot connect to backend: {e}")

    except openai.APITimeoutError as e:
        timeout = MODEL_TIMEOUT.get(req.model, 300)
        logger.error("request timed out  model=%s  timeout=%.0fs", req.model, timeout)
        raise HTTPException(status_code=504, detail=f"backend timed out ({timeout}s): {e}")

    except Exception as e:
        logger.error("unknownError  model=%s\n%s", req.model, traceback.format_exc())
        raise HTTPException(status_code=500, detail=str(e))


async def _stream(client: openai.OpenAI, kwargs: dict, model_name: str):
    try:
        kwargs["stream"] = True
        stream = await asyncio.to_thread(client.chat.completions.create, **kwargs)
        for chunk in stream:
            d = chunk.model_dump()
            d["model"] = model_name
            yield f"data: {json.dumps(d, ensure_ascii=False)}\n\n"
        yield "data: [DONE]\n\n"
    except Exception as e:
        logger.error("streaming error  model=%s\n%s", model_name, traceback.format_exc())
        yield f"data: {json.dumps({'error': str(e)})}\n\n"


# ── start ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="internal LLM proxyserver")
    parser.add_argument("--host",      default="0.0.0.0")
    parser.add_argument("--port",      type=int, default=18080)
    parser.add_argument("--log-level", default="info",
                        choices=["debug", "info", "warning", "error"])
    args = parser.parse_args()

    logging.getLogger().setLevel(args.log_level.upper())

    print(f"\n🚀  LLM proxy service started: http://localhost:18080")
    print(f"    availablemodel: {', '.join(MODELS.keys())}")
    print(f"    log level: {args.log_level}\n")

    uvicorn.run(app, host=args.host, port=args.port, log_level=args.log_level)
