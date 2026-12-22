from __future__ import annotations

import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Any, Literal

import httpx
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import JSONResponse, StreamingResponse

from shunt.config import BackendConfig, ShuntConfig, load_config
from shunt.metrics import (
    REQUEST_LATENCY_SECONDS,
    REQUESTS_TOTAL,
    TOKENS_TOTAL,
    TTFT_SECONDS,
    render_metrics,
)

SSE_HEADERS = {
    "Content-Type": "text/event-stream",
    "Cache-Control": "no-cache",
    "X-Accel-Buffering": "no",
}


@dataclass(slots=True)
class TokenUsage:
    prompt_tokens: int = 0
    completion_tokens: int = 0
    accounting: Literal["confirmed", "estimated"] = "estimated"


def build_http_client(config: ShuntConfig) -> httpx.AsyncClient:
    weak, strong = config.weak_backend, config.strong_backend
    limits = httpx.Limits(
        max_connections=max(weak.max_connections, strong.max_connections),
        max_keepalive_connections=max(
            weak.max_keepalive_connections, strong.max_keepalive_connections
        ),
    )
    timeout = httpx.Timeout(
        connect=max(weak.timeout_connect, strong.timeout_connect),
        read=max(weak.timeout_read, strong.timeout_read),
        write=max(weak.timeout_write, strong.timeout_write),
        pool=max(weak.timeout_pool, strong.timeout_pool),
    )
    return httpx.AsyncClient(limits=limits, timeout=timeout)


def build_upstream_headers(backend: BackendConfig) -> dict[str, str]:
    headers = {"Content-Type": "application/json"}
    if api_key := backend.resolve_api_key():
        headers["Authorization"] = f"Bearer {api_key}"
    return headers


def select_backend(config: ShuntConfig, payload: dict[str, Any]) -> BackendConfig:
    req_model = payload.get("model")
    if req_model == "strong":
        return config.strong_backend
    if req_model == "weak":
        return config.weak_backend
    return config.strong_backend if config.default_target == "strong" else config.weak_backend


def _estimate_tokens(text: str) -> int:
    return max(1, len(text) // 4) if text else 0 #bout 4 chars per token


def _extract_usage(payload: dict[str, Any], data: dict[str, Any]) -> TokenUsage:
    usage = data.get("usage")
    if isinstance(usage, dict):
        prompt = usage.get("prompt_tokens")
        completion = usage.get("completion_tokens")
        if isinstance(prompt, int) and isinstance(completion, int):
            return TokenUsage(
                prompt_tokens=prompt, completion_tokens=completion, accounting="confirmed"
            )

    prompt_text = " ".join(
        m["content"] for m in payload.get("messages", []) if isinstance(m.get("content"), str)
    )
    completion_text = ""
    choices = data.get("choices")
    if isinstance(choices, list) and choices and isinstance(choices[0], dict):
        msg = choices[0].get("message")
        if isinstance(msg, dict) and isinstance(msg.get("content"), str):
            completion_text = msg["content"]

    return TokenUsage(
        prompt_tokens=_estimate_tokens(prompt_text),
        completion_tokens=_estimate_tokens(completion_text),
        accounting="estimated",
    )


def _record_usage(backend: BackendConfig, usage: TokenUsage) -> None:
    TOKENS_TOTAL.labels(
        backend=backend.name,
        model=backend.model,
        direction="prompt",
        accounting=usage.accounting,
    ).inc(usage.prompt_tokens)
    TOKENS_TOTAL.labels(
        backend=backend.name,
        model=backend.model,
        direction="completion",
        accounting=usage.accounting,
    ).inc(usage.completion_tokens)


async def forward_non_streaming(
    client: httpx.AsyncClient,
    backend: BackendConfig,
    payload: dict[str, Any],
) -> Response:
    upstream_payload = {**payload, "model": backend.model}
    url = f"{backend.base_url.rstrip('/')}/chat/completions"
    start = time.perf_counter()

    try:
        resp = await client.post(
            url,
            json=upstream_payload,
            headers=build_upstream_headers(backend),
        )
    except httpx.HTTPError as exc:
        elapsed = time.perf_counter() - start
        REQUESTS_TOTAL.labels(
            backend=backend.name, model=backend.model, stream="false", status="502"
        ).inc()
        REQUEST_LATENCY_SECONDS.labels(backend=backend.name, stream="false").observe(elapsed)
        raise HTTPException(status_code=502, detail=str(exc)) from exc

    elapsed = time.perf_counter() - start
    REQUESTS_TOTAL.labels(
        backend=backend.name,
        model=backend.model,
        stream="false",
        status=str(resp.status_code),
    ).inc()
    REQUEST_LATENCY_SECONDS.labels(backend=backend.name, stream="false").observe(elapsed)

    if resp.status_code >= 400:
        return Response(
            content=resp.content,
            status_code=resp.status_code,
            media_type=resp.headers.get("content-type", "application/json"),
        )

    try:
        data = resp.json()
    except ValueError as exc:
        raise HTTPException(status_code=502, detail="Upstream returned invalid JSON.") from exc

    TTFT_SECONDS.labels(backend=backend.name, stream="false").observe(elapsed)
    _record_usage(backend, _extract_usage(payload, data))
    return JSONResponse(content=data, status_code=resp.status_code)


async def forward_streaming(
    client: httpx.AsyncClient,
    backend: BackendConfig,
    payload: dict[str, Any],
) -> StreamingResponse:
    # TODO: send(stream=True) before StreamingResponse, check status, yield SSE chunks,
    # parse usage incrementally, handle CancelledError + cleanup in finally
    raise NotImplementedError


def create_app(config: ShuntConfig | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        cfg = config or load_config()
        app.state.config = cfg
        app.state.http_client = build_http_client(cfg)
        try:
            yield
        finally:
            await app.state.http_client.aclose()

    app = FastAPI(title="shunt", version="0.1.0", lifespan=lifespan)

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/metrics")
    async def metrics() -> Response:
        body, content_type = render_metrics()
        return Response(content=body, media_type=content_type)

    @app.post("/v1/chat/completions")
    async def chat_completions(request: Request) -> Response:
        payload = await request.json()
        if not isinstance(payload, dict) or "messages" not in payload:
            raise HTTPException(status_code=400, detail="Request must include 'messages'.")

        cfg: ShuntConfig = request.app.state.config
        client: httpx.AsyncClient = request.app.state.http_client
        backend = select_backend(cfg, payload)

        if payload.get("stream", False):
            return await forward_streaming(client, backend, payload)
        return await forward_non_streaming(client, backend, payload)

    return app
