from __future__ import annotations

import asyncio
import json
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
    ACTIVE_STREAMS,
    CLIENT_DISCONNECTS_TOTAL,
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


def _prompt_text(payload: dict[str, Any]) -> str:
    return " ".join(
        m["content"] for m in payload.get("messages", []) if isinstance(m.get("content"), str)
    )


def _extract_usage(payload: dict[str, Any], data: dict[str, Any]) -> TokenUsage:
    usage = data.get("usage")
    if isinstance(usage, dict):
        prompt = usage.get("prompt_tokens")
        completion = usage.get("completion_tokens")
        if isinstance(prompt, int) and isinstance(completion, int):
            return TokenUsage(
                prompt_tokens=prompt, completion_tokens=completion, accounting="confirmed"
            )

    completion_text = ""
    choices = data.get("choices")
    if isinstance(choices, list) and choices and isinstance(choices[0], dict):
        msg = choices[0].get("message")
        if isinstance(msg, dict) and isinstance(msg.get("content"), str):
            completion_text = msg["content"]

    return TokenUsage(
        prompt_tokens=_estimate_tokens(_prompt_text(payload)),
        completion_tokens=_estimate_tokens(completion_text),
        accounting="estimated",
    )


def _parse_sse_line(line: str) -> dict[str, Any] | None:
    line = line.rstrip("\r")
    if not line.startswith("data:"):
        return None
    raw = line[5:].strip()
    if not raw or raw == "[DONE]":
        return None
    try:
        parsed = json.loads(raw)
    except ValueError:
        return None
    return parsed if isinstance(parsed, dict) else None


def _extract_delta_content(event: dict[str, Any]) -> str:
    choices = event.get("choices")
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
        return ""
    delta = choices[0].get("delta")
    if isinstance(delta, dict) and isinstance(delta.get("content"), str):
        return delta["content"]
    return ""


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
) -> Response:
    upstream_payload = {**payload, "model": backend.model}
    upstream_payload.setdefault("stream_options", {"include_usage": True})
    url = f"{backend.base_url.rstrip('/')}/chat/completions"
    start = time.perf_counter()

    req = client.build_request(
        "POST",
        url,
        json=upstream_payload,
        headers=build_upstream_headers(backend),
    )
    try:
        resp = await client.send(req, stream=True)
    except httpx.HTTPError as exc:
        elapsed = time.perf_counter() - start
        REQUESTS_TOTAL.labels(
            backend=backend.name, model=backend.model, stream="true", status="502"
        ).inc()
        REQUEST_LATENCY_SECONDS.labels(backend=backend.name, stream="true").observe(elapsed)
        raise HTTPException(status_code=502, detail=str(exc)) from exc

    if resp.status_code >= 400:
        try:
            error_body = await resp.aread()
            content_type = resp.headers.get("content-type", "application/json")
        finally:
            await resp.aclose()
        elapsed = time.perf_counter() - start
        REQUESTS_TOTAL.labels(
            backend=backend.name,
            model=backend.model,
            stream="true",
            status=str(resp.status_code),
        ).inc()
        REQUEST_LATENCY_SECONDS.labels(backend=backend.name, stream="true").observe(elapsed)
        return Response(
            content=error_body, status_code=resp.status_code, media_type=content_type
        )

    def _consume_line(line: str, completion_parts: list[str]) -> TokenUsage | None:
        event = _parse_sse_line(line)
        if not event:
            return None
        usage = event.get("usage")
        if isinstance(usage, dict):
            prompt = usage.get("prompt_tokens")
            completion = usage.get("completion_tokens")
            if isinstance(prompt, int) and isinstance(completion, int):
                return TokenUsage(
                    prompt_tokens=prompt, completion_tokens=completion, accounting="confirmed"
                )
        if delta_text := _extract_delta_content(event):
            completion_parts.append(delta_text)
        return None

    async def _event_stream() -> AsyncIterator[bytes]:
        ACTIVE_STREAMS.labels(backend=backend.name).inc()
        first_chunk = True
        buffer = ""
        completion_parts: list[str] = []
        confirmed_usage: TokenUsage | None = None
        status = str(resp.status_code)

        try:
            async for chunk in resp.aiter_bytes():
                if not chunk:
                    continue
                if first_chunk:
                    TTFT_SECONDS.labels(backend=backend.name, stream="true").observe(
                        time.perf_counter() - start
                    )
                    first_chunk = False
                buffer += chunk.decode("utf-8", errors="replace")
                while "\n" in buffer:
                    line, buffer = buffer.split("\n", 1)
                    if parsed_usage := _consume_line(line, completion_parts):
                        confirmed_usage = parsed_usage
                yield chunk
            if buffer and (parsed_usage := _consume_line(buffer, completion_parts)):
                confirmed_usage = parsed_usage
        except asyncio.CancelledError:
            status = "cancelled"
            CLIENT_DISCONNECTS_TOTAL.labels(backend=backend.name).inc()
            raise
        except httpx.HTTPError:
            status = "stream_error"
            raise
        finally:
            ACTIVE_STREAMS.labels(backend=backend.name).dec()
            await resp.aclose()
            elapsed = time.perf_counter() - start
            REQUESTS_TOTAL.labels(
                backend=backend.name,
                model=backend.model,
                stream="true",
                status=status,
            ).inc()
            REQUEST_LATENCY_SECONDS.labels(backend=backend.name, stream="true").observe(elapsed)
            final_usage = confirmed_usage or TokenUsage(
                prompt_tokens=_estimate_tokens(_prompt_text(payload)),
                completion_tokens=_estimate_tokens("".join(completion_parts)),
                accounting="estimated",
            )
            _record_usage(backend, final_usage)

    return StreamingResponse(_event_stream(), headers=SSE_HEADERS)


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
