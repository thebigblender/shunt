from __future__ import annotations

import asyncio

import httpx
import pytest
from fastapi import HTTPException

from shunt.config import BackendConfig, ShuntConfig
from shunt.metrics import (
    ACTIVE_STREAMS,
    CLIENT_DISCONNECTS_TOTAL,
    REQUESTS_TOTAL,
    TOKENS_TOTAL,
)
from shunt.proxy import create_app, forward_non_streaming, forward_streaming
from tests.mock_upstream import MockUpstream


def _make_config() -> ShuntConfig:
    weak = BackendConfig(
        name="test-weak",
        base_url="http://weak.local/v1",
        model="qwen2.5:1.5b",
    )
    strong = BackendConfig(
        name="test-strong",
        base_url="http://strong.local/v1",
        model="llama-3.3-70b-versatile",
    )
    return ShuntConfig(weak_backend=weak, strong_backend=strong)


def _counter_value(metric, **labels: str) -> float:
    return metric.labels(**labels)._value.get()


@pytest.fixture
def cfg() -> ShuntConfig:
    return _make_config()


@pytest.fixture
def upstream() -> MockUpstream:
    return MockUpstream()


async def test_health_and_metrics(cfg: ShuntConfig) -> None:
    app = create_app(cfg)
    transport = httpx.ASGITransport(app=app)
    async with app.router.lifespan_context(app), httpx.AsyncClient(
        transport=transport, base_url="http://test"
    ) as client:
        r_health = await client.get("/health")
        assert r_health.status_code == 200
        assert r_health.json() == {"status": "ok"}

        r_metrics = await client.get("/metrics")
        assert r_metrics.status_code == 200
        assert "shunt_requests_total" in r_metrics.text


async def test_non_streaming_confirmed_usage(cfg: ShuntConfig, upstream: MockUpstream) -> None:
    backend = cfg.weak_backend
    before_req = _counter_value(
        REQUESTS_TOTAL, backend=backend.name, model=backend.model, stream="false", status="200"
    )
    before_tok = _counter_value(
        TOKENS_TOTAL,
        backend=backend.name,
        model=backend.model,
        direction="completion",
        accounting="confirmed",
    )

    payload = {"model": "weak", "messages": [{"role": "user", "content": "hi"}]}
    async with httpx.AsyncClient(transport=upstream) as client:
        resp = await forward_non_streaming(client, backend, payload)

    assert resp.status_code == 200
    assert upstream.last_request_body is not None
    assert upstream.last_request_body["model"] == "qwen2.5:1.5b"
    assert payload["model"] == "weak"
    assert (
        _counter_value(
            REQUESTS_TOTAL, backend=backend.name, model=backend.model, stream="false", status="200"
        )
        == before_req + 1
    )
    assert (
        _counter_value(
            TOKENS_TOTAL,
            backend=backend.name,
            model=backend.model,
            direction="completion",
            accounting="confirmed",
        )
        == before_tok + 3
    )


async def test_non_streaming_estimated_usage(cfg: ShuntConfig, upstream: MockUpstream) -> None:
    upstream.include_usage = False
    backend = cfg.weak_backend
    before_est = _counter_value(
        TOKENS_TOTAL,
        backend=backend.name,
        model=backend.model,
        direction="completion",
        accounting="estimated",
    )

    payload = {"model": "weak", "messages": [{"role": "user", "content": "hello world"}]}
    async with httpx.AsyncClient(transport=upstream) as client:
        resp = await forward_non_streaming(client, backend, payload)

    assert resp.status_code == 200
    assert (
        _counter_value(
            TOKENS_TOTAL,
            backend=backend.name,
            model=backend.model,
            direction="completion",
            accounting="estimated",
        )
        > before_est
    )


async def test_non_streaming_error_and_connect_fail(
    cfg: ShuntConfig, upstream: MockUpstream
) -> None:
    backend = cfg.weak_backend
    upstream.status_code = 429
    async with httpx.AsyncClient(transport=upstream) as client:
        resp = await forward_non_streaming(
            client, backend, {"messages": [{"role": "user", "content": "hi"}]}
        )
    assert resp.status_code == 429

    upstream.status_code = 200
    upstream.mode = "connect_error"
    async with httpx.AsyncClient(transport=upstream) as client:
        with pytest.raises(HTTPException) as exc:
            await forward_non_streaming(
                client, backend, {"messages": [{"role": "user", "content": "hi"}]}
            )
    assert exc.value.status_code == 502


async def test_streaming_confirmed_and_split_chunk(
    cfg: ShuntConfig, upstream: MockUpstream
) -> None:
    backend = cfg.weak_backend
    before_tok = _counter_value(
        TOKENS_TOTAL,
        backend=backend.name,
        model=backend.model,
        direction="completion",
        accounting="confirmed",
    )

    payload = {"model": "weak", "stream": True, "messages": [{"role": "user", "content": "hi"}]}
    async with httpx.AsyncClient(transport=upstream) as client:
        resp = await forward_streaming(client, backend, payload)
        chunks = [chunk async for chunk in resp.body_iterator]

    body = b"".join(chunks).decode("utf-8")
    assert "Hello " in body
    assert "world" in body
    assert "[DONE]" in body
    assert upstream.last_stream is not None and upstream.last_stream.closed
    assert ACTIVE_STREAMS.labels(backend=backend.name)._value.get() == 0
    assert (
        _counter_value(
            TOKENS_TOTAL,
            backend=backend.name,
            model=backend.model,
            direction="completion",
            accounting="confirmed",
        )
        == before_tok + 2
    )


async def test_streaming_error_before_200(cfg: ShuntConfig, upstream: MockUpstream) -> None:
    backend = cfg.weak_backend
    upstream.status_code = 429
    async with httpx.AsyncClient(transport=upstream) as client:
        resp = await forward_streaming(
            client,
            backend,
            {"stream": True, "messages": [{"role": "user", "content": "hi"}]},
        )

    assert resp.status_code == 429
    assert upstream.last_stream is not None and upstream.last_stream.closed


async def test_streaming_cancelled_cleans_up(cfg: ShuntConfig, upstream: MockUpstream) -> None:
    backend = cfg.weak_backend
    upstream.include_usage = False
    before_disc = _counter_value(CLIENT_DISCONNECTS_TOTAL, backend=backend.name)
    before_est = _counter_value(
        TOKENS_TOTAL,
        backend=backend.name,
        model=backend.model,
        direction="completion",
        accounting="estimated",
    )

    async with httpx.AsyncClient(transport=upstream) as client:
        resp = await forward_streaming(
            client,
            backend,
            {"stream": True, "messages": [{"role": "user", "content": "hi"}]},
        )
        agen = resp.body_iterator.__aiter__()
        first = await agen.__anext__()
        assert b"Hello " in first
        with pytest.raises(asyncio.CancelledError):
            await agen.athrow(asyncio.CancelledError())

    assert upstream.last_stream is not None and upstream.last_stream.closed
    assert ACTIVE_STREAMS.labels(backend=backend.name)._value.get() == 0
    assert _counter_value(CLIENT_DISCONNECTS_TOTAL, backend=backend.name) == before_disc + 1
    assert (
        _counter_value(
            TOKENS_TOTAL,
            backend=backend.name,
            model=backend.model,
            direction="completion",
            accounting="estimated",
        )
        > before_est
    )
