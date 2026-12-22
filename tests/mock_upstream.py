from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from typing import Any

import httpx


class MockByteStream(httpx.AsyncByteStream):
    def __init__(self, chunks: list[bytes], delay: float = 0.0) -> None:
        self._chunks = chunks
        self._delay = delay
        self.closed = False

    async def __aiter__(self) -> AsyncIterator[bytes]:
        for chunk in self._chunks:
            if self._delay:
                await asyncio.sleep(self._delay)
            yield chunk

    async def aclose(self) -> None:
        self.closed = True


class MockUpstream(httpx.AsyncBaseTransport):
    def __init__(self) -> None:
        self.last_request_body: dict[str, Any] | None = None
        self.last_stream: MockByteStream | None = None
        self.mode: str = "ok"
        self.status_code: int = 200
        self.include_usage: bool = True
        self.chunk_delay: float = 0.0

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        if request.content:
            self.last_request_body = json.loads(request.content.decode("utf-8"))

        if self.mode == "connect_error":
            raise httpx.ConnectError("upstream down", request=request)

        if self.status_code >= 400:
            stream = MockByteStream([b'{"error": "rate limited"}'])
            self.last_stream = stream
            return httpx.Response(
                status_code=self.status_code,
                headers={"content-type": "application/json"},
                stream=stream,
                request=request,
            )

        if self.last_request_body and self.last_request_body.get("stream"):
            return self._stream_response(request)

        return self._json_response(request)

    def _json_response(self, request: httpx.Request) -> httpx.Response:
        body: dict[str, Any] = {
            "id": "chatcmpl-test",
            "model": (self.last_request_body or {}).get("model", "mock"),
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": "Hello world!"},
                    "finish_reason": "stop",
                }
            ],
        }
        if self.include_usage:
            body["usage"] = {"prompt_tokens": 5, "completion_tokens": 3, "total_tokens": 8}
        return httpx.Response(status_code=200, json=body, request=request)

    def _stream_response(self, request: httpx.Request) -> httpx.Response:
        c1 = json.dumps({"choices": [{"delta": {"content": "Hello "}}]})
        c2 = json.dumps({"choices": [{"delta": {"content": "world"}}]})
        raw_line_1 = f"data: {c1}\n\n".encode()
        raw_line_2 = f"data: {c2}\n\n".encode()

        # Split raw_line_2 mid-JSON to test incremental line buffering.
        mid = len(raw_line_2) // 2
        chunks = [raw_line_1, raw_line_2[:mid], raw_line_2[mid:]]

        if self.include_usage:
            usage_line = json.dumps(
                {"choices": [], "usage": {"prompt_tokens": 6, "completion_tokens": 2}}
            )
            chunks.append(f"data: {usage_line}\n\n".encode())

        chunks.append(b"data: [DONE]\n\n")
        stream = MockByteStream(chunks, delay=self.chunk_delay)
        self.last_stream = stream
        return httpx.Response(
            status_code=200,
            headers={"content-type": "text/event-stream"},
            stream=stream,
            request=request,
        )
