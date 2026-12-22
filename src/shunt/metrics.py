from __future__ import annotations

from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, Histogram, generate_latest

REQUESTS_TOTAL = Counter(
    "shunt_requests_total",
    "Total chat completion requests.",
    labelnames=["backend", "model", "stream", "status"],
)

REQUEST_LATENCY_SECONDS = Histogram(
    "shunt_request_latency_seconds",
    "End-to-end request latency (seconds).",
    labelnames=["backend", "stream"],
    buckets=(0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0, 60.0),
)

TTFT_SECONDS = Histogram(
    "shunt_ttft_seconds",
    "Time to first token/byte (seconds).",
    labelnames=["backend", "stream"],
    buckets=(0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0),
)

TOKENS_TOTAL = Counter(
    "shunt_tokens_total",
    "Token counts (confirmed vs estimated).",
    labelnames=["backend", "model", "direction", "accounting"],
)

ACTIVE_STREAMS = Gauge(
    "shunt_active_streams",
    "Active SSE streams.",
    labelnames=["backend"],
)

CLIENT_DISCONNECTS_TOTAL = Counter(
    "shunt_client_disconnects_total",
    "Streams cancelled by client disconnect.",
    labelnames=["backend"],
)


def render_metrics() -> tuple[bytes, str]:
    return generate_latest(), CONTENT_TYPE_LATEST
