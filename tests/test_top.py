from __future__ import annotations

from shunt.metrics import (
    ACTIVE_STREAMS,
    CLIENT_DISCONNECTS_TOTAL,
    REQUESTS_TOTAL,
    TOKENS_TOTAL,
    render_metrics,
)
from shunt.top import build_table, parse_metrics


def test_parse_metrics_and_build_table() -> None:
    REQUESTS_TOTAL.labels(backend="top-test", model="m1", stream="false", status="200").inc(2)
    REQUESTS_TOTAL.labels(backend="top-test", model="m1", stream="false", status="429").inc(1)
    ACTIVE_STREAMS.labels(backend="top-test").set(3)
    CLIENT_DISCONNECTS_TOTAL.labels(backend="top-test").inc(1)
    TOKENS_TOTAL.labels(
        backend="top-test", model="m1", direction="completion", accounting="confirmed"
    ).inc(10)
    TOKENS_TOTAL.labels(
        backend="top-test", model="m1", direction="completion", accounting="estimated"
    ).inc(4)

    raw, _ = render_metrics()
    stats = parse_metrics(raw.decode("utf-8"))
    row = stats["top-test"]
    assert row.requests == 3
    assert row.errors == 1
    assert row.active_streams == 3
    assert row.disconnects == 1
    assert row.confirmed_tokens == 10
    assert row.estimated_tokens == 4

    table = build_table("http://127.0.0.1:8000", stats)
    assert table.row_count == len(stats)
