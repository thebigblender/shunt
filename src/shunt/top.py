from __future__ import annotations

import time
from dataclasses import dataclass

import httpx
from prometheus_client.parser import text_string_to_metric_families
from rich.console import Console
from rich.live import Live
from rich.table import Table

COLUMNS = (
    "Backend",
    "Requests",
    "Errors",
    "Active Streams",
    "Disconnects",
    "Confirmed Tokens",
    "Estimated Tokens",
)


@dataclass
class BackendStats:
    requests: int = 0
    errors: int = 0
    active_streams: int = 0
    disconnects: int = 0
    confirmed_tokens: int = 0
    estimated_tokens: int = 0


def parse_metrics(raw: str) -> dict[str, BackendStats]:
    stats: dict[str, BackendStats] = {}
    for family in text_string_to_metric_families(raw):
        for sample in family.samples:
            backend = sample.labels.get("backend")
            if not backend:
                continue
            row = stats.setdefault(backend, BackendStats())
            value = int(sample.value)
            if sample.name == "shunt_requests_total":
                row.requests += value
                if sample.labels.get("status", "200") != "200":
                    row.errors += value
            elif sample.name == "shunt_active_streams":
                row.active_streams = value
            elif sample.name == "shunt_client_disconnects_total":
                row.disconnects += value
            elif sample.name == "shunt_tokens_total":
                if sample.labels.get("accounting") == "confirmed":
                    row.confirmed_tokens += value
                else:
                    row.estimated_tokens += value
    return stats


def build_table(url: str, stats: dict[str, BackendStats], error: str | None = None) -> Table:
    title = f"shunt top  ({url})" + (f"  [red]error: {error}[/red]" if error else "")
    table = Table(title=title)
    for col in COLUMNS:
        table.add_column(col, justify="left" if col == "Backend" else "right")

    if not stats:
        table.add_row("-", "0", "0", "0", "0", "0", "0")
        return table

    for name in sorted(stats):
        r = stats[name]
        table.add_row(
            name,
            str(r.requests),
            str(r.errors),
            str(r.active_streams),
            str(r.disconnects),
            str(r.confirmed_tokens),
            str(r.estimated_tokens),
        )
    return table


def run_top(url: str = "http://127.0.0.1:8000", interval: float = 1.0) -> None:
    metrics_url = f"{url.rstrip('/')}/metrics"
    stats: dict[str, BackendStats] = {}
    error: str | None = None

    with (
        httpx.Client(timeout=2.0) as client,
        Live(build_table(url, stats), console=Console(), refresh_per_second=4) as live,
    ):
        while True:
            try:
                resp = client.get(metrics_url)
                resp.raise_for_status()
                stats, error = parse_metrics(resp.text), None
            except httpx.HTTPError as exc:
                error = str(exc)
            live.update(build_table(url, stats, error))
            time.sleep(interval)
