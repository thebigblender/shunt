from __future__ import annotations

import time
from dataclasses import dataclass, field

import httpx
from prometheus_client.parser import text_string_to_metric_families
from rich.console import Console
from rich.live import Live
from rich.table import Table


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

    def _get(backend: str) -> BackendStats:
        return stats.setdefault(backend, BackendStats())

    for family in text_string_to_metric_families(raw):
        for sample in family.samples:
            backend = sample.labels.get("backend")
            if not backend:
                continue
            row = _get(backend)
            if sample.name == "shunt_requests_total":
                count = int(sample.value)
                row.requests += count
                if sample.labels.get("status", "200") != "200":
                    row.errors += count
            elif sample.name == "shunt_active_streams":
                row.active_streams = int(sample.value)
            elif sample.name == "shunt_client_disconnects_total":
                row.disconnects += int(sample.value)
            elif sample.name == "shunt_tokens_total":
                if sample.labels.get("accounting") == "confirmed":
                    row.confirmed_tokens += int(sample.value)
                else:
                    row.estimated_tokens += int(sample.value)

    return stats


def build_table(url: str, stats: dict[str, BackendStats], error: str | None = None) -> Table:
    title = f"shunt top  ({url})"
    if error:
        title = f"{title}  [red]error: {error}[/red]"
    table = Table(title=title)
    table.add_column("Backend")
    table.add_column("Requests", justify="right")
    table.add_column("Errors", justify="right")
    table.add_column("Active Streams", justify="right")
    table.add_column("Disconnects", justify="right")
    table.add_column("Confirmed Tokens", justify="right")
    table.add_column("Estimated Tokens", justify="right")

    if not stats:
        table.add_row("-", "0", "0", "0", "0", "0", "0")
        return table

    for name in sorted(stats):
        row = stats[name]
        table.add_row(
            name,
            str(row.requests),
            str(row.errors),
            str(row.active_streams),
            str(row.disconnects),
            str(row.confirmed_tokens),
            str(row.estimated_tokens),
        )
    return table


@dataclass
class _TopState:
    stats: dict[str, BackendStats] = field(default_factory=dict)
    error: str | None = None


def run_top(url: str = "http://127.0.0.1:8000", interval: float = 1.0) -> None:
    metrics_url = f"{url.rstrip('/')}/metrics"
    console = Console()
    state = _TopState()

    with (
        httpx.Client(timeout=2.0) as client,
        Live(build_table(url, state.stats), console=console, refresh_per_second=4) as live,
    ):
        while True:
            try:
                resp = client.get(metrics_url)
                resp.raise_for_status()
                state.stats = parse_metrics(resp.text)
                state.error = None
            except httpx.HTTPError as exc:
                state.error = str(exc)
            live.update(build_table(url, state.stats, state.error))
            time.sleep(interval)
