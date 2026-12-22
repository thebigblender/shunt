from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer
import uvicorn

from shunt.config import load_config
from shunt.proxy import create_app
from shunt.top import run_top

app = typer.Typer(no_args_is_help=True)


@app.command()
def serve(
    config: Annotated[
        Path | None, typer.Option("--config", "-c", help="Path to shunt.yaml")
    ] = None,
    host: Annotated[str | None, typer.Option("--host", help="Bind host override")] = None,
    port: Annotated[int | None, typer.Option("--port", help="Bind port override")] = None,
) -> None:
    cfg = load_config(config)
    bind_host = host or cfg.server.host
    bind_port = port or cfg.server.port
    uvicorn.run(create_app(cfg), host=bind_host, port=bind_port)


@app.command()
def top(
    url: Annotated[str, typer.Option("--url", help="Proxy base URL")] = "http://127.0.0.1:8000",
    interval: Annotated[
        float, typer.Option("--interval", help="Refresh interval in seconds")
    ] = 1.0,
) -> None:
    run_top(url=url, interval=interval)


@app.command()
def bench() -> None:
    typer.echo("Benchmarks will be added in Milestone 5.")
