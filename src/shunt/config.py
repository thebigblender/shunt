from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field


class BackendConfig(BaseModel):
    name: str
    base_url: str
    model: str
    api_key_env: str | None = None
    timeout_connect: float = Field(default=5.0, gt=0)
    timeout_read: float = Field(default=60.0, gt=0)
    timeout_write: float = Field(default=10.0, gt=0)
    timeout_pool: float = Field(default=5.0, gt=0)
    max_connections: int = Field(default=100, ge=1)
    max_keepalive_connections: int = Field(default=20, ge=0)

    def resolve_api_key(self) -> str | None:
        if not self.api_key_env:
            return None
        return os.environ.get(self.api_key_env)


class ServerConfig(BaseModel):
    host: str = "127.0.0.1"
    port: int = Field(default=8000, ge=1, le=65535)


class ShuntConfig(BaseModel):
    server: ServerConfig = Field(default_factory=ServerConfig)
    default_target: Literal["weak", "strong"] = "weak"
    weak_backend: BackendConfig
    strong_backend: BackendConfig


def load_config(path: str | Path | None = None) -> ShuntConfig:
    resolved = path or os.environ.get("SHUNT_CONFIG") or "shunt.yaml"
    config_path = Path(resolved)
    if not config_path.exists():
        raise FileNotFoundError(
            f"Config file not found: {config_path}. "
            "Copy shunt.example.yaml to shunt.yaml or set SHUNT_CONFIG."
        )
    with config_path.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}
    return ShuntConfig.model_validate(raw)
