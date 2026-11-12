"""Configuration loading, merging and hashing."""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

import yaml

from . import ROOT

DEFAULT_PATH = ROOT / "config" / "default.yaml"


def _merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def load_config(path: str | Path | None = None, overrides: dict | None = None) -> dict:
    cfg = yaml.safe_load(DEFAULT_PATH.read_text())
    if path is not None and Path(path).resolve() != DEFAULT_PATH.resolve():
        cfg = _merge(cfg, yaml.safe_load(Path(path).read_text()))
    return _merge(cfg, overrides or {})


def config_hash(cfg: dict) -> str:
    """Hash of everything that determines results. Credentials never enter a config."""
    return hashlib.sha256(json.dumps(cfg, sort_keys=True, default=str).encode()).hexdigest()[:12]
