"""Command line: python -m gmq.cli {instances,run,analyze,license}"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from . import ROOT


def _load_dotenv():
    try:
        from dotenv import load_dotenv
        load_dotenv(ROOT / ".env")
    except ImportError:
        pass


def main(argv=None):
    ap = argparse.ArgumentParser(prog="gmq")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("instances", "run", "analyze"):
        sp = sub.add_parser(name)
        sp.add_argument("--config", default=None, help="YAML merged over config/default.yaml")
        sp.add_argument("--out", default=str(ROOT / "results"), help="results directory")
    sub.choices["run"].add_argument("--jobs", type=int, default=1, help="instances to run in parallel")
    sub.choices["analyze"].add_argument("--outputs", default=None, help="where figures and tables go (default: <out>/../outputs)")
    sub.add_parser("license")
    a = ap.parse_args(argv)
    _load_dotenv()

    if a.cmd == "license":
        from .oracle import test_license
        info = test_license()
        for k, v in info.items():
            print(f"{k}: {v}")
        return 0 if info["ok"] else 1

    from .config import config_hash, load_config
    cfg = load_config(a.config)
    if a.cmd == "instances":
        from .analysis import instance_table
        print(instance_table(cfg).to_string(index=False))
    elif a.cmd == "run":
        from .runner import run
        t0 = time.time()
        print(f"config hash {config_hash(cfg)} -> {a.out}")
        run(cfg, a.out, a.jobs, lambda d, n, msg: print(f"[{time.time() - t0:7.1f}s] {d}/{n} {msg}", flush=True))
    elif a.cmd == "analyze":
        from .analysis import make_outputs
        out = Path(a.outputs) if a.outputs else Path(a.out).resolve().parent / "outputs"
        for p in make_outputs(a.out, out, cfg):
            print(p)
    return 0


if __name__ == "__main__":
    sys.exit(main())
