"""Credential handling for the dashboard.

Rules: password-type inputs; values live in session memory unless the user ticks "remember on
this machine"; then they go to gmqaoa_graver/.env, and `.env` is put in .gitignore *before* the
file is created. Values reach Gurobi as environment parameters only (see oracle.make_env). They
are never written to results, config hashes, logs or on-screen error text.
"""
from __future__ import annotations

import os
from pathlib import Path

from . import ROOT
from .oracle import WLS_KEYS, reset_env

ENV_FILE = ROOT / ".env"
GITIGNORE = ROOT / ".gitignore"
ALL_KEYS = WLS_KEYS + ("GRB_LICENSE_FILE",)


def ensure_ignored() -> None:
    lines = GITIGNORE.read_text().splitlines() if GITIGNORE.exists() else []
    if ".env" not in [ln.strip() for ln in lines]:
        GITIGNORE.write_text("\n".join(lines + [".env"]) + "\n")


def read_saved() -> dict:
    if not ENV_FILE.exists():
        return {}
    from dotenv import dotenv_values
    return {k: v for k, v in dotenv_values(ENV_FILE).items() if k in ALL_KEYS and v}


def save(creds: dict) -> None:
    ensure_ignored()                                   # before the file exists
    fd = os.open(ENV_FILE, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as f:
        for k in ALL_KEYS:
            if creds.get(k):
                f.write(f'{k}="{creds[k]}"\n')


def forget() -> None:
    if ENV_FILE.exists():
        ENV_FILE.unlink()


def apply(creds: dict) -> None:
    """Make `creds` the active license choice for this process (empty dict = shipped license)."""
    for k in ALL_KEYS:
        os.environ.pop(k, None)
    for k in ALL_KEYS:
        if creds.get(k):
            os.environ[k] = str(creds[k])
    reset_env()


def init_session(state) -> None:
    """Session defaults: credentials remembered on this machine (if any); license not yet tested."""
    if "creds" not in state:
        state["creds"] = read_saved()
    if "license_ok" not in state:
        state["license_ok"] = False


def test_simulator() -> dict:
    """Run a two-qubit circuit on Aer and report versions. Qiskit and Aer need no license."""
    import numpy as np
    import qiskit
    import qiskit_aer
    from qiskit import QuantumCircuit

    from .qaoa import simulate_statevector
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    probs = np.abs(simulate_statevector(qc)) ** 2
    return {"ok": bool(np.allclose(probs, [0.5, 0, 0, 0.5])), "qiskit": qiskit.__version__,
            "qiskit_aer": qiskit_aer.__version__, "probabilities": probs.round(6).tolist()}
