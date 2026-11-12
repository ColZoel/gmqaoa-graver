import hashlib
import time
from pathlib import Path

import pandas as pd
import pytest

from gmq import ROOT
from gmq.config import config_hash, load_config
from gmq.runner import TABLES, run


def _digest(d: Path) -> dict:
    return {t: hashlib.sha256((d / f"{t}.parquet").read_bytes()).hexdigest() for t in TABLES}


@pytest.fixture(scope="session")
def smoke(tmp_path_factory):
    cfg = load_config(ROOT / "config" / "smoke.yaml")
    a = tmp_path_factory.mktemp("smoke_a")
    t0 = time.time()
    run(cfg, a)
    return cfg, a, time.time() - t0


def test_smoke_finishes_in_under_two_minutes(smoke):
    assert smoke[2] < 120


def test_rerun_reproduces_bit_for_bit(smoke, tmp_path):
    cfg, a, _ = smoke
    run(cfg, tmp_path)
    assert _digest(a) == _digest(tmp_path)


def test_table_shape_and_keys(smoke):
    cfg, a, _ = smoke
    r = pd.read_parquet(a / "results.parquet")
    key = ["config_hash", "instance", "encoding", "sampler", "p", "loss", "alpha", "replicate", "objective", "k"]
    assert not r.duplicated(key).any()
    assert set(r["config_hash"]) == {config_hash(cfg)} and r["rng_seed"].notna().all()
    assert set(r["instance"]) == set(cfg["select"]) and r["k"].max() == cfg["k_max"]
    assert (r.loc[~r["censored"], "s_star_zero"] <= r.loc[~r["censored"], "cap_zero"]).all()
    assert r.loc[r["censored"], "s_star_zero"].isna().all()                # censored values are never imputed
    m = pd.read_parquet(a / "metrics.parquet")
    g = m[m["sampler"] == "gmqaoa"]
    assert (g["phi_state"] - 1).abs().max() < 1e-9                         # exact fairness
    assert (g["p0"] - g["p0_statevector"]).abs().max() < 1e-9              # cost-level simulator == Aer
    # both encodings: same P0 at the same angles
    w = g.pivot_table(index=["instance", "p", "loss", "alpha"], columns="encoding", values="p0").dropna()
    assert len(w) and (w["binary"] - w["domain_wall"]).abs().max() < 1e-9
    assert g["n_loss_evals"].gt(0).all()
    text = " ".join(map(str, m.columns)) + " ".join(map(str, r.columns))
    assert "WLS" not in text.upper() and "SECRET" not in text.upper()


def test_resume_skips_finished_and_new_hash_appends(smoke):
    cfg, a, _ = smoke
    seen = []
    run(cfg, a, progress=lambda d, n, msg: seen.append(msg))
    assert not any(m.startswith("running") for m in seen)
    cfg2 = load_config(ROOT / "config" / "smoke.yaml", {"select": ["groups4"], "replicates": 3})
    run(cfg2, a)
    r = pd.read_parquet(a / "results.parquet")
    assert set(r["config_hash"]) == {config_hash(cfg), config_hash(cfg2)}
