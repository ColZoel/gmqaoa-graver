import numpy as np
import pandas as pd
import pytest

from gmq import ROOT
from gmq.analysis import FIGURES, km_quantiles, km_summary, make_outputs, plateau
from gmq.config import load_config
from gmq.runner import run


def test_km_recovers_known_median_on_censored_data():
    rng = np.random.default_rng(0)
    n, median = 4000, 100.0
    t = rng.exponential(median / np.log(2), n)
    c = rng.uniform(0, 400, n)
    q = km_quantiles(np.minimum(t, c), t <= c)
    assert q["median"] == pytest.approx(median, rel=0.07)
    assert q["q25"] == pytest.approx(-np.log(0.75) * median / np.log(2), rel=0.1)
    assert q["q75"] == pytest.approx(-np.log(0.25) * median / np.log(2), rel=0.1)
    assert 0.2 < q["censored_frac"] < 0.6
    naive = np.median(t[t <= c])                       # dropping censored values is biased low
    assert naive < 0.85 * median


def test_km_median_not_reached_is_inf_and_fixed_cap():
    q = km_quantiles([5, 7, 100, 100, 100, 100], [True, True, False, False, False, False])
    assert np.isinf(q["median"]) and q["q25"] == 7 and q["censored_frac"] == pytest.approx(4 / 6)
    assert np.isinf(km_quantiles([10, 10], [False, False])["median"])
    df = pd.DataFrame(dict(g="a", s_star_zero=[3.0, np.nan, 5.0], censored=[False, True, False], cap_zero=[50, 50, 50]))
    s = km_summary(df, ["g"])
    assert s["median"].iloc[0] == 5 and s["censored_frac"].iloc[0] == pytest.approx(1 / 3)


def test_plateau():
    c = pd.DataFrame(dict(k=[1, 2, 3, 4], median=[100, 60, 58, 58]))
    assert plateau(c) == 2
    assert np.isnan(plateau(pd.DataFrame(dict(k=[1, 2], median=[np.inf, 10]))))


def test_all_figures_and_tables_render_from_smoke(tmp_path):
    cfg = load_config(ROOT / "config" / "smoke.yaml")
    run(cfg, tmp_path / "results")
    written = make_outputs(tmp_path / "results", tmp_path / "outputs")
    names = {p.name for p in written}
    for f in FIGURES:
        p = tmp_path / "outputs" / f"fig_{f}.pdf"
        assert p.name in names and p.stat().st_size > 2000 and p.read_bytes()[:4] == b"%PDF"
    for t in ["instances", "circuits", "sstar", "training"]:
        tex = (tmp_path / "outputs" / f"tab_{t}.tex").read_text()
        assert r"\begin{tabular}" in tex and r"\bottomrule" in tex
