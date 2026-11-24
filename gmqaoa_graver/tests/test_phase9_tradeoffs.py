import numpy as np
import pandas as pd
import pytest

from gmq import ROOT
from gmq import analysis as an
from gmq import tradeoffs as tr
from gmq.config import load_config
from gmq.runner import run


def test_pareto_hand_built_points():
    #            0       1       2       3       4       5        6
    x = np.array([1.0,   2.0,    3.0,    2.0,    4.0,    1.0,     5.0])
    y = np.array([5.0,   3.0,    1.0,    4.0,    4.0,    6.0,     1.0])
    m = tr.pareto_mask(x, y)
    assert m.tolist() == [True, True, True, False, False, False, False]
    # 3 is beaten by 1 (same x, lower y); 5 by 0 (same x); 6 by 2 (same y, lower x)


def test_pareto_ties_are_all_kept():
    x = np.array([1.0, 1.0, 2.0, 2.0])
    y = np.array([2.0, 2.0, 1.0, 3.0])
    assert tr.pareto_mask(x, y).tolist() == [True, True, True, False]     # exact duplicates both stay


def test_pareto_flipped_direction():
    cost = np.array([1.0, 2.0, 3.0, 4.0, 2.0])
    p0 = np.array([0.1, 0.3, 0.2, 0.5, 0.3])
    m = tr.pareto_mask(cost, p0, x_lower=True, y_lower=False)             # cheaper is better, higher P0 is better
    assert m.tolist() == [True, True, False, True, True]                  # 2 is beaten by 1; the tie 1/4 stays
    assert tr.pareto_mask(cost, p0, x_lower=False, y_lower=False).tolist() == [False, False, False, True, False]


def test_pareto_ignores_nan_and_ineligible_points():
    x = np.array([1.0, np.nan, 0.5, 2.0])
    y = np.array([1.0, 0.0, np.inf, 2.0])
    assert tr.pareto_mask(x, y).tolist() == [True, False, False, False]
    # an ineligible point (e.g. a censored lower bound) is not on the frontier and beats nothing
    assert tr.pareto_mask(np.array([1.0, 2.0]), np.array([1.0, 2.0]), eligible=[False, True]).tolist() == [False, True]


def test_training_gates_charge_each_depth_at_its_own_gate_count():
    g = pd.DataFrame(dict(p=[1, 2, 4], cx=[10.0, 20.0, 40.0], n_loss_evals=[5, 7, 3], n_loss_evals_cum=[5, 12, 19]))
    got = tr._train_gates(g).tolist()                  # depth 3 (unrecorded) used 19 - 3 - 12 = 4 evaluations at cx 30
    n = tr.NOMINAL_SHOTS
    assert got == [5 * n * 10, 5 * n * 10 + 7 * n * 20, 5 * n * 10 + 7 * n * 20 + 4 * n * 30 + 3 * n * 40]


@pytest.fixture(scope="module")
def smoke(tmp_path_factory):
    d = tmp_path_factory.mktemp("tradeoff_smoke")
    run(load_config(ROOT / "config" / "smoke.yaml"), d / "results")
    return d


def test_settings_table_from_smoke(smoke):
    T = an.load(smoke / "results")
    S = tr.settings(T["results"], T["metrics"])
    assert not S.duplicated(["instance", "encoding", "sampler", "p", "loss", "alpha", "k"]).any()
    gm = S[S["sampler"] == "gmqaoa"]
    assert np.allclose(gm["total_shots"], gm["zero_shots"] / gm["p0"])
    assert np.allclose(gm["gate_volume"], gm["total_shots"] * gm["cx"])
    assert (gm["gate_volume_with_training"] > gm["gate_volume"]).all()
    assert (S.loc[S["sampler"] == "uniform", "cx"] == 0).all() and S.loc[S["sampler"] == "sa", "cx"].isna().all()
    # domain wall exists for every instance (run or derived), with more qubits and the same P0 as binary
    w = gm[gm["k"] == 1].pivot_table(index=["instance", "p", "loss_label"], columns="encoding", values=["qubits", "p0", "cx"]).dropna()
    assert set(w.index.get_level_values(0)) == set(S["instance"])
    assert (w["qubits"]["domain_wall"] > w["qubits"]["binary"]).all() and (w["cx"]["domain_wall"] > w["cx"]["binary"]).all()
    assert np.allclose(w["p0"]["domain_wall"], w["p0"]["binary"])


def test_censored_median_becomes_a_lower_bound_not_a_value(smoke):
    T = an.load(smoke / "results")
    R = T["results"].copy()
    hit = (R["instance"] == "row4") & (R["k"] == 1)
    R.loc[hit, "censored"], R.loc[hit, "s_star_zero"] = True, np.nan      # pretend every replicate was censored
    S = tr.settings(R, T["metrics"])
    lb = S[(S["instance"] == "row4") & (S["k"] == 1)]
    assert lb["lower_bound"].all() and (lb["zero_shots"] == lb["cap"]).all()
    d = tr.depth_vs_shots(S, 1)
    assert not d.loc[d["instance"] == "row4", "frontier"].any()           # lower bounds never sit on the frontier


def test_analyze_writes_tradeoff_pdfs_and_pareto_table(smoke):
    written = {p.name for p in an.make_outputs(smoke / "results", smoke / "outputs")}
    for name in tr.FIGURES:
        f = smoke / "outputs" / f"fig_{name}.pdf"
        assert f.name in written and f.read_bytes()[:4] == b"%PDF" and f.stat().st_size > 2000
    tex = (smoke / "outputs" / "tab_pareto.tex").read_text()
    assert r"\begin{tabular}" in tex and "groups4" in tex


def test_all_five_presets_render_from_smoke(smoke, monkeypatch):
    from streamlit.testing.v1 import AppTest
    monkeypatch.setenv("GMQ_RESULTS_DIR", str(smoke / "results"))
    at = AppTest.from_file(str(ROOT / "dashboard" / "views" / "tradeoffs.py"), default_timeout=120).run()
    assert not at.exception, at.exception
    presets = [b for b in at.button if b.label in tr.PRESETS]
    assert len(presets) == 5
    for name, want in tr.PRESETS.items():
        next(b for b in at.button if b.label == name).click().run()
        assert not at.exception, (name, at.exception)
        assert at.session_state["tx"] == want["x"] and at.session_state["ty"] == want["y"]
        assert at.session_state["ttrace"] == want["trace"]
        assert len(at.get("plotly_chart")) == 1 and len(at.dataframe) == 2, name     # instance panel + frontier
        assert not at.warning, name
        assert len(at.dataframe[1].value) > 0, name                       # the frontier table is not empty
    assert any("CSV" in b.label for b in at.get("download_button"))
    labels = [e.label for e in at.expander]
    assert len(labels) == 2 and "Instances" in labels[0] and labels[1] == "Pipeline diagram"
    at.toggle(key="ttrain").set_value(True).run()
    assert not at.exception
