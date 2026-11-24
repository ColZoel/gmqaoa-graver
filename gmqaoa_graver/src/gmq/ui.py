"""Dashboard pieces shared by several pages."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .encoding import n_qubits

LABELS = {
    "instance": "instance", "family": "family", "shape": "A (rows × vars)", "n_vars": "n_vars",
    "qubits_binary": "qubits (binary)", "qubits_domain_wall": "qubits (domain wall)", "graver_size": "|G(A)|",
    "m": "m", "rho": "rho", "ceiling": "box ceiling", "cc_reference": "coupon-collector ref.",
    "feasible_count": "feasible points", "cx_p1": "2q gates (p = 1, binary)", "p0_best": "best P0 (binary)",
}
HELP = {
    "shape": "Constraint matrix size: n_rows × n_vars.",
    "n_vars": "Integer variables; each takes a value in the kernel box {-2, -1, 0, 1}.",
    "qubits_binary": "2 qubits per variable.",
    "qubits_domain_wall": "3 qubits per variable.",
    "graver_size": "Size of the true Graver basis (4ti2), up to sign. Instances are ordered by this.",
    "m": "Zero-cost points in the kernel box, counting the zero vector.",
    "rho": "m / 4^n_vars: chance that a uniform shot is zero-cost. Smaller is harder.",
    "ceiling": "Share of G(A) with a representative in the box. Below 1, some elements can never be sampled.",
    "cc_reference": "Expected zero-cost shots for a fair sampler to see every reachable sign class once.",
    "feasible_points": "Feasible points of the optimization problem (the pool starts are drawn from).",
    "cx_p1": "Two-qubit gates of the transpiled one-round circuit, binary encoding, no ancillas.",
    "p0_best": "Largest trained P0 over the depths in this run, binary encoding.",
}
# True where a larger value means a harder instance; False where a smaller one does.
HARDER_WHEN_LARGER = {"n_vars": True, "qubits_binary": True, "qubits_domain_wall": True, "graver_size": True, "m": True,
                      "rho": False, "ceiling": False, "cc_reference": True, "cx_p1": True, "p0_best": False}
LOG = {"graver_size", "m", "rho", "cc_reference", "cx_p1", "p0_best"}
FORMATS = {"rho": "{:.2e}", "ceiling": "{:.3f}", "cc_reference": "{:,.1f}", "cx_p1": "{:,.0f}", "p0_best": "{:.3f}",
           "m": "{:,.0f}", "graver_size": "{:,.0f}"}


def _shapes() -> dict[str, str]:
    from .config import load_config
    from .instances import instance_ladder
    return {i.name: f"{i.A.shape[0]} × {i.A.shape[1]}" for i in instance_ladder(load_config())}


def _finish(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["qubits_binary"] = [n_qubits("binary", n) for n in df["n_vars"]]
    df["qubits_domain_wall"] = [n_qubits("domain_wall", n) for n in df["n_vars"]]
    shapes = _shapes()
    df["shape"] = df["instance"].map(shapes)
    df = df.sort_values(["graver_size", "n_vars", "instance"])
    cols = [c for c in LABELS if c in df.columns and df[c].notna().any()]
    return df[cols].reset_index(drop=True)


def complexity_from_metrics(metrics: pd.DataFrame) -> pd.DataFrame:
    """One row per instance of a run: size and difficulty indicators already in the metrics table."""
    base = metrics.drop_duplicates("instance")[["instance", "family", "n_vars", "graver_size", "m", "rho", "ceiling",
                                                "cc_reference", "feasible_count"]]
    gm = metrics[(metrics["sampler"] == "gmqaoa") & (metrics["encoding"] == "binary")]
    if len(gm):
        cx = gm[gm["p"] == gm["p"].min()].groupby("instance")["cx"].first().rename("cx_p1")
        base = base.merge(cx, on="instance", how="left").merge(
            gm.groupby("instance")["p0"].max().rename("p0_best"), on="instance", how="left")
    return _finish(base)


def complexity_from_truth(items, cfg: dict) -> pd.DataFrame:
    """The same table from ground truth alone (no results needed). `items` is `runner.ordered_instances(cfg)`."""
    from .runner import shot_cap
    return _finish(pd.DataFrame([dict(instance=i.name, family=i.family, n_vars=i.n_vars, graver_size=len(t.graver), m=t.m,
                                      rho=t.rho, ceiling=t.ceiling, cc_reference=shot_cap(t, cfg)[0]) for i, t in items]))


def style_complexity(df: pd.DataFrame):
    """Shade each column from easy (light) to hard (dark), on a log scale where the values span decades."""
    sty = df.style.format({c: f for c, f in FORMATS.items() if c in df.columns}, na_rep="—")
    for col, larger in HARDER_WHEN_LARGER.items():
        if col not in df.columns or df[col].nunique(dropna=True) < 2:
            continue
        v = df[col].astype(float)
        g = np.log10(v.clip(lower=1e-300)) if col in LOG else v
        sty = sty.background_gradient(cmap="YlOrRd", subset=[col], gmap=g if larger else -g, vmin=None, vmax=None)
    return sty


def instance_panel(df: pd.DataFrame, selected=None, key: str = "instances") -> None:
    """Collapsible instance table. Rows for instances outside `selected` stay visible, for comparison."""
    import streamlit as st
    with st.expander(f"Instances — relative complexity ({len(df)})", icon=":material/table_rows:"):
        if selected is not None:
            shown = df["instance"].isin(list(selected))
            df = df.assign(selected=shown)[["selected", *df.columns]]
        config = {c: st.column_config.Column(LABELS[c], help=HELP.get(c)) for c in df.columns if c in LABELS}
        if "selected" in df.columns:
            config["selected"] = st.column_config.CheckboxColumn("shown", help="Selected in the Instances control.")
        st.dataframe(style_complexity(df), column_config=config, hide_index=True, width="stretch", key=f"panel_{key}")
        st.caption("Ordered by |G(A)|. Darker cells mark the harder end of each column (more qubits, larger Graver basis, "
                   "smaller rho, lower box ceiling, more shots or gates). Hover a column header for its definition.")


def run_options(results: pd.DataFrame) -> tuple[list[tuple[str, ...]], dict]:
    """Choices for the dashboard's run selector: every group of compatible config hashes
    (same seeds on shared instances, shown together) first, then each hash on its own.
    `results` needs config_hash, instance, replicate, rng_seed, sampler and stream. Returns (options, labels)."""
    from . import analysis as an
    rows = results["config_hash"].value_counts()
    groups = an.compatible_runs(results)
    options = groups + [(h,) for h in rows.index]
    labels = {o: (" + ".join(o) + f" · combined, same seeds · {rows[list(o)].sum():,} rows" if len(o) > 1
                  else f"{o[0]} · {rows[o[0]]:,} rows") for o in options}
    return options, labels


def run_selector(options: list[tuple[str, ...]], labels: dict, key: str) -> tuple[str, ...]:
    """Sidebar selector over config hashes (options from run_options). Defaults to the first combined
    group (baseline plus any runs that share its seeds, e.g. a loss sweep); single hashes remain selectable."""
    import streamlit as st
    return st.selectbox("Config hash (run)", options, format_func=labels.get, key=key,
                        help="Combined: runs that drew the same replicate seeds, so they share problems, starts and "
                             "the fair zero-cost stream. A setting present in more than one run is taken from the "
                             "first hash listed (values agree).")


PIPELINE_HTML = "dashboard/assets/pipeline.html"     # relative to the project root


def pipeline_diagram(height: int = 1700) -> bool:
    """Collapsed "Pipeline diagram" expander with the self-contained HTML diagram. Returns False
    (and shows nothing) if the asset is missing."""
    import streamlit as st

    from . import ROOT
    f = ROOT / PIPELINE_HTML
    if not f.exists():
        return False
    with st.expander("Pipeline diagram", expanded=False, icon=":material/account_tree:"):
        if hasattr(st, "iframe"):                 # Streamlit >= 1.5x; components.v1.html is deprecated
            st.iframe(f, height=height)
        else:
            import streamlit.components.v1 as components
            components.html(f.read_text(encoding="utf-8"), height=height, scrolling=True)
    return True
