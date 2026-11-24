import os
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from gmq import ROOT
from gmq import analysis as an
from gmq import plots, ui
from gmq import tradeoffs as tr

RESULTS = Path(os.environ.get("GMQ_RESULTS_DIR", ROOT / "results"))
TABLE = Path(os.environ.get("GMQ_LOSS_SWEEP_CSV", ROOT / "outputs" / "tab_loss_sweep.csv"))
EXACT = ":green-badge[exact · simulator]"
SAMPLED = ":orange-badge[sampled estimate]"
REFS = ("sa", "uniform")

st.title("Loss sweep")

if not TABLE.exists() or not (RESULTS / "metrics.parquet").exists():
    st.info("No loss-sweep table yet (outputs/tab_loss_sweep.csv). Run the sweep and regenerate the outputs first.")
    st.stop()


@st.cache_data(show_spinner="Reading the loss-sweep table…")
def sweep(stamp):
    return pd.read_csv(TABLE)


@st.cache_data(show_spinner="Finding compatible runs…")
def run_options(stamp):
    cols = ["config_hash", "instance", "replicate", "rng_seed", "sampler", "stream"]
    return ui.run_options(pd.read_parquet(RESULTS / "results.parquet", columns=cols))


@st.cache_data(show_spinner="Loading metrics…")
def metrics(stamp, hashes):
    return an.combine_runs({"metrics": pd.read_parquet(RESULTS / "metrics.parquet")}, hashes)["metrics"]


stamp = (TABLE.stat().st_mtime_ns, (RESULTS / "metrics.parquet").stat().st_mtime_ns,
         (RESULTS / "results.parquet").stat().st_mtime_ns)
D = sweep(stamp)
with st.sidebar:
    st.header("Loss-sweep controls")
    hashes = ui.run_selector(*run_options(stamp), key="sweep_run")
    M = metrics(stamp, hashes)
    order = [i for i in an.instance_order(M) if i in set(D["instance"])] or sorted(D["instance"].unique())
    insts = st.multiselect("Instances", order, default=order, key="sweep_insts")
    k = st.radio("Starts k", sorted(D["k"].unique()), horizontal=True, key="sweep_k")

if not insts:
    st.info("Select at least one instance.")
    st.stop()

ui.pipeline_diagram()

losses = sorted(l for l in D["loss_label"].unique() if l not in REFS)
colors = {lab: plots.PALETTE[i % len(plots.PALETTE)] for i, lab in enumerate(losses)}
colors.update(sa="#000000", uniform="#7F7F7F")
labels = losses + [r for r in REFS if r in set(D["loss_label"])]

# ---------------------------------------------------------------- headline numbers (whole table, k shown)
d = D[(D["k"] == k) & D["instance"].isin(insts)]
shots = d.pivot(index="instance", columns="loss_label", values="total_shots").reindex(insts)
gm = shots[[l for l in losses if l in shots.columns]]
best = gm.idxmin(axis=1)
wins = best.value_counts()
geo = np.exp(np.log(gm.div(shots["sa"], axis=0)).mean()) if "sa" in shots else pd.Series(dtype=float)
sa_wins = int((shots["sa"] < gm.min(axis=1)).sum()) if "sa" in shots else 0

st.markdown(f"{SAMPLED} total shots to sufficiency = Kaplan–Meier median of zero-cost shots ÷ P0, at the depth p that "
            f"minimises it for each loss · {EXACT} GM-QAOA and uniform P0 · {SAMPLED} SA P0.")
st.caption(
    "Same rng_seed as the default run, so every loss sees the same problems, starts and fair zero-cost stream; only the "
    "angles were retrained. **CVaR α = 0.25 is the best single setting overall** "
    f"(lowest total shots on {wins.get('cvar α=0.25', 0)} of {len(insts)} instances at k = {k}, and no large losses "
    "elsewhere; α = 0.5 wins on the small instances but falls behind on the larger ones). "
    f"**Simulated annealing still needs fewer samples on {sa_wins} of {len(insts)} instances** than the best GM-QAOA loss. "
    "Larger α or the expected-cost loss can *lower* the trained P0 on row6–8, groups8–10 and transport, so a looser "
    "CVaR is not uniformly better. " + tr.NOTE)

c1, c2 = st.columns([3, 2])
with c1:
    fig = go.Figure()
    sym = {"sa": "square", "uniform": "diamond"}
    for lab in labels:
        g = d[d["loss_label"] == lab].set_index("instance").reindex(insts)
        lb = g["lower_bound"].fillna(False).astype(bool)
        fig.add_trace(go.Scatter(
            x=insts, y=g["total_shots"], mode="markers+lines", name=lab, line=dict(color=colors[lab], width=1),
            marker=dict(color=colors[lab], size=9, symbol=[sym.get(lab, "circle") + ("-open" if b else "") for b in lb]),
            customdata=np.c_[g["p"], g["p0"], g["zero_shots"]],
            hovertemplate=f"{lab}<br>%{{x}}<br>total shots %{{y:,.1f}}<br>p = %{{customdata[0]}} · P0 = %{{customdata[1]:.4f}}"
                          "<br>zero-cost shots %{customdata[2]:,.0f}<extra></extra>"))
    fig.update_yaxes(type="log", title_text=f"total shots to sufficiency, k = {k}")
    fig.update_xaxes(title_text="instance (ordered by |G(A)|)")
    fig.update_layout(**plots.LAYOUT, title="Total shots per loss vs simulated annealing and uniform sampling")
    st.plotly_chart(fig, width="stretch")
with c2:
    st.markdown(f"**Geometric-mean ratio to SA at k = {k}** (1 = as good as SA)")
    st.dataframe(geo.rename("× SA shots").to_frame().style.format("{:.2f}"), width="stretch")
    st.markdown("**Instances won (lowest total shots among GM-QAOA losses)**")
    st.dataframe(wins.rename("instances").to_frame(), width="stretch")

st.subheader(f"Total shots to sufficiency, k = {k}")
show = shots[labels].copy()
show["best GM-QAOA loss"] = best
show["best ÷ SA"] = gm.min(axis=1) / shots["sa"] if "sa" in shots else np.nan
st.dataframe(show.style.format({**{l: "{:,.1f}" for l in labels}, "best ÷ SA": "{:.1f}"})
             .highlight_min(axis=1, subset=[l for l in losses if l in show.columns], color="#d4edda"),
             width="stretch")
with st.expander("Depth p and P0 behind each entry"):
    pp = d.pivot(index="instance", columns="loss_label", values="p").reindex(insts)[labels]
    p0 = d.pivot(index="instance", columns="loss_label", values="p0").reindex(insts)[labels]
    st.markdown("Depth p chosen (minimum total shots):")
    st.dataframe(pp, width="stretch")
    st.markdown("P0 at that depth:")
    st.dataframe(p0.style.format("{:.4f}"), width="stretch")
    if d["lower_bound"].any():
        st.caption("Some entries are censored lower bounds (median not reached within the cap); they are never imputed.")
st.download_button("Download this view as CSV", d.to_csv(index=False).encode(), file_name=f"loss_sweep_k{k}.csv",
                   mime="text/csv", key="dl_loss_sweep")

# ---------------------------------------------------------------- P0 by depth per loss
st.subheader("P0 by depth, per loss")
st.markdown(f"{EXACT} trained P0(p), binary encoding; p = 0 is uniform sampling (P0 = ρ). Dotted lines: P0 = α, above "
            "which the CVaR loss is already 0.")
g = M[(M["sampler"] == "gmqaoa") & (M["encoding"] == "binary") & M["instance"].isin(insts)].copy()
g["loss_label"] = [tr.loss_label(l, a) for l, a in zip(g["loss"], g["alpha"])]
rho = M.drop_duplicates("instance").set_index("instance")["rho"]
all_losses = sorted(g["loss_label"].unique())
pal = {lab: colors.get(lab, plots.PALETTE[(len(losses) + i) % len(plots.PALETTE)]) for i, lab in enumerate(all_losses)}
ncol = 4
nrow = int(np.ceil(len(insts) / ncol))
fig = make_subplots(nrow, ncol, subplot_titles=insts, shared_xaxes=True, vertical_spacing=0.08, horizontal_spacing=0.05)
for i, inst in enumerate(insts):
    r, c = i // ncol + 1, i % ncol + 1
    for lab in all_losses:
        gl = g[(g["instance"] == inst) & (g["loss_label"] == lab)].sort_values("p")
        if not len(gl):
            continue
        fig.add_trace(go.Scatter(x=[0] + gl["p"].tolist(), y=[rho.get(inst, np.nan)] + gl["p0"].tolist(),
                                 mode="lines+markers", name=lab, legendgroup=lab, showlegend=i == 0,
                                 line=dict(color=pal[lab]), marker=dict(size=5)), r, c)
    for lab in all_losses:
        if lab.startswith("cvar"):
            a = float(lab.split("=")[1])
            fig.add_hline(y=a, line=dict(color=pal[lab], dash="dot", width=1), row=r, col=c)
fig.update_yaxes(type="log")
fig.update_xaxes(title_text="p", row=nrow)
fig.update_layout(**{**plots.LAYOUT, "legend": dict(orientation="h", y=-0.08)}, height=260 * nrow + 120)
st.plotly_chart(fig, width="stretch")
cols = ["instance", "loss_label", "p", "p0", "loss_value", "n_loss_evals", "n_loss_evals_cum", "config_hash"]
st.download_button("Download P0 by depth as CSV", g[cols].to_csv(index=False).encode(), file_name="loss_sweep_p0_by_depth.csv",
                   mime="text/csv", key="dl_loss_p0")
