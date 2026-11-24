import os
from pathlib import Path

import pandas as pd
import streamlit as st

from gmq import ROOT
from gmq import analysis as an
from gmq import plots, ui
from gmq import tradeoffs as tr
from gmq.runner import TABLES

RESULTS = Path(os.environ.get("GMQ_RESULTS_DIR", ROOT / "results"))
EXACT = ":green-badge[exact · simulator]"
SAMPLED = ":orange-badge[sampled estimate]"

st.title("Tradeoffs")
st.caption("Every point is derived from the results already on disk; nothing is rerun. " + tr.NOTE)


@st.cache_data(show_spinner="Building the settings table (Kaplan–Meier per instance and k)…")
def settings(stamp, hashes):
    T = an.combine_runs(an.load(RESULTS), hashes)
    R, M = T["results"], T["metrics"]
    return tr.settings(R, M), an.instance_order(M), ui.complexity_from_metrics(M)


files = [RESULTS / f"{t}.parquet" for t in TABLES]
if not all(f.exists() for f in files):
    st.info("No results yet. Run the smoke test or the full experiment first.")
    st.stop()
stamp = tuple(f.stat().st_mtime_ns for f in files)


@st.cache_data(show_spinner="Finding compatible runs…")
def run_options(stamp):
    cols = ["config_hash", "instance", "replicate", "rng_seed", "sampler", "stream"]
    return ui.run_options(pd.read_parquet(RESULTS / "results.parquet", columns=cols))



axis = list(tr.METRICS)
ss = st.session_state
defaults = dict(tx="cx", ty="total_shots", ttrace="p", tlogx=False, tlogy=True, ttrain=False, trefs=True)
for k_, v in defaults.items():
    ss.setdefault(k_, v)


def apply_preset(name):
    pz = tr.PRESETS[name]
    ss.update(tx=pz["x"], ty=pz["y"], ttrace=pz["trace"], tlogx=pz["logx"], tlogy=pz["logy"], tpreset=name)
    for key in ("p", "k", "encoding", "loss"):
        if pz[key] == "all":
            ss[f"tf_{key}"] = "all"
        else:
            ss.pop(f"tf_{key}", None)          # back to that selector's default


st.markdown("**Presets**")
for c, name in zip(st.columns(len(tr.PRESETS)), tr.PRESETS):
    c.button(name, on_click=apply_preset, args=(name,), width="stretch")

with st.sidebar:
    st.header("Tradeoff controls")
    hashes = ui.run_selector(*run_options(stamp), key="tradeoffs_run")
    S, order, complexity = settings(stamp, hashes)
    insts = st.multiselect("Instances", order, default=order)
    st.selectbox("x-axis", axis, format_func=tr.METRICS.get, key="tx")
    st.selectbox("y-axis", axis, format_func=tr.METRICS.get, key="ty")
    c1, c2 = st.columns(2)
    c1.toggle("log x", key="tlogx")
    c2.toggle("log y", key="tlogy")
    st.selectbox("Trace along", list(tr.TRACE), format_func=tr.TRACE.get, key="ttrace")
    st.toggle("Include training cost in gate volume", key="ttrain",
              help=f"Adds loss evaluations × {tr.NOMINAL_SHOTS} nominal shots × two-qubit gates per circuit, summed over "
                   "the depths trained on the way to p.")
    st.toggle("Show simulated annealing reference", key="trefs")
    st.subheader("Held fixed")
    gm = S[S["sampler"] == "gmqaoa"]
    enc0, loss0 = tr.primary(S) if len(gm) else ("binary", "none")
    trace = ss["ttrace"]
    free = {"p": "p", "k": "k", "encoding": "encoding", "loss": "loss", "alpha": "loss"}[trace]

    def fixed(label, key, options, default):
        opts = list(options) + ["all"]
        if ss.get(f"tf_{key}") not in opts:
            ss[f"tf_{key}"] = default if default in opts else opts[0]
        return st.selectbox(label, opts, key=f"tf_{key}", disabled=free == key,
                            help="Ignored: this is the traced parameter." if free == key else None)

    f_enc = fixed("Encoding", "encoding", sorted(gm["encoding"].unique()), enc0)
    f_loss = fixed("Loss", "loss", sorted(gm["loss_label"].unique()), loss0)
    f_p = fixed("Rounds p", "p", sorted(int(v) for v in gm["p"].unique()), int(gm["p"].min()) if len(gm) else 0)
    f_k = fixed("Starts k", "k", sorted(int(v) for v in S["k"].unique()), int(S["k"].min()))

if not insts:
    st.info("Select at least one instance.")
    st.stop()

ui.instance_panel(complexity, insts, key="tradeoffs")
ui.pipeline_diagram()

x, y, with_training = ss["tx"], ss["ty"], ss["ttrain"]
d = tr.select_points(S, insts, x, y, trace, {"encoding": f_enc, "loss_label": f_loss, "p": f_p, "k": f_k},
                     with_training, ss["trefs"])
colors = plots.color_map(order)

kinds = []
used = {d["x_metric"].iloc[0], d["y_metric"].iloc[0]} if len(d) else set()
if used & set(tr.SHOT_METRICS):
    kinds.append(f"{SAMPLED} shot metrics use the Kaplan–Meier median of S*(k) over replicates")
if used - set(tr.SHOT_METRICS):
    kinds.append(f"{EXACT} qubits, depth, gate counts, P0 and loss evaluations")
if (d["sampler"] == "sa").any():
    kinds.append(f"{SAMPLED} simulated annealing P0")
st.markdown(" · ".join(kinds))
n_lb = int(d["is_lower_bound"].sum())
st.caption("● GM-QAOA  ◆ uniform sampling (p = 0)  ■ simulated annealing (reference; dashed line where it has no gate count). "
           "Thick line and large markers: Pareto frontier per instance "
           + ("(higher P0 is better on that axis; lower is better otherwise). " if "p0" in (x, y) else "(lower is better on both axes). ")
           + (f"Open markers: {n_lb} censored lower-bound point(s) — the median was not reached within the cap, so the true value "
              "is at least what is shown; they are never imputed and never placed on the frontier." if n_lb else
              "No censored lower-bound points in this view."))
if d["derived"].any():
    st.caption("Domain-wall settings outside the ablation instances reuse the binary P0, S* and training cost (identical across "
               "encodings, as verified) with circuit resources transpiled in the analysis layer.")

plotted = d[d["x_val"].notna() | d["y_val"].notna()]
if not len(plotted):
    st.warning("No settings match these controls.")
    st.stop()
st.plotly_chart(tr.plotly_tradeoff(d, x, y, ss["tlogx"], ss["tlogy"], {i: colors[i] for i in insts}, with_training),
                width="stretch")

cols = ["instance", "sampler", "encoding", "p", "loss_label", "k", "qubits", "depth", "cx", "p0", "zero_shots", "total_shots",
        "gate_volume", "loss_evals", "train_gates", "gate_volume_with_training", "censored_frac", "is_lower_bound", "derived"]
st.subheader("Pareto-frontier settings")
front = d[d["frontier"]].sort_values(["instance", "x_val"])
st.dataframe(front[cols], width="stretch", hide_index=True)
st.download_button("Download the plotted points as CSV", d[cols + ["x_metric", "x_val", "y_metric", "y_val", "frontier", "setting"]]
                   .to_csv(index=False).encode(), file_name="tradeoff_points.csv", mime="text/csv")
