import pandas as pd
import streamlit as st

from gmq import ROOT
from gmq import analysis as an
from gmq import plots, ui
from gmq.runner import FAIR, TABLES

RESULTS = ROOT / "results"
EXACT = ":green-badge[exact · simulator]"
SAMPLED = ":orange-badge[sampled estimate]"

st.title("Explore")


@st.cache_data(show_spinner="Loading results…")
def load(stamp):
    return an.load(RESULTS)


@st.cache_data(show_spinner="Kaplan–Meier…")
def km(stamp, chash, insts, enc, sampler, p, loss, alpha, unit):
    r = load(stamp)["results"]
    r = r[(r["config_hash"] == chash) & r["instance"].isin(insts) & (r["encoding"] == enc) & (r["sampler"] == sampler)
          & (r["p"] == p) & (r["loss"] == loss) & (r["alpha"] == alpha)]
    return an.km_summary(r, ["instance", "k"], unit)


def download(df: pd.DataFrame, name: str):
    st.download_button("Download this view as CSV", df.to_csv(index=False).encode(), file_name=f"{name}.csv",
                       mime="text/csv", key=f"dl_{name}")


files = [RESULTS / f"{t}.parquet" for t in TABLES]
if not all(f.exists() for f in files):
    st.info("No results yet. Run the smoke test or the full experiment (see README), or launch a small run from the "
            "**Run** page, then reload.")
    st.stop()
stamp = tuple(f.stat().st_mtime_ns for f in files)
T = load(stamp)

# ---------------------------------------------------------------- controls
with st.sidebar:
    st.header("Controls")
    hashes = T["results"].groupby("config_hash").size().sort_values(ascending=False)
    chash = st.selectbox("Config hash (run)", hashes.index, format_func=lambda h: f"{h} · {hashes[h]:,} rows")
    R = T["results"][T["results"]["config_hash"] == chash]
    M = T["metrics"][T["metrics"]["config_hash"] == chash]
    C = T["curves"][T["curves"]["config_hash"] == chash]
    order = an.instance_order(M)
    insts = st.multiselect("Instances", order, default=order)
    combos = M[["encoding", "sampler", "p", "loss", "alpha"]]

    def pick(label, col, frame, fmt=str, key_order=None, **kw):
        """Select box over the values still available; defaults to the most common one (the primary config)."""
        opts = sorted(frame[col].unique(), key=key_order)
        return st.selectbox(label, opts, index=opts.index(frame[col].mode().iloc[0]), format_func=fmt, **kw)

    rank = ["gmqaoa", "uniform", "sa", "gmqaoa_sv"]
    sampler = st.selectbox("Sampler", sorted(combos["sampler"].unique(), key=rank.index),
                           help="uniform and gmqaoa are exactly fair, so they share one zero-cost stream; "
                                "sa and gmqaoa_sv (real statevector shots) have their own.")
    c = combos[combos["sampler"] == sampler]
    enc = pick("Encoding", "encoding", c)
    c = c[c["encoding"] == enc]
    loss = pick("Loss", "loss", c)
    c = c[c["loss"] == loss]
    alpha = pick("α (CVaR level)", "alpha", c, fmt=lambda a: "n/a" if a == 0 else f"{a:g}")
    c = c[c["alpha"] == alpha]
    p = st.selectbox("Depth p", sorted(c["p"].unique()))
    k = st.select_slider("Starts k", sorted(R["k"].unique()))
    unit = st.radio("Shots counted as", ["zero-cost shots", "total shots"], horizontal=True)

if not insts:
    st.info("Select at least one instance.")
    st.stop()
colors = plots.color_map(order)
colors = {i: colors[i] for i in insts}
Mi, Ci = M[M["instance"].isin(insts)], C[C["instance"].isin(insts)]
stream = "fair" if sampler in FAIR else "sa" if sampler == "sa" else f"gmqaoa_sv_{enc}"
gm = M[M["sampler"] == "gmqaoa"]
if sampler == "gmqaoa":
    g_enc, g_loss, g_alpha = enc, loss, alpha
elif len(gm):
    g_enc, g_loss, g_alpha = gm.groupby(["encoding", "loss", "alpha"]).size().idxmax()
else:
    g_enc, g_loss, g_alpha = "binary", "cvar", 0.1

ui.instance_panel(ui.complexity_from_metrics(M), insts, key="explore")

tabs = st.tabs(["S*(k)", "Total-shot conversion", "ρ vs qubits", "P0(p)", "Fairness φ", "Observed vs predicted",
                "Recovery", "Sufficiency share", "Instances"])

with tabs[0]:
    u = "zero" if unit.startswith("zero") else "total"
    s = km(stamp, chash, tuple(insts), enc, sampler, p, loss, alpha, u)
    sel = Mi[(Mi["encoding"] == enc) & (Mi["sampler"] == sampler) & (Mi["p"] == p) & (Mi["loss"] == loss) & (Mi["alpha"] == alpha)]
    cc = sel.set_index("instance")["cc_reference"]
    if u == "total":
        cc = cc / sel.set_index("instance")["p0"]
    label = "S* is a sampled estimate over replicates"
    if u == "total":
        label += "; total shots = zero-cost shots ÷ P0 (expected value) for fair samplers, observed for SA and real shot streams"
    st.markdown(f"{SAMPLED} {label}. Dashed lines: coupon-collector reference {EXACT}.")
    fig, data = plots.sstar(s, cc, colors, unit)
    st.plotly_chart(fig, use_container_width=True)
    at_k = s[s["k"] == k].set_index("instance").reindex(insts)
    st.markdown(f"**At k = {k}** — median, IQR and censored fraction (replicates whose set never became sufficient within the cap; never imputed):")
    show = at_k[["median", "q25", "q75", "censored_frac", "cap", "n"]].rename(columns={"censored_frac": "censored fraction", "n": "replicate × objective pairs"})
    st.dataframe(show.style.format({"censored fraction": "{:.1%}", "median": "{:.4g}", "q25": "{:.4g}", "q75": "{:.4g}", "cap": "{:.4g}"}),
                 use_container_width=True)
    pl = pd.DataFrame([{"instance": i, "plateau k": an.plateau(g)} for i, g in s.groupby("instance", sort=False)])
    st.caption("Plateau (first k with S*(k+1) ≥ 0.95·S*(k) on the KM medians): "
               + ", ".join(f"{r['instance']}: {'—' if pd.isna(r['plateau k']) else int(r['plateau k'])}" for _, r in pl.iterrows()))
    download(data, "sstar_km")

with tabs[1]:
    st.markdown(f"{EXACT} P0 and circuit resources (GM-QAOA, uniform) · {SAMPLED} SA squares. Training cost (loss evaluations) "
                "is reported separately in the table and is not part of any shot count.")
    fig, data = plots.total_shots(Mi, g_enc, g_loss, g_alpha, colors)
    st.plotly_chart(fig, use_container_width=True)
    st.dataframe(data, use_container_width=True, hide_index=True)
    download(data, "total_shot_conversion")

with tabs[2]:
    st.markdown(EXACT)
    fig, data = plots.rho_qubits(Mi, enc)
    st.plotly_chart(fig, use_container_width=True)
    download(data, "rho_vs_qubits")

with tabs[3]:
    st.markdown(f"{EXACT} P0 from the cost-level simulator; `p0_statevector` is the Aer check where the circuit fits.")
    fig, data = plots.p0_depth(Mi, g_enc, g_loss, g_alpha, colors)
    st.plotly_chart(fig, use_container_width=True)
    st.dataframe(data, use_container_width=True, hide_index=True)
    download(data, "p0_vs_depth")

with tabs[4]:
    st.markdown(f"{EXACT} uniform and GM-QAOA · {SAMPLED} SA (collision estimator for φ, plug-in TVD)")
    fig, data = plots.phi(Mi, insts)
    st.plotly_chart(fig, use_container_width=True)
    st.dataframe(data, use_container_width=True, hide_index=True)
    download(data, "fairness")

with tabs[5]:
    st.markdown(f"{EXACT} prediction (coupon-collector integral) · {SAMPLED} observation. Censored replicates are shown as open markers at the cap.")
    fig, data = plots.obs_pred(Ci, Mi)
    st.plotly_chart(fig, use_container_width=True)
    st.dataframe(data, use_container_width=True, hide_index=True)
    download(data, "observed_vs_predicted")

with tabs[6]:
    st.markdown(SAMPLED)
    streams = sorted(Ci["stream"].unique(), key=lambda s_: (s_ != stream, s_ != "fair", s_))
    pick = st.multiselect("Streams", streams, default=[stream] if stream in streams else streams[:1])
    fig, data = plots.recovery(Ci, Mi, colors, pick)
    st.plotly_chart(fig, use_container_width=True)
    download(data, "recovery")

with tabs[7]:
    st.markdown(SAMPLED)
    fig, data = plots.share(Ci, colors, stream if stream in set(Ci["stream"]) else "fair", k)
    st.plotly_chart(fig, use_container_width=True)
    download(data, "sufficiency_share")

with tabs[8]:
    st.markdown(f"{EXACT} ground truth from 4ti2 and full enumeration of the kernel box.")
    inst = M.drop_duplicates("instance").set_index("instance").loc[insts].reset_index()
    inst["qubits_binary"], inst["qubits_domain_wall"] = 2 * inst["n_vars"], 3 * inst["n_vars"]
    cols = ["instance", "family", "n_vars", "qubits_binary", "qubits_domain_wall", "graver_size", "m", "rho", "ceiling",
            "n_usable", "ceiling_usable", "reachable_sufficient_share", "cc_reference", "cap_zero", "feasible_count",
            "n_starts_pool", "has_zero_vector"]
    st.dataframe(inst[cols].style.format({"rho": "{:.3e}", "ceiling": "{:.3f}", "ceiling_usable": "{:.3f}",
                                          "reachable_sufficient_share": "{:.3f}", "cc_reference": "{:.1f}"}),
                 use_container_width=True, hide_index=True)
    st.caption("ceiling: fraction of G(A) with a representative in the box {-2,…,1}. ceiling_usable: the same among "
               "elements small enough to fit inside the problem bounds. reachable_sufficient_share: share of "
               "(objective, start) pairs for which the reachable elements alone reach the optimum. m counts the zero vector.")
    download(inst[cols], "instances")
