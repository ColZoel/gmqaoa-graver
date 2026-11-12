"""Plotly versions of the paper figures for the dashboard. Each returns (figure, data shown)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from . import analysis as an

PALETTE = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9", "#7F7F7F", "#000000",
           "#8C564B", "#17BECF", "#BCBD22", "#9467BD"]
LAYOUT = dict(template="plotly_white", margin=dict(l=60, r=20, t=50, b=50), legend=dict(orientation="h", y=-0.2),
              font=dict(size=13))


def _rgba(hex_color: str, a: float) -> str:
    h = hex_color.lstrip("#")
    return f"rgba({int(h[0:2], 16)},{int(h[2:4], 16)},{int(h[4:6], 16)},{a})"


def color_map(names) -> dict:
    return {n: PALETTE[i % len(PALETTE)] for i, n in enumerate(names)}


def sstar(summary: pd.DataFrame, cc: pd.Series | None, colors: dict, unit_label: str):
    """summary: KM rows with columns instance, k, median, q25, q75, censored_frac, cap."""
    fig = go.Figure()
    for inst, g in summary.groupby("instance", sort=False):
        g = g.sort_values("k")
        col, cap = colors[inst], g["cap"].to_numpy()
        lo, hi = np.minimum(g["q25"], cap), np.minimum(g["q75"], cap)
        fig.add_trace(go.Scatter(x=g["k"], y=hi, mode="lines", line=dict(width=0), showlegend=False, hoverinfo="skip", legendgroup=inst))
        fig.add_trace(go.Scatter(x=g["k"], y=lo, mode="lines", line=dict(width=0), fill="tonexty", fillcolor=_rgba(col, 0.18),
                                 showlegend=False, hoverinfo="skip", legendgroup=inst))
        ok = np.isfinite(g["median"].to_numpy())
        fig.add_trace(go.Scatter(x=g["k"][ok], y=g["median"][ok], mode="lines+markers", name=inst, legendgroup=inst,
                                 line=dict(color=col), customdata=g[["censored_frac", "q25", "q75"]][ok],
                                 hovertemplate="k=%{x}<br>median %{y:.4g}<br>IQR %{customdata[1]:.4g} – %{customdata[2]:.4g}"
                                               "<br>censored %{customdata[0]:.0%}<extra>" + inst + "</extra>"))
        if (~ok).any():
            fig.add_trace(go.Scatter(x=g["k"][~ok], y=cap[~ok], mode="markers", legendgroup=inst, showlegend=False,
                                     marker=dict(symbol="circle-open", size=10, color=col, line=dict(width=2)),
                                     customdata=g[["censored_frac"]][~ok],
                                     hovertemplate="k=%{x}<br>median not reached; cap %{y:.4g}<br>censored %{customdata[0]:.0%}<extra>" + inst + "</extra>"))
        if cc is not None and inst in cc.index:
            fig.add_trace(go.Scatter(x=[g["k"].min(), g["k"].max()], y=[cc[inst]] * 2, mode="lines", legendgroup=inst, showlegend=False,
                                     line=dict(color=col, dash="dash", width=1), hovertemplate="coupon-collector reference %{y:.4g}<extra>" + inst + "</extra>"))
    fig.update_layout(**LAYOUT, title="S*(k): KM median, IQR band; open marker = median not reached (at cap)",
                      xaxis_title="starts k", yaxis_title=f"S*(k), {unit_label}", yaxis_type="log")
    return fig, summary


def total_shots(metrics: pd.DataFrame, enc: str, loss: str, alpha: float, colors: dict):
    g = metrics[(metrics["sampler"] == "gmqaoa") & (metrics["encoding"] == enc) & (metrics["loss"] == loss) & (metrics["alpha"] == alpha)]
    fig = make_subplots(1, 2, subplot_titles=("shots per zero-cost shot, 1/P0 (p=0: uniform; ■: SA)", "CX count (dashed: with ancillas)"))
    rows = []
    for inst in colors:
        r = g[g["instance"] == inst].sort_values("p")
        u = metrics[(metrics["instance"] == inst) & (metrics["sampler"] == "uniform")]
        if not len(u):
            continue
        col = colors[inst]
        ps, inv = [0] + r["p"].tolist(), [1 / u["p0"].iloc[0]] + (1 / r["p0"]).tolist()
        fig.add_trace(go.Scatter(x=ps, y=inv, mode="lines+markers", name=inst, legendgroup=inst, line=dict(color=col)), 1, 1)
        s = metrics[(metrics["instance"] == inst) & (metrics["sampler"] == "sa")]
        if len(s) and s["p0"].iloc[0] > 0:
            fig.add_trace(go.Scatter(x=[-0.5], y=[1 / s["p0"].iloc[0]], mode="markers", legendgroup=inst, showlegend=False,
                                     marker=dict(symbol="square", color=col), hovertemplate="SA (sampled) %{y:.3g}<extra>" + inst + "</extra>"), 1, 1)
        fig.add_trace(go.Scatter(x=r["p"], y=r["cx"], mode="lines+markers", legendgroup=inst, showlegend=False, line=dict(color=col)), 1, 2)
        fig.add_trace(go.Scatter(x=r["p"], y=r["cx_anc"], mode="lines", legendgroup=inst, showlegend=False, line=dict(color=col, dash="dash")), 1, 2)
        rows.append(r.assign(shots_per_zero=1 / r["p0"])[["instance", "encoding", "p", "loss", "alpha", "p0", "shots_per_zero", "n_loss_evals_cum",
                                                           "width", "depth", "cx", "width_anc", "depth_anc", "cx_anc"]])
    fig.update_yaxes(type="log")
    fig.update_xaxes(title_text="depth p")
    fig.update_layout(**LAYOUT)
    return fig, pd.concat(rows) if rows else pd.DataFrame()


def rho_qubits(metrics: pd.DataFrame, enc: str):
    u = metrics[metrics["sampler"] == "uniform"].drop_duplicates("instance").copy()
    u["qubits"] = u["n_vars"] * (2 if enc == "binary" else 3)
    fig = go.Figure()
    for i, (fam, g) in enumerate(u.sort_values("qubits").groupby("family")):
        fig.add_trace(go.Scatter(x=g["qubits"], y=g["rho"], mode="lines+markers+text", text=g["instance"], textposition="top center",
                                 name=fam, line=dict(color=PALETTE[i])))
    fig.update_layout(**LAYOUT, title=f"zero-cost density ρ vs qubit count ({enc} encoding) — exact",
                      xaxis_title="qubits", yaxis_title="ρ = m / 4^n", yaxis_type="log")
    return fig, u[["instance", "family", "n_vars", "qubits", "m", "rho"]]


def p0_depth(metrics: pd.DataFrame, enc: str, loss: str, alpha: float, colors: dict):
    g = metrics[(metrics["sampler"] == "gmqaoa") & (metrics["encoding"] == enc) & (metrics["loss"] == loss) & (metrics["alpha"] == alpha)]
    fig = make_subplots(1, 2, subplot_titles=("P0(p)", "P0(p) / ρ with the (2p+1)² reference"))
    for inst in colors:
        r = g[g["instance"] == inst].sort_values("p")
        if not len(r):
            continue
        rho, col = r["rho"].iloc[0], colors[inst]
        fig.add_trace(go.Scatter(x=[0] + r["p"].tolist(), y=[rho] + r["p0"].tolist(), mode="lines+markers", name=inst, legendgroup=inst, line=dict(color=col)), 1, 1)
        fig.add_trace(go.Scatter(x=[0] + r["p"].tolist(), y=[1.0] + (r["p0"] / rho).tolist(), mode="lines+markers", legendgroup=inst, showlegend=False, line=dict(color=col)), 1, 2)
    if len(g):
        ps = np.arange(0, g["p"].max() + 1)
        fig.add_trace(go.Scatter(x=ps, y=(2 * ps + 1) ** 2, mode="lines", name="(2p+1)² reference", line=dict(color="black", dash="dash")), 1, 2)
        if loss == "cvar":
            fig.add_hline(y=alpha, line=dict(color="gray", dash="dot"), annotation_text="P0 = α (CVaR loss is 0 above)", row=1, col=1)
    fig.update_yaxes(type="log")
    fig.update_xaxes(title_text="depth p")
    fig.update_layout(**LAYOUT)
    return fig, g[["instance", "encoding", "p", "loss", "alpha", "rho", "p0", "p0_statevector", "p0_kind", "loss_value", "n_loss_evals", "n_loss_evals_cum"]]


def phi(metrics: pd.DataFrame, order: list[str]):
    f = an.phi_frame(metrics)
    f = f[f["instance"].isin(order)]
    names = {"uniform": "uniform (exact)", "gmqaoa": "GM-QAOA (exact; min over configs)", "sa": "SA (sampled estimate)"}
    fig = make_subplots(1, 2, shared_yaxes=True, subplot_titles=("zero-cost states: φ = N_eff / m", "Graver sign classes: φ / φ_fair"))
    for i, s in enumerate([s for s in names if s in set(f["sampler_family"])]):
        g = f[f["sampler_family"] == s].set_index("instance").reindex(order).reset_index()
        for c, col in enumerate(["phi_state", "phi_class_rel"], start=1):
            fig.add_trace(go.Scatter(x=g["instance"], y=g[col], mode="markers", name=names[s], legendgroup=s, showlegend=c == 1,
                                     marker=dict(color=PALETTE[i], size=10, symbol="square-open" if s == "sa" else "circle")), 1, c)
    fig.add_hline(y=1, line=dict(color="gray", dash="dash"))
    fig.update_layout(**LAYOUT, yaxis_title="fairness (1 = fair)")
    return fig, f


def obs_pred(curves: pd.DataFrame, metrics: pd.DataFrame):
    f = an.full_recovery(curves, metrics)
    y = f["observed_mean"].fillna(f["observed_km_median"])
    ok = np.isfinite(y)
    fig = go.Figure()
    lim = [f["predicted"].min() * 0.5, max(f["predicted"].max(), f["cap"].max()) * 2]
    fig.add_trace(go.Scatter(x=lim, y=lim, mode="lines", line=dict(color="gray", dash="dash"), name="observed = predicted"))
    sym = np.where(f["stream"] == "fair", "circle", np.where(f["stream"] == "sa", "square", "triangle-up"))
    fig.add_trace(go.Scatter(x=f["predicted"][ok], y=y[ok], mode="markers", name="observed (mean)", text=f["instance"][ok] + " · " + f["stream"][ok],
                             marker=dict(color=f["phi_state"][ok], colorscale="Viridis", cmin=0.5, cmax=1, size=11, symbol=sym[ok],
                                         colorbar=dict(title="φ (state)"), line=dict(width=1, color="black")),
                             hovertemplate="%{text}<br>predicted %{x:.4g}<br>observed %{y:.4g}<extra></extra>"))
    if (~ok).any():
        fig.add_trace(go.Scatter(x=f["predicted"][~ok], y=f["cap"][~ok], mode="markers", name="censored (at cap)", text=f["instance"][~ok] + " · " + f["stream"][~ok],
                                 marker=dict(symbol="circle-open", size=11, color="black")))
    fig.update_layout(**LAYOUT, title="Full recovery, zero-cost shots: observed vs predicted (● fair, ■ SA, ▲ GM-QAOA shots)",
                      xaxis_title="predicted", yaxis_title="observed", xaxis_type="log", yaxis_type="log")
    return fig, f


def recovery(curves: pd.DataFrame, metrics: pd.DataFrame, colors: dict, streams: list[str]):
    r = an.recovery_curves(curves)
    r = r[r["instance"].isin(colors) & r["stream"].isin(streams)]
    ceil = metrics.drop_duplicates("instance").set_index("instance")["ceiling"]
    dash = {s: d for s, d in zip(streams, ["solid", "dot", "dashdot", "longdash"])}
    fig = go.Figure()
    for (inst, s), g in r.groupby(["instance", "stream"], sort=False):
        fig.add_trace(go.Scatter(x=g["budget"], y=g["mean"], mode="lines", name=f"{inst} · {s}", legendgroup=inst,
                                 line=dict(color=colors[inst], dash=dash.get(s, "solid"))))
    for inst in colors:
        if inst in ceil.index and ceil[inst] < 1:
            fig.add_hline(y=ceil[inst], line=dict(color=colors[inst], dash="dash", width=1), annotation_text=f"box ceiling {inst}", annotation_font_size=10)
    fig.update_layout(**LAYOUT, title="fraction of G(A) recovered (mean over replicates) — sampled",
                      xaxis_title="zero-cost shots", yaxis_title="fraction recovered, up to sign", xaxis_type="log", yaxis_range=[0, 1.05])
    return fig, r


def share(curves: pd.DataFrame, colors: dict, stream: str, k: int):
    s = an.share_curves(curves)
    s = s[s["instance"].isin(colors) & (s["stream"] == stream) & (s["k"] == k)]
    fig = go.Figure()
    for inst, g in s.groupby("instance", sort=False):
        fig.add_trace(go.Scatter(x=g["budget"], y=g["suff_share"], mode="lines", name=inst, line=dict(color=colors[inst])))
    fig.update_layout(**LAYOUT, title=f"share of (objective, start-set) pairs with a sufficient set, k = {k} — sampled",
                      xaxis_title="zero-cost shot budget", yaxis_title="share sufficient", xaxis_type="log", yaxis_range=[0, 1.05])
    return fig, s
