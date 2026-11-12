"""Tradeoff curves, derived entirely from the tables a run already wrote.

Nothing here reruns an experiment. The only thing computed afresh is circuit resources for
(instance, encoding, depth) combinations the run did not transpile (domain wall outside the
ablation instances); that is a deterministic transpilation, cached in cache/circuits.json.

Derived quantities, per setting (instance, encoding, sampler, p, loss, alpha, k):
  zero_shots    Kaplan–Meier median of S*(k) in zero-cost shots. If the median is not reached
                the value is the cap and `lower_bound` is True (drawn open, never imputed).
  total_shots   zero_shots / P0                     expected total shots to sufficiency
  gate_volume   total_shots * cx                    two-qubit gates executed while sampling
  train_gates   sum over the depths trained on the way to p of
                loss evaluations * 1024 nominal shots * cx at that depth
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from . import CACHE_DIR
from . import analysis as an

NOMINAL_SHOTS = 1024
NOTE = "Noiseless simulation: depth carries no error penalty."
SHOT_METRICS = ("zero_shots", "total_shots", "gate_volume", "gate_volume_with_training")
METRICS = {  # axis choices for the dashboard: column -> label
    "qubits": "qubits", "depth": "circuit depth", "cx": "two-qubit gates per circuit",
    "zero_shots": "zero-cost shots S*(k)", "total_shots": "expected total shots",
    "gate_volume": "total two-qubit gate volume", "loss_evals": "loss evaluations",
    "k": "starts k", "p0": "P0", "p": "rounds p",
}
HIGHER_IS_BETTER = ("p0",)


# ------------------------------------------------------------------ Pareto
def pareto_mask(x, y, x_lower: bool = True, y_lower: bool = True, eligible=None) -> np.ndarray:
    """True for points not beaten on both axes: no other eligible point is at least as good on
    x and y and strictly better on one. Exact ties are all kept. NaN/inf and ineligible points
    are never on the frontier and never beat anything."""
    sx = np.asarray(x, dtype=float) * (1 if x_lower else -1)
    sy = np.asarray(y, dtype=float) * (1 if y_lower else -1)
    ok = np.isfinite(sx) & np.isfinite(sy)
    if eligible is not None:
        ok &= np.asarray(eligible, dtype=bool)
    mask = np.zeros(len(sx), dtype=bool)
    idx = np.flatnonzero(ok)
    for i in idx:
        beaten = (sx[idx] <= sx[i]) & (sy[idx] <= sy[i]) & ((sx[idx] < sx[i]) | (sy[idx] < sy[i]))
        mask[i] = not beaten.any()
    return mask


def frontier(df: pd.DataFrame, x: str, y: str, by: list[str] | None = None) -> pd.Series:
    """Frontier flag per row, computed within each `by` group. Lower is better except for P0.
    Lower-bound (censored) points and simulated annealing (a reference) are not eligible."""
    elig = df["sampler"].ne("sa").to_numpy()
    if x in SHOT_METRICS or y in SHOT_METRICS:
        elig &= ~df["lower_bound"].to_numpy()
    out = pd.Series(False, index=df.index)
    groups = df.groupby(by, sort=False).indices.values() if by else [np.arange(len(df))]
    for pos in groups:
        sub = df.iloc[pos]
        out.iloc[pos] = pareto_mask(sub[x], sub[y], x not in HIGHER_IS_BETTER, y not in HIGHER_IS_BETTER, elig[pos])
    return out


# ------------------------------------------------------------------ circuit resources not in the table
def _matrices() -> dict:
    from .config import load_config
    from .instances import instance_ladder
    return {i.name: i.A for i in instance_ladder(load_config())}


def circuit_cost(name: str, encoding: str, p: int, level: int = 1) -> dict | None:
    """Transpiled resources for a combination the run did not record (cached on disk)."""
    from .graver import _key
    from .qaoa import circuit_resources

    A = _matrices().get(name)
    if A is None:
        return None
    f = CACHE_DIR / "circuits.json"
    cache = json.loads(f.read_text()) if f.exists() else {}
    key = f"{_key(A)}:{encoding}:{p}:{level}"
    if key not in cache:
        a, b = circuit_resources(A, encoding, p, False, level), circuit_resources(A, encoding, p, True, level)
        cache[key] = dict(width=a["width"], depth=a["depth"], cx=a["cx"], depth_2q=a["depth_2q"],
                          width_anc=b["width"], depth_anc=b["depth"], cx_anc=b["cx"])
        tmp = f.with_suffix(".tmp")
        tmp.write_text(json.dumps(cache, indent=0, sort_keys=True))
        tmp.replace(f)
    return cache[key]


def loss_label(loss: str, alpha: float) -> str:
    return f"cvar α={alpha:g}" if loss == "cvar" else loss


# ------------------------------------------------------------------ the settings table
def _train_gates(g: pd.DataFrame) -> pd.Series:
    """Cumulative training gates along one depth ladder. Depths trained between two recorded
    depths (warm-start stepping stones) are charged at their own gate count; cx is linear in p."""
    g = g.sort_values("p")
    total, prev_cum, prev_p, out = 0.0, 0.0, 0, []
    for p, cx, ev, cum in zip(g["p"], g["cx"], g["n_loss_evals"], g["n_loss_evals_cum"]):
        gap = cum - ev - prev_cum                       # evaluations at unrecorded depths prev_p+1 .. p-1
        if gap > 0 and p - prev_p > 1:
            total += gap * NOMINAL_SHOTS * cx / p * (prev_p + p) / 2
        total += ev * NOMINAL_SHOTS * cx
        out.append(total)
        prev_cum, prev_p = cum, p
    return pd.Series(out, index=g.index)


def settings(results: pd.DataFrame, metrics: pd.DataFrame, derive_domain_wall: bool = True) -> pd.DataFrame:
    """One row per parameter setting with every cost metric. See the module docstring."""
    M = metrics[metrics["sampler"].isin(["uniform", "gmqaoa", "sa"])].copy()
    M["derived"] = False
    gm = M[M["sampler"] == "gmqaoa"]
    if derive_domain_wall and len(gm):
        # P0, S* and training are identical across encodings (verified by the test suite and by
        # p0_statevector), so a domain-wall setting differs from its binary twin only in the circuit.
        have = set(map(tuple, gm[["instance", "encoding", "p", "loss", "alpha"]].to_numpy().tolist()))
        extra = []
        for _, r in gm[gm["encoding"] == "binary"].iterrows():
            if (r["instance"], "domain_wall", r["p"], r["loss"], r["alpha"]) in have:
                continue
            c = circuit_cost(r["instance"], "domain_wall", int(r["p"]))
            if c is None:
                continue
            extra.append({**r.to_dict(), **c, "encoding": "domain_wall", "n_qubits": 3 * r["n_vars"], "derived": True,
                          "p0_statevector": np.nan})
        if extra:
            M = pd.concat([M, pd.DataFrame(extra)], ignore_index=True)
    M.loc[M["sampler"] == "uniform", ["cx", "depth"]] = 0.0        # no entangling circuit at p = 0
    M["train_gates"] = 0.0
    for _, g in M[M["sampler"] == "gmqaoa"].groupby(["instance", "encoding", "loss", "alpha"], sort=False):
        M.loc[g.index, "train_gates"] = _train_gates(g)

    R = results[results["sampler"].isin(["uniform", "sa"])]
    km = an.km_summary(R, ["instance", "sampler", "k"], "zero").rename(columns={"sampler": "stream_key"})
    km["lower_bound"] = ~np.isfinite(km["median"])
    km["zero_shots"] = np.where(km["lower_bound"], km["cap"], km["median"])
    M["stream_key"] = np.where(M["sampler"] == "sa", "sa", "uniform")
    S = M.merge(km[["instance", "stream_key", "k", "zero_shots", "lower_bound", "censored_frac", "cap"]],
                on=["instance", "stream_key"], how="inner")
    S["qubits"] = S["n_qubits"]
    S["loss_evals"] = S["n_loss_evals_cum"]
    S["loss_label"] = [loss_label(l, a) for l, a in zip(S["loss"], S["alpha"])]
    S["total_shots"] = S["zero_shots"] / S["p0"]
    S["gate_volume"] = S["total_shots"] * S["cx"]
    S["gate_volume_with_training"] = S["gate_volume"] + S["train_gates"]
    S["p0_exact"] = S["sampler"] != "sa"
    S["setting"] = (S["instance"] + " · " + S["sampler"] + " · " + S["encoding"] + " · p=" + S["p"].astype(str) + " · "
                    + S["loss_label"] + " · k=" + S["k"].astype(str))
    order = {n: i for i, n in enumerate(an.instance_order(metrics))}
    S["_o"] = S["instance"].map(order)
    cols = ["instance", "family", "encoding", "sampler", "p", "loss", "alpha", "loss_label", "k", "qubits", "depth", "cx",
            "p0", "p0_exact", "zero_shots", "total_shots", "lower_bound", "censored_frac", "cap", "gate_volume",
            "loss_evals", "train_gates", "gate_volume_with_training", "derived", "setting"]
    return S.sort_values(["_o", "sampler", "encoding", "loss", "alpha", "p", "k"])[cols].reset_index(drop=True)


def primary(S: pd.DataFrame) -> tuple[str, str]:
    """(encoding, loss_label) of the configuration with the most GM-QAOA rows that were actually run."""
    g = S[(S["sampler"] == "gmqaoa") & ~S["derived"]]
    return g.groupby(["encoding", "loss_label"]).size().idxmax()


def depth_vs_shots(S: pd.DataFrame, k: int) -> pd.DataFrame:
    """Figure 1 data: uniform (p = 0) and primary GM-QAOA along p, plus SA, at fixed k."""
    enc, lab = primary(S)
    d = S[(S["k"] == k) & ((S["sampler"] != "gmqaoa") | ((S["encoding"] == enc) & (S["loss_label"] == lab)))].copy()
    d["frontier"] = frontier(d, "cx", "total_shots", ["instance"])
    return d


def pareto_table(S: pd.DataFrame) -> pd.DataFrame:
    """Pareto-optimal settings per instance for gates per circuit vs expected total shots, at k = 1 and k_max."""
    rows = []
    for k in sorted({int(S["k"].min()), int(S["k"].max())}):
        d = depth_vs_shots(S, k)
        rows.append(d[d["frontier"]])
    t = pd.concat(rows)
    order = {n: i for i, n in enumerate(dict.fromkeys(S["instance"]))}
    t = t.assign(_o=t["instance"].map(order)).sort_values(["_o", "k", "cx"])
    return t[["instance", "k", "sampler", "p", "qubits", "cx", "p0", "zero_shots", "total_shots", "gate_volume",
              "loss_evals", "train_gates"]].reset_index(drop=True)


# ------------------------------------------------------------------ matplotlib figures (PDF)
def _finish(fig, handles, labels, title, ncol=4):
    h = fig.get_figheight()
    rows = int(np.ceil(len(labels) / ncol))
    fig.suptitle(title, fontsize=8)
    fig.tight_layout(rect=(0, (0.22 * rows + 0.32) / h, 1, 1 - 0.28 / h))
    fig.legend(handles, labels, loc="lower center", ncol=min(ncol, len(labels)), frameon=False, bbox_to_anchor=(0.5, 0.2 / h))
    fig.text(0.5, 0.06 / h, NOTE, ha="center", va="bottom", fontsize=6.5, style="italic", color="0.3")


def _legend(axes):
    by = {}
    for ax in axes:
        by.update(dict(zip(*ax.get_legend_handles_labels()[::-1])))
    return list(by.values()), list(by.keys())


def _points(ax, d, x, y, color, marker="o", label=None, text=None, ms=4):
    """Filled markers; open markers for censored lower bounds."""
    lb = d["lower_bound"].to_numpy() if (x in SHOT_METRICS or y in SHOT_METRICS) else np.zeros(len(d), dtype=bool)
    ax.plot(d[x][~lb], d[y][~lb], marker, ms=ms, color=color, lw=0, label=label)
    if lb.any():
        ax.plot(d[x][lb], d[y][lb], marker, ms=ms + 1, mfc="none", mec=color, lw=0, label="lower bound (median not reached)")
    if text is not None:
        for xi, yi, t in zip(d[x], d[y], text):
            if np.isfinite(xi) and np.isfinite(yi):
                ax.annotate(str(t), (xi, yi), fontsize=5.5, xytext=(2.5, 2.5), textcoords="offset points")


def _frontier_line(ax, d, x, y, label="Pareto frontier"):
    f = d[d["frontier"]].sort_values([x, y])
    if len(f):
        ax.plot(f[x], f[y], "-", color="k", lw=0.9, alpha=0.75, label=label, zorder=1)


def _S(tables):
    return settings(tables["results"], tables["metrics"])


def fig_depth_vs_shots(tables, order, k=None):
    plt = an._style()
    S = _S(tables)
    k = int(S["k"].min()) if k is None else k
    d = depth_vs_shots(S, k)
    fig, axes = an._grid(plt, len(order))
    for ax, inst in zip(axes, order):
        g = d[d["instance"] == inst]
        pts = g[g["sampler"] != "sa"].sort_values("p")
        ax.plot(pts["cx"], pts["total_shots"], "-", color=an.OKABE[0], lw=0.5, alpha=0.5)
        _points(ax, pts, "cx", "total_shots", an.OKABE[0], label="uniform (p=0) and GM-QAOA", text=["p=%d" % p for p in pts["p"]])
        _frontier_line(ax, pts, "cx", "total_shots")
        for _, r in g[g["sampler"] == "sa"].iterrows():
            ax.axhline(r["total_shots"], color=an.OKABE[1], ls="--", lw=0.8, label="simulated annealing (sampled; no gates)")
        ax.set_yscale("log"); ax.set_title(inst); ax.set_xlabel("two-qubit gates per circuit")
    axes[0].set_ylabel("expected total shots")
    _finish(fig, *_legend(axes), f"Depth versus shots at $k$ = {k}: $S^*(k)/P_0(p)$ (KM median) against CX per circuit", ncol=2)
    return fig


def fig_total_work(tables, order, k=None):
    plt = an._style()
    S = _S(tables)
    k = int(S["k"].min()) if k is None else k
    enc, lab = primary(S)
    d = S[(S["k"] == k) & (S["sampler"] == "gmqaoa") & (S["encoding"] == enc) & (S["loss_label"] == lab)].copy()
    d["frontier"] = frontier(d, "p", "gate_volume", ["instance"])
    fig, axes = an._grid(plt, len(order))
    for ax, inst in zip(axes, order):
        g = d[d["instance"] == inst].sort_values("p")
        if not len(g):
            continue
        for col, color, name in [("gate_volume", an.OKABE[0], "sampling only"), ("gate_volume_with_training", an.OKABE[1], "sampling + training")]:
            ax.plot(g["p"], g[col], "-", color=color, lw=0.6, alpha=0.6)
            _points(ax, g, "p", col, color, label=name)
            ok = g[~g["lower_bound"]]
            if len(ok):
                best = ok.loc[ok[col].idxmin()]
                ax.plot([best["p"]], [best[col]], "*", ms=9, mfc="none", mec=color, mew=0.9, label="minimizing $p$")
                ax.annotate("p=%d" % best["p"], (best["p"], best[col]), fontsize=5.5, xytext=(3, -8), textcoords="offset points")
        _frontier_line(ax, g, "p", "gate_volume", "Pareto frontier (sampling only)")
        ax.set_yscale("log"); ax.set_title(inst); ax.set_xlabel("rounds $p$")
        ax.xaxis.set_major_locator(plt.MaxNLocator(integer=True, nbins=6))
    axes[0].set_ylabel("two-qubit gate volume")
    _finish(fig, *_legend(axes), f"Total work at $k$ = {k}: total shots × CX per circuit; training = loss evaluations × {NOMINAL_SHOTS} shots × CX", ncol=3)
    return fig


def fig_starts_vs_shots(tables, order):
    plt = an._style()
    S = _S(tables)
    d = S[S["sampler"].isin(["uniform", "sa"])].copy()
    d["frontier"] = frontier(d, "k", "zero_shots", ["instance"])
    fig, axes = an._grid(plt, len(order))
    for ax, inst in zip(axes, order):
        g = d[d["instance"] == inst]
        fair, sa = g[g["sampler"] == "uniform"].sort_values("k"), g[g["sampler"] == "sa"].sort_values("k")
        _points(ax, sa, "k", "zero_shots", an.OKABE[1], marker="s", label="simulated annealing (reference)", ms=2.5)
        fr = fair[fair["frontier"]]
        _points(ax, fair, "k", "zero_shots", an.OKABE[0], label="fair stream (uniform / GM-QAOA)", ms=3)
        _frontier_line(ax, fair, "k", "zero_shots")
        for _, r in fr.iterrows():
            ax.annotate("k=%d" % r["k"], (r["k"], r["zero_shots"]), fontsize=5, xytext=(2, 3), textcoords="offset points")
        ax.set_yscale("log"); ax.set_title(inst); ax.set_xlabel("starts $k$")
        ax.xaxis.set_major_locator(plt.MaxNLocator(integer=True, nbins=5))
    axes[0].set_ylabel("$S^*(k)$, zero-cost shots")
    _finish(fig, *_legend(axes), "Starts versus shots: KM median of $S^*(k)$ (sampled); frontier points labeled", ncol=2)
    return fig


def encoding_frame(S: pd.DataFrame) -> pd.DataFrame:
    _, lab = primary(S)
    d = S[(S["sampler"] == "gmqaoa") & (S["loss_label"] == lab) & (S["k"] == S["k"].min())].copy()
    d["frontier"] = frontier(d, "qubits", "cx", ["instance", "p"])
    return d


def fig_encoding(tables, order):
    plt = an._style()
    d = encoding_frame(_S(tables))
    fig, axes = an._grid(plt, len(order))
    for ax, inst in zip(axes, order):
        g = d[d["instance"] == inst]
        for p, gp in g.groupby("p"):
            gp = gp.sort_values("qubits")
            ax.plot(gp["qubits"], gp["cx"], "-", color="0.6", lw=0.5, zorder=1)
        for enc, marker, color in [("binary", "o", an.OKABE[0]), ("domain_wall", "s", an.OKABE[1])]:
            ge = g[g["encoding"] == enc]
            _points(ax, ge, "qubits", "cx", color, marker=marker, label=enc.replace("_", " "), text=["p=%d" % p for p in ge["p"]], ms=3.5)
        f = g[g["frontier"]]
        ax.plot(f["qubits"], f["cx"], "o", ms=7.5, mfc="none", mec="k", mew=0.7, lw=0, label="Pareto-optimal at its $p$")
        ax.set_yscale("log"); ax.set_title(inst); ax.set_xlabel("qubits")
        ax.margins(x=0.25)
    axes[0].set_ylabel("two-qubit gates per circuit")
    _finish(fig, *_legend(axes), "Encoding: qubits against CX per circuit at each $p$ (exact; grey lines join the two encodings at one $p$)", ncol=3)
    return fig


def loss_frame(S: pd.DataFrame) -> pd.DataFrame:
    enc, _ = primary(S)
    d = S[(S["sampler"] == "gmqaoa") & (S["encoding"] == enc) & (S["k"] == S["k"].min())].copy()
    d["frontier"] = frontier(d, "loss_evals", "p0", ["instance"])
    return d


def fig_loss(tables, order):
    plt = an._style()
    d = loss_frame(_S(tables))
    multi = [i for i in order if d[d["instance"] == i]["loss_label"].nunique() > 1]
    show = multi or order
    labels = sorted(d["loss_label"].unique())
    colors = {lab: an.OKABE[i % len(an.OKABE)] for i, lab in enumerate(labels)}
    fig, axes = an._grid(plt, len(show), ncols=3, row_h=2.2)
    for ax, inst in zip(axes, show):
        g = d[d["instance"] == inst]
        for lab, gl in g.groupby("loss_label"):
            gl = gl.sort_values("p")
            ax.plot(gl["loss_evals"], gl["p0"], "-", color=colors[lab], lw=0.5, alpha=0.6)
            _points(ax, gl, "loss_evals", "p0", colors[lab], label=f"loss: {lab}", text=["p=%d" % p for p in gl["p"]], ms=3.5)
        _frontier_line(ax, g, "loss_evals", "p0", "Pareto frontier (higher $P_0$ is better)")
        ax.set_xscale("log"); ax.set_yscale("log"); ax.set_title(inst); ax.set_xlabel("loss evaluations (cumulative)")
    axes[0].set_ylabel("$P_0(p)$ reached")
    _finish(fig, *_legend(axes), "Loss: $P_0$ reached against training cost (exact)", ncol=3)
    return fig


FIGURES = {"tradeoff_depth_vs_shots": fig_depth_vs_shots, "tradeoff_total_work": fig_total_work,
           "tradeoff_starts_vs_shots": fig_starts_vs_shots, "tradeoff_encoding": fig_encoding, "tradeoff_loss": fig_loss}

PARETO_HEADER = {"instance": "Instance", "k": "$k$", "sampler": "Sampler", "p": "$p$", "qubits": "Qubits", "cx": "CX / circuit",
                 "p0": "$P_0$", "zero_shots": "$S^*(k)$", "total_shots": "Total shots", "gate_volume": "Gate volume",
                 "loss_evals": "Loss evals"}


# ------------------------------------------------------------------ dashboard: generic tradeoff view
TRACE = {"p": "rounds p", "k": "starts k", "encoding": "encoding", "loss": "loss", "alpha": "CVaR α"}
PRESETS = {
    "1 · Depth vs shots": dict(x="cx", y="total_shots", trace="p", logx=False, logy=True, p="all", k=None, encoding=None, loss=None),
    "2 · Total work": dict(x="p", y="gate_volume", trace="p", logx=False, logy=True, p="all", k=None, encoding=None, loss=None),
    "3 · Starts vs shots": dict(x="k", y="zero_shots", trace="k", logx=False, logy=True, p=None, k="all", encoding=None, loss=None),
    "4 · Encoding": dict(x="qubits", y="cx", trace="encoding", logx=False, logy=True, p="all", k=None, encoding="all", loss=None),
    "5 · Loss": dict(x="loss_evals", y="p0", trace="loss", logx=True, logy=True, p="all", k=None, encoding=None, loss="all"),
}


def select_points(S: pd.DataFrame, instances, x: str, y: str, trace: str, fixed: dict, with_training: bool = False,
                  references: bool = True) -> pd.DataFrame:
    """Rows to plot. `fixed` maps encoding / loss_label / p / k to a value or "all"; the traced
    parameter is always free. Uniform sampling joins as the p = 0 point when tracing p; simulated
    annealing joins as a reference. Adds x_val, y_val, label, frontier (per instance)."""
    S = S[S["instance"].isin(list(instances))]
    free = {"p": "p", "k": "k", "encoding": "encoding", "loss": "loss_label", "alpha": "loss_label"}[trace]
    gm = S[S["sampler"] == "gmqaoa"]
    if trace == "alpha":
        gm = gm[gm["loss"] == "cvar"]
    for col in ("encoding", "loss_label", "p", "k"):
        v = fixed.get(col, "all")
        if col != free and v != "all" and v is not None:
            gm = gm[gm[col] == v]
    parts = [gm]
    kf = fixed.get("k", "all")
    keep_k = (lambda d: d) if (free == "k" or kf in ("all", None)) else (lambda d: d[d["k"] == kf])
    if trace == "p":
        parts.append(keep_k(S[S["sampler"] == "uniform"]))
    if references:
        parts.append(keep_k(S[S["sampler"] == "sa"]))
    d = pd.concat(parts, ignore_index=True)
    col = lambda m: "gate_volume_with_training" if (m == "gate_volume" and with_training) else m
    d["x_val"], d["y_val"] = d[col(x)].astype(float), d[col(y)].astype(float)
    d["x_metric"], d["y_metric"] = col(x), col(y)
    d["is_lower_bound"] = d["lower_bound"] & ((col(x) in SHOT_METRICS) or (col(y) in SHOT_METRICS))
    d["label"] = {"p": "p=" + d["p"].astype(str), "k": "k=" + d["k"].astype(str), "encoding": d["encoding"],
                  "loss": d["loss_label"], "alpha": d["loss_label"]}[trace]
    f = d.rename(columns={"x_val": "_x", "y_val": "_y"})
    d["frontier"] = frontier(f.assign(**{col(x): f["_x"], col(y): f["_y"]}), col(x), col(y), ["instance"]).to_numpy()
    return d


def plotly_tradeoff(d: pd.DataFrame, x: str, y: str, logx: bool, logy: bool, colors: dict, with_training: bool = False):
    import plotly.graph_objects as go

    lab = lambda m: METRICS[m] + (" + training" if (m == "gate_volume" and with_training) else "")
    fig = go.Figure()
    symbol = {"gmqaoa": "circle", "uniform": "diamond", "sa": "square"}
    hover = ("%{customdata[0]}<br>" + lab(x) + ": %{x:.4g}<br>" + lab(y) + ": %{y:.4g}<br>P0: %{customdata[1]:.4g}"
             "<br>censored: %{customdata[2]:.0%}%{customdata[3]}<extra></extra>")
    for inst, g in d.groupby("instance", sort=False):
        col = colors[inst]
        pts = g[np.isfinite(g["x_val"]) & np.isfinite(g["y_val"])]
        f = pts[pts["frontier"]].sort_values(["x_val", "y_val"])
        if len(f):
            fig.add_trace(go.Scatter(x=f["x_val"], y=f["y_val"], mode="lines", line=dict(color=col, width=3), opacity=0.55,
                                     legendgroup=inst, showlegend=False, hoverinfo="skip"))
        sym = [symbol[s] + ("-open" if lb else "") for s, lb in zip(pts["sampler"], pts["is_lower_bound"])]
        note = np.where(pts["is_lower_bound"], "<br><b>lower bound</b> (median not reached)", "") + np.where(
            pts["frontier"], "<br><b>on the Pareto frontier</b>", "") + np.where(pts["derived"], "<br>circuit derived in analysis", "")
        fig.add_trace(go.Scatter(
            x=pts["x_val"], y=pts["y_val"], mode="markers+text", name=inst, legendgroup=inst, text=pts["label"],
            textposition="top center", textfont=dict(size=9),
            marker=dict(color=col, symbol=sym, size=np.where(pts["frontier"], 13, 9), line=dict(width=np.where(pts["frontier"], 2, 1), color=col)),
            customdata=np.column_stack([pts["setting"], pts["p0"], pts["censored_frac"], note]), hovertemplate=hover))
        sa = g[(g["sampler"] == "sa") & ~np.isfinite(g["x_val"]) & np.isfinite(g["y_val"])]
        xs = pts.loc[pts["x_val"] > 0, "x_val"] if logx else pts["x_val"]
        if len(sa) and len(xs):                                            # no gate count: horizontal reference
            for _, r in sa.drop_duplicates("y_val").iterrows():            # (a data trace, so log axes work)
                fig.add_trace(go.Scatter(x=[xs.min(), xs.max()], y=[r["y_val"]] * 2, mode="lines", legendgroup=inst,
                                         showlegend=False, line=dict(color=col, dash="dash", width=1.2),
                                         hovertemplate=f"simulated annealing (sampled) · {inst} · k={r['k']}<br>"
                                                       + lab(y) + ": %{y:.4g}<extra></extra>"))
    fig.update_layout(template="plotly_white", margin=dict(l=60, r=20, t=30, b=90), legend=dict(orientation="h", y=-0.22),
                      xaxis_title=lab(x), yaxis_title=lab(y), font=dict(size=13), height=560,
                      xaxis_type="log" if logx else "linear", yaxis_type="log" if logy else "linear")
    fig.add_annotation(text=NOTE, xref="paper", yref="paper", x=0, y=-0.2, showarrow=False, font=dict(size=11, color="gray"))
    return fig
