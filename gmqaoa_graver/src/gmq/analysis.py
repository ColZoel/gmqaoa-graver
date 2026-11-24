"""Analysis: Kaplan–Meier summaries, tidy frames for every figure, PDF figures and LaTeX tables.

Censored replicates (S* > cap) are never imputed: medians and quartiles come from
Kaplan–Meier (lifelines); where a quantile is not reached it is reported as inf and drawn as
an open marker at the cap.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .encoding import n_qubits
from .runner import FAIR, TABLES, ordered_instances

KEYS = ["instance", "encoding", "sampler", "p", "loss", "alpha"]


# ------------------------------------------------------------------ loading
def load(results_dir: str | Path) -> dict[str, pd.DataFrame]:
    d = Path(results_dir)
    return {t: pd.read_parquet(d / f"{t}.parquet") for t in TABLES if (d / f"{t}.parquet").exists()}


def latest_hash(tables: dict[str, pd.DataFrame]) -> str:
    """Config hash with the most result rows (the default view)."""
    return tables["results"]["config_hash"].value_counts().idxmax()


def compatible_runs(results: pd.DataFrame) -> list[tuple[str, ...]]:
    """Groups of config hashes that can be shown together: on every instance they share, their fair
    zero-cost stream drew the same per-replicate rng_seed (same rng_seed config, hence the same
    problems, starts and fair stream). Each group lists the hash with the most samplers first (the
    baseline run), then by row count. Only groups of two or more hashes are returned.
    `results` needs config_hash, instance, replicate, rng_seed, sampler and stream."""
    fair = results[results["stream"] == "fair"]
    seeds = {h: set(map(tuple, fair[fair["config_hash"] == h][["instance", "replicate", "rng_seed"]]
                        .drop_duplicates().to_numpy().tolist())) for h in results["config_hash"].unique()}
    insts = {h: {s[0] for s in v} for h, v in seeds.items()}

    def ok(a, b):
        shared = insts[a] & insts[b]
        return bool(shared) and {s for s in seeds[a] if s[0] in shared} == {s for s in seeds[b] if s[0] in shared}

    rank = results.groupby("config_hash").agg(n_samplers=("sampler", "nunique"), n=("sampler", "size"))
    hashes = sorted(seeds, key=lambda h: (-rank.loc[h, "n_samplers"], -rank.loc[h, "n"], h))
    groups, used = [], set()
    for h in hashes:
        if h in used:
            continue
        g = [h] + [o for o in hashes if o != h and o not in used and ok(h, o)]
        used.update(g)
        if len(g) > 1:
            groups.append(tuple(g))
    return groups


def combine_runs(tables: dict[str, pd.DataFrame], hashes) -> dict[str, pd.DataFrame]:
    """Restrict every table to the given config hashes. With several hashes, a setting
    (instance, encoding, sampler, p, loss, alpha) present in more than one run is taken from the
    first hash listed only, so shared settings (uniform, a repeated CVaR level) are not doubled.
    The config_hash column keeps each row's own run."""
    hashes = list(hashes)
    out = {}
    for t, df in tables.items():
        parts, seen = [], None
        for h in hashes:
            d = df[df["config_hash"] == h]
            if seen is not None and len(d):
                d = d[~pd.MultiIndex.from_frame(d[KEYS]).isin(seen)]
            parts.append(d)
            keys = pd.MultiIndex.from_frame(d[KEYS].drop_duplicates())
            seen = keys if seen is None else seen.append(keys)
        out[t] = pd.concat(parts, ignore_index=True) if len(parts) > 1 else parts[0]
    return out


def instance_order(metrics: pd.DataFrame) -> list[str]:
    m = metrics.drop_duplicates("instance").sort_values(["graver_size", "n_vars", "instance"])
    return m["instance"].tolist()


def instance_table(cfg: dict) -> pd.DataFrame:
    """Instance characteristics straight from ground truth (no experiment needed)."""
    import copy

    from .instances import make_problem
    rows = []
    for inst, t in ordered_instances(cfg):
        prob = make_problem(copy.deepcopy(inst), cfg)
        n_use, c_use = t.ceiling_truncated(inst.upper)
        rows.append(dict(instance=inst.name, n_vars=inst.n_vars, qubits_binary=n_qubits("binary", inst.n_vars),
                         qubits_domain_wall=n_qubits("domain_wall", inst.n_vars), graver_size=len(t.graver),
                         m=t.m, rho=t.rho, ceiling=t.ceiling, usable=n_use, ceiling_usable=c_use,
                         zero_vector_counted=t.has_zero_vector, feasible_points=len(prob.feasible)))
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ Kaplan–Meier
def km_quantiles(durations, observed) -> dict:
    """KM median and quartiles of a right-censored sample. inf = quantile not reached."""
    from lifelines import KaplanMeierFitter

    d = np.asarray(durations, dtype=float)
    e = np.asarray(observed, dtype=bool)
    out = dict(n=len(d), censored_frac=float(1 - e.mean()) if len(d) else np.nan)
    if len(d) == 0:
        return {**out, "median": np.nan, "q25": np.nan, "q75": np.nan}
    if not e.any():
        return {**out, "median": np.inf, "q25": np.inf, "q75": np.inf}
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")        # lifelines notes that it reads quantiles off the KM step function
        kmf = KaplanMeierFitter().fit(d, e)
        return {**out, "median": float(kmf.percentile(0.5)), "q25": float(kmf.percentile(0.75)),
                "q75": float(kmf.percentile(0.25))}


def km_summary(results: pd.DataFrame, by: list[str], unit: str = "zero") -> pd.DataFrame:
    """KM summary of S* per group. unit = 'zero' (zero-cost shots) or 'total' (all shots)."""
    col, cap = ("s_star_zero", "cap_zero") if unit == "zero" else ("s_star_total", "cap_total")
    rows = []
    for key, g in results.groupby(by, sort=False, observed=True):
        dur = np.where(g["censored"], g[cap], g[col])
        q = km_quantiles(dur, ~g["censored"].to_numpy())
        key = key if isinstance(key, tuple) else (key,)
        rows.append({**dict(zip(by, key)), **q, "cap": float(g[cap].max())})
    return pd.DataFrame(rows)


def one_stream_per_fair(results: pd.DataFrame) -> pd.DataFrame:
    """Zero-cost S* is identical for every fair sampler (same stream), so keep one copy."""
    fair = results[results["sampler"] == "uniform"].assign(stream_label="fair (uniform / GM-QAOA)")
    other = results[~results["sampler"].isin(FAIR)]
    other = other.assign(stream_label=other["sampler"] + np.where(other["sampler"] == "gmqaoa_sv", " " + other["encoding"], ""))
    return pd.concat([fair, other], ignore_index=True)


def sstar_curves(results: pd.DataFrame, unit: str = "zero") -> pd.DataFrame:
    """KM median/IQR of S*(k) per instance and stream."""
    if unit == "zero":
        df = one_stream_per_fair(results)
        return km_summary(df, ["instance", "stream_label", "k"], "zero")
    return km_summary(results, KEYS + ["k"], "total")


def plateau(curve: pd.DataFrame) -> float:
    """First k with S*(k+1) >= 0.95 S*(k) on the KM medians (nan if never, or median not reached)."""
    c = curve.sort_values("k")
    med, ks = c["median"].to_numpy(), c["k"].to_numpy()
    for i in range(len(c) - 1):
        if np.isfinite(med[i]) and med[i + 1] >= 0.95 * med[i]:
            return float(ks[i])
    return np.nan


def sstar_table(results: pd.DataFrame, metrics: pd.DataFrame) -> pd.DataFrame:
    cur = sstar_curves(results, "zero")
    k_max = int(cur["k"].max())
    cc = metrics.drop_duplicates("instance").set_index("instance")
    rows = []
    for (inst, lab), g in cur.groupby(["instance", "stream_label"], sort=False):
        g = g.set_index("k")
        rows.append(dict(instance=inst, stream=lab, s1_median=g.loc[1, "median"], s1_q25=g.loc[1, "q25"],
                         s1_q75=g.loc[1, "q75"], s1_censored=g.loc[1, "censored_frac"],
                         skmax_median=g.loc[k_max, "median"], skmax_censored=g.loc[k_max, "censored_frac"],
                         plateau_k=plateau(g.reset_index()), cc_reference=cc.loc[inst, "cc_reference"],
                         cap=g["cap"].max(), reachable_sufficient=cc.loc[inst, "reachable_sufficient_share"]))
    out = pd.DataFrame(rows)
    order = {n: i for i, n in enumerate(instance_order(metrics))}
    return out.sort_values(by=["instance", "stream"], key=lambda s: s.map(order) if s.name == "instance" else s).reset_index(drop=True)


def flip_summary(results: pd.DataFrame) -> pd.DataFrame:
    """How often sufficiency, once reached, is lost again at a later checkpoint."""
    df = one_stream_per_fair(results)
    g = df[~df["censored"]].groupby(["instance", "stream_label"], sort=False)
    return g.agg(reached=("flips_back", "size"), flipped_back=("flips_back", lambda s: int((s > 0).sum())),
                 insufficient_at_cap=("sufficient_at_cap", lambda s: int((~s).sum()))).reset_index()


def ks_fair_vs_real(results: pd.DataFrame) -> pd.DataFrame:
    """Two-sample KS: S*(k) from the uniform zero-cost stream versus real GM-QAOA shot streams.

    Objectives inside one replicate share a stream, so they are not independent. The headline
    test therefore uses one number per replicate (S* averaged over objectives; censored values
    set just above the shared cap). Per-objective tests (n = replicates each) are reported with a
    Bonferroni-adjusted minimum p-value.
    """
    from scipy.stats import ks_2samp

    rows = []
    sv = results[results["sampler"] == "gmqaoa_sv"]
    fair = results[results["sampler"] == "uniform"]
    for (inst, enc), g in sv.groupby(["instance", "encoding"], sort=False):
        f = fair[fair["instance"] == inst]
        for k in sorted({1, int(g["k"].max())}):
            a, b = g[g["k"] == k], f[f["k"] == k]
            top = max(a["cap_zero"].max(), b["cap_zero"].max()) + 1
            a = a.assign(v=np.where(a["censored"], top, a["s_star_zero"]))
            b = b.assign(v=np.where(b["censored"], top, b["s_star_zero"]))
            rep = ks_2samp(a.groupby("replicate")["v"].mean(), b.groupby("replicate")["v"].mean())
            per_obj = [ks_2samp(a.loc[a["objective"] == o, "v"], b.loc[b["objective"] == o, "v"]).pvalue
                       for o in sorted(a["objective"].unique())]
            rows.append(dict(instance=inst, encoding=enc, p=int(g["p"].iloc[0]), k=k,
                             n_replicates=a["replicate"].nunique(), ks_stat=rep.statistic, p_value=rep.pvalue,
                             min_p_per_objective_bonferroni=min(1.0, min(per_obj) * len(per_obj)),
                             n_objectives=len(per_obj)))
    return pd.DataFrame(rows)


def recovery_curves(curves: pd.DataFrame) -> pd.DataFrame:
    c = curves[curves["k"] == 1]
    return c.groupby(["instance", "stream", "budget"], sort=False)["recovery_frac"].agg(["mean", "min", "max"]).reset_index()


def share_curves(curves: pd.DataFrame) -> pd.DataFrame:
    """Share of (objective, start-set) pairs with a sufficient set at each zero-cost shot budget."""
    return curves.groupby(["instance", "stream", "budget", "k"], sort=False)["suff_share"].mean().reset_index()


def full_recovery(curves: pd.DataFrame, metrics: pd.DataFrame) -> pd.DataFrame:
    """Observed zero-cost shots to recover every reachable class vs the coupon-collector prediction."""
    c = curves[curves["k"] == 1].drop_duplicates(["instance", "stream", "replicate"])
    rows = []
    inst = metrics.drop_duplicates("instance").set_index("instance")
    for (name, stream), g in c.groupby(["instance", "stream"], sort=False):
        obs = g["full_recovery_zero"]
        cens = obs.isna()
        q = km_quantiles(np.where(cens, g["cap_zero"], obs), ~cens.to_numpy())
        if stream == "fair":
            phi, kind = 1.0, "exact"
        else:
            mm = metrics[(metrics["instance"] == name) & (metrics["sampler"] == stream.split("_binary")[0].split("_domain")[0])]
            phi, kind = (float(mm["phi_state"].iloc[0]), mm["fairness_kind"].iloc[0]) if len(mm) else (np.nan, "")
        rows.append(dict(instance=name, stream=stream, predicted=inst.loc[name, "cc_reference"],
                         observed_mean=float(obs.mean()) if not cens.any() else np.nan,
                         observed_km_median=q["median"], censored_frac=q["censored_frac"],
                         cap=float(g["cap_zero"].max()), phi_state=phi, phi_kind=kind))
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ matplotlib figures
OKABE = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9", "#000000", "#F0E442"]


def _style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "legend.fontsize": 7,
                         "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False,
                         "axes.spines.right": False, "pdf.fonttype": 42, "figure.dpi": 150,
                         "axes.grid": True, "grid.alpha": 0.25, "grid.linewidth": 0.5})
    return plt


def _grid(plt, n, width=6.5, row_h=1.7, ncols=4):
    ncols = min(ncols, n)
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(width, row_h * nrows + 1.0), squeeze=False)
    for ax in axes.ravel()[n:]:
        ax.set_visible(False)
    return fig, axes.ravel()[:n]


def _bottom_legend(fig, handles, labels, ncol=4, title=None):
    """Legend in a reserved strip under the panels (never over the axis labels)."""
    h = fig.get_figheight()
    rows = int(np.ceil(len(labels) / ncol))
    strip = (0.22 * rows + 0.12) / h
    top = 1 - (0.28 / h if title else 0)
    if title:
        fig.suptitle(title, fontsize=8)
    fig.tight_layout(rect=(0, strip, 1, top))
    fig.legend(handles, labels, loc="lower center", ncol=min(ncol, len(labels)), frameon=False)


def _stream_colors(labels):
    labs = sorted(labels, key=lambda s: (not s.startswith("fair"), s))
    return {lab: OKABE[i % len(OKABE)] for i, lab in enumerate(labs)}


def fig_sstar(tables, order):
    plt = _style()
    cur = sstar_curves(tables["results"], "zero")
    cc = tables["metrics"].drop_duplicates("instance").set_index("instance")["cc_reference"]
    colors = _stream_colors(cur["stream_label"].unique())
    fig, axes = _grid(plt, len(order))
    for ax, inst in zip(axes, order):
        for lab, g in cur[cur["instance"] == inst].groupby("stream_label", sort=False):
            g = g.sort_values("k")
            col, cap = colors[lab], g["cap"].to_numpy()
            med = g["median"].to_numpy()
            ok = np.isfinite(med)
            ax.plot(g["k"][ok], med[ok], "-o", ms=2.5, lw=1, color=col, label=lab)
            ax.plot(g["k"][~ok], cap[~ok], "o", ms=3.5, mfc="none", mec=col, lw=0)      # median not reached
            ax.fill_between(g["k"], np.minimum(g["q25"], cap), np.minimum(g["q75"], cap), color=col, alpha=0.18, lw=0)
        ax.axhline(cc[inst], color="0.35", ls="--", lw=0.8, label="coupon-collector reference")
        ax.set_yscale("log")
        ax.set_title(inst)
        ax.xaxis.set_major_locator(plt.MaxNLocator(integer=True, nbins=5))
    for ax in axes:
        ax.set_xlabel("starts $k$")
    axes[0].set_ylabel("$S^*(k)$, zero-cost shots")
    by = {}
    for ax in axes:
        by.update(dict(zip(*ax.get_legend_handles_labels()[::-1])))
    _bottom_legend(fig, list(by.values()), list(by.keys()), ncol=3,
                   title="KM median and IQR of $S^*(k)$; open markers: median not reached within the cap")
    return fig


def fig_total_shots(tables, order):
    plt = _style()
    m = tables["metrics"]
    pr = m[(m["sampler"] == "gmqaoa") & (m["encoding"] == "binary")]
    loss, alpha = pr.groupby(["loss", "alpha"]).size().idxmax()
    pr = pr[(pr["loss"] == loss) & (pr["alpha"] == alpha)]
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.5, 2.9))
    cmap = plt.get_cmap("viridis")
    for i, inst in enumerate(order):
        col = cmap(i / max(1, len(order) - 1))
        g = pr[pr["instance"] == inst].sort_values("p")
        u = m[(m["instance"] == inst) & (m["sampler"] == "uniform")]
        a.plot([0] + g["p"].tolist(), [1 / u["p0"].iloc[0]] + (1 / g["p0"]).tolist(), "-o", ms=2.5, lw=1, color=col, label=inst)
        s = m[(m["instance"] == inst) & (m["sampler"] == "sa")]
        if len(s) and s["p0"].iloc[0] > 0:
            a.plot([-0.6], [1 / s["p0"].iloc[0]], "s", ms=3, color=col)
        b.plot(g["p"], g["cx"], "-o", ms=2.5, lw=1, color=col)
        b.plot(g["p"], g["cx_anc"], "--", lw=0.8, color=col)
    a.set_yscale("log"); b.set_yscale("log")
    a.set_xlabel("depth $p$ (0 = uniform; squares = SA)")
    a.set_ylabel("shots per zero-cost shot, $1/P_0$")
    b.set_xlabel("depth $p$"); b.set_ylabel("CX count")
    a.set_title(f"binary, loss = {loss}" + (f", $\\alpha$ = {alpha:g}" if loss == "cvar" else ""))
    b.set_title("dashed: with ancillas")
    ticks = sorted(g["p"].unique()) if len(pr) else []
    a.set_xticks([0] + list(ticks)); b.set_xticks(list(ticks))
    fig.tight_layout(rect=(0, 0, 0.82, 1))
    fig.legend(*a.get_legend_handles_labels(), loc="center right", frameon=False)
    return fig


def fig_rho_qubits(tables, order):
    plt = _style()
    m = tables["metrics"]
    u = m[m["sampler"] == "uniform"].drop_duplicates("instance").set_index("instance").loc[order]
    fam = sorted(u["family"].unique())
    fig, ax = plt.subplots(figsize=(3.4, 2.8))
    for i, f in enumerate(fam):
        g = u[u["family"] == f]
        ax.plot(g["n_qubits"], g["rho"], "o-", ms=3.5, lw=0.8, color=OKABE[i], label=f)
        for name, r in g.iterrows():
            ax.annotate(name, (r["n_qubits"], r["rho"]), fontsize=5.5, xytext=(3, 3), textcoords="offset points")
    ax.set_yscale("log")
    ax.set_xlabel("qubits (binary encoding)"); ax.set_ylabel(r"zero-cost density $\rho = m / 4^{n}$")
    ax.legend(frameon=False)
    fig.tight_layout()
    return fig


def fig_p0(tables, order):
    plt = _style()
    m = tables["metrics"]
    g = m[(m["sampler"] == "gmqaoa") & (m["encoding"] == "binary")]
    combos = g.groupby(["loss", "alpha"]).size().sort_values(ascending=False).index.tolist()
    loss, alpha = combos[0]
    g = g[(g["loss"] == loss) & (g["alpha"] == alpha)]
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.5, 2.9))
    cmap = plt.get_cmap("viridis")
    ps = np.arange(0, g["p"].max() + 1)
    for i, inst in enumerate(order):
        col = cmap(i / max(1, len(order) - 1))
        r = g[g["instance"] == inst].sort_values("p")
        rho = r["rho"].iloc[0]
        a.plot([0] + r["p"].tolist(), [rho] + r["p0"].tolist(), "-o", ms=2.5, lw=1, color=col, label=inst)
        b.plot([0] + r["p"].tolist(), [1.0] + (r["p0"] / rho).tolist(), "-o", ms=2.5, lw=1, color=col)
    b.plot(ps, (2 * ps + 1) ** 2, "k--", lw=1, label=r"$(2p+1)^2$ reference")
    if loss == "cvar":
        a.axhline(alpha, color="0.4", ls=":", lw=0.8)
        a.annotate(r"$P_0 = \alpha$: CVaR loss is 0 above this", (0.02, alpha), xycoords=("axes fraction", "data"), fontsize=6, va="bottom")
    a.set_yscale("log"); b.set_yscale("log")
    a.set_xlabel("depth $p$"); a.set_ylabel("$P_0(p)$")
    b.set_xlabel("depth $p$"); b.set_ylabel(r"$P_0(p) / \rho$")
    b.legend(frameon=False)
    a.set_title(f"exact (simulator); loss = {loss}" + (f", $\\alpha$ = {alpha:g}" if loss == "cvar" else ""))
    fig.tight_layout(rect=(0, 0, 0.82, 1))
    fig.legend(*a.get_legend_handles_labels(), loc="center right", frameon=False)
    return fig


def phi_frame(metrics: pd.DataFrame) -> pd.DataFrame:
    """One row per instance and sampler family (GM-QAOA: worst case over depths/encodings)."""
    m = metrics.copy()
    m["phi_class_rel"] = m["phi_class"] / m["phi_class_fair"]
    m["exact"] = m["fairness_kind"].str.startswith("exact")
    fam = m["sampler"].replace({"gmqaoa_sv": "gmqaoa"})
    g = m.assign(sampler_family=fam).groupby(["instance", "sampler_family"], sort=False)
    return g.agg(phi_state=("phi_state", "min"), phi_class=("phi_class", "min"), phi_class_rel=("phi_class_rel", "min"),
                 tvd_state=("tvd_state", "max"), tvd_class=("tvd_class", "max"), exact=("exact", "all")).reset_index()


def fig_phi(tables, order):
    plt = _style()
    f = phi_frame(tables["metrics"])
    fams = [s for s in ("uniform", "gmqaoa", "sa") if s in set(f["sampler_family"])]
    names = {"uniform": "uniform (exact)", "gmqaoa": "GM-QAOA (exact, min over configs)", "sa": "SA (sampled estimate)"}
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 2.8), sharey=True)
    x = np.arange(len(order))
    for ax, col, title in zip(axes, ["phi_state", "phi_class_rel"],
                              [r"zero-cost states: $\phi = N_{\mathrm{eff}}/m$", r"Graver sign classes: $\phi / \phi_{\mathrm{fair}}$"]):
        for i, s in enumerate(fams):
            g = f[f["sampler_family"] == s].set_index("instance").reindex(order)
            ax.plot(x + (i - 1) * 0.18, g[col], "o" if s != "sa" else "s", ms=3.5, color=OKABE[i], label=names[s],
                    mfc=OKABE[i] if s != "sa" else "none", lw=0)
        ax.axhline(1, color="0.4", lw=0.6, ls="--")
        ax.set_xticks(x); ax.set_xticklabels(order, rotation=60, ha="right")
        ax.set_title(title)
    axes[0].set_ylabel("fairness (1 = fair)")
    axes[0].legend(frameon=False, loc="lower left")
    fig.tight_layout()
    return fig


def fig_obs_pred(tables, order):
    plt = _style()
    f = full_recovery(tables["curves"], tables["metrics"])
    fig, ax = plt.subplots(figsize=(3.6, 3.0))
    lim = [f["predicted"].min() * 0.5, max(f["predicted"].max(), f["cap"].max()) * 2]
    ax.plot(lim, lim, color="0.4", lw=0.7, ls="--")
    for marker, sel, lab in [("o", f["stream"] == "fair", "fair stream"), ("s", f["stream"] == "sa", "SA"),
                             ("^", f["stream"].str.startswith("gmqaoa_sv"), "GM-QAOA shots")]:
        g = f[sel]
        if not len(g):
            continue
        y = g["observed_mean"].fillna(g["observed_km_median"])
        ok = np.isfinite(y)
        sc = ax.scatter(g["predicted"][ok], y[ok], c=g["phi_state"][ok], cmap="viridis", vmin=0.5, vmax=1.0, marker=marker,
                        s=22, edgecolor="k", linewidth=0.3, label=lab)
        ax.scatter(g["predicted"][~ok], g["cap"][~ok], marker=marker, s=22, facecolor="none", edgecolor="k", linewidth=0.6)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("coupon-collector prediction (zero-cost shots)")
    ax.set_title("zero-cost shots to recover every reachable class")
    ax.set_ylabel("observed (mean; open = censored)")
    fig.colorbar(sc, ax=ax, label=r"$\phi$ (state level)")
    ax.legend(frameon=False, loc="upper left")
    fig.tight_layout()
    return fig


def fig_recovery(tables, order):
    plt = _style()
    r = recovery_curves(tables["curves"])
    ceil = tables["metrics"].drop_duplicates("instance").set_index("instance")["ceiling"]
    labs = {s: ("fair (uniform / GM-QAOA)" if s == "fair" else s.replace("_", " ")) for s in r["stream"].unique()}
    colors = _stream_colors(labs.values())
    fig, axes = _grid(plt, len(order))
    for ax, inst in zip(axes, order):
        for s, g in r[r["instance"] == inst].groupby("stream", sort=False):
            ax.plot(g["budget"], g["mean"], lw=1, color=colors[labs[s]], label=labs[s])
            ax.fill_between(g["budget"], g["min"], g["max"], color=colors[labs[s]], alpha=0.12, lw=0)
        ax.axhline(ceil[inst], color="0.35", ls=":", lw=0.8, label="box ceiling")
        ax.set_xscale("log"); ax.set_ylim(0, 1.05); ax.set_title(inst)
        ax.set_xlabel("zero-cost shots")
    axes[0].set_ylabel("fraction of $G(A)$ recovered")
    by = {}
    for ax in axes:
        by.update(dict(zip(*ax.get_legend_handles_labels()[::-1])))
    _bottom_legend(fig, list(by.values()), list(by.keys()), ncol=3)
    return fig


def fig_share(tables, order):
    plt = _style()
    s = share_curves(tables["curves"])
    s = s[s["stream"] == "fair"]
    ks = sorted(s["k"].unique())
    pick = sorted({ks[0], ks[len(ks) // 4], ks[-1]})
    fig, axes = _grid(plt, len(order))
    for ax, inst in zip(axes, order):
        for i, k in enumerate(pick):
            g = s[(s["instance"] == inst) & (s["k"] == k)]
            ax.plot(g["budget"], g["suff_share"], lw=1, color=OKABE[i], label=f"$k$ = {k}")
        ax.set_xscale("log"); ax.set_ylim(0, 1.05); ax.set_title(inst); ax.set_xlabel("zero-cost shots")
    axes[0].set_ylabel("share of (objective, start-set)\npairs sufficient")
    _bottom_legend(fig, *axes[0].get_legend_handles_labels(), ncol=len(pick))
    return fig


FIGURES = {"sstar_by_instance": fig_sstar, "total_shot_conversion": fig_total_shots, "rho_vs_qubits": fig_rho_qubits,
           "p0_vs_depth": fig_p0, "phi_by_sampler": fig_phi, "observed_vs_predicted_recovery": fig_obs_pred,
           "recovery_vs_shots": fig_recovery, "sufficiency_share_vs_budget": fig_share}


# ------------------------------------------------------------------ LaTeX tables
def _num(x, digits=3):
    if isinstance(x, (bool, np.bool_)):
        return "yes" if x else "no"
    if isinstance(x, (int, np.integer)):
        return f"{x:d}"
    if isinstance(x, (float, np.floating)):
        if np.isnan(x):
            return "--"
        if np.isinf(x):
            return r"$>$cap"
        if x == int(x) and abs(x) < 1e7:
            return f"{int(x):d}"
        return f"{x:.{digits}g}" if abs(x) >= 1e-3 else f"{x:.2e}"
    return str(x).replace("_", r"\_")


def to_tex(df: pd.DataFrame, path: Path, header: dict[str, str]) -> None:
    d = df[list(header)].rename(columns=header)
    body = d.map(_num) if hasattr(d, "map") else d.applymap(_num)
    path.write_text(body.to_latex(index=False, escape=False, column_format="l" + "r" * (len(header) - 1)))


def circuit_table(metrics: pd.DataFrame) -> pd.DataFrame:
    g = metrics[(metrics["sampler"] == "gmqaoa") & metrics["cx"].notna()]
    g = g.drop_duplicates(["instance", "encoding", "p"])
    order = {n: i for i, n in enumerate(instance_order(metrics))}
    g = g.assign(_o=g["instance"].map(order)).sort_values(["_o", "encoding", "p"])
    return g[["instance", "encoding", "p", "width", "depth", "depth_2q", "cx", "width_anc", "depth_anc", "cx_anc"]].reset_index(drop=True)


def training_table(metrics: pd.DataFrame) -> pd.DataFrame:
    g = metrics[metrics["sampler"] == "gmqaoa"].drop_duplicates(["instance", "loss", "alpha", "p"])
    order = {n: i for i, n in enumerate(instance_order(metrics))}
    g = g.assign(_o=g["instance"].map(order)).sort_values(["_o", "loss", "alpha", "p"])
    return g[["instance", "loss", "alpha", "p", "p0", "loss_value", "n_loss_evals", "n_loss_evals_cum"]].reset_index(drop=True)


def make_outputs(results_dir: str | Path, outputs_dir: str | Path, cfg: dict | None = None, chash: str | None = None) -> list[Path]:
    """Write every figure (PDF) and table (.tex, plus .csv) for one config hash."""
    tables = load(results_dir)
    chash = chash or latest_hash(tables)
    tables = {k: v[v["config_hash"] == chash] for k, v in tables.items()}
    out = Path(outputs_dir)
    out.mkdir(parents=True, exist_ok=True)
    order = instance_order(tables["metrics"])
    plt = _style()
    written = []
    from . import tradeoffs                      # imported here: tradeoffs builds on this module
    for name, fn in {**FIGURES, **tradeoffs.FIGURES}.items():
        fig = fn(tables, order)
        fig.savefig(out / f"fig_{name}.pdf", bbox_inches="tight")
        plt.close(fig)
        written.append(out / f"fig_{name}.pdf")
    m = tables["metrics"]
    inst = m.drop_duplicates("instance").set_index("instance").loc[order].reset_index()
    inst["qubits_binary"] = 2 * inst["n_vars"]
    inst["qubits_dw"] = 3 * inst["n_vars"]
    tabs = {
        "instances": (inst, {"instance": "Instance", "n_vars": "$n$", "qubits_binary": "Qubits (bin.)", "qubits_dw": "Qubits (DW)",
                             "graver_size": r"$|\mathcal{G}(A)|$", "m": "$m$", "rho": r"$\rho$", "ceiling": "Box ceiling",
                             "ceiling_usable": "Ceiling (usable)", "cc_reference": "CC ref.", "feasible_count": "Feasible"}),
        "circuits": (circuit_table(m), {"instance": "Instance", "encoding": "Encoding", "p": "$p$", "width": "Width", "depth": "Depth",
                                        "cx": "CX", "width_anc": "Width (anc.)", "depth_anc": "Depth (anc.)", "cx_anc": "CX (anc.)"}),
        "sstar": (sstar_table(tables["results"], m), {"instance": "Instance", "stream": "Stream", "s1_median": "$S^*(1)$ med.",
                                                      "s1_q25": "Q1", "s1_q75": "Q3", "s1_censored": "Cens. $k{=}1$",
                                                      "skmax_median": r"$S^*(k_{\max})$ med.", "skmax_censored": r"Cens. $k_{\max}$",
                                                      "plateau_k": "Plateau $k$", "cc_reference": "CC ref."}),
        "training": (training_table(m), {"instance": "Instance", "loss": "Loss", "alpha": r"$\alpha$", "p": "$p$", "p0": "$P_0$",
                                         "n_loss_evals": "Loss evals", "n_loss_evals_cum": "Cumulative"}),
    }
    ks = ks_fair_vs_real(tables["results"])
    if len(ks):
        tabs["ks_fair_vs_real"] = (ks, {"instance": "Instance", "encoding": "Encoding", "p": "$p$", "k": "$k$", "ks_stat": "KS $D$",
                                        "p_value": "$p$-value", "min_p_per_objective_bonferroni": "min $p$ per obj. (Bonf.)"})
    tabs["flips"] = (flip_summary(tables["results"]), {"instance": "Instance", "stream_label": "Stream", "reached": "Reached",
                                                       "flipped_back": "Flipped back", "insufficient_at_cap": "Insufficient at cap"})
    tabs["pareto"] = (tradeoffs.pareto_table(tradeoffs.settings(tables["results"], m)), tradeoffs.PARETO_HEADER)
    for name, (df, header) in tabs.items():
        to_tex(df, out / f"tab_{name}.tex", header)
        df.to_csv(out / f"tab_{name}.csv", index=False)
        written += [out / f"tab_{name}.tex", out / f"tab_{name}.csv"]
    return written
