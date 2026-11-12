"""Config-driven, resumable experiment runner.

Output directory layout:
  parts/<config_hash>/<instance>.{results,metrics,curves}.parquet   one unit of work per instance
  parts/<config_hash>/config.yaml
  results.parquet, metrics.parquet, curves.parquet                  consolidated over all hashes
"""
from __future__ import annotations

import copy
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from . import qaoa, theory
from .config import config_hash
from .encoding import n_qubits, valid_state_indices
from .graver import KernelTruth, kernel_truth
from .instances import Instance, instance_ladder, make_problem, name_seed, seed_int
from .oracle import find_starts, solve_optimum
from .samplers import Stream, sa_stream, uniform_zero_stream
from .augment import TOL, augment, ordered_moves
from .sufficiency import NEVER, ProblemData, process_stream

TABLES = ("results", "metrics", "curves")
FAIR = ("uniform", "gmqaoa")          # samplers whose zero-cost stream is exactly fair
NA_ALPHA = 0.0


# ------------------------------------------------------------------ instance selection
def ordered_instances(cfg: dict) -> list[tuple[Instance, KernelTruth]]:
    """Selected instances with ground truth, ordered by |G(A)| (then size, then name)."""
    sel = cfg.get("select")
    items = [(i, kernel_truth(i.A)) for i in instance_ladder(cfg) if not sel or i.name in sel]
    if sel and len(items) != len(set(sel)):
        raise ValueError(f"Unknown instance in select: {sel}")
    return sorted(items, key=lambda it: (len(it[1].graver), it[0].n_vars, it[0].name))


def sampler_configs(cfg: dict, in_ablation: bool, in_verify: bool, n_vars: int) -> list[dict]:
    pr, ab = cfg["primary"], cfg["ablations"]
    alpha = lambda loss, a: float(a) if loss == "cvar" else NA_ALPHA
    out = [dict(encoding="binary", sampler="uniform", p=0, loss="none", alpha=NA_ALPHA)]
    combos = [(pr["encoding"], pr["loss"], alpha(pr["loss"], pr["alpha"]))]
    if in_ablation:
        combos += [(e, pr["loss"], alpha(pr["loss"], pr["alpha"])) for e in ab.get("encodings", [])]
        combos += [(pr["encoding"], l, alpha(l, pr["alpha"])) for l in ab.get("losses", [])]
        combos += [(pr["encoding"], "cvar", float(a)) for a in ab.get("alphas", [])]
    seen = set()
    for enc, loss, a in combos:
        if (enc, loss, a) in seen:
            continue
        seen.add((enc, loss, a))
        out += [dict(encoding=enc, sampler="gmqaoa", p=int(p), loss=loss, alpha=a) for p in cfg["depths"]]
    if cfg["sa"]["enabled"]:
        out.append(dict(encoding="binary", sampler="sa", p=0, loss="none", alpha=NA_ALPHA))
    if in_verify:
        for enc in dict.fromkeys(e for e, _, _ in combos):
            if n_qubits(enc, n_vars) <= cfg["statevector"]["max_qubits"]:
                out.append(dict(encoding=enc, sampler="gmqaoa_sv", p=int(cfg["verify_streams"]["depth"]),
                                loss=pr["loss"], alpha=alpha(pr["loss"], pr["alpha"])))
    return out


# ------------------------------------------------------------------ helpers
def shot_cap(truth: KernelTruth, cfg: dict) -> tuple[float, int]:
    cc = theory.coupon_collector(truth.class_probs)
    cap = int(min(math.ceil(cfg["shot_cap"]["cc_multiple"] * cc), cfg["shot_cap"]["max_zero_shots"]))
    return cc, max(cap, 1)


def budget_grid(cap: int) -> np.ndarray:
    return np.unique(np.rint(np.logspace(0, np.log10(max(cap, 2)), 40)).astype(np.int64).clip(1, cap))


def replicate_problem(inst: Instance, pool: np.ndarray, fopt: np.ndarray, k_max: int,
                      rng: np.random.Generator) -> ProblemData:
    """Starts for one replicate: per objective, the pool without that objective's optima, in a
    random order (so the first k starts are a prefix of the first k+1), cut at k_max."""
    starts = []
    for o, obj in enumerate(inst.objectives):
        s = pool[obj.value(pool) > fopt[o] + 1e-7]
        starts.append(s[rng.permutation(len(s))][:k_max])
    return ProblemData(np.array([o.quad for o in inst.objectives]), np.array([o.lin for o in inst.objectives]),
                       fopt, starts, inst.upper)


def statevector_probs(inst: Instance, truth: KernelTruth, enc: str, tr: qaoa.Trained) -> np.ndarray:
    psi = qaoa.simulate_statevector(qaoa.build_circuit(inst.A, enc, tr.gammas, tr.betas))
    return np.abs(psi) ** 2


def sv_zero_stream(probs: np.ndarray, truth: KernelTruth, enc: str, cap: int, rng: np.random.Generator,
                   max_total: int = 20_000_000) -> Stream:
    """Real GM-QAOA shots: sample bitstrings from the Aer statevector until `cap` zero-cost shots."""
    lut = np.full(len(probs), -1, dtype=np.int64)
    lut[valid_state_indices(enc, truth.n_vars)[truth.zero_idx]] = np.arange(truth.m)
    p = probs / probs.sum()
    p0 = p[lut >= 0].sum()
    cdf = np.cumsum(p)
    cdf[-1] = 1.0
    ids, pos, total = [], [], 0
    got = 0
    while got < cap and total < max_total:
        n = int(min(max_total - total, max(1000, 1.2 * (cap - got) / p0)))
        z = lut[np.searchsorted(cdf, rng.random(n), side="right")]
        hit = np.flatnonzero(z >= 0)
        ids.append(z[hit]); pos.append(hit + 1 + total)
        got += len(hit); total += n
    ids, pos = np.concatenate(ids)[:cap], np.concatenate(pos)[:cap]
    return Stream(ids, pos, int(pos[-1]) if len(pos) == cap else total)


def fairness_exact(pz: np.ndarray, truth: KernelTruth) -> dict:
    """Exact fairness from the probabilities of the m zero-cost states."""
    cls = truth.state_canon
    reach = truth.graver_canon[truth.reachable]
    pc = np.bincount(cls[cls >= 0], weights=pz[cls >= 0], minlength=len(truth.canon_vecs))[reach]
    fair_c = truth.graver_mult[truth.reachable].astype(float)
    return dict(phi_state=theory.phi_exact(pz)[1], tvd_state=theory.tvd(pz, np.ones(truth.m)),
                phi_class=theory.phi_exact(pc)[1], tvd_class=theory.tvd(pc, fair_c))


def fairness_sampled(state_counts: np.ndarray, truth: KernelTruth) -> dict:
    cls = truth.state_canon
    reach = truth.graver_canon[truth.reachable]
    cc = np.bincount(cls[cls >= 0], weights=state_counts[cls >= 0], minlength=len(truth.canon_vecs))[reach]
    fair_c = truth.graver_mult[truth.reachable].astype(float)
    return dict(phi_state=theory.phi_collision(state_counts)[1], tvd_state=theory.tvd_plugin(state_counts, np.ones(truth.m)),
                phi_class=theory.phi_collision(cc)[1], tvd_class=theory.tvd_plugin(cc, fair_c))


# ------------------------------------------------------------------ one instance
def run_instance(inst: Instance, truth: KernelTruth, cfg: dict, chash: str, in_ablation: bool,
                 in_verify: bool, tick=lambda msg: None) -> dict[str, pd.DataFrame]:
    inst = make_problem(copy.deepcopy(inst), cfg)
    base, R, k_max = cfg["rng_seed"], int(cfg["replicates"]), int(cfg["k_max"])
    n_obj = len(inst.objectives)
    pool = find_starts(inst, cfg["start_pool"])
    fopt = np.array([solve_optimum(inst, o)[1] for o in inst.objectives])
    cc, cap = shot_cap(truth, cfg)
    budgets = budget_grid(cap)
    configs = sampler_configs(cfg, in_ablation, in_verify, inst.n_vars)
    n_reach = int(truth.reachable.sum())
    fair_c = truth.graver_mult[truth.reachable].astype(float)
    phi_class_fair = theory.phi_exact(fair_c)[1]
    n_use, ceil_use = truth.ceiling_truncated(inst.upper)

    # Would the reachable part of G(A) be enough? (upper bound on what any stream can achieve)
    pd_all = replicate_problem(inst, pool, fopt, len(pool), np.random.default_rng(0))
    n_pairs = sum(len(s) for s in pd_all.starts)
    Gr = truth.graver[truth.reachable]
    moves, keys = ordered_moves(Gr, np.arange(len(Gr), dtype=float))
    ok = 0
    for o in range(n_obj):
        for x0 in pd_all.starts[o]:
            xT = augment(x0, moves, keys, pd_all.quad[o], pd_all.lin[o], inst.upper)[0][-1]
            ok += (pd_all.quad[o] * xT**2 + pd_all.lin[o] * xT).sum() <= fopt[o] + 10 * TOL
    reach_share = ok / n_pairs if n_pairs else float("nan")

    common = dict(config_hash=chash, instance=inst.name, family=inst.family)
    inst_cols = dict(n_vars=inst.n_vars, graver_size=len(truth.graver), m=truth.m, rho=truth.rho,
                     has_zero_vector=truth.has_zero_vector, ceiling=truth.ceiling, n_usable=n_use,
                     ceiling_usable=ceil_use, n_reachable=n_reach, cc_reference=cc, cap_zero=cap,
                     feasible_count=len(inst.feasible), feasible_target_met=inst.feasible_target_met,
                     n_starts_pool=len(pool), reachable_sufficient_share=reach_share,
                     phi_class_fair=phi_class_fair)

    # ---- training, one run per (loss, alpha); angles are per instance, never transferred
    trained: dict[tuple, dict[int, qaoa.Trained]] = {}
    for c in configs:
        key = (c["loss"], c["alpha"])
        if c["sampler"].startswith("gmqaoa") and key not in trained:
            tick(f"{inst.name}: training {c['loss']}" + (f" α={c['alpha']}" if c["loss"] == "cvar" else ""))
            rng = np.random.default_rng(name_seed(base, inst.name, "train", c["loss"], c["alpha"]))
            p_max = max(list(cfg["depths"]) + [int(cfg["verify_streams"]["depth"])])
            trained[key] = qaoa.train(truth.costs, truth.counts, p_max, c["loss"], c["alpha"], rng,
                                      cfg["training"]["restarts_p1"], cfg["training"]["restarts_warm"],
                                      cfg["training"]["maxiter"])

    # ---- streams
    obj_kind = np.array([o.kind for o in inst.objectives])
    res_rows, cur_rows, met_rows = [], [], []
    stream_cache: dict[str, list] = {}

    def run_stream(tag: str, make) -> list:
        """R replicates of one stream type. Returns [(seed, Stream, StreamResult, n_starts)]."""
        out = []
        for r in range(R):
            ss = name_seed(base, inst.name, tag, r)
            rng = np.random.default_rng(ss)
            prob = replicate_problem(inst, pool, fopt, k_max, rng)
            prio = rng.random(len(truth.canon_vecs))
            st = make(rng, seed_int(ss))
            out.append((seed_int(ss), st, process_stream(truth, prob, prio, st.zero_ids, k_max),
                        np.array([len(s) for s in prob.starts])))
        return out

    def result_frame(c: dict, stream: str, reps: list, p0: float, observed: bool) -> pd.DataFrame:
        frames = []
        kk = np.arange(1, k_max + 1)
        O, K = np.meshgrid(np.arange(n_obj), kk, indexing="ij")
        for r, (seed, st, sr, n_starts) in enumerate(reps):
            cens = sr.s_star == NEVER
            sz = np.where(cens, np.nan, sr.s_star).astype(float)
            if observed:
                tot = np.where(cens, np.nan, st.total_pos[np.where(cens, 1, sr.s_star) - 1] if sr.cap else np.nan)
                cap_tot = float(st.total_shots)
            else:
                tot, cap_tot = sz / p0, sr.cap / p0
            frames.append(pd.DataFrame(dict(
                replicate=r, objective=O.ravel(), objective_kind=obj_kind[O.ravel()], k=K.ravel(),
                n_starts=np.minimum(n_starts[O.ravel()], K.ravel()),
                s_star_zero=sz.ravel(), censored=cens.ravel(), cap_zero=sr.cap,
                s_star_total=np.asarray(tot, dtype=float).ravel(), cap_total=cap_tot,
                flips_back=sr.flips_back.ravel(), sufficient_at_cap=sr.sufficient_at_cap.ravel(), rng_seed=seed)))
        df = pd.concat(frames, ignore_index=True)
        for k_, v in {**common, **c, "stream": stream, "p0": p0,
                      "total_kind": "observed" if observed else "expected"}.items():
            df[k_] = v
        return df

    def curve_frame(c: dict, stream: str, reps: list) -> pd.DataFrame:
        frames = []
        for r, (seed, st, sr, _) in enumerate(reps):
            b = budgets[budgets <= max(sr.cap, 1)]
            share = sr.sufficient_at(b, k_max).mean(axis=1)                  # (budgets, k)
            rec = sr.recovered_at(b) / len(truth.graver)
            full_rec = sr.first_seen[truth.reachable].max() if n_reach else NEVER
            B, K = np.meshgrid(b, np.arange(1, k_max + 1), indexing="ij")
            frames.append(pd.DataFrame(dict(
                replicate=r, budget=B.ravel(), k=K.ravel(), suff_share=share.ravel(),
                recovery_frac=np.repeat(rec, k_max),
                full_recovery_zero=np.nan if full_rec == NEVER else float(full_rec),
                cap_zero=sr.cap, set_size_at_cap=sr.final_set_size, spurious_at_cap=sr.final_spurious, rng_seed=seed)))
        df = pd.concat(frames, ignore_index=True)
        for k_, v in {**common, **c, "stream": stream}.items():
            df[k_] = v
        return df

    circ_cache: dict[tuple, dict] = {}

    def circuit_cols(enc: str, p: int) -> dict:
        blank = dict(width=np.nan, depth=np.nan, cx=np.nan, depth_2q=np.nan, width_anc=np.nan, depth_anc=np.nan, cx_anc=np.nan)
        if not cfg["circuits"]["enabled"] or n_qubits(enc, inst.n_vars) > cfg["circuits"]["max_qubits"]:
            return blank
        if (enc, p) not in circ_cache:
            lvl = cfg["circuits"]["optimization_level"]
            a = qaoa.circuit_resources(inst.A, enc, p, False, lvl)
            b = qaoa.circuit_resources(inst.A, enc, p, True, lvl)
            circ_cache[(enc, p)] = dict(width=a["width"], depth=a["depth"], cx=a["cx"], depth_2q=a["depth_2q"],
                                        width_anc=b["width"], depth_anc=b["depth"], cx_anc=b["cx"])
        return circ_cache[(enc, p)]

    def metric_row(c: dict, **kw) -> dict:
        row = {**common, **c, **inst_cols, "n_qubits": n_qubits(c["encoding"], inst.n_vars),
               "p0_statevector": np.nan, "loss_value": np.nan, "n_loss_evals": 0, "n_loss_evals_cum": 0,
               "gammas": "[]", "betas": "[]",
               **dict(width=np.nan, depth=np.nan, cx=np.nan, depth_2q=np.nan, width_anc=np.nan, depth_anc=np.nan, cx_anc=np.nan)}
        row.update(kw)
        return row

    fair_exact = dict(phi_state=1.0, tvd_state=0.0, phi_class=phi_class_fair, tvd_class=0.0)
    for c in configs:
        s = c["sampler"]
        tick(f"{inst.name}: {s} {c['encoding']} p={c['p']} {c['loss']}")
        if s in FAIR:
            if "fair" not in stream_cache:
                stream_cache["fair"] = run_stream("fair", lambda rng, seed: uniform_zero_stream(truth, cap, rng))
                cur_rows.append(curve_frame(dict(encoding="any", sampler="fair", p=0, loss="none", alpha=NA_ALPHA),
                                            "fair", stream_cache["fair"]))
            reps = stream_cache["fair"]
            if s == "uniform":
                met_rows.append(metric_row(c, p0=truth.rho, p0_kind="exact", fairness_kind="exact", **fair_exact))
                res_rows.append(result_frame(c, "fair", reps, truth.rho, False))
                continue
            tr = trained[(c["loss"], c["alpha"])][c["p"]]
            extra = dict(p0=tr.p0, p0_kind="exact (cost-level)", fairness_kind="exact (cost-level)", **fair_exact)
            nq = n_qubits(c["encoding"], inst.n_vars)
            if cfg["statevector"]["check_p0"] and nq <= cfg["statevector"]["max_qubits"]:
                probs = statevector_probs(inst, truth, c["encoding"], tr)
                pz = probs[valid_state_indices(c["encoding"], inst.n_vars)[truth.zero_idx]]
                extra.update(p0_statevector=float(pz.sum()), fairness_kind="exact (statevector)", **fairness_exact(pz, truth))
            met_rows.append(metric_row(c, loss_value=tr.loss, n_loss_evals=tr.n_loss_evals,
                                       n_loss_evals_cum=tr.n_loss_evals_cum, gammas=json.dumps(tr.gammas.tolist()),
                                       betas=json.dumps(tr.betas.tolist()), **extra, **circuit_cols(c["encoding"], c["p"])))
            res_rows.append(result_frame(c, "fair", reps, tr.p0, False))
        elif s == "sa":
            n_reads = int(min(cfg["sa"]["max_reads"], 2 * cap))
            reps = run_stream("sa", lambda rng, seed: sa_stream(truth, n_reads, cfg["sa"]["num_sweeps"], seed, cap))
            counts = np.bincount(np.concatenate([st.zero_ids for _, st, _, _ in reps]), minlength=truth.m)
            n_zero = sum(len(st.zero_ids) for _, st, _, _ in reps)
            n_tot = sum(st.total_pos[-1] if len(st.zero_ids) == cap else st.total_shots for _, st, _, _ in reps)
            p0 = n_zero / n_tot if n_tot else np.nan
            met_rows.append(metric_row(c, p0=p0, p0_kind="sampled", fairness_kind="sampled", **fairness_sampled(counts, truth)))
            res_rows.append(result_frame(c, "sa", reps, p0, True))
            cur_rows.append(curve_frame(c, "sa", reps))
        elif s == "gmqaoa_sv":
            tr = trained[(c["loss"], c["alpha"])][c["p"]]
            probs = statevector_probs(inst, truth, c["encoding"], tr)
            pz = probs[valid_state_indices(c["encoding"], inst.n_vars)[truth.zero_idx]]
            tag = f"gmqaoa_sv_{c['encoding']}"
            reps = run_stream(tag, lambda rng, seed: sv_zero_stream(probs, truth, c["encoding"], cap, rng))
            met_rows.append(metric_row(c, p0=float(pz.sum()), p0_kind="exact (statevector)", p0_statevector=float(pz.sum()),
                                       loss_value=tr.loss, n_loss_evals=tr.n_loss_evals, n_loss_evals_cum=tr.n_loss_evals_cum,
                                       gammas=json.dumps(tr.gammas.tolist()), betas=json.dumps(tr.betas.tolist()),
                                       fairness_kind="exact (statevector)", **fairness_exact(pz, truth),
                                       **circuit_cols(c["encoding"], c["p"])))
            res_rows.append(result_frame(c, tag, reps, float(pz.sum()), True))
            cur_rows.append(curve_frame(c, tag, reps))
    return dict(results=pd.concat(res_rows, ignore_index=True), metrics=pd.DataFrame(met_rows),
                curves=pd.concat(cur_rows, ignore_index=True))


# ------------------------------------------------------------------ whole run
def _unit(args):
    name, cfg, chash, out_dir, in_ab, in_ver = args
    part = Path(out_dir) / "parts" / chash
    inst, truth = next((i, t) for i, t in ordered_instances({**cfg, "select": [name]}))
    tables = run_instance(inst, truth, cfg, chash, in_ab, in_ver)
    for t in TABLES:
        tmp = part / f"{name}.{t}.parquet.tmp"
        tables[t].to_parquet(tmp, index=False)
        tmp.replace(part / f"{name}.{t}.parquet")
    return name


def consolidate(out_dir: str | Path) -> dict[str, Path]:
    """Rebuild the three consolidated tables from every part under every config hash."""
    out_dir = Path(out_dir)
    paths = {}
    for t in TABLES:
        parts = sorted((out_dir / "parts").glob(f"*/*.{t}.parquet"))
        if parts:
            pd.concat([pd.read_parquet(p) for p in parts], ignore_index=True).to_parquet(out_dir / f"{t}.parquet", index=False)
            paths[t] = out_dir / f"{t}.parquet"
    return paths


def run(cfg: dict, out_dir: str | Path, jobs: int = 1, progress=None) -> str:
    """Run every selected instance that does not already have parts under this config hash."""
    out_dir = Path(out_dir)
    chash = config_hash(cfg)
    part = out_dir / "parts" / chash
    part.mkdir(parents=True, exist_ok=True)
    (part / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=True))
    items = ordered_instances(cfg)
    n_ab, n_ver = int(cfg["ablations"]["n_smallest"]), int(cfg["verify_streams"]["n_smallest"])
    todo = []
    for rank, (inst, _) in enumerate(items):
        if all((part / f"{inst.name}.{t}.parquet").exists() for t in TABLES):
            continue
        todo.append((inst.name, cfg, chash, str(out_dir), rank < n_ab,
                     cfg["verify_streams"]["enabled"] and rank < n_ver))
    done = len(items) - len(todo)
    report = progress or (lambda d, n, msg: None)
    report(done, len(items), f"{done} of {len(items)} instances already done")
    if jobs > 1 and len(todo) > 1:
        import multiprocessing as mp
        with mp.get_context("spawn").Pool(min(jobs, len(todo))) as pool:
            for name in pool.imap_unordered(_unit, todo):
                done += 1
                report(done, len(items), f"finished {name}")
    else:
        for u in todo:
            report(done, len(items), f"running {u[0]}")
            _unit(u)
            done += 1
            report(done, len(items), f"finished {u[0]}")
    consolidate(out_dir)
    return chash
