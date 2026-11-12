"""Gurobi: license handling, starts (GAMA's second QUBO with the solution pool), optima.

Credentials are read from process environment variables and handed to Gurobi as environment
parameters only. They are never logged, stored in results, or included in error text.
"""
from __future__ import annotations

import os
import re

import numpy as np

from .instances import Instance, Objective

WLS_KEYS = ("GRB_WLSACCESSID", "GRB_WLSSECRET", "GRB_LICENSEID")
_env = None


def _secrets() -> list[str]:
    return [os.environ[k] for k in WLS_KEYS if os.environ.get(k)]


def scrub(text: str) -> str:
    """Remove any credential value from a message before it is shown or logged."""
    for s in _secrets():
        text = text.replace(s, "***")
    return re.sub(r"(?i)(WLSSECRET|WLSACCESSID|LICENSEID)\s*=\s*\S+", r"\1=***", text)


def license_source() -> str:
    if all(os.environ.get(k) for k in WLS_KEYS):
        return "wls"
    if os.environ.get("GRB_LICENSE_FILE"):
        return "file"
    return "default"


def make_env(output: bool = False, logfile: str | None = None):
    """Start a Gurobi environment. WLS credentials if set, else GRB_LICENSE_FILE / a license
    file in Gurobi's default locations, else the size-limited license shipped with gurobipy."""
    import gurobipy as gp

    params: dict = {"OutputFlag": 1 if output else 0}
    if logfile:
        params["LogFile"] = logfile
        params["LogToConsole"] = 0
    if license_source() == "wls":
        params.update(WLSACCESSID=os.environ["GRB_WLSACCESSID"], WLSSECRET=os.environ["GRB_WLSSECRET"],
                      LICENSEID=int(os.environ["GRB_LICENSEID"]))
    try:
        return gp.Env(params=params)
    except Exception as e:  # re-raise without credential values in the text
        raise RuntimeError(scrub(str(e))) from None


def get_env():
    global _env
    if _env is None:
        _env = make_env()
    return _env


def reset_env():
    global _env
    if _env is not None:
        _env.dispose()
    _env = None


def _model(inst: Instance, name: str):
    import gurobipy as gp

    m = gp.Model(name, env=get_env())
    m.Params.Threads = 1
    m.Params.Seed = 0
    x = m.addMVar(inst.n_vars, lb=0, ub=inst.upper, vtype=gp.GRB.INTEGER, name="x")
    return m, x


def find_starts(inst: Instance, pool_size: int) -> np.ndarray:
    """Distinct zero-cost solutions of min ||A x - b||^2 over the bounds (PoolSearchMode=2)."""
    m, x = _model(inst, "starts")
    r = inst.A.astype(float) @ x - inst.b.astype(float)
    m.setObjective(r @ r)
    m.Params.PoolSearchMode = 2
    m.Params.PoolSolutions = int(pool_size)
    m.optimize()
    sols = []
    for i in range(m.SolCount):
        m.Params.SolutionNumber = i
        if m.PoolObjVal < 0.5:
            sols.append(np.rint(x.Xn).astype(np.int64))
    m.dispose()
    S = np.unique(np.array(sols, dtype=np.int64).reshape(-1, inst.n_vars), axis=0)
    assert (S @ inst.A.T == inst.b).all()
    return S


def solve_optimum(inst: Instance, obj: Objective) -> tuple[np.ndarray, float]:
    """Exact optimum of min f(x) s.t. A x = b, 0 <= x <= upper, x integer."""
    import gurobipy as gp

    m, x = _model(inst, "oracle")
    m.addConstr(inst.A.astype(float) @ x == inst.b.astype(float))
    m.setObjective(x @ np.diag(obj.quad) @ x + obj.lin @ x, gp.GRB.MINIMIZE)
    m.Params.MIPGap = 0.0
    m.Params.MIPGapAbs = 0.0
    m.Params.IntegralityFocus = 1
    m.optimize()
    if m.Status != gp.GRB.OPTIMAL:
        raise RuntimeError(f"Gurobi status {m.Status} for {inst.name}")
    xs = np.rint(x.X).astype(np.int64)
    m.dispose()
    return xs, float(obj.value(xs))


def test_license() -> dict:
    """Start an environment, solve a two-variable model, report which license is active."""
    import tempfile

    import gurobipy as gp

    out = {"ok": False, "source": license_source(), "gurobi_version": ".".join(map(str, gp.gurobi.version()))}
    try:
        with tempfile.NamedTemporaryFile("r", suffix=".log") as log:
            env = make_env(output=True, logfile=log.name)
            try:
                m = gp.Model("license_test", env=env)
                x = m.addVar(ub=4, vtype=gp.GRB.INTEGER)
                y = m.addVar(ub=4, vtype=gp.GRB.INTEGER)
                m.addConstr(x + 2 * y <= 7)
                m.setObjective(x + y, gp.GRB.MAXIMIZE)
                m.optimize()
                out["test_objective"] = float(m.ObjVal)
                # Probe the size limit: the restricted license refuses models above 2000 variables.
                big = gp.Model("size_probe", env=env)
                big.addVars(2001)
                try:
                    big.optimize()
                    out["size_limited"] = False
                    out["limits"] = "no size limit detected (a 2001-variable model was accepted)"
                except gp.GurobiError as e:
                    out["size_limited"] = True
                    out["limits"] = "size-limited: at most 2000 variables, 2000 linear constraints, 200 quadratic constraints"
                    out["probe_message"] = scrub(str(e))
            finally:
                env.dispose()
            text = scrub(log.read())
        lines = [ln.strip() for ln in text.splitlines() if re.search(r"(?i)licen[sc]e|expires", ln)]
        out["license_lines"] = lines
        joined = " ".join(lines).lower()
        out["type"] = ("restricted (size-limited, ships with gurobipy)" if "restricted" in joined
                       else "academic" if "academic" in joined
                       else "web license service" if "wls" in joined or "web license" in joined
                       else "full / other")
        out["ok"] = out.get("test_objective") == 5.0
    except Exception as e:
        out["error"] = scrub(str(e))
    return out
