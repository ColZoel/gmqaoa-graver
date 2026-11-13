import shlex
import time

import streamlit as st
import yaml

from gmq import ROOT, creds, ui
from gmq.config import config_hash, load_config
from gmq.encoding import n_qubits
from gmq.runner import ordered_instances, run, shot_cap

RESULTS = ROOT / "results"
BUDGET_S = 60

creds.init_session(st.session_state)
st.title("Run")
if not st.session_state.get("license_ok"):
    st.error("Runs are locked: the Gurobi license test has not passed in this session. "
             "Open **Settings**, choose a license, and press **Test license**.")
    st.stop()

base = load_config()
all_items = ordered_instances({**base, "select": None})
names = [i.name for i, _ in all_items]
truth = {i.name: t for i, t in all_items}

panel = st.container()
c1, c2, c3 = st.columns(3)
sel = c1.multiselect("Instances", names, default=[names[0]])
with panel:
    ui.instance_panel(ui.complexity_from_truth(all_items, base), sel, key="run")
enc = c2.selectbox("Encoding", ["binary", "domain_wall"])
depths = c3.multiselect("Depths p", [1, 2, 3, 4, 5, 6, 7, 8], default=[1, 2])
c1, c2, c3 = st.columns(3)
loss = c1.selectbox("Loss", ["cvar", "expected"])
alpha = c2.number_input("CVaR α", 0.01, 1.0, float(base["primary"]["alpha"]), 0.01, disabled=loss != "cvar")
reps = c3.number_input("Replicates", 1, 500, 10)
c1, c2, c3, c4 = st.columns(4)
cc_mult = c1.number_input("Shot cap (× coupon-collector reference)", 1, 1000, int(base["shot_cap"]["cc_multiple"]))
cap_max = c2.number_input("Shot cap (max zero-cost shots)", 100, 10_000_000, int(base["shot_cap"]["max_zero_shots"]), 1000)
k_max = c3.number_input("k_max", 1, 32, int(base["k_max"]))
sweeps = c4.number_input("SA sweeps", 10, 100_000, int(base["sa"]["num_sweeps"]), 100)
sa_on = st.checkbox("Include simulated annealing", value=True)

if not sel or not depths:
    st.info("Pick at least one instance and one depth.")
    st.stop()

cfg = load_config(overrides=dict(
    select=sorted(sel), depths=sorted(depths), primary=dict(encoding=enc, loss=loss, alpha=float(alpha)),
    ablations=dict(n_smallest=0), replicates=int(reps), k_max=int(k_max),
    shot_cap=dict(cc_multiple=int(cc_mult), max_zero_shots=int(cap_max)),
    sa=dict(enabled=bool(sa_on), num_sweeps=int(sweeps)), verify_streams=dict(enabled=False)))
chash = config_hash(cfg)


def estimate_seconds() -> float:
    """Rough cost model calibrated on an M-series laptop (see README)."""
    total = 0.0
    for n in sel:
        t = truth[n]
        _, cap = shot_cap(t, cfg)
        nq = n_qubits(enc, t.n_vars)
        total += 1.0 + 0.9 * max(depths)                                   # training
        total += reps * (0.03 + cap * 1.2e-6 + min(len(t.canon_vecs), cap) * 6e-5)   # fair streams
        if sa_on:
            total += reps * min(cfg["sa"]["max_reads"], 2 * cap) * sweeps * 2 * t.n_vars * 1.5e-8
        total += len(depths) * (0.4 + (2.0 ** max(0, nq - 20) if nq <= cfg["statevector"]["max_qubits"] else 0) * 0.5)
    return total


est = estimate_seconds()
st.caption(f"Config hash `{chash}` · estimated run time ≈ {est:.0f} s. Results append to "
           f"`{RESULTS.relative_to(ROOT)}/results.parquet` under this hash. Credentials are not part of the config.")

if est > BUDGET_S:
    cfg_path = RESULTS / "configs" / f"{chash}.yaml"
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=True))
    st.warning(f"This is larger than the dashboard launches directly (about {BUDGET_S} s). Run it from a terminal:")
    st.code(f"cd {shlex.quote(str(ROOT))} && conda run -n gmqaoa_graver --no-capture-output python -m gmq.cli run "
            f"--config {shlex.quote(str(cfg_path.relative_to(ROOT)))} --out results --jobs {min(4, len(sel))}", language="bash")
    st.caption("The run is resumable: rerunning the same command skips instances that already finished. "
               "Reload the Explore page when it is done.")
elif st.button("Launch run", type="primary"):
    creds.apply(st.session_state.get("creds", {}))
    bar = st.progress(0.0, text="starting…")
    t0 = time.time()
    try:
        run(cfg, RESULTS, progress=lambda d, n, msg: bar.progress(min(1.0, d / max(n, 1)), text=f"{msg} ({d}/{n}, {time.time() - t0:.0f} s)"))
    except Exception as e:  # noqa: BLE001
        from gmq.oracle import scrub
        st.error("Run failed:")
        st.code(scrub(f"{type(e).__name__}: {e}"), language=None)
    else:
        st.cache_data.clear()
        st.success(f"Done in {time.time() - t0:.0f} s. Results are under config hash `{chash}` — open **Explore** and pick it.")
