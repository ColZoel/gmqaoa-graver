import os

import streamlit as st

from gmq import creds
from gmq.oracle import WLS_KEYS, test_license

creds.init_session(st.session_state)
st.title("Settings")
st.caption("Enter license information here before launching a run. Nothing typed on this page is written to "
           "results, config hashes or logs.")

st.header("Gurobi license")
saved = st.session_state["creds"]
default = 2 if all(saved.get(k) for k in WLS_KEYS) else 1 if saved.get("GRB_LICENSE_FILE") else 0
mode = st.radio("License to use", ["Size-limited license shipped with gurobipy", "License file (gurobi.lic)",
                                   "Web License Service (WLS) credentials"], index=default)
new: dict = {}
if mode.startswith("License file"):
    path = st.text_input("Path to gurobi.lic", value=saved.get("GRB_LICENSE_FILE", ""), placeholder="/Users/you/gurobi.lic")
    if path:
        if os.path.isfile(os.path.expanduser(path)):
            new["GRB_LICENSE_FILE"] = os.path.expanduser(path)
        else:
            st.warning("No file at that path.")
    st.caption("Gurobi only accepts a license file through the GRB_LICENSE_FILE variable, so the path (not its "
               "contents) is set in this process's environment.")
elif mode.startswith("Web"):
    c1, c2, c3 = st.columns(3)
    new["GRB_WLSACCESSID"] = c1.text_input("WLSACCESSID", value=saved.get("GRB_WLSACCESSID", ""), type="password")
    new["GRB_WLSSECRET"] = c2.text_input("WLSSECRET", value=saved.get("GRB_WLSSECRET", ""), type="password")
    new["GRB_LICENSEID"] = c3.text_input("LICENSEID", value=saved.get("GRB_LICENSEID", ""), type="password")
    if new["GRB_LICENSEID"] and not new["GRB_LICENSEID"].strip().isdigit():
        st.warning("LICENSEID should be a number.")
    st.caption("Passed to Gurobi as environment parameters only.")
else:
    st.caption("No credentials needed. Limits: 2000 variables, 2000 linear constraints — enough for every instance here.")

remember = st.checkbox("Remember on this machine", value=creds.ENV_FILE.exists(),
                       help="Writes the values to gmqaoa_graver/.env (owner-readable only). `.env` is added to "
                            ".gitignore before the file is created. Unticked: kept in session memory only.")
c1, c2 = st.columns([1, 3])
if c1.button("Test license", type="primary"):
    new = {k: v.strip() for k, v in new.items() if v and v.strip()}
    st.session_state["creds"] = new
    creds.apply(new)
    if remember and new:
        creds.save(new)
    elif not remember:
        creds.forget()
    with st.spinner("Starting a Gurobi environment and solving a two-variable model…"):
        info = test_license()
    st.session_state["license_ok"] = bool(info["ok"])
    st.session_state["license_info"] = info

info = st.session_state.get("license_info")
if info:
    if info["ok"]:
        st.success(f"License test passed — Gurobi {info['gurobi_version']}.")
        src = {"wls": "WLS credentials entered above", "file": "license file", "default": "Gurobi's default lookup "
               "(a gurobi.lic in a standard location if present, else the license shipped with gurobipy)"}[info["source"]]
        st.markdown(f"- **Active license source:** {src}\n- **Type:** {info.get('type', 'unknown')}\n"
                    f"- **Size limits:** {info.get('limits', 'unknown')}")
        for ln in info.get("license_lines", []):
            st.code(ln, language=None)
    else:
        st.error("License test failed. Exact error from Gurobi:")
        st.code(info.get("error", "the test model did not solve to the expected optimum"), language=None)
else:
    st.info("The license has not been tested in this session. The Run page stays locked until the test passes.")

st.header("Qiskit simulator")
st.caption("Qiskit and Qiskit Aer are open source and need no license. This project is simulation only: no hardware, "
           "no cloud, no tokens.")
if st.button("Test simulator"):
    try:
        st.session_state["sim_info"] = creds.test_simulator()
    except Exception as e:  # noqa: BLE001
        st.session_state["sim_info"] = {"ok": False, "error": str(e)}
sim = st.session_state.get("sim_info")
if sim:
    if sim["ok"]:
        st.success(f"Aer ran a two-qubit Bell circuit. qiskit {sim['qiskit']}, qiskit-aer {sim['qiskit_aer']}; "
                   f"probabilities {sim['probabilities']}.")
    else:
        st.error("Simulator test failed.")
        st.code(sim.get("error", str(sim)), language=None)
