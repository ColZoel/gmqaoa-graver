"""GM-QAOA as the Graver sampler in GAMA — local dashboard.

    streamlit run dashboard/app.py
"""
import streamlit as st

st.set_page_config(page_title="GM-QAOA Graver sampler", layout="wide")

from gmq import creds  # noqa: E402

creds.init_session(st.session_state)

st.navigation([
    st.Page("views/explore.py", title="Explore", icon=":material/monitoring:", default=True),
    st.Page("views/tradeoffs.py", title="Tradeoffs", icon=":material/scatter_plot:"),
    st.Page("views/loss_sweep.py", title="Loss sweep", icon=":material/tune:"),
    st.Page("views/run.py", title="Run", icon=":material/play_arrow:"),
    st.Page("views/settings.py", title="Settings", icon=":material/key:"),
]).run()
