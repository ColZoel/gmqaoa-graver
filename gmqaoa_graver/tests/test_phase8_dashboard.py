import os

import pytest

from gmq import ROOT, creds, oracle


def test_env_file_is_ignored_before_it_is_created(tmp_path, monkeypatch):
    env, ign = tmp_path / ".env", tmp_path / ".gitignore"
    ign.write_text("results/\n")
    monkeypatch.setattr(creds, "ENV_FILE", env)
    monkeypatch.setattr(creds, "GITIGNORE", ign)
    real_open = os.open

    def checked_open(path, *a, **k):
        if str(path) == str(env):
            assert ".env" in ign.read_text().split()        # ignored first
        return real_open(path, *a, **k)

    monkeypatch.setattr(os, "open", checked_open)
    creds.save({"GRB_WLSACCESSID": "id-123", "GRB_WLSSECRET": "s3cr3t-value", "GRB_LICENSEID": "42", "OTHER": "x"})
    assert (env.stat().st_mode & 0o777) == 0o600
    assert creds.read_saved() == {"GRB_WLSACCESSID": "id-123", "GRB_WLSSECRET": "s3cr3t-value", "GRB_LICENSEID": "42"}
    creds.forget()
    assert not env.exists()


def test_repo_gitignore_covers_env():
    assert ".env" in (ROOT / ".gitignore").read_text().split()


def test_secrets_are_scrubbed_from_messages(monkeypatch):
    monkeypatch.setenv("GRB_WLSSECRET", "s3cr3t-value")
    monkeypatch.setenv("GRB_WLSACCESSID", "id-123")
    msg = oracle.scrub("bad key s3cr3t-value for id-123; WLSSECRET=abc LICENSEID = 77")
    assert "s3cr3t-value" not in msg and "id-123" not in msg and "abc" not in msg and "77" not in msg


def test_bad_wls_credentials_fail_cleanly_without_leaking(monkeypatch):
    monkeypatch.setenv("GRB_WLSACCESSID", "00000000-0000-0000-0000-000000000000")
    monkeypatch.setenv("GRB_WLSSECRET", "not-a-real-secret-zzz")
    monkeypatch.setenv("GRB_LICENSEID", "123456")
    try:
        info = oracle.test_license()
    finally:
        oracle.reset_env()
    assert info["ok"] is False and info["source"] == "wls"
    assert "not-a-real-secret-zzz" not in str(info)


def test_run_page_refuses_until_license_test_passes():
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(ROOT / "dashboard" / "views" / "run.py"), default_timeout=60).run()
    assert not at.exception
    assert len(at.error) == 1 and "license test has not passed" in at.error[0].value
    assert not at.button                                   # nothing to launch
    at.session_state["license_ok"] = True
    at.run()
    assert not at.exception and not at.error
    assert any(b.label == "Launch run" for b in at.button)
    assert len(at.expander) == 1 and "Instances" in at.expander[0].label


def test_settings_page_uses_password_inputs_and_has_no_ibm_token():
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(ROOT / "dashboard" / "views" / "settings.py"), default_timeout=60).run()
    assert not at.exception
    at.radio[0].set_value("Web License Service (WLS) credentials").run()
    labels = [t.label for t in at.text_input]
    assert labels == ["WLSACCESSID", "WLSSECRET", "LICENSEID"]
    assert all(t.proto.type == 1 for t in at.text_input)   # 1 = PASSWORD
    page_text = " ".join(str(getattr(e, "value", "")) for e in list(at.markdown) + list(at.caption)).lower()
    assert "ibm" not in " ".join(labels).lower() and "token field" not in page_text


def test_explore_page_renders_every_tab_from_existing_results():
    if not (ROOT / "results" / "results.parquet").exists():
        pytest.skip("no results yet")
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(ROOT / "dashboard" / "views" / "explore.py"), default_timeout=300).run()
    assert not at.exception, at.exception
    assert len(at.tabs) == 9
    labels = [e.label for e in at.expander]
    assert len(labels) == 2 and "Instances" in labels[0] and labels[1] == "Pipeline diagram"
    labels = [b.label for b in at.get("download_button")]
    assert len(labels) == 9 and all("CSV" in lab for lab in labels)     # one CSV export per view
    body = " ".join(m.value for m in at.markdown)
    assert "exact · simulator" in body and "sampled estimate" in body and "censored fraction" in body


def test_combine_runs_dedups_shared_settings_and_groups_runs_by_fair_stream_seed():
    import pandas as pd
    from gmq import analysis as an
    base = dict(encoding="binary", p=1, objective=0, k=1)

    def rows(h, seed, settings):
        return pd.DataFrame([dict(config_hash=h, instance="i1", replicate=r, rng_seed=seed + r, sampler=s, loss=l, alpha=a,
                                  stream="fair" if s != "sa" else "sa", val=h, **base) for r in range(2) for s, l, a in settings])

    a = rows("A", 10, [("uniform", "none", 0.0), ("gmqaoa", "cvar", 0.1), ("sa", "none", 0.0)])
    b = rows("B", 10, [("uniform", "none", 0.0), ("gmqaoa", "cvar", 0.25), ("gmqaoa", "cvar", 0.1)])
    c = rows("C", 99, [("uniform", "none", 0.0)])
    res = pd.concat([a, b, c], ignore_index=True)
    assert an.compatible_runs(res) == [("A", "B")]                 # C drew other seeds; A has more samplers
    out = an.combine_runs({"results": res}, ("A", "B"))["results"]
    assert not out.duplicated(an.KEYS + ["replicate"]).any()
    assert set(out[out["alpha"] == 0.1]["val"]) == {"A"} and set(out[out["alpha"] == 0.25]["val"]) == {"B"}
    assert set(out[out["sampler"] == "uniform"]["val"]) == {"A"}
    assert an.combine_runs({"results": res}, ("C",))["results"]["val"].eq("C").all()


def test_loss_sweep_page_renders():
    if not (ROOT / "outputs" / "tab_loss_sweep.csv").exists() or not (ROOT / "results" / "metrics.parquet").exists():
        pytest.skip("no loss sweep yet")
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(ROOT / "dashboard" / "views" / "loss_sweep.py"), default_timeout=300).run()
    assert not at.exception, at.exception
    assert "Simulated annealing still needs fewer samples" in at.caption[0].value
    assert len(at.get("download_button")) == 2


def test_pipeline_diagram_asset_exists_and_renders_collapsed():
    import hashlib

    from gmq import ui
    f = ROOT / ui.PIPELINE_HTML
    assert f.exists()
    assert hashlib.sha256(f.read_bytes()).hexdigest() == "826174a38eaa354d7c7beaf63d2557286d82a6d90f54db4a834f885e1e479499"
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_string("from gmq import ui\nassert ui.pipeline_diagram()", default_timeout=60).run()
    assert not at.exception, at.exception
    assert len(at.expander) == 1 and at.expander[0].label == "Pipeline diagram"
    assert not at.expander[0].proto.expanded
