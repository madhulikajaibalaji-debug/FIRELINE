"""Headless dashboard tests: the command centre runs, steps the live incident, applies a weather change,
runs the fleet optimisation and the 5-strategy comparison without any exception."""
from streamlit.testing.v1 import AppTest


def _btn(at, label):
    return next(b for b in at.button if b.label == label)


def test_dashboard_runs():
    at = AppTest.from_file("../app/streamlit_app.py", default_timeout=300)
    at.run()
    assert not at.exception, [e.value for e in at.exception]


def test_dashboard_live_controls_and_optimisation():
    at = AppTest.from_file("../app/streamlit_app.py", default_timeout=600)
    at.run()
    _btn(at, "+1 h").click().run()
    assert not at.exception, [e.value for e in at.exception]
    S = at.session_state["live"]
    assert S.sim.state.t_min == 60.0
    _btn(at, "+10 min").click().run()
    _btn(at, "Apply weather change").click().run()
    assert at.session_state["live"].events, "weather change must be logged"
    _btn(at, "Run fleet optimisation now (≈5–10 s)").click().run()
    assert not at.exception, [e.value for e in at.exception]
    assert at.session_state["sweep"]["chosen"]["cost"] > 0
    labels = " ".join(m.value for m in at.markdown)
    for k in ("Affected now", "Predicted affected, +120 min", "Protected vs no suppression", "Resources deployed / total"):
        assert k in labels
    _btn(at, "Run comparison for the sidebar incident").click().run()
    assert not at.exception, [e.value for e in at.exception]
