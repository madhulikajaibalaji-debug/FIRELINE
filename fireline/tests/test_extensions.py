"""Tests for: grounded briefings + Adaption AI fallback, hazard-aware routing, weather before/after, explanations."""
import json, os, sys
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from fireline.config import load_config
from fireline.data.build import load_grid
from fireline.scenario import make_scenario
from fireline.live import IncidentSession
from fireline.agents import AgentManager
from fireline.briefing import incident_facts, template_briefing, check_grounding, alert_text, facts_to_prompt
from fireline import adaption_ai, recommend, alerts

CFG = load_config()
GRID, L = load_grid()


@pytest.fixture(scope="module")
def S():
    sc = make_scenario(L, CFG, 1, ignition=(40, 44), base_weather=dict(wind_ms=8.0, wind_from_deg=78.0, temp_c=25.0, rh_pct=21.0), duration=30)
    s = IncidentSession(GRID, L, CFG, sc, "dynamic"); s.step(10)
    return s


def test_template_briefing_is_grounded(S):
    fc = S.forecast(members=6)
    f = incident_facts(S, fc, recommend.build(S, fc), alerts.evaluate_alerts(GRID, L, fc, S.sim.state.t_min, S.sim.state.state))
    t = template_briefing(f)
    g = check_grounding(t, f)
    assert g["ok"], g
    assert str(f["affected_ha"]) in t and str(f["protected_ha"]) in t
    assert "affected_ha" in facts_to_prompt(f)


def test_grounding_rejects_invented_numbers(S):
    f = incident_facts(S, S.forecast(members=4))
    assert not check_grounding("The fire covers 98765 ha.", f)["ok"]
    assert check_grounding("Units ENG-1 and CRE-2 are working near Z4.", f)["ok"]   # identifiers are not numbers


def test_adaption_falls_back_offline_without_key(S, monkeypatch):
    monkeypatch.delenv("ADAPTION_API_KEY", raising=False)
    monkeypatch.setattr(adaption_ai, "_from_windows_registry", lambda: None)
    if (ROOT / ".env").exists() and "ADAPTION_API_KEY" in (ROOT / ".env").read_text():
        pytest.skip(".env with a key present in this checkout")
    f = incident_facts(S, S.forecast(members=4))
    b = adaption_ai.generate_briefing(f)
    assert b["source"].startswith("template") and b["grounding"]["ok"] and "not found" in b["note"]
    a = {"zone": "Z4", "level": "WARNING", "eta_min": 45, "fire_in_zone": False}
    tr = adaption_ai.translate_alert(a, f, "ta")
    assert tr["lang"] == "en" and "[EXERCISE]" in tr["text"] and "45" in tr["text"]


class _FakeClient:
    """Stands in for the Adaption SDK client to test the acceptance logic without network or credits."""
    def __init__(self, reply): self.reply = reply
    class _M:
        def __init__(self, r): self.r = r
        def create(self, **kw):
            m = type("M", (), {"content": self.r}); c = type("C", (), {"message": m})
            return type("R", (), {"choices": [c]})
    @property
    def chat(self): return type("Ch", (), {"completions": _FakeClient._M(self.reply)})


def test_adaption_output_accepted_only_if_grounded(S):
    f = incident_facts(S, S.forecast(members=4))
    good = _FakeClient(f"Affected area {f['affected_ha']} ha, protected {f['protected_ha']} ha.")
    bad = _FakeClient("Affected area 123456 ha.")
    assert adaption_ai.generate_briefing(f, client=good, model="m")["source"] == "adaption:m"
    r = adaption_ai.generate_briefing(f, client=bad, model="m")
    assert r["source"].startswith("template") and "123456" in r["rejected_text"]


def test_fetch_keys_never_in_repo_files():
    for p in ["fireline/adaption_ai.py", "scripts/adaption_pipeline.py", "scripts/fetch_firms.py"]:
        src = (ROOT / p).read_text()
        assert "api_key=\"" not in src and "print(key" not in src
    assert ".env" in (ROOT / ".gitignore").read_text()


def test_briefing_dataset_splits_do_not_overlap():
    d = ROOT / "data/processed/adaption"
    if not (d / "briefing_train.csv").exists():
        pytest.skip("dataset not built")
    tr, ho = pd.read_csv(d / "briefing_train.csv"), pd.read_csv(d / "briefing_holdout.csv")
    assert set(tr.seed).isdisjoint(set(ho.seed))
    assert set(tr.split) == {"train"} and set(ho.split) == {"holdout"}
    assert not set(tr.seed) & set(range(0, 10)) and not set(tr.seed) & set(range(100, 130))   # experiment seeds unused
    assert tr.data_type.str.contains("simulated").all()


def test_routes_avoid_predicted_fire_zone(S):
    m = AgentManager(GRID, L, CFG, {"crew": 1, "engine": 0, "helicopter": 0})
    blocked = m.blocked(S.sim)
    hz = m.travel.slow
    assert hz is not None and hz.shape == GRID.shape
    t_avoid = m.travel.times_from("crew", 20, 20, blocked)
    m.travel.slow = None
    t_plain = m.travel.times_from("crew", 20, 20, blocked)
    fin = np.isfinite(t_avoid) & np.isfinite(t_plain)
    assert (t_avoid[fin] >= t_plain[fin] - 1e-6).all()             # avoidance never makes a route faster
    if hz.any():
        assert (t_avoid[hz & fin] > t_plain[hz & fin]).any()       # crossing hazard cells is penalised


def test_weather_change_before_after_comparison():
    sc = make_scenario(L, CFG, 1, ignition=(40, 44), base_weather=dict(wind_ms=8.0, wind_from_deg=78.0, temp_c=25.0, rh_pct=21.0), duration=24)
    s = IncidentSession(GRID, L, CFG, sc, "dynamic"); s.step(8)
    s.set_weather(wind_from_deg=258.0, wind_ms=12.0, rh_pct=10.0)
    wc = s.weather_comparison
    assert wc["old"]["wind_from_deg"] == 78.0 and wc["new"]["wind_from_deg"] == 258.0
    assert wc["after"]["area"][120]["mean_ha"] != wc["before"]["area"][120]["mean_ha"]
    assert not np.array_equal(wc["after"]["prob"][120], wc["before"]["prob"][120])


def test_explanations_present_and_consistent():
    for f in ("reports/explain_ignition.json", "reports/explain_spread.json"):
        p = ROOT / f
        if not p.exists():
            pytest.skip(f"{f} missing")
        E = json.load(open(p))
        assert E["shap"]["mean_abs_shap"] and 0 <= E["expected_calibration_error"] < 0.1
        assert E["threshold"]["curve"] and E["reliability"]


def test_alert_text_accepts_live_alert_objects(S):
    fc = S.forecast(members=4)
    al = alerts.evaluate_alerts(GRID, L, {"horizons_min": fc["horizons_min"], "prob": {h: np.ones(GRID.shape) for h in fc["horizons_min"]},
                                          "median_arrival_min": np.full(GRID.shape, 42.4)}, 0.0)
    t = alert_text(al[0], {})
    assert al[0]["zone_id"] in t and "42" in t and "[EXERCISE]" in t
    assert adaption_ai.translate_alert(al[0], {}, "en")["text"] == t


def test_env_file_encodings_and_session_key(tmp_path, monkeypatch):
    """PowerShell `echo ... > .env` writes UTF-16; Notepad may add a BOM; keys may be quoted or `$env:`-prefixed."""
    from fireline import adaption_ai as a
    fake = "pt_test_" + "0" * 8
    for content, enc in ((f"ADAPTION_API_KEY={fake}\n", "utf-16"), (f'ADAPTION_API_KEY="{fake}"\n', "utf-8-sig"),
                         (f'$env:ADAPTION_API_KEY = "{fake}"\n', "utf-8"), (f"export ADAPTION_API_KEY='{fake}'\n", "utf-8")):
        p = tmp_path / ".env"
        p.write_bytes(content.encode(enc))
        assert a._from_env_file(p) == fake, (content, enc)
    monkeypatch.delenv("ADAPTION_API_KEY", raising=False)
    monkeypatch.setattr(a, "ROOT", tmp_path)
    monkeypatch.chdir(tmp_path)
    assert a.find_key() == (fake, f".env file ({tmp_path / '.env'})")
    a.set_session_key("pt_typed_x")
    try:
        assert a.find_key()[1].startswith("typed")
    finally:
        a.set_session_key(None)
    d = a.key_diagnostics()
    assert fake not in str(d) and d["key_found"]
