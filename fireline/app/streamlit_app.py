"""Fireline command centre. It DISPLAYS outputs of fireline.live / runner / forecast / optimiser / recommend /
alerts and saved reports; it never re-implements the science.   Run:  streamlit run app/streamlit_app.py
"""
import json, sys
from pathlib import Path
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from fireline.config import load_config, path
from fireline.data.build import load_grid
from fireline.scenario import make_scenario
from fireline.runner import run_scenario
from fireline.optimiser import STRATEGIES
from fireline.sim.engine import Weather
from fireline.vulnerability import burn_probability
from fireline.live import IncidentSession
from fireline import recommend, alerts as alerts_mod
from fireline.models.ignition import load_ignition_map
from fireline import adaption_ai
from fireline.briefing import incident_facts
from fireline.accounting import protected_mask

st.set_page_config(page_title="Fireline command centre", layout="wide", page_icon=None)
LABEL = {"no_suppression": "No suppression (reference)", "baseline": "L1 Baseline (nearest feasible)",
         "risk_aware": "L2 Risk-aware assignment", "dynamic": "L3 Dynamic replanning",
         "resource_optimised": "L4 Resource-optimised (min fleet)"}
KIND_SYMBOL = {"crew": "circle", "engine": "square", "helicopter": "diamond"}
KIND_COLOR = {"crew": "#ffd166", "engine": "#06d6a0", "helicopter": "#ef476f"}
LEVEL_COLOR = {"EVACUATE": "#ff3b30", "WARNING": "#ff9500", "WATCH": "#ffd60a"}
st.markdown("""<style>
div[data-testid="stMetric"] {background:#1b1f27;border:1px solid #2c323d;border-radius:8px;padding:8px 12px}
div[data-testid="stMetricValue"] {font-size:1.45rem}
.rec {border-left:4px solid #888;padding:4px 10px;margin:4px 0;background:#161a21;border-radius:4px}
.rec.p1 {border-color:#ff3b30} .rec.p2 {border-color:#ff9500} .rec.p3 {border-color:#4c8dff}
.rec small {color:#9aa3b2}
.kpis {display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:8px;margin:6px 0 10px}
.kpi {background:#1b1f27;border:1px solid #2c323d;border-radius:8px;padding:8px 12px}
.kpi .kl {font-size:.8rem;color:#9aa3b2} .kpi .kv {font-size:1.5rem;font-weight:700} .kpi .ks {font-size:.78rem;color:#c7ccd6}
.alert {padding:6px 10px;margin:4px 0;border-radius:4px;color:#111;font-weight:600}
</style>""", unsafe_allow_html=True)


@st.cache_resource
def base():
    cfg = load_config()
    grid, L = load_grid()
    return cfg, grid, L


cfg, grid, L = base()
H, W = grid.shape
CELL_HA = grid.cell_m ** 2 / 1e4
IGN = load_ignition_map()            # None if the FIRMS model has not been trained


@st.cache_data(show_spinner="Running the same incident under all five strategies (L4 runs look-ahead sweeps)...")
def run_all(params: str):
    p = json.loads(params)
    sc = make_scenario(L, cfg, p["seed"], fleet=p["fleet"], ignition=tuple(p["ignition"]), base_weather=p["weather"],
                       wind_shift=tuple(p["shift"]) if p["shift"] else None, duration=p["steps"])
    out = {}
    for s in STRATEGIES:
        r = run_scenario(grid, L, cfg, sc, s)
        out[s] = {"state": r.frames_state, "intensity": r.frames_intensity, "agents": r.agents, "decisions": r.decisions,
                  "metrics": r.metrics, "cf": r.frames_cf, "l4": [{k: v for k, v in h.items() if k != "sweep"} for h in (r.l4_history or [])]}
    return sc.to_dict(), out


@st.cache_data(show_spinner="Monte Carlo burn probability under the current weather...")
def risk(wind, wdir, temp, rh, n, use_ign, month):
    wts = IGN["prob"][month - 1] if (use_ign and IGN is not None) else None
    return burn_probability(grid, L, cfg, Weather(wind, wdir, temp, rh), n_runs=n, steps=24, seed=7, ignition_weights=wts)


def base_rgb():
    hs = (L["hillshade"] * 150 + 60).astype(np.uint8)
    img = np.stack([hs, hs, hs], -1).astype(float)
    lc = np.rint(L["landcover"]).astype(int)
    for k, col in {10: (40, 90, 40), 30: (120, 120, 50), 40: (110, 100, 60), 20: (80, 100, 50)}.items():
        m = lc == k
        img[m] = 0.6 * img[m] + 0.4 * np.array(col)
    img[lc == 80] = (40, 80, 160)
    img[lc == 50] = (200, 60, 200)
    return img


BASE_RGB = base_rgb()


def rgb(state, intensity, protected=None):
    img = BASE_RGB.copy()
    if protected is not None:
        img[protected] = 0.45 * img[protected] + 0.55 * np.array([40, 220, 120])
    img[state == 3] = (35, 30, 30)
    img[state == 5] = (0, 230, 255)
    img[state == 4] = (90, 160, 255)
    burn = state == 2
    if burn.any():
        k = np.clip(intensity[burn] / 3000.0, 0, 1)[:, None]
        img[burn] = (1 - k) * np.array([255, 200, 0]) + k * np.array([255, 30, 0])
    return img.astype(np.uint8)


def add_agents(fig, snaps, history=None):
    for kind in ("crew", "engine", "helicopter"):
        a = [s for s in snaps if s["kind"] == kind and not s.get("reserved")]
        if not a:
            continue
        for s in a:
            if history:
                tr = [(x["c"], x["r"]) for fr in history for x in fr if x["id"] == s["id"]]
                xs, ys = zip(*tr)
                fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", line=dict(color=KIND_COLOR[kind], width=1, dash="dot"),
                                         showlegend=False, hoverinfo="skip"))
            if s["target"]:
                pts = [(s["c"], s["r"])] + [(p[1], p[0]) for p in s.get("path", [])] + [(s["target"][1], s["target"][0])]
                fig.add_trace(go.Scatter(x=[p[0] for p in pts], y=[p[1] for p in pts], mode="lines",
                                         line=dict(color=KIND_COLOR[kind], width=2.5), showlegend=False, hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=[s["c"] for s in a], y=[s["r"] for s in a], mode="markers+text", name=kind,
                                 text=[s["id"] for s in a], textposition="top center", textfont=dict(size=10, color="white"),
                                 marker=dict(symbol=KIND_SYMBOL[kind], size=13, color=KIND_COLOR[kind], line=dict(color="black", width=1)),
                                 hovertext=[f"{s['id']} {s['status']} cap {s['capacity']} target {s['target']}" for s in a], hoverinfo="text"))


def fire_map(state, intensity, snaps=None, history=None, title="", height=640, prob=None, protected=None, alert_list=None,
             disruption=None, wind=None):
    fig = go.Figure(go.Image(z=rgb(state, intensity, protected), hoverinfo="skip"))
    if prob is not None and (prob > 0).any():
        for lev, dash, col in ((0.5, "solid", "#ff6b00"), (0.1, "dot", "#ffb347")):
            fig.add_trace(go.Contour(z=prob, x=np.arange(W), y=np.arange(H), showscale=False, hoverinfo="skip",
                                     contours=dict(start=lev, end=lev, size=1, coloring="none"),
                                     line=dict(color=col, width=2, dash=dash), name=f"forecast p≥{lev}", showlegend=True))
    if snaps:
        add_agents(fig, snaps, history)
        bad = [a for a in snaps if a.get("failed")]
        if bad:
            fig.add_trace(go.Scatter(x=[a["c"] for a in bad], y=[a["r"] for a in bad], mode="markers+text",
                                     marker=dict(symbol="x", size=20, color="#ff2d55", line=dict(color="white", width=1)),
                                     text=[f"{a['id']} FAILED" for a in bad], textposition="top center",
                                     textfont=dict(color="#ff2d55", size=11), name="failed unit (out of service)"))
    if disruption and disruption.get("event", {}).get("secondary_ignition"):
        r_, c_ = disruption["event"]["secondary_ignition"]
        fig.add_trace(go.Scatter(x=[c_], y=[r_], mode="markers+text", marker=dict(symbol="star", size=22, color="#ffffff",
                                 line=dict(color="#ff2d55", width=2)), text=["new ignition"], textposition="bottom center",
                                 textfont=dict(color="white", size=11), name="secondary ignition (12th hour)"))
    if wind is not None:
        import math
        to = math.radians((wind.wind_from_deg + 180) % 360)
        x0, y0 = W - 7, 6
        fig.add_annotation(x=x0 + 4 * math.sin(to), y=y0 - 4 * math.cos(to), ax=x0, ay=y0, xref="x", yref="y", axref="x", ayref="y",
                           showarrow=True, arrowhead=3, arrowsize=1.5, arrowwidth=3, arrowcolor="#5ac8fa", text="")
        fig.add_annotation(x=x0, y=y0 + 5, text=f"wind {wind.wind_ms:.0f} m/s", showarrow=False, font=dict(color="#5ac8fa", size=12))
    if alert_list:
        fig.add_trace(go.Scatter(x=[a["col"] for a in alert_list], y=[a["row"] for a in alert_list], mode="markers+text",
                                 marker=dict(symbol="triangle-up", size=18, color=[LEVEL_COLOR[a["level"]] for a in alert_list],
                                             line=dict(color="black", width=1)),
                                 text=[f"{a['zone_id']} {a['level']}" for a in alert_list], textposition="bottom center",
                                 textfont=dict(color="white", size=10), name="alert zones", hoverinfo="text"))
    fig.update_layout(title=title, height=height, margin=dict(l=0, r=0, t=40, b=0), legend=dict(orientation="h", y=-0.05),
                      xaxis=dict(title="column (100 m cells, east →)", showgrid=False, range=[-0.5, W - 0.5]),
                      yaxis=dict(title="row (north at top)", showgrid=False, range=[H - 0.5, -0.5]))
    return fig


def heat(a, title, cs="YlOrRd", zmin=None, zmax=None, unit="", height=420):
    fig = px.imshow(a, color_continuous_scale=cs, zmin=zmin, zmax=zmax, origin="upper", aspect="equal")
    fig.update_layout(title=title, height=height, margin=dict(l=0, r=0, t=40, b=0), coloraxis_colorbar=dict(title=unit))
    return fig


# ---------------- sidebar: incident setup (shared by the live session and the comparison) ----------------
st.sidebar.title("Fireline")
st.sidebar.caption(f"{cfg['aoi']['name']} · {H}×{W} cells · {grid.cell_m:.0f} m · EPSG:{grid.epsg} · 10-min steps · "
                   f"core data: {cfg['sources']['core_source']}")
with st.sidebar.expander("Adaption AI key", expanded=not bool(adaption_ai.read_key())):
    _typed = st.text_input("Paste ADAPTION_API_KEY (kept in memory for this session only, never saved)",
                           type="password", key="adaption_key_input")
    if _typed:
        adaption_ai.set_session_key(_typed)
    _d = adaption_ai.key_diagnostics()
    st.caption(f"Key: {'found via ' + _d['source'] if _d['key_found'] else 'not found'} · "
               f"adaption package: {_d['adaption_package']}")
with st.sidebar.form("incident"):
    st.subheader("Incident setup")
    c1, c2 = st.columns(2)
    ig_r = c1.number_input("Ignition row", 0, H - 1, 40)
    ig_c = c2.number_input("Ignition col", 0, W - 1, 44)
    wind = st.slider("Wind speed at 10 m (m/s)", 0.0, 15.0, 8.0, 0.5)
    wdir = st.slider("Wind FROM direction (° from north)", 0, 359, 78)
    temp = st.slider("Air temperature (°C)", 10.0, 40.0, 25.0, 0.5)
    rh = st.slider("Relative humidity (%)", 5.0, 90.0, 21.0, 1.0)
    st.markdown("**Scripted weather change** (strategy comparison tab)")
    shift_on = st.checkbox("Wind shift", True)
    shift_step = st.slider("Shift at step (×10 min)", 1, 47, 15)
    shift_deg = st.slider("Wind direction change (°)", -180, 180, 90)
    st.markdown("**Available resources**")
    n_crew = st.slider("Ground crews", 0, 6, cfg["agents"]["crew"]["count"])
    n_eng = st.slider("Engines", 0, 4, cfg["agents"]["engine"]["count"])
    n_heli = st.slider("Helicopters", 0, 2, cfg["agents"]["helicopter"]["count"])
    steps = st.slider("Duration (steps of 10 min)", 12, 72, cfg["scenario"]["duration_steps"])
    live_strat = st.selectbox("Live strategy", STRATEGIES[1:], index=2, format_func=lambda s: LABEL[s])
    submitted = st.form_submit_button("Start new incident", type="primary")

if not L["burnable"][ig_r, ig_c]:
    st.sidebar.error("Ignition cell is not burnable (water, built-up or bare). Pick another cell.")
fleet = {"crew": n_crew, "engine": n_eng, "helicopter": n_heli}
params = json.dumps({"seed": 1, "fleet": fleet, "ignition": [int(ig_r), int(ig_c)],
                     "weather": {"wind_ms": wind, "wind_from_deg": float(wdir), "temp_c": temp, "rh_pct": rh},
                     "shift": [int(shift_step), float(shift_deg)] if shift_on else None, "steps": int(steps)}, sort_keys=True)


def new_session():
    p = json.loads(params)
    sc = make_scenario(L, cfg, 1, fleet=fleet, ignition=(int(ig_r), int(ig_c)), base_weather=p["weather"], wind_shift=None,
                       duration=int(steps))
    st.session_state.live = IncidentSession(grid, L, cfg, sc, live_strat)
    st.session_state.playing = False
    st.session_state.sweep = None
    st.session_state.params = params


if "live" not in st.session_state or submitted:
    new_session()

TAB_NAMES = ['Command centre (live)', 'Wind Shift (12th hour)', 'Fire prediction', 'Weather intelligence', 'Vulnerability & routes', 'Risk & ignition', 'Explainable AI', 'Strategy comparison', 'Performance analytics', 'Predictive models', 'Adaption AI', 'Alerts & methods', 'Data & provenance', 'About']
TABS = dict(zip(TAB_NAMES, st.tabs(TAB_NAMES)))

# =====================================================================================================
# TAB 1: live command centre
# =====================================================================================================
with TABS['Command centre (live)']:
    S: IncidentSession = st.session_state.live
    c = st.columns([1, 1, 1, 1, 1, 3])
    if c[0].button("▶ Run"):
        st.session_state.playing = True
    if c[1].button("⏸ Pause"):
        st.session_state.playing = False
    if c[2].button("+10 min"):
        S.step(1)
    if c[3].button("+1 h"):
        S.step(6)
    if c[4].button("⟲ Reset"):
        new_session(); S = st.session_state.live
    horizon = c[5].select_slider("Forecast horizon shown on map", cfg["forecast"]["horizons_min"], 60,
                                 format_func=lambda h: f"{h} min")
    with st.expander("Change the weather NOW (applies to this incident and its no-suppression counterfactual)"):
        w_now = S.current_weather()
        cc = st.columns(5)
        nw = cc[0].slider("Wind speed (m/s)", 0.0, 15.0, float(round(w_now.wind_ms * 2) / 2), 0.5, key="nw")
        nd = cc[1].slider("Wind FROM (°)", 0, 359, int(w_now.wind_from_deg) % 360, key="nd")
        nr = cc[2].slider("RH (%)", 5.0, 90.0, float(round(w_now.rh_pct)), 1.0, key="nr")
        nt = cc[3].slider("Temperature (°C)", 10.0, 40.0, float(round(w_now.temp_c)), 0.5, key="nt")
        if cc[4].button("Apply weather change"):
            S.set_weather(wind_ms=nw, wind_from_deg=nd, rh_pct=nr, temp_c=nt)
            st.session_state.sweep = None
            st.info("Weather changed: see the Weather intelligence tab for the before/after forecast.")

    with st.expander("⚡ 12th-hour mission: THE WIND SHIFT (disrupt the running incident, no restart)",
                     expanded=S.disruption_report is None):
        dc = st.columns([1, 1, 1.3, 1.3, 1])
        d_rev = dc[0].checkbox("Reverse the wind (+180°)", True, key="d_rev")
        d_fac = dc[1].slider("Wind speed ×", 1.0, 2.5, 1.5, 0.1, key="d_fac")
        ids = ["auto (most capable engaged unit)", "none"] + [a.id for a in S.mgr.agents if not a.failed]
        d_fail = dc[2].selectbox("Unit failure", ids, key="d_fail")
        d_ign = dc[3].selectbox("Secondary ignition", ["auto (≥1.5 km from the fire)", "none", "choose row/col"], key="d_ign")
        rc_ = None
        if d_ign == "choose row/col":
            q = st.columns(2)
            rc_ = (q[0].number_input("row", 5, H - 6, 12, key="d_r"), q[1].number_input("col", 5, W - 6, 12, key="d_c"))
        S.autonomous = dc[4].toggle("Autonomous re-planning", value=S.autonomous, key="d_auto",
                                    help="Detects wind changes, new fire fronts and unit failures every step and re-plans all units at once.")
        if st.button("⚡ Trigger disruption NOW", type="primary", disabled=S.done or S.strategy_name == "no_suppression"):
            from fireline.disruption import Disruption
            dd = Disruption(wind_reverse=d_rev, wind_speed_factor=d_fac,
                            fail_unit=None if d_fail == "none" else ("auto" if d_fail.startswith("auto") else d_fail),
                            secondary_ignition=None if d_ign == "none" else (tuple(map(int, rc_)) if rc_ else "auto"),
                            seed=int(getattr(S.scenario, "seed", 0)))
            with st.spinner("Applying disruption, reassessing risk, re-planning, and running original vs adapted to the end…"):
                S.disrupt(dd)
            st.session_state.sweep = None
        R = S.disruption_report
        if R:
            ev = R["event"]
            st.markdown(f"**Disruption at t = {ev['t_min']:.0f} min:** wind {ev['old_weather']['wind_ms']:.1f} → "
                        f"{ev['new_weather']['wind_ms']:.1f} m/s, from {ev['old_weather']['wind_from_deg']:.0f}° → "
                        f"{ev['new_weather']['wind_from_deg']:.0f}°"
                        + (f" · unit **{ev['failed_unit']['id']}** failed (out of service)" if ev.get("failed_unit") else "")
                        + (f" · new ignition at row {ev['secondary_ignition'][0]}, col {ev['secondary_ignition'][1]}" if ev.get("secondary_ignition") else ""))
            rp = R.get("replan") or {}
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Risk reassessment", f"{R['reassess_ms']:.0f} ms", help="New ensemble forecast + settlement alerts with the new weather and fires")
            m2.metric("Re-planning", f"{rp.get('replan_ms', 0):.0f} ms", help="Time for the planner to re-task every available unit")
            m3.metric("Unit tasks changed", len(rp.get("changes", [])))
            m4.metric("Settlement alerts", f"{len(R['alerts_before'])} → {len(R['alerts_after'])}")
            if R.get("comparison"):
                o, a_ = R["comparison"]["original"], R["comparison"]["adapted"]
                rows_ = [(lbl, o[k], a_[k]) for lbl, k in (("Additional area affected after disruption (ha)", "additional_affected_after_disruption_ha"),
                                                         ("Affected at end (ha)", "affected_ha"), ("Protected vs no suppression (ha)", "protected_ha"),
                                                         ("Water used after disruption (L)", "water_after_disruption_l"),
                                                         ("Travel after disruption (km)", "travel_after_disruption_km"),
                                                         ("Unit-hours after disruption", "agent_h_after_disruption"),
                                                         ("Minutes until a unit is sent to the new fire", "secondary_first_unit_min"))]
                st.markdown("**Original vs adapted strategy, identical disruption, run to the end of the incident (simulated)**")
                st.dataframe(pd.DataFrame([{"metric": l, "original plan (stale picture)": None if v1 is None else round(float(v1), 1),
                                            "adapted (autonomous re-plan)": None if v2 is None else round(float(v2), 1)} for l, v1, v2 in rows_]),
                             hide_index=True, use_container_width=True)
                st.caption("Original = the pre-disruption plan keeps using the old weather and learns of the new fire only after the "
                           "60-min dispatch delay. Adapted = immediate re-planning of every unit across all fire fronts. Same physics, "
                           "weather, failure and ignition. One incident is not evidence: see Performance analytics for 30 paired fires.")
            if rp.get("changes"):
                st.dataframe(pd.DataFrame(rp["changes"]).astype(str), hide_index=True, use_container_width=True)

    @st.fragment(run_every=1.2 if st.session_state.get("playing") else None)
    def live():
        S: IncidentSession = st.session_state.live
        if st.session_state.get("playing"):
            if S.done:
                st.session_state.playing = False
            else:
                S.step(1)
        playing = st.session_state.get("playing")
        k = S.kpis()
        fc = S.forecast(members=12 if playing else None)
        al = alerts_mod.evaluate_alerts(grid, L, fc, S.sim.state.t_min, S.sim.state.state)
        w = S.current_weather()
        a120 = fc["area"][120]
        cards = [("Elapsed", f"{int(k['t_min'])//60} h {int(k['t_min'])%60:02d} min", f"status: <b>{k['control']}</b>", "#4c8dff"),
                 ("Affected now", f"{k['affected_ha']:.0f} ha", f"burned {k['burned_ha']:.0f} · burning {k['burning_ha']:.0f} ha", "#ff9500"),
                 ("Predicted affected, +120 min", f"{a120['mean_ha']:.0f} ha", f"P10–P90 {a120['p10_ha']:.0f}–{a120['p90_ha']:.0f} · {a120['confidence']} confidence", "#ff3b30"),
                 ("Protected vs no suppression", f"{k['protected_ha']:.0f} ha", f"no-suppression fire now {k['counterfactual_affected_ha']:.0f} ha", "#34c759"),
                 ("Resources deployed / total", f"{k['units_deployed']} / {k['units_total']}", f"idle {k['units_available']} · reserve {k['units_reserve']} · refit {k['units_cooldown']}", "#ffd60a"),
                 ("Water · travel", f"{k['water_l']/1000:.1f} kL", f"{k['travel_km']:.1f} km · {k['agent_active_h']:.1f} unit-hours", "#5ac8fa"),
                 ("Wind now", f"{w.wind_ms:.1f} m/s", f"from {w.wind_from_deg:.0f}° · RH {w.rh_pct:.0f}%", "#af52de")]
        html = "".join(f"<div class='kpi' style='border-top:3px solid {c}'><div class='kl'>{a}</div><div class='kv'>{b}</div><div class='ks'>{d}</div></div>"
                       for a, b, d, c in cards)
        st.markdown(f"<div class='kpis'>{html}</div>", unsafe_allow_html=True)
        left, right = st.columns([3, 2])
        prot = None
        if S.strategy_name != "no_suppression":
            from fireline.accounting import protected_mask
            prot = protected_mask(S.sim.state.state, S.cf.state.state, S.treated)
        left.plotly_chart(fire_map(S.sim.state.state, S.sim.state.intensity, S.mgr.snapshot(), S.agent_frames, prob=fc["prob"][horizon],
                                   protected=prot, alert_list=al, disruption=S.disruption_report, wind=w,
                                   title=f"{LABEL[S.strategy_name]} · t = {k['t_min']:.0f} min · forecast contours for +{horizon} min"),
                          use_container_width=True)
        with right:
            st.markdown("**Recommendations** (computed from the simulation, forecast and look-ahead)")
            recs = recommend.build(S, fc, st.session_state.get("sweep"))
            for r in recs[:8]:
                st.markdown(f"<div class='rec p{r['priority']}'><b>{r['title']}</b><br>{r['detail']}<br><small>{r['evidence']}</small></div>",
                            unsafe_allow_html=True)
            st.markdown("**Evacuation alerts — SIMULATED, nothing is sent**")
            if al:
                for a in al:
                    eta = "fire in zone" if a["fire_in_zone"] else (f"ETA ~{a['eta_min']:.0f} min" if a["eta_min"] is not None else "")
                    st.markdown(f"<div class='alert' style='background:{LEVEL_COLOR[a['level']]}'>{a['level']} · zone {a['zone_id']} "
                                f"({a['lat']:.4f} N, {a['lon']:.4f} E)" + (f" · {eta}" if eta else "") + "</div>", unsafe_allow_html=True)
            else:
                st.caption("No settlement zone reaches an alert threshold in the forecast.")
        st.caption("Map: yellow→red burning (by intensity) · dark burned · cyan fireline · light blue wetted · green = protected "
                   "(burned in the no-suppression counterfactual, still unburned here, never treated) · magenta built-up · "
                   "orange contour = ensemble p≥0.5 (solid) / p≥0.1 (dotted) at the chosen horizon · triangles = alert zones. "
                   f"Units are dispatched after {cfg['agents']['dispatch_delay_min']} min (detection + dispatch delay).")
        hist = pd.DataFrame(S.kpi_log)
        c1, c2 = st.columns(2)
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=hist.t_min, y=hist.counterfactual_affected_ha, name="no suppression (counterfactual)", line=dict(color="#ff3b30", dash="dash")))
        fig.add_trace(go.Scatter(x=hist.t_min, y=hist.affected_ha, name="affected with strategy", line=dict(color="#ff9500")))
        fig.add_trace(go.Scatter(x=hist.t_min, y=hist.protected_ha, name="protected", line=dict(color="#34c759")))
        fig.add_trace(go.Scatter(x=hist.t_min, y=hist.burning_ha, name="burning now", line=dict(color="#ffd60a", width=1)))
        fig.update_layout(title="Area over time (ha, 1 cell = 1 ha)", height=320, margin=dict(l=0, r=0, t=40, b=0),
                          xaxis_title="minutes since ignition", legend=dict(orientation="h", y=-0.3))
        c1.plotly_chart(fig, use_container_width=True)
        fct = pd.DataFrame([{"horizon": f"+{h} min", "mean affected (ha)": round(fc["area"][h]["mean_ha"], 1),
                             "P10–P90 (ha)": f"{fc['area'][h]['p10_ha']:.0f}–{fc['area'][h]['p90_ha']:.0f}",
                             "new area (ha)": round(fc["area"][h]["new_mean_ha"], 1), "likely ≥0.7 (ha)": fc["area"][h]["likely_ha"],
                             "confidence": fc["area"][h]["confidence"]} for h in fc["horizons_min"]])
        with c2:
            st.markdown(f"**Spread forecast** from now with no further suppression ({fc['members']}-member physics ensemble)")
            st.dataframe(fct, hide_index=True, use_container_width=True)
            if not playing:
                pj = pd.DataFrame(S.projections())
                pj.columns = ["horizon (min)", "without suppression (ha)", "with strategy (ha)", "protected (ha)"]
                st.markdown("**Projection with vs without suppression** (deterministic, weather held at current value)")
                st.dataframe(pj, hide_index=True, use_container_width=True)
        c3, c4 = st.columns(2)
        c3.markdown("**Units**")
        c3.dataframe(pd.DataFrame(S.mgr.snapshot()), hide_index=True, use_container_width=True, height=240)
        c4.markdown("**Decision log** (latest first)")
        c4.dataframe(pd.DataFrame([d for d in S.mgr.log if "reason" in d][-15:][::-1]), hide_index=True, use_container_width=True, height=240)
    live()

    st.markdown("---")
    st.markdown("### AI incident briefing and multilingual alerts (Adaption AI)")
    _c, _why = adaption_ai.get_client()
    if _c is None:
        with st.expander("Why is Adaption AI not connected? (diagnostics, the key is never shown)"):
            st.json(adaption_ai.key_diagnostics())
            st.markdown("Fixes (any one): paste the key in the sidebar box **Adaption AI key**; or create a file "
                        "`.env` in the project folder containing `ADAPTION_API_KEY=pt_live_...`; or in the SAME "
                        "PowerShell window that runs Streamlit: `$env:ADAPTION_API_KEY = \"pt_live_...\"`. "
                        "If the package is missing: `python -m pip install adaption`.")
    st.caption(("Adaption AI connected." if _c else f"Adaption AI not available ({_why}): the offline template is used and labelled.")
               + " Numbers always come from the simulation; generated text with any number not in the simulation facts is rejected.")
    b1, b2 = st.columns([1, 1])
    if b1.button("Generate incident briefing"):
        S = st.session_state.live
        fc_ = S.forecast()
        al_ = alerts_mod.evaluate_alerts(grid, L, fc_, S.sim.state.t_min, S.sim.state.state)
        facts = incident_facts(S, fc_, recommend.build(S, fc_, st.session_state.get("sweep")), al_)
        st.session_state.briefing = adaption_ai.generate_briefing(facts, client=_c)
        st.session_state.briefing_facts = facts
        st.session_state.briefing_alerts = al_
    br = st.session_state.get("briefing")
    if br:
        st.markdown(f"**Source:** `{br['source']}` · grounding check: "
                    f"{'passed' if br['grounding']['ok'] else 'FAILED'} ({br['grounding']['numbers_checked']} numbers checked)")
        st.info(br["text"])
        if br.get("rejected_text"):
            with st.expander("Rejected model output (unsupported numbers)"):
                st.write(br["rejected_text"])
        al_ = st.session_state.get("briefing_alerts") or []
        if al_:
            lang = b2.selectbox("Alert language", list(adaption_ai.LANGS), format_func=lambda k: adaption_ai.LANGS[k])
            for a in al_[:4]:
                ck = f"tr|{a['zone_id']}|{a['level']}|{a['eta_min']}|{lang}"
                if ck not in st.session_state:
                    st.session_state[ck] = adaption_ai.translate_alert(a, st.session_state.briefing_facts, lang, client=_c)
                tr = st.session_state[ck]
                st.markdown(f"<div class='alert' style='background:{LEVEL_COLOR[a['level']]}'>{tr['text']}</div>", unsafe_allow_html=True)
                st.caption(f"source: {tr['source']}")

    st.markdown("---")
    st.markdown("### Resource optimisation: can we protect as much with fewer units?")
    st.caption("Exhaustive look-ahead over every subset of the available fleet (plus one extra unit of each type as a what-if), "
               f"{cfg['optimiser']['l4_lookahead_steps']*10} min ahead, weather held at the current value. Costs are relative planning "
               f"weights {cfg['optimiser']['unit_cost']} (assumed, not budgets). Optimal only within this set, horizon and assumption.")
    if st.button("Run fleet optimisation now (≈5–10 s)"):
        st.session_state.sweep = S.fleet_analysis()
    sw = st.session_state.get("sweep")
    if sw:
        rows = pd.DataFrame([{**r, **{f"n_{k}": v for k, v in r["fleet"].items()}, "fleet": f"{r['fleet']['crew']}C/{r['fleet']['engine']}E/{r['fleet']['helicopter']}H"}
                             for r in sw["rows"]])
        rows["type"] = np.where(rows.what_if_extra.astype(bool), "what-if +1 unit", "available subset")
        par = pd.DataFrame(sw["pareto"])
        c1, c2 = st.columns(2)
        fig = px.scatter(rows, x="cost", y="protected_ha", color="type", hover_data=["fleet", "water_l", "affected_ha"],
                         title=f"Protected area vs resource cost ({sw['horizon_min']:.0f}-min look-ahead)")
        fig.add_trace(go.Scatter(x=par.cost, y=par.protected_ha, mode="lines+markers", name="Pareto front", line=dict(color="#34c759")))
        ch = sw["chosen"]
        fig.add_trace(go.Scatter(x=[ch["cost"]], y=[ch["protected_ha"]], mode="markers", marker=dict(size=18, symbol="star", color="#ffd60a"),
                                 name="minimum fleet meeting target"))
        fig.add_hline(y=sw["target_ha"], line_dash="dot", annotation_text=f"target {cfg['optimiser']['l4_target_fraction']:.0%} of best")
        c1.plotly_chart(fig, use_container_width=True)
        eff = par.copy()
        eff["marginal ha per extra cost unit"] = eff.protected_ha.diff() / eff.cost.diff()
        fig2 = px.bar(eff.dropna(), x="cost", y="marginal ha per extra cost unit", title="Resource-efficiency curve (along the Pareto front)")
        c2.plotly_chart(fig2, use_container_width=True)
        st.dataframe(rows[["fleet", "type", "units", "cost", "protected_ha", "affected_ha", "treated_ha", "water_l", "ha_per_cost"]]
                     .sort_values(["cost", "protected_ha"], ascending=[True, False]), hide_index=True, use_container_width=True)

# =====================================================================================================
# TAB 2: risk and ignition
# =====================================================================================================
with TABS['Risk & ignition']:
    st.markdown("**Simulated fire risk**: share of Monte Carlo fires (current sidebar weather, no suppression, 4 h) that reach each cell. "
                "Ignition points are drawn from the FIRMS-trained fire-activity model when available (choose the month), otherwise uniformly.")
    c0, c1_, c2_ = st.columns(3)
    n = c0.select_slider("Monte Carlo fires", [30, 60, 120, 240], 60)
    month = c1_.selectbox("Month (for ignition likelihood)", list(range(1, 13)), index=2,
                          format_func=lambda m: ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"][m - 1])
    use_ign = c2_.checkbox("Use FIRMS ignition model", IGN is not None, disabled=IGN is None)
    if IGN is None:
        st.info("Fire-activity model not trained (no FIRMS data). Using UNIFORM ignition sampling as the documented fallback.")
    bp, vul = risk(wind, float(wdir), temp, rh, n, bool(use_ign), int(month))
    c1, c2, c3 = st.columns(3)
    if IGN is not None:
        c1.plotly_chart(heat(IGN["prob"][month - 1], f"Fire-activity likelihood, month {month} ({IGN['model']}) - ignition PROXY",
                             "Oranges", zmin=0, unit="p"), use_container_width=True)
    c2.plotly_chart(heat(bp, "Burn probability (simulated, 4 h)", zmin=0, zmax=max(bp.max(), 1e-3)), use_container_width=True)
    c3.plotly_chart(heat(vul, "Vulnerability = burn probability × (1 + w·exposure)", "OrRd"), use_container_width=True)
    c3_, c4, c5 = st.columns(3)
    c3_.plotly_chart(heat(L["elevation"], "Elevation (Copernicus DEM, m)", "earth", unit="m"), use_container_width=True)
    c4.plotly_chart(heat(L["slope"], "Slope (°)", "Viridis", unit="°"), use_container_width=True)
    c5.plotly_chart(heat(L["r0"], "Estimated no-wind spread rate R0 (m/min)", "YlGn", unit="m/min"), use_container_width=True)
    lcn = {int(k): v["name"] for k, v in cfg["fuels"].items()}
    vals, cnts = np.unique(np.rint(L["landcover"]).astype(int), return_counts=True)
    st.dataframe(pd.DataFrame({"WorldCover class": [lcn.get(v, v) for v in vals], "cells (ha)": cnts}), hide_index=True)

# =====================================================================================================
# TAB 3: strategy comparison on the same incident
# =====================================================================================================
with TABS['Strategy comparison']:
    st.markdown("All five strategies run on **exactly the same** ignition, weather timeline (incl. the scripted wind shift), terrain, fuel and "
                "available fleet. Protected area is measured against the matched no-suppression run.")
    if st.button("Run comparison for the sidebar incident") or st.session_state.get("cmp_params") == params:
        st.session_state.cmp_params = params
        scen, runs = run_all(params)
        T = len(runs["baseline"]["state"]) - 1
        tsel = st.slider("Compare at step", 0, T, T, key="cmp_t")
        cols = st.columns(5)
        for col, s in zip(cols, STRATEGIES):
            r = runs[s]
            col.plotly_chart(fire_map(r["state"][tsel], r["intensity"][tsel], r["agents"][tsel] if s != "no_suppression" else None,
                                      title=LABEL[s], height=330), use_container_width=True)
        mt = pd.DataFrame({LABEL[s]: runs[s]["metrics"] for s in STRATEGIES}).T
        keep = ["affected_ha", "burned_ha", "burning_ha", "protected_ha", "treated_ha", "contained", "containment_time_min",
                "units_deployed", "resource_cost", "protected_per_cost", "water_l", "fireline_m", "agent_active_h", "travel_km",
                "reassignments", "exposed_built_cells", "compute_s"]
        st.dataframe(mt[keep].round(2), use_container_width=True)
        curve = pd.DataFrame({LABEL[s]: [int(((f == 2) | (f == 3)).sum()) for f in runs[s]["state"]] for s in STRATEGIES})
        curve.index = curve.index * 10
        st.plotly_chart(px.line(curve, labels={"index": "minutes since ignition", "value": "affected = burned + burning (ha)", "variable": ""},
                                title="Fire size over time (same incident)"), use_container_width=True)
        if runs["resource_optimised"]["l4"]:
            st.markdown("**L4 fleet decisions**")
            st.dataframe(pd.DataFrame(runs["resource_optimised"]["l4"]), hide_index=True, use_container_width=True)
        st.caption(f"All areas at the end of the {T*10}-min run. One incident is an illustration, not proof: see Experiments.")

# =====================================================================================================
# TAB 4: experiments
# =====================================================================================================
# =====================================================================================================
# TAB: 12th-hour mission results (30 paired disrupted fires)
# =====================================================================================================
with TABS['Wind Shift (12th hour)']:
    st.subheader("THE WIND SHIFT: original vs dynamically adapted strategy under identical disruptions")
    f = path("results/disruption_summary.json")
    if not f.exists():
        st.warning("Run `python scripts/run_disruption_experiments.py` first.")
    else:
        D = json.load(open(f)); dfd = pd.read_csv(path("results/disruption_experiments.csv"))
        dd = D["disruption"]
        st.markdown(f"**{D['n_scenarios']} simulated fires** (evaluation seeds {D['eval_seeds'][0]}–{D['eval_seeds'][1]-1}). At "
                    f"t = {dd['at_step']*10} min each running incident gets the same disruption: wind reversed (+180°), wind × "
                    f"{dd['wind_speed_factor']}, the most capable engaged unit fails for good, and a second fire starts ≥ "
                    f"{dd['min_separation_cells']*100/1000:.1f} km away. From the identical state, the incident continues twice to 8 h. "
                    f"{D['definition']}")
        rows_ = []
        for stn in ("baseline", "dynamic", "resource_optimised"):
            P = D["paired_adapted_minus_original"][stn]; Sm = D["summary"]
            x = P["additional_affected_after_disruption_ha"]
            rows_.append({"strategy": LABEL.get(stn, stn),
                          "extra area after disruption, original (ha)": round(Sm[f"{stn}|original"]["additional_affected_after_disruption_ha"]["mean"], 1),
                          "adapted (ha)": round(Sm[f"{stn}|adapted"]["additional_affected_after_disruption_ha"]["mean"], 1),
                          "difference [95% CI]": f"{x['mean_diff']:+.1f} [{x['ci95_mean_diff'][0]:+.1f}, {x['ci95_mean_diff'][1]:+.1f}]",
                          "adapted better / worse / tie": f"{x['better']} / {x['worse']} / {x['ties']}",
                          "Wilcoxon p": round(x["wilcoxon_p"], 4),
                          "median re-planning time (ms)": round(D["replan_ms"][stn]["median"], 1),
                          "minutes to first unit on new fire (orig → adapted, median)":
                              f"{D['checks'][stn]['median_minutes_to_first_unit_on_secondary_original']:.0f} → {D['checks'][stn]['median_minutes_to_first_unit_on_secondary_adapted']:.0f}",
                          "failed unit never reused": D["checks"][stn]["failed_unit_never_reused"]})
        st.dataframe(pd.DataFrame(rows_), hide_index=True, use_container_width=True)
        metric = st.selectbox("Metric (per fire)", ["additional_affected_after_disruption_ha", "protected_ha", "water_after_disruption_l",
                                                    "travel_after_disruption_km", "agent_h_after_disruption", "units_deployed", "replan_ms"], key="dmet")
        st.plotly_chart(px.box(dfd, x="strategy", y=metric, color="mode", points="all"), use_container_width=True)
        piv = dfd.pivot_table(index=["seed"], columns=["strategy", "mode"], values="additional_affected_after_disruption_ha")
        figp = go.Figure()
        for stn, col in (("baseline", "#8e8e93"), ("dynamic", "#ff9500"), ("resource_optimised", "#34c759")):
            if (stn, "original") in piv:
                figp.add_trace(go.Scatter(x=piv[(stn, "original")], y=piv[(stn, "adapted")], mode="markers", name=LABEL.get(stn, stn), marker=dict(color=col, size=9)))
        mx = float(np.nanmax(piv.values)) if piv.size else 1
        figp.add_trace(go.Scatter(x=[0, mx], y=[0, mx], mode="lines", line=dict(color="white", dash="dash"), name="no difference"))
        figp.update_layout(title="Each fire: extra hectares after the disruption (below the line = adapting helped)", height=460,
                           xaxis_title="original plan (ha)", yaxis_title="adapted (ha)")
        st.plotly_chart(figp, use_container_width=True)
        st.caption("p-values: two-sided Wilcoxon signed-rank test on the 30 paired differences (zero differences dropped); CI: "
                   "bootstrap of the mean difference, 2,000 resamples. Resource use after the disruption and full metrics are in "
                   "results/disruption_summary.json. SIMULATED outcomes.")

with TABS['Performance analytics']:
    f = path("results/experiments_summary.json")
    if not f.exists():
        st.warning("Run `python scripts/run_experiments.py` first.")
    else:
        S_ = json.load(open(f)); df = pd.read_csv(path("results/experiments.csv"))
        st.markdown(f"**{S_['n_scenarios']} evaluation scenarios**, each run under every strategy from identical initial conditions. "
                    f"Weights chosen on separate tuning seeds (asset_weight = {S_['asset_weight']}). **Simulated outcomes**, not field-validated.")
        strategies = [s for s in STRATEGIES if s in set(df.strategy)]
        metrics = [m for m in ["affected_ha", "protected_ha", "resource_cost", "units_deployed", "protected_per_cost",
                               "containment_time_min_censored", "water_l", "travel_km", "agent_active_h", "exposed_built_cells"] if m in df]
        metric = st.selectbox("Metric", metrics)
        st.plotly_chart(px.box(df, x="strategy", y=metric, points="all", category_orders={"strategy": strategies}), use_container_width=True)
        if "summary" in S_:
            st.markdown("**Mean with 95% bootstrap CI**")
            st.dataframe(pd.DataFrame(S_["summary"]).T, use_container_width=True)
        if "by_condition" in S_:
            st.markdown("**By condition** (mean affected / protected ha)")
            st.dataframe(pd.DataFrame(S_["by_condition"]), hide_index=True, use_container_width=True)
        rows = []
        for k, v in S_["paired_tests"].items():
            for m_, r in v.items():
                rows.append({"comparison": k, "metric": m_, **{a: (round(b, 3) if isinstance(b, float) else b) for a, b in r.items()}})
        st.markdown("**Paired comparisons** (difference = strategy − reference; Wilcoxon signed-rank on non-tied pairs)")
        st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)

# =====================================================================================================
# TAB 5: models
# =====================================================================================================
with TABS['Predictive models']:
    st.markdown("Three different predictive components, kept separate: **(1)** the 100 m / 10-min physics simulator + ensemble forecast "
                "(Command centre), **(2)** the next-day spread model learned from observed fires (1 km, daily), **(3)** the fire-activity "
                "(ignition proxy) model learned from FIRMS VIIRS detections (≈1 km, monthly).")
    f = path("reports/spread_model_metrics.json")
    st.subheader("Next-day spread model (NDWS)")
    if f.exists():
        R = json.load(open(f))
        tab = pd.DataFrame({k: v["test"] for k, v in R["results"].items()}).T
        st.dataframe(tab[["pr_auc_average_precision", "roc_auc", "precision", "recall", "f1", "iou", "predicted_to_observed_area_ratio", "threshold"]].round(3), use_container_width=True)
        st.caption(f"Published reference (test AUC-PR, Huot et al. Table II): {R['published_reference_test_auc_pr']}")
        card = json.load(open(path("models/spread_model_card.json")))
        imp = pd.Series(card["feature_importance_gain"]).sort_values()
        st.plotly_chart(px.bar(imp, orientation="h", title="LightGBM feature importance (gain)"), use_container_width=True)
        st.info(card["scale_warning"])
    st.subheader("Fire-activity (ignition proxy) model (FIRMS VIIRS)")
    fi = path("reports/ignition_model_metrics.json")
    if fi.exists():
        R = json.load(open(fi))
        rows = [{"model": m, "split": s_, **{k: v[k] for k in ("pr_auc_average_precision", "roc_auc", "f1", "base_rate", "positives") if k in v},
                 "brier": v.get("brier")} for m, d in R["results"].items() for s_, v in d.items()]
        st.dataframe(pd.DataFrame(rows).round(4), hide_index=True, use_container_width=True)
        st.caption(f"Target: {R['target']}. Split {R['split']}. Chosen: {R['chosen_for_dashboard']} ({R['chosen_rule']}).")
        st.plotly_chart(px.bar(pd.Series(R["lightgbm_gain_importance"]).sort_values(), orientation="h", title="LightGBM importance (gain)"),
                        use_container_width=True)
        for cv in R["caveats"]:
            st.caption("• " + cv)
    else:
        st.warning("Not trained: set FIRMS_MAP_KEY, run scripts/fetch_firms.py and scripts/train_ignition_model.py. Fallback: uniform ignitions.")

# =====================================================================================================
# TAB 6-8
# =====================================================================================================
with TABS['Data & provenance']:
    st.markdown("Every layer carries its source, native resolution and type (observed / derived / estimated / synthetic / simulated). "
                f"Core data source in use: **{cfg['sources']['core_source']}** (set `sources.core_source: organiser` once organiser data arrives).")
    st.json(json.load(open(path("data/processed/provenance.json"))))
    st.markdown("**Data-quality report**")
    st.json(json.load(open(path("reports/data_quality.json"))))
    fq = path("reports/firms_quality.json")
    if fq.exists():
        st.markdown("**FIRMS data-quality report**"); st.json(json.load(open(fq)))

with TABS['Alerts & methods']:
    st.markdown("""
**What the dashboard does:** for every settlement cluster (WorldCover built-up cells) it computes, from the live ensemble forecast,
the probability that fire reaches the cluster or its 100 m buffer by each horizon and the earliest median arrival time.
Levels (team rule): **EVACUATE** p ≥ 0.5 within 60 min · **WARNING** p ≥ 0.3 within 120 min · **WATCH** p ≥ 0.1 within 240 min.
Each alert is prepared in Common Alerting Protocol (CAP 1.2) structure. **Nothing is sent. This is a simulation.**

**How real phone alerts work (no app needed):** in India, authorised agencies issue alerts through NDMA's CAP-based Integrated Alert
System (SACHET, developed by C-DOT). It sends geo-targeted SMS through all mobile operators, and cell broadcast is being added for
time-critical alerts (PIB, 30 June 2025). Cell broadcast reaches every compatible phone in the selected cell towers without a phone number
or an installed app. A platform like Fireline would hand a CAP message to the authority; only the authority can send it.
""")
    S = st.session_state.live
    al = alerts_mod.evaluate_alerts(grid, L, S.forecast(), S.sim.state.t_min, S.sim.state.state)
    st.markdown("**Current simulated CAP payloads**")
    st.json([a["cap"] for a in al] if al else {"alerts": "none"})

with TABS['About']:
    st.markdown((ROOT / "docs" / "EVALUATOR_GUIDE.md").read_text() if (ROOT / "docs" / "EVALUATOR_GUIDE.md").exists() else "See README.md")

# =====================================================================================================
# TAB 9: fire prediction (all horizons)
# =====================================================================================================
with TABS['Fire prediction']:
    S = st.session_state.live
    fc = S.forecast()
    st.markdown(f"**Physics ensemble forecast** from the live state at t = {S.sim.state.t_min:.0f} min, no further suppression, "
                f"{fc['members']} members (perturbed wind, humidity, fuel spread rate). Colour = probability that a cell is burning or burned.")
    cols = st.columns(len(fc["horizons_min"]))
    for col, h in zip(cols, fc["horizons_min"]):
        a = fc["area"][h]
        col.plotly_chart(heat(fc["prob"][h], f"+{h} min: {a['mean_ha']:.0f} ha ({a['p10_ha']:.0f}–{a['p90_ha']:.0f}) · {a['confidence']}",
                              "YlOrRd", zmin=0, zmax=1, height=300), use_container_width=True)
    st.markdown("**Confidence rule:** relative P10–P90 spread of the new area < 0.5 → high, < 1.0 → medium, otherwise low "
                "(a stated team rule, not a calibrated probability).")
    st.dataframe(pd.DataFrame([{"horizon (min)": h, **fc["area"][h]} for h in fc["horizons_min"]]).round(2), hide_index=True, use_container_width=True)

# =====================================================================================================
# TAB 10: weather intelligence (before / after)
# =====================================================================================================
with TABS['Weather intelligence']:
    S = st.session_state.live
    w = S.current_weather()
    c = st.columns(4)
    for col, (k, v) in zip(c, [("Wind", f"{w.wind_ms:.1f} m/s from {w.wind_from_deg:.0f}°"), ("Relative humidity", f"{w.rh_pct:.0f} %"),
                               ("Temperature", f"{w.temp_c:.1f} °C"), ("Dead fuel moisture (simulated)", f"{S.sim.state.fmc*100:.1f} %")]):
        col.markdown(f"<div class='kpi'><div class='kl'>{k}</div><div class='kv'>{v}</div></div>", unsafe_allow_html=True)
    wc = S.weather_comparison
    if not wc:
        st.info("Change the weather in the Command centre (\"Change the weather NOW\") to see the forecast before and after the change, "
                "computed from the same fire state.")
    else:
        st.markdown(f"**Weather change at t = {wc['t_min']:.0f} min**: wind {wc['old']['wind_ms']:.1f} → {wc['new']['wind_ms']:.1f} m/s, "
                    f"from {wc['old']['wind_from_deg']:.0f}° → {wc['new']['wind_from_deg']:.0f}°, RH {wc['old']['rh_pct']:.0f} → {wc['new']['rh_pct']:.0f} %, "
                    f"T {wc['old']['temp_c']:.1f} → {wc['new']['temp_c']:.1f} °C")
        rows = [{"horizon (min)": h, "before: mean ha": round(wc["before"]["area"][h]["mean_ha"]), "after: mean ha": round(wc["after"]["area"][h]["mean_ha"]),
                 "change ha": round(wc["after"]["area"][h]["mean_ha"] - wc["before"]["area"][h]["mean_ha"]),
                 "before P10–P90": f"{wc['before']['area'][h]['p10_ha']:.0f}–{wc['before']['area'][h]['p90_ha']:.0f}",
                 "after P10–P90": f"{wc['after']['area'][h]['p10_ha']:.0f}–{wc['after']['area'][h]['p90_ha']:.0f}"} for h in wc["after"]["horizons_min"]]
        st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
        hsel = st.select_slider("Horizon", wc["after"]["horizons_min"], 120, key="wc_h")
        c1, c2 = st.columns(2)
        c1.plotly_chart(heat(wc["before"]["prob"][hsel], f"BEFORE change: probability at +{hsel} min", "YlOrRd", 0, 1), use_container_width=True)
        c2.plotly_chart(heat(wc["after"]["prob"][hsel], f"AFTER change: probability at +{hsel} min", "YlOrRd", 0, 1), use_container_width=True)
        st.markdown("**Revised deployment:** the L3 planner re-tasks units every step with the new weather; the L4 strategy re-runs its fleet "
                    "sweep automatically when the wind changes ≥ 30° or ≥ 3 m/s. Press *Run fleet optimisation now* in the Command centre "
                    "for the recommended fleet under the new weather.")

# =====================================================================================================
# TAB 11: vulnerability and routes
# =====================================================================================================
with TABS['Vulnerability & routes']:
    S = st.session_state.live
    fc = S.forecast()
    al = alerts_mod.evaluate_alerts(grid, L, fc, S.sim.state.t_min, S.sim.state.state)
    lab, n = alerts_mod.built_clusters(L)
    rows = []
    for k_ in range(1, n + 1):
        m_ = lab == k_
        zone = np.zeros_like(m_)
        from scipy import ndimage as _nd
        zone = _nd.binary_dilation(m_, np.ones((3, 3)))
        rr, cc_ = np.nonzero(m_)
        lon, lat = grid.lonlat_of_cell(int(rr.mean()), int(cc_.mean()))
        arr = fc["median_arrival_min"][zone]
        present = bool(np.isin(S.sim.state.state[zone], (2, 3)).any())
        a = next((x for x in al if x["zone_id"] == f"Z{k_}"), None)
        rows.append({"zone": f"Z{k_}", "built-up cells": int(m_.sum()), "lat": round(lat, 5), "lon": round(lon, 5),
                     **{f"p(+{h} min)": round(float(fc["prob"][h][zone].max()), 2) for h in fc["horizons_min"]},
                     "earliest median ETA (min)": None if not np.isfinite(arr).any() else round(float(np.nanmin(arr))),
                     "alert level (simulated)": a["level"] if a else "none",
                     "status": "FIRE PRESENT in simulation" if present else "risk estimate (forecast)"})
    st.markdown("**Settlements and infrastructure** (WorldCover built-up clusters + 100 m buffer). *Risk estimate* = forecast probability; "
                "*fire present* = the simulated fire is already in the zone. Neither is a confirmed real emergency.")
    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
    c1, c2 = st.columns(2)
    hz = S.mgr.hazard(S.sim).astype(float)
    fig = fire_map(S.sim.state.state, S.sim.state.intensity, S.mgr.snapshot(), None,
                   title="Response routes (solid) · orange = cells the fire may reach within 30 min (avoided)", height=520, alert_list=al)
    fig.add_trace(go.Contour(z=hz, x=np.arange(W), y=np.arange(H), showscale=False, hoverinfo="skip",
                             contours=dict(start=0.5, end=0.5, size=1, coloring="none"), line=dict(color="#ff9500", width=2), name="30-min hazard"))
    c1.plotly_chart(fig, use_container_width=True)
    units = []
    for a_ in S.mgr.agents:
        if a_.target is not None:
            eta = len(a_.path)
            units.append({"unit": a_.id, "task": a_.target[2], "target": f"row {a_.target[0]}, col {a_.target[1]}",
                          "route cells left": eta, "route length (m)": round(eta * grid.cell_m), "reroutes so far": a_.reroutes})
    with c2:
        st.markdown("**Active routes** (Dijkstra on terrain-dependent speed; burning cells impassable; cells predicted to burn within "
                    f"{cfg['agents']['route_safety_min']} min cost {cfg['agents']['hazard_penalty']:.0f}× more time; routes are recomputed "
                    "when fire reaches a planned cell)")
        st.dataframe(pd.DataFrame(units) if units else pd.DataFrame({"info": ["no unit currently en route"]}), hide_index=True, use_container_width=True)

# =====================================================================================================
# TAB 12: explainable AI
# =====================================================================================================
with TABS['Explainable AI']:
    st.markdown("**Why the models predict what they predict** (TreeSHAP values from LightGBM, on held-out test data) and **why units were sent** "
                "(the optimiser's own logged scores and reasons).")
    for name, f_ in (("Fire-activity (ignition proxy) model", "reports/explain_ignition.json"), ("Next-day spread model (NDWS)", "reports/explain_spread.json")):
        fp = path(f_)
        if not fp.exists():
            st.warning(f"{name}: run `python scripts/explain_models.py` first."); continue
        E = json.load(open(fp))
        st.subheader(name)
        c1, c2, c3 = st.columns(3)
        imp = pd.Series(E["shap"]["mean_abs_shap"]).sort_values()
        c1.plotly_chart(px.bar(imp, orientation="h", title="Mean |SHAP| (log-odds), test data", height=380), use_container_width=True)
        rel = pd.DataFrame(E["reliability"])
        fig = go.Figure([go.Scatter(x=rel.mean_predicted, y=rel.observed_rate, mode="lines+markers", name="model"),
                         go.Scatter(x=[0, rel.mean_predicted.max()], y=[0, rel.mean_predicted.max()], mode="lines", name="perfect", line=dict(dash="dot"))])
        fig.update_layout(title=f"Reliability (confidence) · ECE {E['expected_calibration_error']:.4f}", height=380,
                          xaxis_title="predicted probability", yaxis_title="observed frequency")
        c2.plotly_chart(fig, use_container_width=True)
        sw = pd.DataFrame(E["threshold"]["curve"])
        fig = px.line(sw, x="threshold", y=["precision", "recall", "f1"], title="Threshold trade-off (test)", height=380)
        if E["threshold"]["chosen_on_validation"]:
            fig.add_vline(x=E["threshold"]["chosen_on_validation"], line_dash="dot", annotation_text="chosen on validation")
        c3.plotly_chart(fig, use_container_width=True)
        if "aoi_march" in E:
            tc = E["aoi_march"]["top_cell"]
            st.markdown(f"Highest March likelihood in the AOI: row {tc['row']}, col {tc['col']}, p = {tc['probability']:.3f}. Feature contributions:")
            st.plotly_chart(px.bar(pd.Series(tc["shap"]).sort_values(), orientation="h", height=360), use_container_width=True)
    st.subheader("Why each unit was sent (live incident)")
    S = st.session_state.live
    dec = pd.DataFrame([d for d in S.mgr.log if "reason" in d])
    if len(dec):
        st.dataframe(dec[::-1], hide_index=True, use_container_width=True, height=300)
    st.caption("Score = protected value (ha-equivalent) per hour of travel + work. 'reassigned' = the dynamic planner switched target because the new one "
               "scored ≥ 20% better. FLEET rows = Level 4 fleet decisions with the look-ahead protected area that justified them.")

# =====================================================================================================
# TAB 13: Adaption AI
# =====================================================================================================
with TABS['Adaption AI']:
    c_, why_ = adaption_ai.get_client()
    st.markdown(f"**Status:** {'connected' if c_ else 'offline fallback (' + why_ + ')'}. Adaption AI is used for the language layer only: "
                "dataset adaptation/evaluation of the incident-briefing dataset, grounded briefings and alert translation. "
                "Fire physics, forecasts, optimisation and every metric are computed by Fireline and never depend on it.")
    for f_, title in (("reports/adaption/check.json", "Connection check"), ("reports/adaption/adapt.json", "Adaptive Data run (train split only)"),
                      ("reports/adaption/adapt_estimate.json", "Credit estimate"), ("reports/adaption/translate.json", "Translation run"),
                      ("reports/adaption/briefing_eval.json", "Briefing evaluation on held-out incidents")):
        fp = path(f_)
        if fp.exists():
            st.markdown(f"**{title}**"); st.json(json.load(open(fp)), expanded=False)
    tp = path("data/processed/adaption/briefing_train.csv")
    if tp.exists():
        d = pd.read_csv(tp)
        st.markdown(f"**Briefing dataset** (SIMULATED incidents; {len(d)} train rows uploaded to Adaption; hold-out rows are never uploaded)")
        st.dataframe(d[["id", "split", "data_type", "completion"]].head(20), hide_index=True, use_container_width=True)
