"""Adaption AI pipeline (needs ADAPTION_API_KEY and network; everything else in Fireline works without it).

Steps (each writes a report under reports/adaption/; credits are always ESTIMATED first and a run needs --yes):
  python scripts/adaption_pipeline.py check                     # key, package, connectivity, available models
  python scripts/adaption_pipeline.py adapt [--yes] [--max-rows 240]
        upload data/processed/adaption/briefing_train.csv (simulated, train seeds only), map prompt/completion,
        estimate credits, run Adaptive Data, wait, download the adapted dataset, fetch Adaption's evaluation
  python scripts/adaption_pipeline.py translate [--yes] [--languages ta kn ml]
        add translated rows of the uploaded dataset (multilingual briefings/alerts)
  python scripts/adaption_pipeline.py eval-briefings [--n 40]
        generate briefings for HOLD-OUT incidents (never uploaded) with an Adaption-served model and measure:
        grounding pass rate (no number outside the simulation facts), coverage of key facts, latency
"""
import argparse, json, sys, time, tarfile, io
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import pandas as pd
from fireline.adaption_ai import get_client, default_model, generate_briefing

OUT = ROOT / "reports/adaption"
DATA = ROOT / "data/processed/adaption"


def save(name, obj):
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / name).write_text(json.dumps(obj, indent=2, default=str))
    print(json.dumps(obj, indent=2, default=str)[:3000])


def need_client():
    c, why = get_client()
    if c is None:
        sys.exit(f"Adaption unavailable: {why}. Set ADAPTION_API_KEY (see README).")
    return c


def to_dict(x):
    return x.model_dump() if hasattr(x, "model_dump") else (x.to_dict() if hasattr(x, "to_dict") else str(x))


def cmd_check(a):
    c = need_client()
    models = [m.id for m in c.models.list().data]
    save("check.json", {"ok": True, "models": models, "default_model": default_model(c), "checked_at": time.strftime("%Y-%m-%d %H:%M:%S")})


def cmd_adapt(a):
    c = need_client()
    state = {}
    f = DATA / "briefing_train.csv"
    ds = c.datasets.upload_file(str(f), name="fireline-incident-briefings-train")
    did = ds.dataset_id
    state["dataset_id"] = did
    while True:
        st = c.datasets.get_status(did)
        if st.status == "failed":
            save("adapt.json", {**state, "error": "ingestion failed", "status": to_dict(st)}); sys.exit(1)
        if st.row_count is not None:
            break
        time.sleep(5)
    state["rows_ingested"] = st.row_count
    cm = {"prompt": "prompt", "completion": "completion"}
    js = {"max_rows": a.max_rows}
    est = c.datasets.adapt(did, column_mapping=cm, job_specification=js, estimate=True)
    state["estimate"] = to_dict(est)
    if not a.yes:
        save("adapt_estimate.json", state); print("Estimate only. Re-run with --yes to spend credits."); return
    run = c.datasets.adapt(did, column_mapping=cm, job_specification=js)
    state["run"] = to_dict(run)
    st = c.datasets.wait_for_completion(did, timeout=3600)
    state["final_status"] = to_dict(st)
    raw = c.datasets.download(did, file_format="csv").read()
    DATA.mkdir(parents=True, exist_ok=True)
    p = DATA / "briefing_train_adapted.csv"
    try:  # csv may come plain or archived depending on SDK version
        with tarfile.open(fileobj=io.BytesIO(raw)) as t:
            m = [x for x in t.getmembers() if x.isfile()][0]
            p.write_bytes(t.extractfile(m).read())
    except tarfile.ReadError:
        p.write_bytes(raw)
    state["adapted_rows"] = len(pd.read_csv(p))
    try:
        ev = c.datasets.wait_for_evaluation(did) if hasattr(c.datasets, "wait_for_evaluation") else c.datasets.get_evaluation(did)
        state["evaluation"] = to_dict(ev)
    except Exception as e:
        state["evaluation"] = f"not available: {type(e).__name__}"
    save("adapt.json", state)


def cmd_translate(a):
    c = need_client()
    st = json.loads((OUT / "adapt.json").read_text())
    did = st["dataset_id"]
    est = c.datasets.translate(did, sample_rate=a.sample_rate, languages=a.languages, estimate=True)
    out = {"dataset_id": did, "languages": a.languages, "estimate": to_dict(est)}
    if a.yes:
        out["run"] = to_dict(c.datasets.translate(did, sample_rate=a.sample_rate, languages=a.languages))
    save("translate.json", out)


def cmd_eval(a):
    c = need_client()
    model = a.model or default_model(c)
    df = pd.read_csv(DATA / "briefing_holdout.csv").head(a.n)
    rows = []
    for _, r in df.iterrows():
        facts = json.loads(r.facts_json)
        g = generate_briefing(facts, client=c, model=model)
        key = [str(facts[k]) for k in ("affected_ha", "protected_ha", "forecast_120_mean_ha")]
        text = g.get("rejected_text", g["text"]) if g["source"].startswith("template (Adaption") else g["text"]
        rows.append({"id": r.id, "source": g["source"], "grounded": g["grounding"]["ok"],
                     "unsupported": g["grounding"]["unsupported_numbers"], "key_facts_covered": sum(k in text for k in key) / 3,
                     "latency_s": g.get("latency_s"), "words": len(text.split())})
    d = pd.DataFrame(rows)
    used = d[d.source.str.startswith("adaption")]
    save("briefing_eval.json", {"model": model, "n_holdout": len(d), "grounding_pass_rate": float(d.grounded.mean()),
                                "accepted_adaption_outputs": int(len(used)), "mean_key_fact_coverage": float(d.key_facts_covered.mean()),
                                "mean_latency_s": float(d.latency_s.dropna().mean()) if d.latency_s.notna().any() else None,
                                "mean_words": float(d.words.mean()), "rows": rows,
                                "note": "holdout incidents (seeds 2000+) were never uploaded to Adaption"})


def main():
    ap = argparse.ArgumentParser(); sp = ap.add_subparsers(dest="cmd", required=True)
    sp.add_parser("check")
    p = sp.add_parser("adapt"); p.add_argument("--yes", action="store_true"); p.add_argument("--max-rows", type=int, default=240)
    p = sp.add_parser("translate"); p.add_argument("--yes", action="store_true"); p.add_argument("--languages", nargs="+", default=["ta", "kn", "ml"])
    p.add_argument("--sample-rate", type=float, default=0.25)
    p = sp.add_parser("eval-briefings"); p.add_argument("--n", type=int, default=40); p.add_argument("--model", default=None)
    a = ap.parse_args()
    {"check": cmd_check, "adapt": cmd_adapt, "translate": cmd_translate, "eval-briefings": cmd_eval}[a.cmd](a)


if __name__ == "__main__":
    main()
