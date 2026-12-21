"""Adaption AI integration (organiser-mandated platform, https://docs.adaptionlabs.ai).

What Adaption is used for in Fireline (its documented capabilities are TEXT / language-model data tools):
  1. Adaptive Data: the briefing dataset built by scripts/build_briefing_dataset.py (incident facts from the simulator
     -> reference situation report) is uploaded, adapted/augmented and evaluated by Adaption
     (scripts/adaption_pipeline.py). Held-out incidents are never uploaded.
  2. Chat completions: the dashboard asks an Adaption-served model to write the incident briefing and to translate
     simulated alerts into Tamil, Kannada and Malayalam. Every output is checked by briefing.check_grounding; text
     with a number not present in the simulation facts is rejected and the deterministic template is shown instead.
  3. Fallback: without the `adaption` package, an ADAPTION_API_KEY or network access, everything falls back to the
     offline templates and says so. The simulation, forecast, optimiser and metrics NEVER depend on Adaption.

The key is read from the ADAPTION_API_KEY environment variable or a git-ignored `.env`; it is never stored or printed.
"""
from __future__ import annotations
import os
import time
from pathlib import Path

from fireline.briefing import check_grounding, facts_to_prompt, template_briefing, alert_text

ROOT = Path(__file__).resolve().parents[1]
LANGS = {"en": "English", "ta": "Tamil", "kn": "Kannada", "ml": "Malayalam", "hi": "Hindi"}
SYSTEM = ("You are a wildfire incident briefing assistant. Rephrase the provided facts into a short, clear briefing. "
          "Use ONLY numbers that appear in the facts, copied exactly. Do not invent numbers, places, units or advice "
          "that is not in the facts. Plain text, at most 140 words.")


_SESSION_KEY: dict = {}


def set_session_key(key: str | None) -> None:
    """Key typed into the dashboard; kept in process memory only, never written to disk."""
    if key and key.strip():
        _SESSION_KEY["key"] = key.strip()
    else:
        _SESSION_KEY.pop("key", None)


def _read_text_any(p: Path) -> str:
    """.env files written by PowerShell (`echo ... > .env`) are UTF-16; Notepad may add a UTF-8 BOM."""
    raw = p.read_bytes()
    for enc in ("utf-16",) if raw[:2] in (b"\xff\xfe", b"\xfe\xff") else ("utf-8-sig", "cp1252"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            pass
    return raw.decode("latin-1")


def _clean(v: str) -> str:
    return v.strip().strip('"').strip("'").strip()


def _from_env_file(p: Path) -> str | None:
    try:
        if not p.is_file():
            return None
        for line in _read_text_any(p).splitlines():
            line = line.strip()
            if line.lower().startswith("export "):
                line = line[7:].strip()
            if line.startswith("$env:"):
                line = line[5:]
            k, sep, v = line.partition("=")
            if sep and k.strip().upper() == "ADAPTION_API_KEY" and _clean(v):
                return _clean(v)
    except OSError:
        return None
    return None


def _from_windows_registry() -> str | None:
    """`setx ADAPTION_API_KEY ...` writes HKCU\\Environment, but terminals/IDEs opened earlier (and anything they
    launch) keep the old environment. Read the registry directly so the key works without a full re-login."""
    if os.name != "nt":
        return None
    try:
        import winreg
        for hive, sub in ((winreg.HKEY_CURRENT_USER, "Environment"),
                          (winreg.HKEY_LOCAL_MACHINE, r"SYSTEM\CurrentControlSet\Control\Session Manager\Environment")):
            try:
                with winreg.OpenKey(hive, sub) as k:
                    v, _ = winreg.QueryValueEx(k, "ADAPTION_API_KEY")
                    if v and _clean(str(v)):
                        return _clean(str(v))
            except OSError:
                continue
    except Exception:
        return None
    return None


def find_key() -> tuple[str | None, str]:
    """(key, where it came from). Search order: dashboard field, env var, .env in project folder, .env in the
    current folder, Windows user/system environment (setx). The key itself is never printed."""
    if _SESSION_KEY.get("key"):
        return _SESSION_KEY["key"], "typed in dashboard (this session only)"
    v = _clean(os.environ.get("ADAPTION_API_KEY", ""))
    if v:
        return v, "environment variable"
    for p in (ROOT / ".env", Path.cwd() / ".env"):
        v = _from_env_file(p)
        if v:
            return v, f".env file ({p})"
    v = _from_windows_registry()
    if v:
        return v, "Windows user environment (setx)"
    return None, "not found"


def read_key() -> str | None:
    return find_key()[0]


def key_diagnostics() -> dict:
    """Safe-to-show facts for the dashboard: never the key, only where it was looked for and its shape."""
    key, src = find_key()
    d = {"key_found": bool(key), "source": src, "project_env_file": str(ROOT / ".env"),
         "project_env_exists": (ROOT / ".env").is_file(), "cwd": str(Path.cwd())}
    if key:
        d["key_length"] = len(key)
        d["looks_like_adaption_key"] = key.startswith("pt_")
    try:
        import adaption  # noqa: F401
        d["adaption_package"] = getattr(adaption, "__version__", "installed")
    except Exception as e:
        d["adaption_package"] = f"NOT importable: {type(e).__name__}: {e}"
    return d


def get_client():
    """Adaption client, or (None, reason) when unavailable. The reason names the real cause."""
    key, src = find_key()
    if not key:
        return None, (f"ADAPTION_API_KEY not found: looked in the environment of this Streamlit process, "
                      f"{ROOT / '.env'} and the Windows user environment")
    try:
        from adaption import Adaption
    except Exception as e:
        return None, (f"key found ({src}) but python package 'adaption' cannot be imported "
                      f"({type(e).__name__}: {e}); run: python -m pip install adaption")
    try:
        return Adaption(api_key=key, timeout=60, max_retries=1), "ok"
    except Exception as e:  # never echo the key
        return None, f"key found ({src}) but client creation failed: {type(e).__name__}"


def default_model(client) -> str:
    m = os.environ.get("ADAPTION_MODEL")
    if m:
        return m
    ids = [x.id for x in client.models.list().data] if hasattr(client.models.list(), "data") else []
    return ids[0] if ids else ""


def _chat(client, model, system, user, max_tokens=400):
    r = client.chat.completions.create(model=model, messages=[{"role": "system", "content": system},
                                                              {"role": "user", "content": user}],
                                       temperature=0.2, max_tokens=max_tokens)
    return r.choices[0].message.content.strip()


def generate_briefing(facts: dict, client=None, model=None) -> dict:
    """Returns {text, source, grounding, latency_s, note}. source = 'adaption:<model>' or 'template (offline fallback)'."""
    ref = template_briefing(facts)
    if client is None:
        client, why = get_client()
        if client is None:
            return {"text": ref, "source": "template (offline fallback)", "grounding": check_grounding(ref, facts), "note": why}
    t0 = time.time()
    try:
        model = model or default_model(client)
        text = _chat(client, model, SYSTEM, "FACTS (from the Fireline simulation):\n" + ref +
                     "\n\nRewrite these facts as a briefing for the incident commander: one headline line, then 4-6 short bullet "
                     "points (situation, forecast, weather, resources, priorities, alerts). Plain words, no field names, no markdown "
                     "headings. Keep every number exactly as given.")
    except Exception as e:
        return {"text": ref, "source": "template (offline fallback)", "grounding": check_grounding(ref, facts),
                "note": f"Adaption call failed: {type(e).__name__}"}
    g = check_grounding(text, facts)
    if not g["ok"]:
        return {"text": ref, "source": "template (Adaption output rejected by grounding check)", "grounding": g,
                "rejected_text": text, "latency_s": time.time() - t0, "note": f"unsupported numbers {g['unsupported_numbers']}"}
    return {"text": text, "source": f"adaption:{model}", "grounding": g, "latency_s": time.time() - t0, "note": "ok"}


def translate_alert(alert: dict, facts: dict, lang: str, client=None, model=None) -> dict:
    en = alert_text(alert, facts)
    if lang == "en":
        return {"text": en, "source": "template", "lang": "en"}
    if client is None:
        client, why = get_client()
        if client is None:
            return {"text": en, "source": f"English only (offline fallback: {why})", "lang": "en"}
    try:
        model = model or default_model(client)
        out = _chat(client, model, "Translate the emergency alert into " + LANGS[lang] + ". Keep every number and the zone "
                    "identifier exactly as written. Keep '[EXERCISE]'. Output only the translation.", en, max_tokens=300)
    except Exception as e:
        return {"text": en, "source": f"English only (Adaption call failed: {type(e).__name__})", "lang": "en"}
    g = check_grounding(out, {"alert": en})
    if not g["ok"]:
        return {"text": en, "source": "English only (translation rejected: number mismatch)", "lang": "en", "rejected_text": out}
    return {"text": out, "source": f"adaption:{model}", "lang": lang, "english": en}
