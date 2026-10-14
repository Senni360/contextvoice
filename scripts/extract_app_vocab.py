"""Extract the user's configured vocabulary and dictation settings from
Wispr Flow, Handy and Spokenly app config copies.

Reads ONLY from private copies under D:\\contextvoice-data (never from
%APPDATA% / %LOCALAPPDATA% directly). Writes ONLY to
D:\\contextvoice-data\\sprint3-c\\appdicts\\ (private, never committed).

Outputs:
  user_app_lexicon.json - [{term, replacement?, source_app, kind}]
  app_settings_summary.json - redacted engines/models/prompts/languages/counts

Secrets (API keys, tokens) are stripped by key name and never printed
or written. Run:
  D:\\contextvoice-data\\venv\\Scripts\\python.exe scripts/extract_app_vocab.py
"""

import json
import sqlite3
from pathlib import Path

PRIVATE = Path("D:/contextvoice-data/sprint3-c/appdicts")
UD = Path("D:/contextvoice-data/user-dictation")

SECRET_HINTS = ("key", "token", "secret", "credential", "auth", "password")


def is_secret_key(name: str) -> bool:
    n = name.lower()
    return any(h in n for h in SECRET_HINTS)


def redact(obj):
    """Recursively replace secret values with a length-only placeholder."""
    if isinstance(obj, dict):
        out = {}
        for k, v in obj.items():
            if is_secret_key(str(k)):
                out[k] = "<REDACTED len=%d>" % len(str(v or ""))
            else:
                out[k] = redact(v)
        return out
    if isinstance(obj, list):
        return [redact(v) for v in obj]
    return obj


def ro_connect(path: Path) -> sqlite3.Connection:
    return sqlite3.connect(f"file:{path.as_posix()}?mode=ro", uri=True)


def handy_lexicon() -> tuple[list, dict]:
    cfg = json.loads((PRIVATE / "handy-settings_store.json").read_text())["settings"]
    entries = [
        {"term": w, "source_app": "handy", "kind": "custom_word"}
        for w in (cfg.get("custom_words") or [])
    ]
    prompts = [
        {"id": p.get("id"), "name": p.get("name"),
         "prompt": p.get("prompt", ""), "length": len(p.get("prompt", ""))}
        for p in (cfg.get("post_process_prompts") or [])
    ]
    summary = {
        "custom_words_count": len(entries),
        "custom_filler_words": cfg.get("custom_filler_words"),
        "asr_model": cfg.get("selected_model"),
        "asr_language": cfg.get("selected_language"),
        "app_language": cfg.get("app_language"),
        "translate_to_english": cfg.get("translate_to_english"),
        "post_process_enabled": cfg.get("post_process_enabled"),
        "post_process_provider": cfg.get("post_process_provider_id"),
        "post_process_models": {k: v for k, v in
                                (cfg.get("post_process_models") or {}).items() if v},
        "post_process_selected_prompt": cfg.get("post_process_selected_prompt_id"),
        "post_process_prompts": prompts,
        "word_correction_threshold": cfg.get("word_correction_threshold"),
        "filler_word_removal_enabled": cfg.get("filler_word_removal_enabled"),
    }
    con = ro_connect(UD / "handy" / "history.db")
    cur = con.cursor()
    summary["history_rows"] = cur.execute(
        "SELECT COUNT(*) FROM transcription_history").fetchone()[0]
    summary["history_prompt_lengths"] = sorted(
        len(r[0] or "") for r in
        cur.execute("SELECT DISTINCT post_process_prompt FROM transcription_history"))
    con.close()
    return entries, summary


def wispr_lexicon() -> tuple[list, dict]:
    cfg = json.loads((PRIVATE / "wispr-config.json").read_text())
    user = cfg["prefs"]["user"]
    con = ro_connect(PRIVATE / "flow-live.sqlite")
    cur = con.cursor()
    n_dict = cur.execute(
        "SELECT COUNT(*) FROM Dictionary WHERE isDeleted=0 OR isDeleted IS NULL"
    ).fetchone()[0]
    n_hist = cur.execute("SELECT COUNT(*) FROM History").fetchone()[0]
    providers = cur.execute(
        "SELECT usedProvider, COUNT(*) FROM Polish GROUP BY usedProvider").fetchall()
    models = cur.execute(
        "SELECT modelVersion, COUNT(*) FROM Polish GROUP BY modelVersion").fetchall()
    prompt_names = cur.execute(
        "SELECT promptName, COUNT(*) FROM Polish GROUP BY promptName").fetchall()
    con.close()
    scon = ro_connect(PRIVATE / "wispr-shared-dict.db")
    shared_rows = scon.execute("SELECT COUNT(*) FROM dictionaries").fetchone()[0]
    scon.close()
    summary = {
        "local_dictionary_rows": n_dict,
        "local_history_rows": n_hist,
        "shared_dictionary_rows": shared_rows,
        "history_audio_storage": "History.audio / History.builtInAudio BLOB columns "
                                 "(plus opusChunks JSON); 0 local rows so no local audio",
        "selected_languages": user.get("selectedLanguages"),
        "used_languages": user.get("usedLanguages"),
        "default_transcription_format": user.get("defaultTranscriptionFormat"),
        "ai_formatting": user.get("aiFormatting"),
        "polish_enabled": user.get("polishEnabled"),
        "auto_polish": user.get("autoPolishAfterDictation"),
        "auto_learn_words": user.get("shouldAutoLearnWords"),
        "style_detection": user.get("styleDetectionEnabled"),
        "command_mode": user.get("commandModeEnabled"),
        "personalization_style_slots": list((user.get("personalizationStyles") or {}).keys()),
        "polish_providers": providers,
        "polish_model_versions": models,
        "polish_prompt_names": prompt_names,
        "cloud_sync": user.get("cloudSync"),
        "note": "Dictionary/History tables are empty locally; history and "
                "dictionary live server-side (cloudSync=true).",
    }
    return [], summary  # no local dictionary entries to extract


def spokenly_lexicon() -> tuple[list, dict]:
    cfg = json.loads((PRIVATE / "spokenly-settings.json").read_text())
    modes = [
        {"id": it["value"].get("id"), "name": it["value"].get("name"),
         "prompt": it["value"].get("prompt", "") or "",
         "prompt_length": len(it["value"].get("prompt") or ""),
         "reasoning_effort": it["value"].get("reasoningEffort")}
        for it in cfg.get("modes.v2", {}).get("envelope", {}).get("items", [])
    ]
    providers = []
    for it in cfg.get("aiProviders.v1", {}).get("envelope", {}).get("items", []):
        v = it.get("value", {})
        p = v.get("provider", {}) or {}
        providers.append({"type": v.get("type"),
                          "model": None if is_secret_key("model") else p.get("model"),
                          "state": p.get("state")})
    summary = {
        "custom_vocabulary_entries": 0,
        "custom_vocabulary_store": "none found in settings.json "
                                   "(no vocab/glossary/dictionary/keyword keys)",
        "dictation_model": cfg.get("selectedDictationModelID"),
        "providers": providers,
        "modes": modes,
        "history_schema": "History/<date>/<uuid>.json "
                          "{id, creation_date, content.dictation.success{transcription_text, "
                          "ai_result_text, mode_id, model_id, audio_file_name, "
                          "audio_duration, paste_destination{bundle_identifier, "
                          "application_name}}} + sibling .wav per clip",
    }
    return [], summary


def main() -> None:
    lexicon: list = []
    summaries = {}
    for app, fn in (("wispr", wispr_lexicon), ("handy", handy_lexicon),
                    ("spokenly", spokenly_lexicon)):
        entries, summary = fn()
        lexicon.extend(entries)
        summaries[app] = summary
    lexicon.sort(key=lambda e: (e["source_app"], e["term"].lower()))
    (PRIVATE / "user_app_lexicon.json").write_text(
        json.dumps(lexicon, indent=1, ensure_ascii=False))
    (PRIVATE / "app_settings_summary.json").write_text(
        json.dumps(redact(summaries), indent=1, ensure_ascii=False))
    # Console: counts only, never terms/secrets/prompts.
    print("lexicon entries:", len(lexicon),
          {a: sum(1 for e in lexicon if e["source_app"] == a)
           for a in ("wispr", "handy", "spokenly")})
    print("wrote user_app_lexicon.json + app_settings_summary.json")


if __name__ == "__main__":
    main()
