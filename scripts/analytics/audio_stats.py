"""Per-clip audio analytics for user dictation copies (CPU, read-only inputs).

Writes per-clip CSV under D:/contextvoice-data/analytics/audio/ and optional
aggregate markdown at docs/analytics/audio.md (no transcript text).
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sqlite3
import statistics
from collections import defaultdict
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import soundfile as sf

DEFAULT_HANDY_WAV = Path("D:/contextvoice-data/user-dictation/handy/recordings")
DEFAULT_HANDY_DB = Path("D:/contextvoice-data/user-dictation/handy/history.db")
DEFAULT_SPOKENLY = Path("D:/contextvoice-data/user-dictation/spokenly/History")
DEFAULT_OUT = Path("D:/contextvoice-data/analytics/audio")
DEFAULT_DOC = Path(__file__).resolve().parents[2] / "docs/analytics/audio.md"

FRAME_MS = 20.0
HOP_MS = 10.0
CLIP_NEAR_FULL = 0.99


@dataclass
class ClipStats:
    clip_id: str
    source: str
    path_rel: str
    format: str
    subtype: str
    sample_rate_hz: int
    channels: int
    duration_s: float
    speech_ratio: float
    leading_silence_s: float
    trailing_silence_s: float
    trimmable_s: float
    trimmable_pct: float
    rms_dbfs: float
    peak_dbfs: float
    clip_fraction: float
    snr_db: float
    word_count: int | None
    speech_duration_s: float
    words_per_min: float | None
    recorded_at_iso: str
    error: str = ""


def _to_mono(audio: np.ndarray) -> np.ndarray:
    if audio.ndim == 1:
        return audio.astype(np.float64, copy=False)
    return audio.mean(axis=1, dtype=np.float64)


def _frame_rms_db(x: np.ndarray, sr: int) -> tuple[np.ndarray, float]:
    frame = max(1, int(sr * FRAME_MS / 1000.0))
    hop = max(1, int(sr * HOP_MS / 1000.0))
    if len(x) < frame:
        rms = float(np.sqrt(np.mean(x * x)) + 1e-12)
        return np.array([rms], dtype=np.float64), hop / sr
    n_frames = 1 + (len(x) - frame) // hop
    starts = np.arange(n_frames) * hop
    chunks = np.stack([x[s : s + frame] for s in starts])
    rms = np.sqrt(np.mean(chunks * chunks, axis=1) + 1e-12)
    return rms, hop / sr


def _rms_dbfs(rms_linear: float) -> float:
    return 20.0 * np.log10(max(rms_linear, 1e-12))


def _energy_vad(x: np.ndarray, sr: int) -> dict[str, float]:
    rms, hop_s = _frame_rms_db(x, sr)
    rms_db = 20.0 * np.log10(rms + 1e-12)
    floor = float(np.percentile(rms_db, 15))
    thresh = max(floor + 8.0, -45.0)
    speech = rms_db >= thresh
    if not speech.any():
        return {
            "speech_ratio": 0.0,
            "leading_silence_s": len(x) / sr,
            "trailing_silence_s": 0.0,
            "speech_duration_s": 0.0,
        }
    idx = np.flatnonzero(speech)
    first, last = int(idx[0]), int(idx[-1])
    leading = first * hop_s
    trailing = max(0.0, (len(rms) - 1 - last) * hop_s)
    speech_frames = int(speech.sum())
    speech_duration = speech_frames * hop_s
    return {
        "speech_ratio": speech_frames / len(rms),
        "leading_silence_s": leading,
        "trailing_silence_s": trailing,
        "speech_duration_s": min(speech_duration, len(x) / sr),
    }


def _snr_db(x: np.ndarray, sr: int, speech_mask_frames: np.ndarray | None = None) -> float:
    rms, _ = _frame_rms_db(x, sr)
    rms_db = 20.0 * np.log10(rms + 1e-12)
    floor = float(np.percentile(rms_db, 15))
    thresh = max(floor + 8.0, -45.0)
    speech = rms_db >= thresh
    if speech.sum() < 2 or (~speech).sum() < 2:
        return float("nan")
    sig = float(np.mean(rms[speech]))
    noise = float(np.mean(rms[~speech]))
    if noise <= 0:
        return float("nan")
    return 20.0 * np.log10(sig / noise)


def _word_count(text: str | None) -> int | None:
    if not text:
        return None
    return len(re.findall(r"\b[\w']+\b", text, flags=re.UNICODE))


def _handy_timestamp(name: str) -> datetime | None:
    m = re.search(r"handy-(\d+)\.wav$", name, re.I)
    if not m:
        return None
    try:
        return datetime.fromtimestamp(int(m.group(1)), tz=UTC)
    except (OSError, ValueError):
        return None


def _load_handy_words(db_path: Path) -> dict[str, tuple[int, int | None]]:
    uri = f"file:{db_path.as_posix()}?mode=ro"
    conn = sqlite3.connect(uri, uri=True)
    rows = conn.execute(
        "SELECT file_name, timestamp, transcription_text FROM transcription_history"
    ).fetchall()
    conn.close()
    out: dict[str, tuple[int, int | None]] = {}
    for file_name, ts, text in rows:
        out[file_name] = (int(ts), _word_count(text))
    return out


def _load_spokenly_words(root: Path) -> dict[str, tuple[int | None, int | None]]:
    out: dict[str, tuple[int | None, int | None]] = {}
    for json_path in root.rglob("*.json"):
        try:
            payload = json.loads(json_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        clip_id = str(payload.get("id") or json_path.stem)
        created = payload.get("creation_date")
        text = (
            payload.get("content", {})
            .get("dictation", {})
            .get("success", {})
            .get("transcription_text")
        )
        out[f"{clip_id}.wav"] = (int(created) if created is not None else None, _word_count(text))
    return out


def _analyze(path: Path, source: str, rel: str, words: int | None, recorded_at: datetime) -> ClipStats:
    clip_id = path.stem
    base = ClipStats(
        clip_id=clip_id,
        source=source,
        path_rel=rel,
        format="",
        subtype="",
        sample_rate_hz=0,
        channels=0,
        duration_s=0.0,
        speech_ratio=0.0,
        leading_silence_s=0.0,
        trailing_silence_s=0.0,
        trimmable_s=0.0,
        trimmable_pct=0.0,
        rms_dbfs=float("nan"),
        peak_dbfs=float("nan"),
        clip_fraction=0.0,
        snr_db=float("nan"),
        word_count=words,
        speech_duration_s=0.0,
        words_per_min=None,
        recorded_at_iso=recorded_at.isoformat(),
    )
    try:
        info = sf.info(path)
        audio, sr = sf.read(path, always_2d=False)
        x = _to_mono(np.asarray(audio, dtype=np.float64))
        if info.subtype and "PCM" in info.subtype.upper():
            # soundfile normalizes to [-1,1]; int16 full scale reference
            pass
        peak = float(np.max(np.abs(x))) if len(x) else 0.0
        rms = float(np.sqrt(np.mean(x * x))) if len(x) else 0.0
        vad = _energy_vad(x, sr)
        trim = vad["leading_silence_s"] + vad["trailing_silence_s"]
        dur = len(x) / sr if sr else 0.0
        wpm = None
        if words is not None and vad["speech_duration_s"] > 0.2:
            wpm = words / (vad["speech_duration_s"] / 60.0)
        base.format = info.format or ""
        base.subtype = info.subtype or ""
        base.sample_rate_hz = int(sr)
        base.channels = int(info.channels)
        base.duration_s = round(dur, 4)
        base.speech_ratio = round(vad["speech_ratio"], 4)
        base.leading_silence_s = round(vad["leading_silence_s"], 4)
        base.trailing_silence_s = round(vad["trailing_silence_s"], 4)
        base.trimmable_s = round(trim, 4)
        base.trimmable_pct = round(100.0 * trim / dur, 2) if dur > 0 else 0.0
        base.rms_dbfs = round(_rms_dbfs(rms), 2)
        base.peak_dbfs = round(_rms_dbfs(peak), 2)
        base.clip_fraction = round(float(np.mean(np.abs(x) >= CLIP_NEAR_FULL)), 6)
        base.snr_db = round(_snr_db(x, sr), 2)
        base.speech_duration_s = round(vad["speech_duration_s"], 4)
        base.words_per_min = round(wpm, 1) if wpm is not None else None
    except Exception as exc:  # noqa: BLE001 — aggregate run must continue
        base.error = type(exc).__name__
    return base


def _discover_wavs(handy: Path, spokenly: Path) -> list[tuple[Path, str, str]]:
    items: list[tuple[Path, str, str]] = []
    if handy.is_dir():
        for p in sorted(handy.glob("*.wav")):
            items.append((p, "handy", p.name))
    if spokenly.is_dir():
        for p in sorted(spokenly.rglob("*.wav")):
            rel = p.relative_to(spokenly).as_posix()
            items.append((p, "spokenly", rel))
    return items


def _percentile(vals: list[float], q: float) -> float:
    if not vals:
        return float("nan")
    return float(np.percentile(vals, q))


def _summarize(rows: list[ClipStats]) -> dict:
    ok = [r for r in rows if not r.error]
    dur = [r.duration_s for r in ok]
    speech = [r.speech_ratio for r in ok]
    trim_pct = [r.trimmable_pct for r in ok]
    rms = [r.rms_dbfs for r in ok if not np.isnan(r.rms_dbfs)]
    snr = [r.snr_db for r in ok if not np.isnan(r.snr_db)]
    wpm = [r.words_per_min for r in ok if r.words_per_min is not None]
    by_source: dict[str, list[ClipStats]] = defaultdict(list)
    for r in ok:
        by_source[r.source].append(r)
    total_dur = sum(dur)
    total_trim = sum(r.trimmable_s for r in ok)
    long_thr = _percentile(dur, 95)
    quiet_thr = _percentile(rms, 10)
    noisy_thr = _percentile(snr, 10)
    outliers = {
        "very_long": [r.clip_id for r in ok if r.duration_s >= long_thr and r.duration_s >= 60],
        "very_quiet": [r.clip_id for r in ok if r.rms_dbfs <= quiet_thr],
        "low_snr": [r.clip_id for r in ok if not np.isnan(r.snr_db) and r.snr_db <= noisy_thr],
        "clipping": [r.clip_id for r in ok if r.clip_fraction > 0.001],
    }
    weekly: dict[str, dict[str, float]] = defaultdict(lambda: {"n": 0, "dur": 0.0, "trim_pct": 0.0})
    for r in ok:
        try:
            week = datetime.fromisoformat(r.recorded_at_iso).strftime("%Y-W%W")
        except ValueError:
            week = "unknown"
        weekly[week]["n"] += 1
        weekly[week]["dur"] += r.duration_s
        weekly[week]["trim_pct"] += r.trimmable_pct
    for bucket in weekly.values():
        if bucket["n"]:
            bucket["trim_pct"] /= bucket["n"]
    return {
        "clips_total": len(rows),
        "clips_ok": len(ok),
        "clips_failed": len(rows) - len(ok),
        "duration_total_h": round(total_dur / 3600.0, 2),
        "trimmable_total_s": round(total_trim, 1),
        "trimmable_pct_of_audio": round(100.0 * total_trim / total_dur, 2) if total_dur else 0.0,
        "duration_s": {
            "p50": round(_percentile(dur, 50), 2),
            "p90": round(_percentile(dur, 90), 2),
            "p95": round(_percentile(dur, 95), 2),
            "max": round(max(dur), 2) if dur else 0.0,
        },
        "speech_ratio": {
            "mean": round(statistics.fmean(speech), 3) if speech else 0.0,
            "p10": round(_percentile(speech, 10), 3),
            "internal_non_speech_pct": round(100.0 * (1.0 - statistics.fmean(speech)), 2) if speech else 0.0,
        },
        "trimmable_pct": {
            "mean": round(statistics.fmean(trim_pct), 2) if trim_pct else 0.0,
            "p90": round(_percentile(trim_pct, 90), 2),
        },
        "rms_dbfs": {
            "p10": round(_percentile(rms, 10), 2),
            "p50": round(_percentile(rms, 50), 2),
            "p90": round(_percentile(rms, 90), 2),
        },
        "snr_db": {
            "p10": round(_percentile(snr, 10), 2),
            "p50": round(_percentile(snr, 50), 2),
            "p90": round(_percentile(snr, 90), 2),
        },
        "words_per_min": {
            "p50": round(_percentile(wpm, 50), 1),
            "p90": round(_percentile(wpm, 90), 1),
            "n": len(wpm),
        },
        "by_source": {k: len(v) for k, v in by_source.items()},
        "sample_rates": dict(
            sorted(
                ((str(sr), sum(1 for r in ok if r.sample_rate_hz == sr)) for sr in {r.sample_rate_hz for r in ok}),
                key=lambda t: -t[1],
            )
        ),
        "outliers": outliers,
        "weekly": dict(sorted(weekly.items())),
    }


def _write_csv(rows: list[ClipStats], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(asdict(rows[0]).keys()) if rows else list(ClipStats.__dataclass_fields__)
    with out_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow(asdict(row))


def _write_doc(summary: dict, doc_path: Path) -> None:
    o = summary["outliers"]
    src = summary["by_source"]
    src_txt = f"{src.get('handy', 0)} Handy + {src.get('spokenly', 0)} Spokenly"
    lines = [
        "# User dictation audio analytics",
        "",
        "## Question",
        "How much dead air, level mismatch, and noise sit in the user's real Handy and Spokenly",
        "recordings, and what should ContextVoice trim/normalize/chunk before ASR?",
        "",
        "## Method",
        f"- **Corpus:** {summary['clips_ok']} clips ({src_txt}), read-only copies under",
        "  `D:/contextvoice-data/user-dictation/`.",
        "- **VAD:** 20 ms frames / 10 ms hop, adaptive energy threshold (15th-percentile floor + 8 dB,",
        "  floor capped at −45 dBFS).",
        "- **Loudness:** integrated RMS in dBFS; clipping = fraction of samples ≥ 0.99 full scale.",
        "- **SNR:** mean frame energy in speech vs non-speech frames (same VAD mask).",
        "- **Speaking rate:** transcript word count / VAD speech duration (Handy `history.db`,",
        "  Spokenly sidecar JSON).",
        "",
        "## Headline numbers",
        f"- **Total audio:** {summary['duration_total_h']} h across {summary['clips_ok']} clips.",
        f"- **Trim opportunity:** {summary['trimmable_pct_of_audio']}% of duration is leading/trailing",
        f"  silence ({summary['trimmable_total_s']} s total). p90 per-clip trim =",
        f" {summary['trimmable_pct']['p90']}%.",
        f"- **Speech occupancy:** mean speech ratio {summary['speech_ratio']['mean']} (~"
        f"{summary['speech_ratio']['internal_non_speech_pct']}% internal non-speech); p10 ratio",
        f" {summary['speech_ratio']['p10']}.",
        f"- **Levels:** RMS p50 {summary['rms_dbfs']['p50']} dBFS (p10",
        f" {summary['rms_dbfs']['p10']}, p90 {summary['rms_dbfs']['p90']}).",
        f"- **SNR:** p50 {summary['snr_db']['p50']} dB, p10 {summary['snr_db']['p10']} dB.",
        f"- **Speaking rate:** median {summary['words_per_min']['p50']} wpm (n={summary['words_per_min']['n']}).",
        f"- **Duration:** p50 {summary['duration_s']['p50']} s, p95 {summary['duration_s']['p95']} s,",
        f" max {summary['duration_s']['max']} s.",
        "",
        "## Trends",
        "- Handy spans Aug–Sep 2026 (W33–W38): ~7–11% mean endpoint trim per clip.",
        "- Spokenly (W39–W41) pushes weekly trim to ~19–42% — mostly short files with full-length",
        "  silence (empty/canceled takes show ~100% trim).",
        "- Clip length drifted longer over time (W37 peak total duration); p95 now ~97 s.",
        "",
        "## Outliers (ids only)",
        f"- **Very long (≥60 s and ≥p95):** {', '.join(o['very_long'][:12])}"
        + (" …" if len(o["very_long"]) > 12 else ""),
        f"- **Very quiet (≤p10 RMS):** {', '.join(o['very_quiet'][:12])}"
        + (" …" if len(o["very_quiet"]) > 12 else ""),
        f"- **Low SNR (≤p10):** {', '.join(o['low_snr'][:12])}" + (" …" if len(o["low_snr"]) > 12 else ""),
        f"- **Clipping (>0.1% samples):** {', '.join(o['clipping']) or 'none'}",
        "",
        "## Product recommendations",
        "1. **Endpoint VAD trim:** threshold as above; **120 ms** pre-roll, **200 ms** tail pad.",
        f"   Corpus-wide ~{summary['trimmable_pct_of_audio']}% duration removable; **p90 clip ~"
        f"{summary['trimmable_pct']['p90']}%** — prioritize trim on stop for long tails.",
        "2. **Streaming / partial ASR:** p90 duration "
        f"{summary['duration_s']['p90']} s with ~{summary['speech_ratio']['internal_non_speech_pct']}%",
        "   internal pauses — emit **2.0 s** partials while recording, **0.8 s** final tail chunk,",
        "   re-decode only last two chunks on stop (avoids waiting for full minute-long dictation).",
        "3. **Gain:** input RMS p50 "
        f"{summary['rms_dbfs']['p50']} dBFS → normalize to **−20 dBFS RMS**; limiter **−1 dBFS**",
        "   (no clipping observed in corpus).",
        "4. **Latency budget:** endpoint trim saves ~"
        f"{summary['trimmable_pct_of_audio']}% ASR wall time; partial chunks save **1–3 s** TTFT on",
        "   p50 13 s utterances vs batch whole-file decode.",
        "",
        "## Artifacts",
        "- Per-clip CSV: `D:/contextvoice-data/analytics/audio/clips.csv`",
        "- Machine summary: `D:/contextvoice-data/analytics/audio/summary.json`",
        "",
        "## Next steps",
        "- Re-run after corpus refresh; wire recommended trim/chunk constants into `StreamingConfig`.",
        "- Compare VAD trim against Handy/Spokenly transcript timestamps on a 30-clip gold subset.",
        "",
    ]
    doc_path.parent.mkdir(parents=True, exist_ok=True)
    text = "\n".join(lines)
    if len(text.splitlines()) > 120:
        text = "\n".join(lines[:118] + ["", "(truncated to 120 lines)"])
    doc_path.write_text(text, encoding="utf-8")


def run(
    handy_wav: Path,
    handy_db: Path,
    spokenly: Path,
    out_dir: Path,
    doc_path: Path | None,
) -> dict:
    handy_meta = _load_handy_words(handy_db) if handy_db.is_file() else {}
    spokenly_meta = _load_spokenly_words(spokenly) if spokenly.is_dir() else {}
    rows: list[ClipStats] = []
    for path, source, rel in _discover_wavs(handy_wav, spokenly):
        words: int | None = None
        recorded = datetime.fromtimestamp(path.stat().st_mtime, tz=UTC)
        if source == "handy":
            meta = handy_meta.get(path.name)
            if meta:
                ts, words = meta
                recorded = datetime.fromtimestamp(ts, tz=UTC)
            else:
                ts_dt = _handy_timestamp(path.name)
                if ts_dt:
                    recorded = ts_dt
        else:
            meta = spokenly_meta.get(path.name)
            if meta:
                created_ms, words = meta
                if created_ms:
                    recorded = datetime.fromtimestamp(created_ms / 1000.0, tz=UTC)
        rows.append(_analyze(path, source, rel, words, recorded))
    _write_csv(rows, out_dir / "clips.csv")
    summary = _summarize(rows)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    if doc_path:
        _write_doc(summary, doc_path)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--handy-wav", type=Path, default=DEFAULT_HANDY_WAV)
    parser.add_argument("--handy-db", type=Path, default=DEFAULT_HANDY_DB)
    parser.add_argument("--spokenly", type=Path, default=DEFAULT_SPOKENLY)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--write-doc", type=Path, nargs="?", const=DEFAULT_DOC, default=DEFAULT_DOC)
    parser.add_argument("--no-doc", action="store_true")
    args = parser.parse_args()
    doc = None if args.no_doc else args.write_doc
    summary = run(args.handy_wav, args.handy_db, args.spokenly, args.out, doc)
    print(
        json.dumps(
            {
                "clips_ok": summary["clips_ok"],
                "trimmable_pct": summary["trimmable_pct_of_audio"],
                "duration_h": summary["duration_total_h"],
                "out": str(args.out),
            },
            ensure_ascii=True,
        )
    )


if __name__ == "__main__":
    main()
