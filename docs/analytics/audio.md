# User dictation audio analytics

## Question
How much dead air, level mismatch, and noise sit in the user's real Handy and Spokenly
recordings, and what should ContextVoice trim/normalize/chunk before ASR?

## Method
- **Corpus:** 716 clips (683 Handy + 33 Spokenly), read-only copies under
  `D:/contextvoice-data/user-dictation/`.
- **VAD:** 20 ms frames / 10 ms hop, adaptive energy threshold (15th-percentile floor + 8 dB,
  floor capped at −45 dBFS).
- **Loudness:** integrated RMS in dBFS; clipping = fraction of samples ≥ 0.99 full scale.
- **SNR:** mean frame energy in speech vs non-speech frames (same VAD mask).
- **Speaking rate:** transcript word count / VAD speech duration (Handy `history.db`,
  Spokenly sidecar JSON).

## Headline numbers
- **Total audio:** 5.53 h across 716 clips.
- **Trim opportunity:** 2.14% of duration is leading/trailing
  silence (425.4 s total). p90 per-clip trim =
 24.51%.
- **Speech occupancy:** mean speech ratio 0.465 (~53.52% internal non-speech); p10 ratio
 0.352.
- **Levels:** RMS p50 -37.72 dBFS (p10
 -40.58, p90 -34.27).
- **SNR:** p50 12.82 dB, p10 9.78 dB.
- **Speaking rate:** median 263.5 wpm (n=698).
- **Duration:** p50 13.3 s, p95 97.16 s,
 max 339.69 s.

## Trends
- Handy spans Aug–Sep 2026 (W33–W38): ~7–11% mean endpoint trim per clip.
- Spokenly (W39–W41) pushes weekly trim to ~19–42% — mostly short files with full-length
  silence (empty/canceled takes show ~100% trim).
- Clip length drifted longer over time (W37 peak total duration); p95 now ~97 s.

## Outliers (ids only)
- **Very long (≥60 s and ≥p95):** handy-1787313427, handy-1787397570, handy-1787400876, handy-1788115015, handy-1788115534, handy-1788184566, handy-1788185731, handy-1788187157, handy-1788196112, handy-1788367810, handy-1788372462, handy-1788374217 …
- **Very quiet (≤p10 RMS):** handy-1787162393, handy-1787162401, handy-1787162409, handy-1787162429, handy-1787264220, handy-1787268128, handy-1787297164, handy-1787418529, handy-1787649276, handy-1787786970, handy-1787787155, handy-1787787198 …
- **Low SNR (≤p10):** handy-1787162393, handy-1787162401, handy-1787162409, handy-1787162429, handy-1787324022, handy-1787324161, handy-1787398264, handy-1787399784, handy-1787403303, handy-1787403727, handy-1787405366, handy-1787419548 …
- **Clipping (>0.1% samples):** none

## Product recommendations
1. **Endpoint VAD trim:** threshold as above; **120 ms** pre-roll, **200 ms** tail pad.
   Corpus-wide ~2.14% duration removable; **p90 clip ~24.51%** — prioritize trim on stop for long tails.
2. **Streaming / partial ASR:** p90 duration 69.81 s with ~53.52%
   internal pauses — emit **2.0 s** partials while recording, **0.8 s** final tail chunk,
   re-decode only last two chunks on stop (avoids waiting for full minute-long dictation).
3. **Gain:** input RMS p50 -37.72 dBFS → normalize to **−20 dBFS RMS**; limiter **−1 dBFS**
   (no clipping observed in corpus).
4. **Latency budget:** endpoint trim saves ~2.14% ASR wall time; partial chunks save **1–3 s** TTFT on
   p50 13 s utterances vs batch whole-file decode.

## Artifacts
- Per-clip CSV: `D:/contextvoice-data/analytics/audio/clips.csv`
- Machine summary: `D:/contextvoice-data/analytics/audio/summary.json`

## Next steps
- Re-run after corpus refresh; wire recommended trim/chunk constants into `StreamingConfig`.
- Compare VAD trim against Handy/Spokenly transcript timestamps on a 30-clip gold subset.
