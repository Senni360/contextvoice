# Group C models: one-shot structured audio experiment

Worker `s3-gc-models`, branch `w/s3-gc-models`. Experimental only; product defaults
and shared modules unchanged. Baseline harness committed before cloud pilots.

One audio chat call through `contextvoice.llm.chat`, tag exactly `s3-gc-models`,
`budget_usd=3.0` on every call. Sequential clip processing and a worker process
lock; no GPU, nested workers, direct-provider transport or paid retries.
Private inputs and generated artifacts stay under
`D:/contextvoice-data/sprint3-groups/C/models`.

`scripts/group_c_models.py` uses 16 weighted spelling terms, optionally spoken
forms or complete strictly preceding messages. Context JSON is at most 2200
UTF-8 bytes; summaries, references, labels, clip IDs, baselines and current/future
messages are never prompt inputs. Private timestamp provenance is checked before
message inclusion. Public captions end at or before clip start, with the known
boundary-touch limitation from the corpus; these are not T3 messages.

Schema: `{text,spans:[{start,end,text,heard,candidates,confidence}]}`. Offsets are
zero-based Unicode characters in **final text**, end exclusive; span text must
match exactly. The local parser rejects malformed JSON/duplicate keys, ambiguous
or overlapping offsets, word-interior anchors and invalid candidates/confidence.
Repeated text is located only by explicit exact offsets, never searched/relocated.

- Corrected: final model text.
- Plain: replaces only declared uncertain spans with model-reported heard text.
  Confident text remains final text; this is not an independent raw ASR.
- Annotated: heard rendering with `[maybe:["candidate",...]]` after each span.
  JSON string escaping makes candidate delimiters deterministic.

Self-reported confidence is uncalibrated. A span-free answer is not proof of
correctness. On any invalid/failed response the one-shot output is empty, scoring
deletions and zero target hits; no saved-ASR fallback receives credit. Failures
remain in all attempted/target/word denominators; FA is unknown for failed rows.
Case-sensitive literal term FA is used; normalized WER is a separate quality
metric and is not a safety metric. Canonical textual trap scoring belongs to the
Group C safety worker and is not audio evidence.

Real Stop-to-parsed timing starts before context load/audio read/PCM WAV/base64
encoding and ends after JSON validation and rendering. HTTP latency, client spend
guard/network time, duration, provider, tier, usage and cost are retained. This is
file-backed Stop simulation, not physical mic/composer delivery.

Commands in this worker checkout:

```powershell
$env:PYTHONPATH="$PWD/src"
$env:CONTEXTVOICE_ENV='C:/Users/senni/contextvoice/.env'
$python='D:/contextvoice-data/venv/Scripts/python.exe'
& $python -m pytest tests/group_c_models -q --basetemp D:/contextvoice-data/sprint3-groups/C/tmp/check
& $python scripts/group_c_models.py run --run pilot-lite-terms --limit 8 --allow-cloud
& $python scripts/group_c_models.py spend
```

DEV policies freeze before TEST; immutable run manifests and TEST registry prevent
new policy/output names from silently repeating a held-out paid run. Interrupted
attempt markers prevent retry. Results and blocked endpoints will be added after
authorized pilots and full public/private evaluation. No measured results yet.

New dependencies: none. Shared-file requests: none.
