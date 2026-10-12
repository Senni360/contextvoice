# Cached resolver framing compatibility diagnostic

Worker `resolver-compat`, branch `w/resolver-compat`. All work is offline and
uses the exact resolver-models response cache. Original prompts, candidate
inventories, frozen parser, vetoes, scores and result files remain unchanged.
This is a new research method on previously exposed DEV/TEST, not a blind
holdout or a relabeling of the original study. No model calls are planned.

## DEV-derived repair protocol, recorded before TEST replay

The worker-owned `scripts/resolve_compat_replay.py` adapter only normalizes
response framing. It accepts one complete terminal JSON object, optionally
inside a bare or `json` Markdown fence, with optional preceding prose. An
unfenced object must begin on its own line. Prefix prose supplies no choices:
free-text option mapping, string-to-index conversion, guessed missing entries,
and new canonical spellings are forbidden.

Competing object braces, multiple/incomplete fences, trailing prose, partial
JSON, duplicate keys, nonfinite values, extra keys, wrong slot cardinality,
booleans, nonintegers and out-of-range indices fail closed to the base. Input
response length and reconstructed output bounds match the frozen validator.
Normalized JSON is replayed through that unchanged validator and its three
DEV-derived vetoes. Reconstruction must use exactly the frozen ranges and
offered candidate strings, preserving every gap byte-for-byte. An additional
research check rejects any change to the sequence of explicit negation tokens
(`no`, `not`, `never`, `neither`, `nor`, `without`, and `n't` contractions).
It does not claim to prove general semantic preservation.

`prepare` replays only DEV, then writes an immutable repair plan under
`D:/contextvoice-data/runs/resolver-compat/repair-plan.json`. The plan records
DEV measurements, timestamp, Git commit, normalized source hashes, cache/data
hashes and the protocol above. Reading the TEST file bytes to hash them does
not inspect TEST responses or tune the method. `test` requires this plan and
unchanged sources/cache/DEV report, and refuses to overwrite an existing TEST
diagnostic. `verify` replays into a separate directory and compares outputs.
No TEST-dependent revisions are permitted after preparation.

## Evidence boundary

The shared client requested JSON object mode at temperature zero with a
256-token output limit. Its cached `raw` field is the returned message content,
not the complete HTTP/provider response envelope. Saved usage includes token
counts, model ID, cost and reasoning-token details; provider identity,
`finish_reason`, response headers and other message fields were not retained.
Prose preceding a complete JSON object establishes a framing mismatch. Using
all 256 tokens with no complete JSON object is consistent with an output cap
interrupting the response, but a missing finish reason prevents a definitive
provider truncation claim. No inference about hidden reasoning settings or
provider-side schema enforcement follows from this cache.

## Reproduction

```powershell
$env:PYTHONPATH='C:/Users/senni/contextvoice-wt/resolver-compat/src'
$env:PYTHONPYCACHEPREFIX='D:/contextvoice-data/runs/resolver-compat/pycache'
$env:TEMP='D:/contextvoice-data/runs/resolver-compat'
$env:TMP=$env:TEMP
& D:/contextvoice-data/venv/Scripts/python.exe scripts/resolve_compat_replay.py prepare
& D:/contextvoice-data/venv/Scripts/python.exe scripts/resolve_compat_replay.py test
& D:/contextvoice-data/venv/Scripts/python.exe scripts/resolve_compat_replay.py verify
& D:/contextvoice-data/venv/Scripts/python.exe -m pytest tests/resolver_compat -q -p no:cacheprovider --basetemp=D:/contextvoice-data/runs/resolver-compat/pytest-final
& D:/contextvoice-data/venv/Scripts/python.exe -m ruff check scripts/resolve_compat_*.py tests/resolver_compat --no-cache
```

New dependencies: none. Shared-source change requests: none. Additional spend:
$0. All run/cache/temp artifacts stay on D:. No GPU, ASR, Ollama, downloads,
environment synchronization or package installation.
