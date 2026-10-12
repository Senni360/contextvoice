# Independent matched-decoder review

Reviewed 2026-10-12 on `w/review-matched-decoder`, base `d8964d1`, in
`C:/Users/senni/contextvoice-wt/review-matched-decoder`. Read TEAM and ARCHITECTURE.
Changes are confined to this document and `tests/decoder_matched_review/`.
No production/owner edits, new dependencies, network access, acoustic inference,
GPU use, fresh LLM calls, or spend. Existing eSpeak candidate G2P is deterministic
CPU pronunciation lookup during exact-request replay, never recognized evidence.

## Verdict and independently reproduced measurements

**No new blocking decoder defect, provenance mismatch, or inaccurate headline
measurement was found in the reviewed snapshot.** The matched comparison supports
a false-term reduction, not an overall accuracy win. Existing R1–R9 reproductions
remain closed: all **43 original independent cases pass with `--runxfail`**, with
their original files/markers unchanged. The new owned suite has **12 passes**.

Independent literal term matching and a separate full-matrix Unicode word edit
distance implementation reproduce every saved aggregate, including all positive
and negative partitions. All **240 TEST rows** were rescored, with all six saved
methods checked; DEV110 and the six completed DEV grid trials were also rescored.

Coding TEST171, 234 targets and 1,603 reference words:

- ASR: **22 hits, 8 false terms, 815 word errors** (WER **50.8422%**).
- Guarded aliases: **129 hits, 18 false terms, 636 errors** (**39.6756%**).
- Common no-phone LLM: **140 hits, 32 false terms, 602 errors** (**37.5546%**).
- Common phone LLM: **136 hits, 20 false terms, 620 errors** (**38.6775%**).

The two LLM outputs differ on **16/171** rows. There are **zero phone-only target
recoveries** and **four no-phone-only recoveries**, counted by target identity,
not merely net per-row hit differences. Phones remove 12 false terms while
losing four hits and adding 18 word errors. They still have two more false terms
than aliases.

Clean controls TEST69: every method has **9/15 hits, zero false terms,
14/468 word errors**. All **54 negatives** have zero false insertions and
**1/378 errors**, and **neither LLM arm makes any request on those negatives**.
The single no-phone request is on a positive; phone LLM makes none on all 69.
These are exposed synthetic controls, not new blind controls. They do not test
LLM choice safety among admissible acoustic alternatives. No noisy/human speech
or full-600 accuracy was measured by this review.

DEV110 independently reproduces **76/115 hits, 7 false terms, 180/921 errors**
without phones and **75/115, 7, 183/921** with phones. All 46 DEV negatives make
zero requests and contribute **6/322 errors**, zero false terms. The **5%** phone
coverage policy wins the declared six-trial DEV objective for one extra phone
hit relative to stricter policies; this remains weak calibration. Production's
50% default is unchanged.

## Protocol, provenance, and exact candidates

`tests/decoder_matched_review/audit.py` independently binds saved report rows to
the complete manifest split, references, targets, context terms, encoded WAV
hashes, imported pairs, and original acoustic envelope payloads. It checks unique
IDs, schema/key/payload hashes, null inference context, native timed ASR, actual
phone `prob`, ordered nonoverlapping phone intervals, and frozen acoustic
model/options/backend/device/implementation identities. All **350 pairs** pass.
The source fusion `hypothesis` is not an input to candidate construction.

Every ordered candidate inventory, including full serialized candidate/term
metadata and span boundaries, was reconstructed from ASR/context only and
compared exactly with its saved inventory. Both arms start from that same
unmodified object; each selector leaves it unchanged. No-phone requests retain
the entire requested candidate list. Phone requests retain an ordered subset;
their observed IPA is independently reconstructed from **cached recognized
phone midpoints**, with count/confidence/coverage checked both for the whole
span and every included native word. Candidate 0 is the heard text; integer IDs
are fixed within each request. Filtered phone IDs are local to their request,
not an assertion of identical numerical IDs across differently filtered arms.

All **350 direct/app row pairs per arm** reproduce the original outputs,
decision IDs/text, local phone audits, statuses, and exact request-key sequence.
This includes the required **240 held-out direct/app rows per arm**. Our own
read-only cache adapter reconstructs **91 distinct request hashes** from the
actual messages/kwargs, verifies response hashes/model, and refuses missing
receipts. The full acceptance test additionally blocks socket connections and
shared `llm.chat`. **Zero fresh calls** occurred. Missing recognized phones
cannot be replaced by ASR text or a context term's cached IPA; a separate
adversarial test checks this and checks that no-phone selection never reads
phones or calls pronunciation/distance functions.

The original freeze SHA is
`680b9da45a137a29935fd8b181511d2862a825304e895537c9917c656d93236c`, with recorded
time **19:32:58 CEST**. Both later source bindings retain every original scalar,
grid result, DEV identity/audio hash, context allowlist, model, objective, and
freeze timestamp. Their parent/equivalence-audit hashes validate; the final
binding's source file hashes match this checkout, allowing Git line-ending
normalization only. All six trials contain exactly the original DEV110 IDs,
audio hashes, references and targets. An independent first-max calculation
selects **coverage .05 / distance .20 / confidence .55**. TEST IDs/exact audio
do not overlap DEV. The matched CLI rejects TEST tuning before loading rows.

The ten coding context files match the separate whole-corpus vocabulary freeze
recorded at **17:38:35 CEST**, before decoder calibration finished; the cohort's
eleven context hashes and canonical context allowlist also validate. These
checks support the recorded DEV-only protocol and absence of label-dependent
candidate construction. Static files cannot prove that an investigator never
looked at predictions earlier. Prior pilot/control exposure remains known;
neither the pilot nor exposed controls are reclassified as blind holdouts.

## Receipts, limits, and reproduction

All **99 completed response receipts** have valid hashes/model and total
**$0.0240312**, including eight receipts outside the 91 selected-report request
keys. Coding TEST direct calls are **73 no-phone / 9 phone**, app calls all cache
hits. Recorded stage/network medians recompute exactly; cached app medians are
not fresh end-to-end latency, and stage medians cannot be added. No fresh
acoustic, model, or end-to-end performance was measured here.

This review verifies consistency of the recorded acoustic provenance, not an
independent rerun of the recognizers. The source fingerprint covers the listed
decoder/fusion files and protocol wrappers; it is not a complete environment,
app, evaluator, or phonetics dependency lock. Current exact replay verifies the
actual behavior of those additional components on these cached rows. Synthetic
speech and all-abstaining negatives leave general semantic intent safety open;
the different prompts/gates compare complete methods, not a causal isolation of
phone symbols alone. No production/shared-file changes are requested.

Run offline from this worktree with the existing shared venv:

```powershell
$env:PYTHONPATH = "$PWD/src"
$env:PYTHONPYCACHEPREFIX = 'D:/contextvoice-data/cache/review-matched-decoder-pycache'
$env:PYTHONIOENCODING = 'utf-8'
$python = 'D:/contextvoice-data/venv/Scripts/python.exe'
& $python -m pytest tests/decoder_matched_review --runxfail -q -o cache_dir=D:/contextvoice-data/cache/review-matched-decoder-pytest --basetemp D:/contextvoice-data/runs/review-matched-decoder/owned-new
& $python tests/decoder_matched_review/audit.py --output D:/contextvoice-data/runs/review-matched-decoder/evidence-new.json
# Preserve the original reviewer suite, importing this checkout's production source:
& $python -m pytest C:/Users/senni/contextvoice-wt/review-decoder3/tests/fusion_decoder_review/test_review_regressions.py C:/Users/senni/contextvoice-wt/review-decoder3/tests/fusion_decoder_review/test_followup_regressions.py C:/Users/senni/contextvoice-wt/review-decoder3/tests/fusion_decoder_review/test_evidence_policy.py --runxfail -q -m 'not gpu and not network' -o cache_dir=D:/contextvoice-data/cache/review-matched-decoder-pytest --basetemp D:/contextvoice-data/runs/review-matched-decoder/prior-new
& $python -m ruff check tests/decoder_matched_review --no-cache
& $python -m ruff format --check tests/decoder_matched_review --no-cache
git diff --check
```

Saved reviewer audit: `D:/contextvoice-data/runs/review-matched-decoder/final-evidence-audit.json`.
SHA-256: `b53e222937664fd95d411dd39803c4edf253d4b52f61b3db407afcb698f98cc1`.
External evidence tests skip explicitly if the decoder-controls artifact directory
is absent; this review ran them against the real saved files with **no skips**.
