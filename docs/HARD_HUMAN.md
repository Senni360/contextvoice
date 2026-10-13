# Hard real technical speech

Raw unhinted Whisper mines lexical misses; contexts freeze before ASR from
abstracts and strictly preceding transcript. Formatting/casing/spacing/inflections,
questionable captions and duplicates are excluded. Raw0/N is an error-conditioned
stress set, not population accuracy. Publisher references are screened, not
independently listened gold.

| Cohort | Clips | Targets | Split |
|---|---:|---:|---|
| Balanced technical v1 | 110 | 124 | DEV55/TEST55 |
| Fresh performance v1 | 219 | 237 | Original TEST |
| Parliamentary names | 31 | 34 | Separate secondary |

Balanced uses seed20261013 source assignment based only on raw-error counts.
It is source-disjoint replay:94 audio clips previously evaluated,16 new audio
from known sources; four speakers overlap. Fresh uses four new MIT lectures and
three new lecturers; original source/speaker TEST assignment predates ASR.
Fresh20 raw-correct controls and30 formatting clips stay separate.

Provenance: MIT OCW CC BY-NC-SA4.0 captions, AMI CC BY4.0 manual XML,
secondary VoxPopuli CC0; source/license records remain beside datasets on D:.
Do not use withdrawn v004 with corrupt public-name captions.

Markers D:/contextvoice-data/runs/s2-hard-human/:
READY_BALANCED_TECHNICAL.json and READY_FRESH_TECHNICAL.json.
They supply manifests, strictly prior context, raw hypotheses, fixed FA inventory
and source assignments. Exact backend/dataset IDs use whisper/hard-human.

Fresh219 raw0/237 FA3 WER553/4904; controls24/24 FA0 WER0/437.
Balanced TEST55 raw0/58 FA0 WER189/1121. Paired results in [REPORT2.md](REPORT2.md).
Total technical hard clips329; secondary names do not inflate this count.

Code scripts/data_hard_human.py; eight focused tests pass.
No paid mining, new dependencies or pending GPU jobs.
