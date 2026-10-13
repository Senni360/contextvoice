# Validity check

Timing: zero caption/crop overlaps; **21/219** contexts end strictly earlier,
**198** touch the start boundary. All contexts reconstruct exactly;239/239 audio
hashes are unique. The builder uses end≤start, not end<start.

≥6-word matches: **18** full-context clips, **10** actually-sent-context clips.
Excluding the broader18 leaves **208/219 targets, FA4, WER3.99%**; excluding10
sent-context matches leaves216/227, FA4, WER3.98%.

No context: genuine n-best+Parakeet **183/237, FA8, WER10.42%**.
Matched raw-only **185/237, FA7, WER5.63%**, versus context225/237, FA4, WER3.92%.
Both ablation controls retain24/24, FA1; word errors19/437 and4/437 respectively.

Memorization: **0/20** verbatim or word-exact completions; longest matching tail
three words. Public-lecture training exposure remains possible and unexcluded.

Additional spend **$0.63064**. [Evidence](wildcard-validity.results.json);
raw artifacts under `D:/contextvoice-data/runs/s2-x-wildcard/validity/`.
