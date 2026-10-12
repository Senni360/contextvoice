# Report evidence inventory

Captured **2026-10-12T20:48:19+02:00 → 2026-10-12T20:48:26+02:00**. Active sprint; snapshots can change. File reads are sequential, not an atomic multi-file snapshot.

Authoritative shared `contextvoice.llm.spent_usd()` = **$2.25649741** at 2026-10-12T20:48:26+02:00 (charges plus unresolved reservations); report worker $0.

Full configs, selections, model/dependency/source hashes and file inventory: `D:/contextvoice-data/runs/report-draft/inventory-final-2048.json`.
Snapshot SHA256: `c61010c27a46fcdf700612f021d9b0b8cb641f763169cf7cd02ab04d4851c271`. This is a local inventory, not independent execution certification.

## Baseline measurements

Every available measured dataset/variant is retained, including partial runs and failures. Rows from different revisions/backends must not be pooled. Hits/count uses successful target occurrences; attempted target count retains failed targets. WER is micro word errors/reference words. FA is total distinct false context terms per utterance, including inherited ASR terms; old rows without full context snapshots cannot prove FA completeness. F = fresh pipeline wall; R = current cached/mixed replay wall. Historical ASR/phone times stay in JSON and are not fresh latency. Milliseconds p50/p95 with actual sample count; no stage medians are summed.

| Run / dataset / variant | State | Success/attempt; failed | Terms; attempted targets | FA count / per utterance | Micro WER | F p50/p95; n | R p50/p95; n |
|---|---|---:|---:|---:|---:|---|---|
| coding-dev3-whisper-gpu-uncached / synth-coding / plain | complete | 3/3; 0 | 2/8; 8 | 0 / 0.0000 | 14/35 | 2892.42/2927.41; n=3 | unmeasured/unmeasured; n=0 |
| coding-dev3-whisper-gpu-uncached / synth-coding / hints | complete | 3/3; 0 | 3/8; 8 | 0 / 0.0000 | 12/35 | 2458.45/2477.98; n=3 | unmeasured/unmeasured; n=0 |
| coding-dev3-whisper-gpu-uncached / synth-coding / aliases | complete | 3/3; 0 | 7/8; 8 | 0 / 0.0000 | 5/35 | 2482.68/3982.36; n=3 | unmeasured/unmeasured; n=0 |
| coding-dev3-whisper-gpu-uncached / synth-coding / fusion | complete | 3/3; 0 | 7/8; 8 | 0 / 0.0000 | 5/35 | 5308.88/9989.38; n=3 | unmeasured/unmeasured; n=0 |
| coding-dev4-producer-compatibility / synth-coding / acoustics | complete | 4/4; 0 | 2/10; 10 | 0 / 0.0000 | 19/42 | 1587.10/55874.86; n=4 | unmeasured/unmeasured; n=0 |
| coding-dev420-parakeet-gpu-acoustics / synth-coding / acoustics | complete | 420/420; 0 | 125/741; 741 | 15 / 0.0357 | 1795/4023 | 838.37/2871.87; n=356 | 823.47/2192.12; n=420 |
| coding-dev64-gpu-acoustics / synth-coding / acoustics | complete | 64/64; 0 | 23/115; 115 | 5 / 0.0781 | 250/599 | unmeasured/unmeasured; n=0 | 688.37/2805.60; n=64 |
| coding-heldout171-gpu-acoustics / synth-coding / acoustics | complete | 171/171; 0 | 22/234; 234 | 8 / 0.0468 | 815/1603 | 1204.14/3633.00; n=171 | unmeasured/unmeasured; n=0 |
| coding-heldout171-parakeet-gpu-acoustics / synth-coding / acoustics | complete | 171/171; 0 | 14/234; 234 | 3 / 0.0175 | 839/1603 | unmeasured/unmeasured; n=0 | 155.47/250.12; n=171 |
| controls-dev-first-gpu16 / coding-controls-project / plain | complete | 16/16; 0 | 1/1; 1 | 0 / 0.0000 | 1/113 | 340.80/869.81; n=16 | unmeasured/unmeasured; n=0 |
| controls-dev-first-gpu16 / coding-controls-project / fusion | complete | 16/16; 0 | 1/1; 1 | 15 / 0.9375 | 14/113 | unmeasured/unmeasured; n=0 | 681.80/4494.32; n=16 |
| controls-dev-gpu56 / coding-controls-project / plain | complete | 56/56; 0 | 3/10; 10 | 0 / 0.0000 | 11/387 | 347.90/1130.24; n=56 | unmeasured/unmeasured; n=0 |
| controls-dev-gpu56 / coding-controls-project / aliases | complete | 56/56; 0 | 10/10; 10 | 46 / 0.8214 | 40/387 | unmeasured/unmeasured; n=0 | 26.49/35.36; n=56 |
| controls-dev-gpu56 / coding-controls-project / fusion | complete | 56/56; 0 | 10/10; 10 | 46 / 0.8214 | 40/387 | unmeasured/unmeasured; n=0 | 650.88/2827.91; n=56 |
| controls-dev-no-exact-phonetic / coding-controls-project / fusion | complete | 56/56; 0 | 3/10; 10 | 0 / 0.0000 | 11/387 | unmeasured/unmeasured; n=0 | 45.19/57.23; n=56 |
| controls-test-gpu69-acoustics / coding-controls-project / acoustics | complete | 69/69; 0 | 9/15; 15 | 0 / 0.0000 | 14/468 | 1076.14/3397.36; n=69 | unmeasured/unmeasured; n=0 |
| hear-parakeet-cpu / hearincontext-english / plain | complete | 320/320; 0 | 32/66; 66 | 0 / 0.0000 | 180/2128 | 509.83/730.92; n=40 | 21.76/525.61; n=320 |
| hear-parakeet-cpu / hearincontext-english / aliases | complete | 320/320; 0 | 36/66; 66 | 0 / 0.0000 | 180/2128 | unmeasured/unmeasured; n=0 | 20.25/29.03; n=320 |
| paired-dev-whisper-gpu-asr / synth-coding / plain | interrupted | 420/420; 0 | 122/741; 741 | 25 / 0.0595 | 1616/4023 | 389.71/765.78; n=420 | unmeasured/unmeasured; n=0 |
| paired-dev-whisper-gpu-asr / synth-coding / hints | interrupted | 420/420; 0 | 216/741; 741 | 23 / 0.0548 | 1389/4023 | 396.77/666.77; n=420 | unmeasured/unmeasured; n=0 |
| paired-dev-whisper-gpu-asr / synth-coding-production / plain | interrupted | 420/420; 0 | 122/741; 741 | 217 / 0.5167 | 1616/4023 | unmeasured/unmeasured; n=0 | 40.35/188.66; n=420 |
| paired-dev-whisper-guarded-aliases / synth-coding / aliases | complete | 420/420; 0 | 439/741; 741 | 37 / 0.0881 | 1140/4023 | unmeasured/unmeasured; n=0 | 85.58/235.71; n=420 |
| paired-dev-whisper-guarded-aliases / synth-coding-production / aliases | complete | 420/420; 0 | 174/741; 741 | 240 / 0.5714 | 1520/4023 | unmeasured/unmeasured; n=0 | 32.29/55.74; n=420 |
| paired-dev420-parakeet-quality / synth-coding / plain | complete | 420/420; 0 | 125/741; 741 | 15 / 0.0357 | 1795/4023 | unmeasured/unmeasured; n=0 | 10.71/17.15; n=420 |
| paired-dev420-parakeet-quality / synth-coding / aliases | complete | 420/420; 0 | 489/741; 741 | 32 / 0.0762 | 1222/4023 | unmeasured/unmeasured; n=0 | 7.89/13.10; n=420 |
| paired-dev420-parakeet-quality / synth-coding / fusion | complete | 420/420; 0 | 489/741; 741 | 32 / 0.0762 | 1222/4023 | unmeasured/unmeasured; n=0 | 8.96/15.19; n=420 |
| paired-dev420-parakeet-quality / synth-coding-production / plain | complete | 420/420; 0 | 125/741; 741 | 234 / 0.5571 | 1795/4023 | unmeasured/unmeasured; n=0 | 9.07/13.52; n=420 |
| paired-dev420-parakeet-quality / synth-coding-production / aliases | complete | 420/420; 0 | 181/741; 741 | 262 / 0.6238 | 1679/4023 | unmeasured/unmeasured; n=0 | 37.68/70.40; n=420 |
| paired-dev420-parakeet-quality / synth-coding-production / fusion | complete | 420/420; 0 | 181/741; 741 | 262 / 0.6238 | 1679/4023 | unmeasured/unmeasured; n=0 | 34.89/55.23; n=420 |
| paired-dev420-whisper-cumulative / synth-coding / aliases | complete | 420/420; 0 | 423/741; 741 | 34 / 0.0810 | 1084/4023 | unmeasured/unmeasured; n=0 | 26.67/94.84; n=420 |
| paired-dev420-whisper-cumulative / synth-coding / fusion | complete | 420/420; 0 | 423/741; 741 | 34 / 0.0810 | 1084/4023 | unmeasured/unmeasured; n=0 | 10.37/16.66; n=420 |
| paired-dev420-whisper-cumulative / synth-coding-production / aliases | complete | 420/420; 0 | 199/741; 741 | 203 / 0.4833 | 1360/4023 | unmeasured/unmeasured; n=0 | 61.10/128.33; n=420 |
| paired-dev420-whisper-cumulative / synth-coding-production / fusion | complete | 420/420; 0 | 199/741; 741 | 203 / 0.4833 | 1360/4023 | unmeasured/unmeasured; n=0 | 40.13/65.22; n=420 |
| paired-dev420-whisper-quality / synth-coding / plain | complete | 420/420; 0 | 122/741; 741 | 25 / 0.0595 | 1616/4023 | unmeasured/unmeasured; n=0 | 9.95/27.39; n=420 |
| paired-dev420-whisper-quality / synth-coding / aliases | complete | 420/420; 0 | 439/741; 741 | 37 / 0.0881 | 1140/4023 | unmeasured/unmeasured; n=0 | 8.41/13.94; n=420 |
| paired-dev420-whisper-quality / synth-coding / fusion | complete | 420/420; 0 | 439/741; 741 | 37 / 0.0881 | 1140/4023 | unmeasured/unmeasured; n=0 | 15.38/22.49; n=420 |
| paired-dev420-whisper-quality / synth-coding-production / plain | complete | 420/420; 0 | 122/741; 741 | 217 / 0.5167 | 1616/4023 | unmeasured/unmeasured; n=0 | 8.76/13.72; n=420 |
| paired-dev420-whisper-quality / synth-coding-production / aliases | complete | 420/420; 0 | 174/741; 741 | 240 / 0.5714 | 1520/4023 | unmeasured/unmeasured; n=0 | 38.21/77.41; n=420 |
| paired-dev420-whisper-quality / synth-coding-production / fusion | complete | 420/420; 0 | 174/741; 741 | 240 / 0.5714 | 1520/4023 | unmeasured/unmeasured; n=0 | 35.48/62.48; n=420 |
| paired-heldout171-parakeet-quality / synth-coding / plain | complete | 171/171; 0 | 14/234; 234 | 3 / 0.0175 | 839/1603 | unmeasured/unmeasured; n=0 | 9.43/12.59; n=171 |
| paired-heldout171-parakeet-quality / synth-coding / aliases | complete | 171/171; 0 | 136/234; 234 | 16 / 0.0936 | 625/1603 | unmeasured/unmeasured; n=0 | 7.28/11.87; n=171 |
| paired-heldout171-parakeet-quality / synth-coding / fusion | complete | 171/171; 0 | 136/234; 234 | 16 / 0.0936 | 625/1603 | unmeasured/unmeasured; n=0 | 6.90/10.54; n=171 |
| paired-heldout171-parakeet-quality / synth-coding-production / plain | complete | 171/171; 0 | 14/234; 234 | 92 / 0.5380 | 839/1603 | unmeasured/unmeasured; n=0 | 8.13/14.55; n=171 |
| paired-heldout171-parakeet-quality / synth-coding-production / aliases | complete | 171/171; 0 | 48/234; 234 | 99 / 0.5789 | 778/1603 | unmeasured/unmeasured; n=0 | 32.52/54.41; n=171 |
| paired-heldout171-parakeet-quality / synth-coding-production / fusion | complete | 171/171; 0 | 48/234; 234 | 99 / 0.5789 | 778/1603 | unmeasured/unmeasured; n=0 | 33.17/47.33; n=171 |
| paired-heldout171-whisper-cumulative / synth-coding / aliases | complete | 171/171; 0 | 121/234; 234 | 11 / 0.0643 | 528/1603 | unmeasured/unmeasured; n=0 | 14.79/20.99; n=171 |
| paired-heldout171-whisper-cumulative / synth-coding / fusion | complete | 171/171; 0 | 121/234; 234 | 11 / 0.0643 | 528/1603 | unmeasured/unmeasured; n=0 | 9.82/16.79; n=171 |
| paired-heldout171-whisper-cumulative / synth-coding-production / aliases | complete | 171/171; 0 | 48/234; 234 | 104 / 0.6082 | 694/1603 | unmeasured/unmeasured; n=0 | 45.93/68.02; n=171 |
| paired-heldout171-whisper-cumulative / synth-coding-production / fusion | complete | 171/171; 0 | 48/234; 234 | 104 / 0.6082 | 694/1603 | unmeasured/unmeasured; n=0 | 42.80/60.51; n=171 |
| paired-heldout171-whisper-hints / synth-coding / hints | complete | 171/171; 0 | 32/234; 234 | 1 / 0.0058 | 680/1603 | 371.58/456.09; n=171 | unmeasured/unmeasured; n=0 |
| paired-heldout171-whisper-hints / synth-coding-production / hints | complete | 171/171; 0 | 25/234; 234 | 101 / 0.5906 | 729/1603 | 386.50/463.87; n=171 | unmeasured/unmeasured; n=0 |
| paired-heldout171-whisper-quality / synth-coding / plain | complete | 171/171; 0 | 22/234; 234 | 8 / 0.0468 | 815/1603 | unmeasured/unmeasured; n=0 | 3.77/5.25; n=171 |
| paired-heldout171-whisper-quality / synth-coding / aliases | complete | 171/171; 0 | 129/234; 234 | 18 / 0.1053 | 636/1603 | unmeasured/unmeasured; n=0 | 6.68/11.68; n=171 |
| paired-heldout171-whisper-quality / synth-coding / fusion | complete | 171/171; 0 | 129/234; 234 | 18 / 0.1053 | 636/1603 | unmeasured/unmeasured; n=0 | 7.93/12.93; n=171 |
| paired-heldout171-whisper-quality / synth-coding-production / plain | complete | 171/171; 0 | 22/234; 234 | 81 / 0.4737 | 815/1603 | unmeasured/unmeasured; n=0 | 7.27/12.08; n=171 |
| paired-heldout171-whisper-quality / synth-coding-production / aliases | complete | 171/171; 0 | 52/234; 234 | 85 / 0.4971 | 765/1603 | unmeasured/unmeasured; n=0 | 26.90/41.65; n=171 |
| paired-heldout171-whisper-quality / synth-coding-production / fusion | complete | 171/171; 0 | 52/234; 234 | 85 / 0.4971 | 765/1603 | unmeasured/unmeasured; n=0 | 30.35/47.74; n=171 |
| paired-overlap9-whisper-quality / synth-coding / plain | complete | 9/9; 0 | 0/10; 10 | 0 / 0.0000 | 35/96 | unmeasured/unmeasured; n=0 | 3.91/12.83; n=9 |
| paired-overlap9-whisper-quality / synth-coding / aliases | complete | 9/9; 0 | 4/10; 10 | 2 / 0.2222 | 25/96 | unmeasured/unmeasured; n=0 | 8.69/12.86; n=9 |
| paired-overlap9-whisper-quality / synth-coding / fusion | complete | 9/9; 0 | 4/10; 10 | 2 / 0.2222 | 25/96 | unmeasured/unmeasured; n=0 | 10.07/206.59; n=9 |
| paired-overlap9-whisper-quality / synth-coding-production / plain | complete | 9/9; 0 | 0/10; 10 | 5 / 0.5556 | 35/96 | unmeasured/unmeasured; n=0 | 9.01/19.98; n=9 |
| paired-overlap9-whisper-quality / synth-coding-production / aliases | complete | 9/9; 0 | 0/10; 10 | 5 / 0.5556 | 35/96 | unmeasured/unmeasured; n=0 | 31.90/39.70; n=9 |
| paired-overlap9-whisper-quality / synth-coding-production / fusion | complete | 9/9; 0 | 0/10; 10 | 5 / 0.5556 | 35/96 | unmeasured/unmeasured; n=0 | 33.64/36.93; n=9 |
| paired-overlap9-whisper-smoke-acoustics / synth-coding / acoustics | complete | 9/9; 0 | 0/10; 10 | 0 / 0.0000 | 35/96 | 1106.42/36353.06; n=9 | unmeasured/unmeasured; n=0 |
| paired-overlap9-whisper-smoke-acoustics / synth-coding / hints | complete | 9/9; 0 | 0/10; 10 | 0 / 0.0000 | 33/96 | 409.73/503.09; n=9 | unmeasured/unmeasured; n=0 |
| paired-overlap9-whisper-smoke-acoustics / synth-coding-production / acoustics | complete | 9/9; 0 | 0/10; 10 | 5 / 0.5556 | 35/96 | unmeasured/unmeasured; n=0 | 28.84/32.98; n=9 |
| paired-overlap9-whisper-smoke-acoustics / synth-coding-production / hints | complete | 9/9; 0 | 0/10; 10 | 6 / 0.6667 | 33/96 | 414.78/437.93; n=9 | unmeasured/unmeasured; n=0 |
| pilot-cpu-dev / synth-coding-pilot / plain | interrupted | 21/21; 0 | 9/39; 39 | 3 / 0.1429 | 60/248 | 22354.87/35150.78; n=21 | unmeasured/unmeasured; n=0 |
| pilot-cpu-dev-aliases / synth-coding-pilot / aliases | complete | 21/21; 0 | 27/39; 39 | 6 / 0.2857 | 30/248 | unmeasured/unmeasured; n=0 | 125.72/214.62; n=21 |
| pilot-cpu-hints16-dev / synth-coding-pilot / hints | complete | 21/21; 0 | 21/39; 39 | 1 / 0.0476 | 37/248 | 18233.69/30099.85; n=21 | unmeasured/unmeasured; n=0 |
| pilot-cpu-hints16-smoke-test / synth-coding-pilot / hints | complete | 9/9; 0 | 0/10; 10 | 0 / 0.0000 | 36/96 | 17326.95/53716.92; n=9 | unmeasured/unmeasured; n=0 |
| pilot-cpu-smoke-test / synth-coding-pilot / plain | complete | 9/9; 0 | 0/10; 10 | 0 / 0.0000 | 36/96 | 17222.73/36362.41; n=9 | unmeasured/unmeasured; n=0 |
| pilot-cpu-smoke-test / synth-coding-pilot / aliases | complete | 9/9; 0 | 5/10; 10 | 4 / 0.4444 | 26/96 | unmeasured/unmeasured; n=0 | 121.05/770.04; n=9 |
| pilot-cpu-uncached-fusion3-pinned / synth-coding-pilot / fusion | complete | 3/3; 0 | 3/4; 4 | 1 / 0.3333 | 7/37 | 14860.12/26334.01; n=3 | unmeasured/unmeasured; n=0 |
| pilot-cpu-uncached-latency3 / synth-coding-pilot / plain | complete_with_errors | 3/3; 0 | 0/4; 4 | 1 / 0.3333 | 11/37 | 14251.39/19023.64; n=3 | unmeasured/unmeasured; n=0 |
| pilot-cpu-uncached-latency3 / synth-coding-pilot / hints | complete_with_errors | 3/3; 0 | 1/4; 4 | 0 / 0.0000 | 10/37 | 13957.07/17187.52; n=3 | unmeasured/unmeasured; n=0 |
| pilot-cpu-uncached-latency3 / synth-coding-pilot / aliases | complete_with_errors | 3/3; 0 | 3/4; 4 | 1 / 0.3333 | 7/37 | 13252.59/13947.77; n=3 | unmeasured/unmeasured; n=0 |
| pilot-cpu-uncached-latency3 / synth-coding-pilot / fusion | complete_with_errors | 0/3; 3 | N/A (0 targets); 4 | 0 / unmeasured | 0/0 | unmeasured/unmeasured; n=0 | unmeasured/unmeasured; n=0 |
| pilot-parakeet-cpu-dev / synth-coding-pilot / plain | complete | 21/21; 0 | 11/39; 39 | 0 / 0.0000 | 61/248 | 870.59/1268.23; n=21 | unmeasured/unmeasured; n=0 |
| pilot-parakeet-cpu-dev / synth-coding-pilot / aliases | complete | 21/21; 0 | 33/39; 39 | 3 / 0.1429 | 27/248 | unmeasured/unmeasured; n=0 | 36.31/43.52; n=21 |
| pilot-parakeet-cpu-smoke-test / synth-coding-pilot / plain | complete | 9/9; 0 | 0/10; 10 | 0 / 0.0000 | 38/96 | 851.14/5906.00; n=9 | unmeasured/unmeasured; n=0 |
| pilot-parakeet-cpu-smoke-test / synth-coding-pilot / aliases | complete | 9/9; 0 | 5/10; 10 | 5 / 0.5556 | 28/96 | unmeasured/unmeasured; n=0 | 34.30/40.37; n=9 |
| pilot-parakeet-phones-replay-v2-dev / synth-coding-pilot / fusion | complete | 21/21; 0 | 33/39; 39 | 3 / 0.1429 | 27/248 | unmeasured/unmeasured; n=0 | 48.52/57.10; n=21 |
| pilot-parakeet-phones-replay-v2-test / synth-coding-pilot / fusion | complete | 9/9; 0 | 5/10; 10 | 5 / 0.5556 | 28/96 | unmeasured/unmeasured; n=0 | 45.69/63.72; n=9 |
| pilot-trie-cpu-dev / synth-coding-pilot / decoder_trie_plain | complete | 21/21; 0 | 12/39; 39 | 0 / 0.0000 | 65/248 | 914.69/1374.75; n=21 | unmeasured/unmeasured; n=0 |
| pilot-trie-cpu-dev / synth-coding-pilot / decoder_trie | complete | 21/21; 0 | 13/39; 39 | 0 / 0.0000 | 58/248 | 1299.54/1720.16; n=21 | unmeasured/unmeasured; n=0 |
| pilot-trie-cpu-smoke-test / synth-coding-pilot / decoder_trie_plain | complete | 9/9; 0 | 0/10; 10 | 1 / 0.1111 | 41/96 | 968.00/2791.36; n=9 | unmeasured/unmeasured; n=0 |
| pilot-trie-cpu-smoke-test / synth-coding-pilot / decoder_trie | complete | 9/9; 0 | 0/10; 10 | 2 / 0.2222 | 40/96 | 1236.80/1707.40; n=9 | unmeasured/unmeasured; n=0 |
| pilot-whisper-hints-cumulative-dev / synth-coding-pilot / aliases | complete | 21/21; 0 | 30/39; 39 | 4 / 0.1905 | 24/248 | unmeasured/unmeasured; n=0 | 49.49/61.21; n=21 |
| pilot-whisper-hints-cumulative-dev / synth-coding-pilot / fusion | complete | 21/21; 0 | 30/39; 39 | 4 / 0.1905 | 24/248 | unmeasured/unmeasured; n=0 | 39.38/45.46; n=21 |
| pilot-whisper-hints-cumulative-test / synth-coding-pilot / aliases | complete | 9/9; 0 | 5/10; 10 | 4 / 0.4444 | 26/96 | unmeasured/unmeasured; n=0 | 43.89/64.92; n=9 |
| pilot-whisper-hints-cumulative-test / synth-coding-pilot / fusion | complete | 9/9; 0 | 5/10; 10 | 4 / 0.4444 | 26/96 | unmeasured/unmeasured; n=0 | 42.89/54.29; n=9 |
| pilot-whisper-phones-replay-v2-dev / synth-coding-pilot / fusion | complete | 21/21; 0 | 27/39; 39 | 6 / 0.2857 | 30/248 | unmeasured/unmeasured; n=0 | 64.89/150.17; n=21 |
| pilot-whisper-phones-replay-v2-test / synth-coding-pilot / fusion | complete | 9/9; 0 | 5/10; 10 | 4 / 0.4444 | 26/96 | unmeasured/unmeasured; n=0 | 52.39/76.16; n=9 |
| production-dev-whisper-hints-completion / synth-coding-production / hints | complete | 292/292; 0 | 120/519; 519 | 132 / 0.4521 | 1016/2802 | 383.31/545.54; n=292 | unmeasured/unmeasured; n=0 |
| public-full-parakeet-cpu-guarded / librispeech-test-clean / plain | complete | 240/240; 0 | N/A (0 targets); 0 | 0 / 0.0000 | 167/5560 | 959.30/2609.74; n=240 | unmeasured/unmeasured; n=0 |
| public-full-parakeet-cpu-guarded / librispeech-test-clean / aliases | complete | 240/240; 0 | N/A (0 targets); 0 | 0 / 0.0000 | 167/5560 | unmeasured/unmeasured; n=0 | 28.86/39.36; n=240 |
| public-full-parakeet-cpu-guarded / ami-technical-test / plain | complete | 160/160; 0 | 0/201; 201 | 0 / 0.0000 | 276/3400 | 730.20/1672.59; n=160 | unmeasured/unmeasured; n=0 |
| public-full-parakeet-cpu-guarded / ami-technical-test / aliases | complete | 160/160; 0 | 0/201; 201 | 0 / 0.0000 | 276/3400 | unmeasured/unmeasured; n=0 | 31.43/43.83; n=160 |
| public-full-parakeet-cpu-guarded / contextasr-english / plain | complete | 120/120; 0 | 336/888; 888 | 0 / 0.0000 | 2006/12839 | 5140.76/6718.57; n=120 | unmeasured/unmeasured; n=0 |
| public-full-parakeet-cpu-guarded / contextasr-english / aliases | complete | 120/120; 0 | 336/888; 888 | 0 / 0.0000 | 2006/12839 | unmeasured/unmeasured; n=0 | 411.23/775.90; n=120 |
| public-full-parakeet-cpu-guarded / hearincontext-english / plain | complete | 320/320; 0 | 32/66; 66 | 0 / 0.0000 | 180/2128 | 506.74/857.39; n=40 | 39.76/530.07; n=320 |
| public-full-parakeet-cpu-guarded / hearincontext-english / aliases | complete | 320/320; 0 | 32/66; 66 | 0 / 0.0000 | 180/2128 | unmeasured/unmeasured; n=0 | 22.18/28.51; n=320 |
| public12-parakeet-cpu / librispeech-test-clean / plain | complete | 12/12; 0 | N/A (0 targets); 0 | 0 / 0.0000 | 7/387 | 1383.91/5482.63; n=12 | unmeasured/unmeasured; n=0 |
| public12-parakeet-cpu / librispeech-test-clean / aliases | complete | 12/12; 0 | N/A (0 targets); 0 | 0 / 0.0000 | 7/387 | unmeasured/unmeasured; n=0 | 31.32/36.24; n=12 |
| public12-parakeet-cpu / ami-technical-test / plain | complete | 12/12; 0 | 0/15; 15 | 0 / 0.0000 | 8/185 | 629.34/986.63; n=12 | unmeasured/unmeasured; n=0 |
| public12-parakeet-cpu / ami-technical-test / aliases | complete | 12/12; 0 | 15/15; 15 | 0 / 0.0000 | 8/185 | unmeasured/unmeasured; n=0 | 29.81/35.43; n=12 |
| public12-parakeet-cpu / contextasr-english / plain | complete | 12/12; 0 | 34/86; 86 | 0 / 0.0000 | 208/1317 | 5614.55/6684.28; n=12 | unmeasured/unmeasured; n=0 |
| public12-parakeet-cpu / contextasr-english / aliases | complete | 12/12; 0 | 38/86; 86 | 0 / 0.0000 | 208/1317 | unmeasured/unmeasured; n=0 | 49.07/63.01; n=12 |

### Interrupted flushed logs without a checkpointed result

Counts below come from retained output rows, not requested but unattempted IDs. Failed targets stay in attempted denominators; WER/FA use successful rows only. These are partial runs and cannot establish full-cohort accuracy.

| Log | Success/logged; failed | Successful terms; attempted targets | FA total/per successful row | Micro WER | Fresh pipeline p50/p95; n |
|---|---:|---:|---:|---:|---|
| paired-dev-whisper-gpu-asr/synth-coding-production--hints.jsonl (interrupted) | 128/128; 0 | 49/222; 222 | 56/0.4375 | 401/1221 | 421.76/495.34; n=128 |
| pilot-cpu-dev/synth-coding-pilot--hints.jsonl (interrupted) | 1/6; 5 | 2/2; 10 | 0/0.0000 | 4/9 | 28407.46/28407.46; n=1 |
| public-full-whisper-gpu-acoustics-hints/librispeech-test-clean--acoustics.jsonl (interrupted) | 32/32; 0 | N/A (0 targets); 0 | 0/0.0000 | 27/894 | 1176.98/3652.75; n=32 |

## Decoder, resolver and performance measurements

All rows below are local artifact extraction. Historical stage (H), replay stage (R), and original client call (C) scopes never imply fresh E2E. Linear-interpolated p50/p95 are calculated only from saved measured samples; no missing sample is filled. Decoder original calls are deduplicated by exact request key; pipeline-row n can differ from call n. Source metadata/configs and hashes are retained in the D: snapshot. Final acoustic grids can have no recorded per-row latency, explicitly unmeasured.

| Source / pipeline | N | TermAcc | FA total/per utterance | Micro WER | Recorded/replay stage p50/p95; n | Original call p50/p95; n |
|---|---:|---:|---:|---:|---|---|
| Reconciled production DEV hints16 (128+292; exact config/source/dependency/context and full ID union audit) | 420 | 169/741 | 188/0.4476 | 1417/4023 | F pooled individual requests 393.22/495.88; n=420 | no LLM |
| tiny.en original controls clean all / none | 125 | 3/25 | 0/0.0000 | 57/855 | H ASR 715.31/1141.02; n=125 | E2E unmeasured |
| tiny.en original controls clean all / unrelated | 125 | 1/25 | 5/0.0400 | 69/855 | H ASR 731.79/1364.16; n=125 | E2E unmeasured |
| tiny.en original controls clean all / project | 125 | 21/25 | 38/0.3040 | 75/855 | H ASR 714.44/1273.26; n=125 | E2E unmeasured |
| tiny.en original controls clean all / homophones | 125 | 21/25 | 36/0.2880 | 76/855 | H ASR 760.84/1161.43; n=125 | E2E unmeasured |
| tiny.en original controls clean dev / none | 56 | 3/10 | 0/0.0000 | 25/387 | H ASR 726.24/1082.72; n=56 | E2E unmeasured |
| tiny.en original controls clean dev / unrelated | 56 | 1/10 | 5/0.0893 | 36/387 | H ASR 724.94/1270.96; n=56 | E2E unmeasured |
| tiny.en original controls clean dev / project | 56 | 6/10 | 21/0.3750 | 39/387 | H ASR 716.31/1204.62; n=56 | E2E unmeasured |
| tiny.en original controls clean dev / homophones | 56 | 6/10 | 17/0.3036 | 41/387 | H ASR 727.17/1155.82; n=56 | E2E unmeasured |
| tiny.en original controls clean test / none | 69 | 0/15 | 0/0.0000 | 32/468 | H ASR 679.99/1207.55; n=69 | E2E unmeasured |
| tiny.en original controls clean test / unrelated | 69 | 0/15 | 0/0.0000 | 33/468 | H ASR 735.66/1351.19; n=69 | E2E unmeasured |
| tiny.en original controls clean test / project | 69 | 15/15 | 17/0.2464 | 36/468 | H ASR 714.44/1286.30; n=69 | E2E unmeasured |
| tiny.en original controls clean test / homophones | 69 | 15/15 | 19/0.2754 | 35/468 | H ASR 771.63/1209.22; n=69 | E2E unmeasured |
| decoder-real/pilot-phone-dev-final.json / baseline | 21 | 12/39 | 0/0.0000 | 68/248 | H 1087.15/1619.17; n=21 | H unmeasured/unmeasured; n=0 |
| decoder-real/pilot-phone-dev-final.json / nbest | 21 | 13/39 | 0/0.0000 | 64/248 | R 0.51/0.79; n=21 | H 1859.60/14178.11; n=21 |
| decoder-real/pilot-phone-dev-final.json / context_exact | 21 | 30/39 | 3/0.1429 | 41/248 | R 3.23/5.01; n=21 | H unmeasured/unmeasured; n=0 |
| decoder-real/pilot-phone-dev-final.json / context_llm | 21 | 30/39 | 0/0.0000 | 41/248 | R 0.49/0.76; n=21 | H 1379.66/2216.92; n=15 |
| decoder-real/pilot-phone-dev-final.json / phone_only | 21 | 18/39 | 0/0.0000 | 63/248 | R 54.72/90.33; n=21 | H unmeasured/unmeasured; n=0 |
| decoder-real/pilot-phone-dev-final.json / phone_default | 21 | 12/39 | 0/0.0000 | 68/248 | R 0.20/0.38; n=21 | H unmeasured/unmeasured; n=0 |
| decoder-real/pilot-phone-dev-final.json / phone_llm | 21 | 23/39 | 0/0.0000 | 56/248 | R 54.73/90.99; n=21 | H 2277.39/7643.47; n=10 |
| decoder-real/pilot-phone-dev-final.json / phone_llm_terms | 21 | 23/39 | 0/0.0000 | 56/248 | R 54.73/90.84; n=21 | H 1192.81/1648.32; n=10 |
| decoder-real/pilot-phone-dev-final.json / phone_llm_summary | 21 | 22/39 | 0/0.0000 | 57/248 | R 54.73/90.82; n=21 | H 1202.74/1666.98; n=10 |
| decoder-real/pilot-phone-dev-final.json / phone_llm_no_selection_context | 21 | 19/39 | 0/0.0000 | 60/248 | R 54.73/90.80; n=21 | H 1161.42/1773.49; n=10 |
| decoder-real/pilot-phone-dev-final.json / nbest_no_context | 21 | 13/39 | 0/0.0000 | 64/248 | R 0.47/0.60; n=21 | H 1602.80/2325.70; n=21 |
| decoder-real/pilot-phone-dev-final.json / wrong_context | 21 | 12/39 | 0/0.0000 | 68/248 | R 0.02/0.53; n=21 | H 1204.86/3217.50; n=5 |
| decoder-real/pilot-phone-dev-final.json / reversed_phone_control | 21 | 12/39 | 0/0.0000 | 68/248 | R 47.40/94.19; n=21 | H unmeasured/unmeasured; n=0 |
| decoder-real/pilot-phone-test-final.json / baseline | 9 | 0/10 | 1/0.1111 | 38/96 | H 1467.93/1650.99; n=9 | H unmeasured/unmeasured; n=0 |
| decoder-real/pilot-phone-test-final.json / nbest | 9 | 0/10 | 1/0.1111 | 38/96 | R 0.51/0.75; n=9 | H 1438.38/1710.83; n=9 |
| decoder-real/pilot-phone-test-final.json / context_exact | 9 | 4/10 | 6/0.6667 | 30/96 | R 2.09/4.86; n=9 | H unmeasured/unmeasured; n=0 |
| decoder-real/pilot-phone-test-final.json / context_llm | 9 | 4/10 | 4/0.4444 | 30/96 | R 0.54/0.75; n=9 | H 1133.10/1397.02; n=6 |
| decoder-real/pilot-phone-test-final.json / phone_only | 9 | 2/10 | 3/0.3333 | 35/96 | R 75.16/151.56; n=9 | H unmeasured/unmeasured; n=0 |
| decoder-real/pilot-phone-test-final.json / phone_default | 9 | 0/10 | 1/0.1111 | 38/96 | R 0.20/2.95; n=9 | H unmeasured/unmeasured; n=0 |
| decoder-real/pilot-phone-test-final.json / phone_llm | 9 | 3/10 | 3/0.3333 | 35/96 | R 75.17/152.20; n=9 | H 1361.58/6689.10; n=5 |
| decoder-real/pilot-phone-test-final.json / phone_llm_terms | 9 | 4/10 | 3/0.3333 | 32/96 | R 75.17/152.24; n=9 | H 1177.01/1914.22; n=5 |
| decoder-real/pilot-phone-test-final.json / phone_llm_summary | 9 | 4/10 | 3/0.3333 | 32/96 | R 75.17/152.42; n=9 | H 1524.96/8673.45; n=5 |
| decoder-real/pilot-phone-test-final.json / phone_llm_no_selection_context | 9 | 3/10 | 2/0.2222 | 34/96 | R 75.17/152.28; n=9 | H 1187.06/5414.29; n=5 |
| decoder-real/pilot-phone-test-final.json / nbest_no_context | 9 | 0/10 | 1/0.1111 | 38/96 | R 0.39/0.49; n=9 | H 1339.79/2086.97; n=9 |
| decoder-real/pilot-phone-test-final.json / wrong_context | 9 | 0/10 | 1/0.1111 | 38/96 | R 0.02/0.03; n=9 | H unmeasured/unmeasured; n=0 |
| decoder-real/pilot-phone-test-final.json / reversed_phone_control | 9 | 0/10 | 1/0.1111 | 38/96 | R 73.74/128.48; n=9 | H unmeasured/unmeasured; n=0 |
| decoder-real/controls-context-test-final.json / baseline | 138 | 0/30 | 0/0.0000 | 63/936 | H 528.06/937.39; n=138 | H unmeasured/unmeasured; n=0 |
| decoder-real/controls-context-test-final.json / nbest | 138 | 0/30 | 0/0.0000 | 58/936 | R 8.67/17.59; n=138 | H 1345.58/1984.02; n=138 |
| decoder-real/controls-context-test-final.json / context_exact | 138 | 6/30 | 92/0.6667 | 115/936 | R 0.35/0.59; n=138 | H unmeasured/unmeasured; n=0 |
| decoder-real/controls-context-test-final.json / context_llm | 138 | 6/30 | 53/0.3841 | 65/936 | R 0.48/13.74; n=138 | H 1137.92/1564.43; n=68 |
| decoder-real/controls-context-test-final.json / phone_only | 138 | 0/30 | 0/0.0000 | 63/936 | R 0.28/0.52; n=138 | H unmeasured/unmeasured; n=0 |
| decoder-real/controls-context-test-final.json / phone_default | 138 | 0/30 | 0/0.0000 | 63/936 | R 0.01/0.02; n=138 | H unmeasured/unmeasured; n=0 |
| decoder-real/controls-context-test-final.json / phone_llm | 138 | 0/30 | 0/0.0000 | 63/936 | R 0.29/0.53; n=138 | H unmeasured/unmeasured; n=0 |
| decoder-real/controls-context-test-final.json / phone_llm_terms | 138 | 0/30 | 0/0.0000 | 63/936 | R 0.28/0.53; n=138 | H unmeasured/unmeasured; n=0 |
| decoder-real/controls-context-test-final.json / phone_llm_summary | 138 | 0/30 | 0/0.0000 | 63/936 | R 0.28/0.53; n=138 | H unmeasured/unmeasured; n=0 |
| decoder-real/controls-context-test-final.json / phone_llm_no_selection_context | 138 | 0/30 | 0/0.0000 | 63/936 | R 0.28/0.53; n=138 | H unmeasured/unmeasured; n=0 |
| decoder-real/controls-context-test-final.json / nbest_no_context | 138 | 0/30 | 0/0.0000 | 54/936 | R 5.48/23.29; n=138 | H 1343.04/1989.72; n=138 |
| decoder-real/controls-context-test-final.json / wrong_context | 138 | 0/30 | 0/0.0000 | 63/936 | R 0.02/0.03; n=138 | H unmeasured/unmeasured; n=0 |
| decoder-real/controls-context-test-final.json / reversed_phone_control | 138 | 0/30 | 0/0.0000 | 63/936 | R 0.26/0.47; n=138 | H unmeasured/unmeasured; n=0 |
| decoder-real/controls-phone-dev-canonical.json / baseline | 6 | 0/0 | 0/0.0000 | 0/40 | H 819.57/3799.49; n=6 | H unmeasured/unmeasured; n=0 |
| decoder-real/controls-phone-dev-canonical.json / nbest | 6 | 0/0 | 0/0.0000 | 0/40 | R 1817.74/3243.96; n=6 | H unmeasured/unmeasured; n=0 |
| decoder-real/controls-phone-dev-canonical.json / context_exact | 6 | 0/0 | 6/1.0000 | 2/40 | R 0.34/0.80; n=6 | H unmeasured/unmeasured; n=0 |
| decoder-real/controls-phone-dev-canonical.json / context_llm | 6 | 0/0 | 2/0.3333 | 0/40 | R 1189.01/2180.10; n=6 | H unmeasured/unmeasured; n=0 |
| decoder-real/controls-phone-dev-canonical.json / phone_only | 6 | 0/0 | 0/0.0000 | 0/40 | R 5.55/6.86; n=6 | H unmeasured/unmeasured; n=0 |
| decoder-real/controls-phone-dev-canonical.json / phone_default | 6 | 0/0 | 0/0.0000 | 0/40 | R 0.02/0.02; n=6 | H unmeasured/unmeasured; n=0 |
| decoder-real/controls-phone-dev-canonical.json / phone_llm | 6 | 0/0 | 0/0.0000 | 0/40 | R 5.56/6.88; n=6 | H unmeasured/unmeasured; n=0 |
| decoder-real/controls-phone-dev-canonical.json / phone_llm_terms | 6 | 0/0 | 0/0.0000 | 0/40 | R 5.55/6.87; n=6 | H unmeasured/unmeasured; n=0 |
| decoder-real/controls-phone-dev-canonical.json / phone_llm_summary | 6 | 0/0 | 0/0.0000 | 0/40 | R 5.56/6.87; n=6 | H unmeasured/unmeasured; n=0 |
| decoder-real/controls-phone-dev-canonical.json / phone_llm_no_selection_context | 6 | 0/0 | 0/0.0000 | 0/40 | R 5.55/6.87; n=6 | H unmeasured/unmeasured; n=0 |
| decoder-real/controls-phone-dev-canonical.json / nbest_no_context | 6 | 0/0 | 0/0.0000 | 0/40 | R 1287.85/1503.38; n=6 | H unmeasured/unmeasured; n=0 |
| decoder-real/controls-phone-dev-canonical.json / wrong_context | 6 | 0/0 | 0/0.0000 | 0/40 | R 0.02/0.03; n=6 | H unmeasured/unmeasured; n=0 |
| decoder-real/controls-phone-dev-canonical.json / reversed_phone_control | 6 | 0/0 | 0/0.0000 | 0/40 | R 5.20/6.62; n=6 | H unmeasured/unmeasured; n=0 |
| decoder-real/controls-phone-test-canonical.json / baseline | 6 | 0/0 | 0/0.0000 | 0/42 | H 908.43/2054.05; n=6 | H unmeasured/unmeasured; n=0 |
| decoder-real/controls-phone-test-canonical.json / nbest | 6 | 0/0 | 0/0.0000 | 0/42 | R 14.29/20.98; n=6 | H unmeasured/unmeasured; n=0 |
| decoder-real/controls-phone-test-canonical.json / context_exact | 6 | 0/0 | 4/0.6667 | 4/42 | R 0.34/0.54; n=6 | H unmeasured/unmeasured; n=0 |
| decoder-real/controls-phone-test-canonical.json / context_llm | 6 | 0/0 | 4/0.6667 | 4/42 | R 0.44/12.50; n=6 | H unmeasured/unmeasured; n=0 |
| decoder-real/controls-phone-test-canonical.json / phone_only | 6 | 0/0 | 0/0.0000 | 0/42 | R 4.02/5.11; n=6 | H unmeasured/unmeasured; n=0 |
| decoder-real/controls-phone-test-canonical.json / phone_default | 6 | 0/0 | 0/0.0000 | 0/42 | R 0.01/0.01; n=6 | H unmeasured/unmeasured; n=0 |
| decoder-real/controls-phone-test-canonical.json / phone_llm | 6 | 0/0 | 0/0.0000 | 0/42 | R 4.03/5.12; n=6 | H unmeasured/unmeasured; n=0 |
| decoder-real/controls-phone-test-canonical.json / phone_llm_terms | 6 | 0/0 | 0/0.0000 | 0/42 | R 4.03/5.12; n=6 | H unmeasured/unmeasured; n=0 |
| decoder-real/controls-phone-test-canonical.json / phone_llm_summary | 6 | 0/0 | 0/0.0000 | 0/42 | R 4.03/5.12; n=6 | H unmeasured/unmeasured; n=0 |
| decoder-real/controls-phone-test-canonical.json / phone_llm_no_selection_context | 6 | 0/0 | 0/0.0000 | 0/42 | R 4.03/5.12; n=6 | H unmeasured/unmeasured; n=0 |
| decoder-real/controls-phone-test-canonical.json / nbest_no_context | 6 | 0/0 | 0/0.0000 | 0/42 | R 13.16/14.73; n=6 | H unmeasured/unmeasured; n=0 |
| decoder-real/controls-phone-test-canonical.json / wrong_context | 6 | 0/0 | 0/0.0000 | 0/42 | R 0.02/0.02; n=6 | H unmeasured/unmeasured; n=0 |
| decoder-real/controls-phone-test-canonical.json / reversed_phone_control | 6 | 0/0 | 0/0.0000 | 0/42 | R 4.47/4.91; n=6 | H unmeasured/unmeasured; n=0 |
| decoder-real/trie-dev.json / strength_0.0 | 21 | 12/39 | 0/0.0000 | 65/248 | H 1017.34/2354.20; n=21 | H unmeasured/unmeasured; n=0 |
| decoder-real/trie-dev.json / strength_0.5 | 21 | 13/39 | 0/0.0000 | 62/248 | H 1334.53/2256.38; n=21 | H unmeasured/unmeasured; n=0 |
| decoder-real/trie-dev.json / strength_1.0 | 21 | 13/39 | 0/0.0000 | 60/248 | H 1317.26/1880.04; n=21 | H unmeasured/unmeasured; n=0 |
| decoder-real/trie-dev.json / strength_2.0 | 21 | 13/39 | 0/0.0000 | 58/248 | H 1274.05/1785.93; n=21 | H unmeasured/unmeasured; n=0 |
| decoder-real/trie-test.json / strength_0.0 | 9 | 0/10 | 1/0.1111 | 41/96 | H 931.29/1269.21; n=9 | H unmeasured/unmeasured; n=0 |
| decoder-real/trie-test.json / strength_2.0 | 9 | 0/10 | 2/0.2222 | 40/96 | H 1187.83/1295.35; n=9 | H unmeasured/unmeasured; n=0 |
| decoder-controls/controls-dev-r8-r9-llm-app.json / baseline | 56 | 3/10 | 0/0.0000 | 11/387 | H 321.76/1096.68; n=56 | H unmeasured/unmeasured; n=0 |
| decoder-controls/controls-dev-r8-r9-llm-app.json / no_phone | 56 | 3/10 | 0/0.0000 | 11/387 | R 0.42/0.66; n=56 | H unmeasured/unmeasured; n=0 |
| decoder-controls/controls-dev-r8-r9-llm-app.json / phone | 56 | 3/10 | 0/0.0000 | 11/387 | R 0.42/0.60; n=56 | H unmeasured/unmeasured; n=0 |
| decoder-controls/controls-dev-r8-r9-llm-app.json / no_phone_llm | 56 | 3/10 | 0/0.0000 | 11/387 | R 0.43/0.68; n=56 | H unmeasured/unmeasured; n=0 |
| decoder-controls/controls-dev-r8-r9-llm-app.json / phone_llm | 56 | 3/10 | 0/0.0000 | 11/387 | R 0.43/0.63; n=56 | H unmeasured/unmeasured; n=0 |
| decoder-controls/controls-dev-r8-r9-llm-app.json / app_no_phone | 56 | 3/10 | 0/0.0000 | 11/387 | R 0.55/0.76; n=56 | H unmeasured/unmeasured; n=0 |
| decoder-controls/controls-dev-r8-r9-llm-app.json / app_phone | 56 | 3/10 | 0/0.0000 | 11/387 | R 0.56/0.81; n=56 | H unmeasured/unmeasured; n=0 |
| decoder-controls/controls-test-r8-r9-llm-app.json / baseline | 69 | 9/15 | 0/0.0000 | 14/468 | H 319.12/587.23; n=69 | H unmeasured/unmeasured; n=0 |
| decoder-controls/controls-test-r8-r9-llm-app.json / no_phone | 69 | 9/15 | 0/0.0000 | 14/468 | R 0.48/0.87; n=69 | H unmeasured/unmeasured; n=0 |
| decoder-controls/controls-test-r8-r9-llm-app.json / phone | 69 | 9/15 | 0/0.0000 | 14/468 | R 0.46/0.83; n=69 | H unmeasured/unmeasured; n=0 |
| decoder-controls/controls-test-r8-r9-llm-app.json / no_phone_llm | 69 | 9/15 | 0/0.0000 | 14/468 | R 0.49/0.88; n=69 | H unmeasured/unmeasured; n=0 |
| decoder-controls/controls-test-r8-r9-llm-app.json / phone_llm | 69 | 9/15 | 0/0.0000 | 14/468 | R 0.47/0.86; n=69 | H unmeasured/unmeasured; n=0 |
| decoder-controls/controls-test-r8-r9-llm-app.json / app_no_phone | 69 | 9/15 | 0/0.0000 | 14/468 | R 0.62/1.06; n=69 | H unmeasured/unmeasured; n=0 |
| decoder-controls/controls-test-r8-r9-llm-app.json / app_phone | 69 | 9/15 | 0/0.0000 | 14/468 | R 0.64/1.18; n=69 | H unmeasured/unmeasured; n=0 |
| decoder-controls/matched-dev110-bounded-llm.json / baseline | 110 | 23/115 | 5/0.0455 | 256/921 | H 341.81/669.33; n=110 | H unmeasured/unmeasured; n=0 |
| decoder-controls/matched-dev110-bounded-llm.json / aliases | 110 | 74/115 | 7/0.0636 | 184/921 | R 0.83/2.01; n=110 | H unmeasured/unmeasured; n=0 |
| decoder-controls/matched-dev110-bounded-llm.json / common_no_phone_llm | 110 | 76/115 | 7/0.0636 | 180/921 | Recorded postprocess (saved acoustics; abstentions/calls included) 1.91/9.29; n=110 | H 17142.60/125575.87; n=7 |
| decoder-controls/matched-dev110-bounded-llm.json / common_phone_llm | 110 | 75/115 | 7/0.0636 | 183/921 | Recorded postprocess (saved acoustics; abstentions/calls included) 1.92/9.36; n=110 | H 15515.56/15515.56; n=1 |
| decoder-controls/matched-dev110-bounded-llm.json / app_common_no_phone_llm | 110 | 76/115 | 7/0.0636 | 180/921 | R 1.85/7.85; n=110 | H 17142.60/125575.87; n=7 |
| decoder-controls/matched-dev110-bounded-llm.json / app_common_phone_llm | 110 | 75/115 | 7/0.0636 | 183/921 | R 1.90/8.05; n=110 | H 15515.56/15515.56; n=1 |
| decoder-controls/matched-heldout171-llm-app.json / baseline | 171 | 22/234 | 8/0.0468 | 815/1603 | H 372.85/2105.55; n=171 | H unmeasured/unmeasured; n=0 |
| decoder-controls/matched-heldout171-llm-app.json / aliases | 171 | 129/234 | 18/0.1053 | 636/1603 | R 1.45/2.70; n=171 | H unmeasured/unmeasured; n=0 |
| decoder-controls/matched-heldout171-llm-app.json / common_no_phone_llm | 171 | 140/234 | 32/0.1871 | 602/1603 | Recorded postprocess (saved acoustics; abstentions/calls included) 8.82/7946.74; n=171 | H 3509.19/14648.85; n=73 |
| decoder-controls/matched-heldout171-llm-app.json / common_phone_llm | 171 | 136/234 | 20/0.1170 | 620/1603 | Recorded postprocess (saved acoustics; abstentions/calls included) 8.67/968.70; n=171 | H 1790.76/4520.73; n=9 |
| decoder-controls/matched-heldout171-llm-app.json / app_common_no_phone_llm | 171 | 140/234 | 32/0.1871 | 602/1603 | R 8.20/60.50; n=171 | H 3509.19/14648.85; n=73 |
| decoder-controls/matched-heldout171-llm-app.json / app_common_phone_llm | 171 | 136/234 | 20/0.1170 | 620/1603 | R 8.61/47.89; n=171 | H 1790.76/4520.73; n=9 |
| decoder-controls/matched-controls69-llm-app.json / baseline | 69 | 9/15 | 0/0.0000 | 14/468 | H 319.12/587.23; n=69 | H unmeasured/unmeasured; n=0 |
| decoder-controls/matched-controls69-llm-app.json / aliases | 69 | 9/15 | 0/0.0000 | 14/468 | R 0.43/0.84; n=69 | H unmeasured/unmeasured; n=0 |
| decoder-controls/matched-controls69-llm-app.json / common_no_phone_llm | 69 | 9/15 | 0/0.0000 | 14/468 | Recorded postprocess (saved acoustics; abstentions/calls included) 0.77/1.38; n=69 | H 22456.18/22456.18; n=1 |
| decoder-controls/matched-controls69-llm-app.json / common_phone_llm | 69 | 9/15 | 0/0.0000 | 14/468 | Recorded postprocess (saved acoustics; abstentions/calls included) 0.77/1.38; n=69 | H unmeasured/unmeasured; n=0 |
| decoder-controls/matched-controls69-llm-app.json / app_common_no_phone_llm | 69 | 9/15 | 0/0.0000 | 14/468 | R 0.89/1.71; n=69 | H 22456.18/22456.18; n=1 |
| decoder-controls/matched-controls69-llm-app.json / app_common_phone_llm | 69 | 9/15 | 0/0.0000 | 14/468 | R 0.92/1.71; n=69 | H unmeasured/unmeasured; n=0 |
| resolver-controls/v3/dev / base_unhinted | 56 | 3/10 | 0/0.0000 | 25/387 | saved ASR; E2E unmeasured | C unmeasured/unmeasured; n=0 |
| resolver-controls/v3/dev / biased_asr | 56 | 6/10 | 21/0.3750 | 39/387 | saved ASR; E2E unmeasured | C unmeasured/unmeasured; n=0 |
| resolver-controls/v3/dev / biased_rich_resolver | 56 | 10/10 | 0/0.0000 | 20/387 | saved ASR; E2E unmeasured | C 1161.05/2034.83; n=53 |
| resolver-controls/v3/dev / context_rich_resolver | 56 | 10/10 | 0/0.0000 | 20/387 | saved ASR; E2E unmeasured | C 1163.10/1742.24; n=53 |
| resolver-controls/v3/test / base_unhinted | 69 | 0/15 | 0/0.0000 | 32/468 | saved ASR; E2E unmeasured | C unmeasured/unmeasured; n=0 |
| resolver-controls/v3/test / biased_asr | 69 | 15/15 | 17/0.2464 | 36/468 | saved ASR; E2E unmeasured | C unmeasured/unmeasured; n=0 |
| resolver-controls/v3/test / biased_rich_resolver | 69 | 12/15 | 10/0.1449 | 30/468 | saved ASR; E2E unmeasured | C 970.11/1364.97; n=69 |
| resolver-controls/v3/test / context_rich_resolver | 69 | 12/15 | 6/0.0870 | 22/468 | saved ASR; E2E unmeasured | C 983.83/1391.46; n=69 |

### Acoustic policy reports

| Source / cohort / pipeline | N | TermAcc | FA total/per utterance | Micro WER | Latency |
|---|---:|---:|---:|---:|---|
| fusion-acoustic/coding-dev64-constrained-v1.json / all / asr | 110 | 23/115 | 5/0.0455 | 256/921 | cached postprocess; fresh E2E unmeasured; per-row timing absent |
| fusion-acoustic/coding-dev64-constrained-v1.json / all / no_phones | 110 | 74/115 | 7/0.0636 | 184/921 | cached postprocess; fresh E2E unmeasured; per-row timing absent |
| fusion-acoustic/coding-dev64-constrained-v1.json / all / phones | 110 | 74/115 | 7/0.0636 | 184/921 | cached postprocess; fresh E2E unmeasured; per-row timing absent |
| fusion-acoustic/coding-dev64-constrained-v1.json / coding / asr | 64 | 23/115 | 5/0.0781 | 250/599 | cached postprocess; fresh E2E unmeasured; per-row timing absent |
| fusion-acoustic/coding-dev64-constrained-v1.json / coding / no_phones | 64 | 74/115 | 7/0.1094 | 178/599 | cached postprocess; fresh E2E unmeasured; per-row timing absent |
| fusion-acoustic/coding-dev64-constrained-v1.json / coding / phones | 64 | 74/115 | 7/0.1094 | 178/599 | cached postprocess; fresh E2E unmeasured; per-row timing absent |
| fusion-acoustic/coding-dev64-constrained-v1.json / controls / asr | 46 | 0/0 | 0/0.0000 | 6/322 | cached postprocess; fresh E2E unmeasured; per-row timing absent |
| fusion-acoustic/coding-dev64-constrained-v1.json / controls / no_phones | 46 | 0/0 | 0/0.0000 | 6/322 | cached postprocess; fresh E2E unmeasured; per-row timing absent |
| fusion-acoustic/coding-dev64-constrained-v1.json / controls / phones | 46 | 0/0 | 0/0.0000 | 6/322 | cached postprocess; fresh E2E unmeasured; per-row timing absent |
| fusion-acoustic/coding-heldout171-frozen-v2.json / all / asr | 171 | 22/234 | 8/0.0468 | 815/1603 | cached postprocess; fresh E2E unmeasured; per-row timing absent |
| fusion-acoustic/coding-heldout171-frozen-v2.json / all / no_phones | 171 | 129/234 | 18/0.1053 | 636/1603 | cached postprocess; fresh E2E unmeasured; per-row timing absent |
| fusion-acoustic/coding-heldout171-frozen-v2.json / all / phones | 171 | 129/234 | 18/0.1053 | 636/1603 | cached postprocess; fresh E2E unmeasured; per-row timing absent |
| fusion-acoustic/coding-heldout171-frozen-v2.json / coding / asr | 171 | 22/234 | 8/0.0468 | 815/1603 | cached postprocess; fresh E2E unmeasured; per-row timing absent |
| fusion-acoustic/coding-heldout171-frozen-v2.json / coding / no_phones | 171 | 129/234 | 18/0.1053 | 636/1603 | cached postprocess; fresh E2E unmeasured; per-row timing absent |
| fusion-acoustic/coding-heldout171-frozen-v2.json / coding / phones | 171 | 129/234 | 18/0.1053 | 636/1603 | cached postprocess; fresh E2E unmeasured; per-row timing absent |
| fusion-acoustic/coding-heldout171-frozen-v2.json / controls / asr | 0 | 0/0 | 0/unmeasured | 0/0 | cached postprocess; fresh E2E unmeasured; per-row timing absent |
| fusion-acoustic/coding-heldout171-frozen-v2.json / controls / no_phones | 0 | 0/0 | 0/unmeasured | 0/0 | cached postprocess; fresh E2E unmeasured; per-row timing absent |
| fusion-acoustic/coding-heldout171-frozen-v2.json / controls / phones | 0 | 0/0 | 0/unmeasured | 0/0 | cached postprocess; fresh E2E unmeasured; per-row timing absent |
| fusion-acoustic/controls-dev-v1.json / all / asr | 56 | 3/10 | 0/0.0000 | 11/387 | cached postprocess; fresh E2E unmeasured; per-row timing absent |
| fusion-acoustic/controls-dev-v1.json / all / no_phones | 56 | 3/10 | 0/0.0000 | 11/387 | cached postprocess; fresh E2E unmeasured; per-row timing absent |
| fusion-acoustic/controls-dev-v1.json / all / phones | 56 | 3/10 | 0/0.0000 | 11/387 | cached postprocess; fresh E2E unmeasured; per-row timing absent |
| fusion-acoustic/controls-dev-v2.json / all / asr | 56 | 3/10 | 0/0.0000 | 11/387 | cached postprocess; fresh E2E unmeasured; per-row timing absent |
| fusion-acoustic/controls-dev-v2.json / all / no_phones | 56 | 3/10 | 0/0.0000 | 11/387 | cached postprocess; fresh E2E unmeasured; per-row timing absent |
| fusion-acoustic/controls-dev-v2.json / all / phones | 56 | 3/10 | 0/0.0000 | 11/387 | cached postprocess; fresh E2E unmeasured; per-row timing absent |
| fusion-acoustic/controls-dev-v3.json / all / asr | 56 | 3/10 | 0/0.0000 | 11/387 | cached postprocess; fresh E2E unmeasured; per-row timing absent |
| fusion-acoustic/controls-dev-v3.json / all / no_phones | 56 | 3/10 | 0/0.0000 | 11/387 | cached postprocess; fresh E2E unmeasured; per-row timing absent |
| fusion-acoustic/controls-dev-v3.json / all / phones | 56 | 3/10 | 0/0.0000 | 11/387 | cached postprocess; fresh E2E unmeasured; per-row timing absent |
| fusion-acoustic/controls-test-frozen-v3.json / all / asr | 69 | 9/15 | 0/0.0000 | 14/468 | cached postprocess; fresh E2E unmeasured; per-row timing absent |
| fusion-acoustic/controls-test-frozen-v3.json / all / no_phones | 69 | 9/15 | 0/0.0000 | 14/468 | cached postprocess; fresh E2E unmeasured; per-row timing absent |
| fusion-acoustic/controls-test-frozen-v3.json / all / phones | 69 | 9/15 | 0/0.0000 | 14/468 | cached postprocess; fresh E2E unmeasured; per-row timing absent |

### Performance scope

Cached context below still runs fresh ASR; external context preparation and startup are excluded from request wall unless explicitly stated. Phase names are copied from producer artifacts.

| Source / phase | N | TermAcc | FA total/per request | Micro WER | Request p50/p95 ms; n | Including external preparation p95 ms |
|---|---:|---:|---:|---:|---|---:|
| performance-gpu/parakeet-app-pipeline-dev12.json / first_request/fresh | 1 | 1/2 | 0/0.0000 | 4/9 | 51672.95/51672.95; n=1 | 51672.95 |
| performance-gpu/parakeet-app-pipeline-dev12.json / subsequent_request/fresh | 11 | 2/16 | 8/0.7273 | 42/122 | 9203.56/10147.76; n=11 | 10147.76 |
| performance-gpu/parakeet-app-pipeline-dev12.json / subsequent_request/cached | 12 | 3/18 | 8/0.6667 | 46/131 | 7182.83/8529.43; n=12 | 9647.26 |
| performance-gpu/parakeet-session-pipeline-dev12.json / first_request/fresh | 1 | 1/2 | 0/0.0000 | 4/9 | 1697.11/1697.11; n=1 | 1697.11 |
| performance-gpu/parakeet-session-pipeline-dev12.json / subsequent_request/fresh | 11 | 2/16 | 8/0.7273 | 42/122 | 783.89/2755.56; n=11 | 2755.56 |
| performance-gpu/parakeet-session-pipeline-dev12.json / subsequent_request/cached | 12 | 3/18 | 8/0.6667 | 46/131 | 190.46/897.54; n=12 | 2728.82 |
| performance-gpu/whisper-app-pipeline-dev12.json / first_request/fresh | 1 | 1/2 | 0/0.0000 | 4/9 | 6188.60/6188.60; n=1 | 6188.60 |
| performance-gpu/whisper-app-pipeline-dev12.json / subsequent_request/fresh | 11 | 1/16 | 9/0.8182 | 43/122 | 3813.89/5529.70; n=11 | 5529.70 |
| performance-gpu/whisper-app-pipeline-dev12.json / subsequent_request/cached | 12 | 2/18 | 9/0.7500 | 47/131 | 2471.33/4465.89; n=12 | 5079.30 |
| performance-gpu/whisper-session-pipeline-dev12.json / first_request/fresh | 1 | 1/2 | 0/0.0000 | 4/9 | 2089.54/2089.54; n=1 | 2089.54 |
| performance-gpu/whisper-session-pipeline-dev12.json / subsequent_request/fresh | 11 | 1/16 | 9/0.8182 | 43/122 | 1115.41/3166.48; n=11 | 3166.48 |
| performance-gpu/whisper-session-pipeline-dev12.json / subsequent_request/cached | 12 | 2/18 | 9/0.7500 | 47/131 | 377.39/1035.48; n=12 | 2859.41 |
| performance-release/tiny-cli-smoke.json / cold_process/fresh | 2 | 1/3 | 2/1.0000 | 7/23 | 3622.71/3837.98; n=2 | unmeasured |
| performance-release/tiny-final-http-check.json / first_request/fresh | 1 | 1/2 | 1/1.0000 | 4/9 | 2926.23/2926.23; n=1 | 2926.23 |
| performance-release/tiny-final-http-check.json / subsequent_request/fresh | 1 | 0/1 | 1/1.0000 | 2/14 | 3118.58/3118.58; n=1 | 3118.58 |
| performance-release/tiny-final-http-check.json / subsequent_request/cached | 2 | 1/3 | 2/1.0000 | 6/23 | 984.65/1067.78; n=2 | 2721.49 |
| performance-release/tiny-http-smoke.json / first_request/fresh | 1 | 1/2 | 1/1.0000 | 4/9 | 2395.85/2395.85; n=1 | 2395.85 |
| performance-release/tiny-http-smoke.json / subsequent_request/fresh | 11 | 3/16 | 17/1.5455 | 42/117 | 2144.80/2995.34; n=11 | 2995.34 |
| performance-release/tiny-http-smoke.json / subsequent_request/cached | 12 | 4/18 | 18/1.5000 | 46/126 | 957.69/2618.30; n=12 | 2957.22 |
| performance-release/tiny-pipeline-session-dev12.json / first_request/fresh | 1 | 1/2 | 1/1.0000 | 4/9 | 2248.82/2248.82; n=1 | 2248.82 |
| performance-release/tiny-pipeline-session-dev12.json / subsequent_request/fresh | 11 | 5/16 | 10/0.9091 | 41/122 | 2235.25/3050.68; n=11 | 3050.68 |
| performance-release/tiny-pipeline-session-dev12.json / subsequent_request/cached | 12 | 6/18 | 11/0.9167 | 45/131 | 959.68/2232.74; n=12 | 3047.36 |
| performance-release/tiny-pipeline-session-dev12.json / subsequent_request/provided | 12 | 6/18 | 11/0.9167 | 45/131 | 1007.27/2232.83; n=12 | 3009.54 |
| performance-release/tiny-pipeline-smoke.json / first_request/fresh | 1 | 1/2 | 1/1.0000 | 4/9 | 3246.56/3246.56; n=1 | unmeasured |
| performance-release/tiny-pipeline-smoke.json / subsequent_request/fresh | 11 | 3/16 | 17/1.5455 | 44/117 | 1922.50/2830.20; n=11 | unmeasured |
| performance-release/tiny-pipeline-smoke.json / subsequent_request/cached | 12 | 4/18 | 18/1.5000 | 48/126 | 738.71/2424.86; n=12 | unmeasured |
| performance-release/tiny-pipeline-smoke.json / subsequent_request/provided | 12 | 4/18 | 18/1.5000 | 48/126 | 829.95/2371.08; n=12 | unmeasured |

### Full verified public-human cache audit

Execution is verified_exact_cache_replay. H ASR is recorded producer time; R paired wall is current measured cache/audit/postprocess shared by plain and aliases. No fresh400 inference or warm startup classification is inferred. Strict and lexical FA are distinct.

| Dataset / variant | Success/cohort | Strict targets | Lexical targets | Strict FA / lexical FA per row | Micro WER | H ASR p50/p95; n | R paired wall p50/p95; n |
|---|---:|---:|---:|---:|---:|---|---|
| librispeech-test-clean / plain | 240/240 | N/A (0 targets) | N/A (0 targets) | 0 / 0/0.00000 | 167/5560 | 919.32/2567.75; n=240 | 4.22/8.28; n=240 |
| librispeech-test-clean / aliases | 240/240 | N/A (0 targets) | N/A (0 targets) | 0 / 0/0.00000 | 167/5560 | 919.32/2567.75; n=240 | 4.22/8.28; n=240 |
| ami-technical-test / plain | 160/160 | 0/201 | 198/201 | 0 / 1/0.00625 | 276/3400 | 704.24/1643.86; n=160 | 5.89/11.00; n=160 |
| ami-technical-test / aliases | 160/160 | 0/201 | 198/201 | 0 / 1/0.00625 | 276/3400 | 704.24/1643.86; n=160 | 5.89/11.00; n=160 |

Stopped duplicate fresh diagnostic: 209 successful source records (excluded from full audit timing); cold model load 24419.37 ms, n=1; first ASR 11985.87 ms, n=1; warm ASR 852.21/2068.13 ms, n=208; warm RTF 0.12773. Shared CPU load; no full400 fresh latency inference.

### Frozen exposed model comparison

These providers see saved lexical candidates and a previously exposed TEST set. Invalid response fallback is preservation, not semantic success. C samples are original client calls with ledger IDs; no-call rows are excluded. Missing TEST reports remain absent, not zero.

| Split / model / inventory | Rows | Terms | FA total/per row | Micro WER | C p50/p95; n | Statuses |
|---|---:|---:|---:|---:|---|---|
| dev / anthropic/claude-sonnet-4.5 / biased_rich_resolver | 56 | 3/10 | 0/0.0000 | 25/387 | 7054.81/8426.41; n=53 | {"invalid_response_base_fallback": 52, "no_choices_no_call": 3, "selected": 1} |
| dev / anthropic/claude-sonnet-4.5 / context_rich_resolver | 56 | 3/10 | 0/0.0000 | 25/387 | 7009.73/8106.32; n=53 | {"invalid_response_base_fallback": 51, "no_choices_no_call": 3, "selected": 2} |
| dev / deepseek/deepseek-v3.2 / biased_rich_resolver | 56 | 8/10 | 0/0.0000 | 22/387 | 1652.35/3496.96; n=53 | {"no_choices_no_call": 3, "selected": 53} |
| dev / deepseek/deepseek-v3.2 / context_rich_resolver | 56 | 9/10 | 0/0.0000 | 21/387 | 1550.65/2711.79; n=53 | {"no_choices_no_call": 3, "selected": 53} |
| test / anthropic/claude-sonnet-4.5 / biased_rich_resolver | 69 | 0/15 | 0/0.0000 | 32/468 | 7075.14/7821.01; n=69 | {"invalid_response_base_fallback": 69} |
| test / anthropic/claude-sonnet-4.5 / context_rich_resolver | 69 | 0/15 | 0/0.0000 | 32/468 | 7162.12/8788.17; n=69 | {"invalid_response_base_fallback": 69} |
| test / deepseek/deepseek-v3.2 / biased_rich_resolver | 69 | 6/15 | 0/0.0000 | 28/468 | 1437.57/3942.29; n=69 | {"selected": 69} |
| test / deepseek/deepseek-v3.2 / context_rich_resolver | 69 | 4/15 | 0/0.0000 | 32/468 | 1421.97/3363.23; n=69 | {"selected": 69} |

### Offline Sonnet framing compatibility replay

DEV-derived framing repair reuses original responses on exposed TEST. New calls/spend are zero. Original paid-call latencies are provenance, not new latency; no current replay timing was recorded. Failed/no-call rows remain in denominators.

| Split / inventory | Rows | Terms | FA total/per utterance | Micro WER | New latency |
|---|---:|---:|---:|---:|---|
| dev / biased_rich_resolver | 56 | 7/10 | 0/0.0000 | 20/387 | unmeasured |
| dev / context_rich_resolver | 56 | 8/10 | 0/0.0000 | 19/387 | unmeasured |
| test / biased_rich_resolver | 69 | 4/15 | 1/0.0145 | 26/468 | unmeasured |
| test / context_rich_resolver | 69 | 6/15 | 2/0.0290 | 25/468 | unmeasured |

### Actual warm HTTP attempts

Only retained measured requests contribute. A partial/failed run has no fabricated result for missing requests. First model use is included in all-request wall; steady excludes that first use. Context precollection is measured separately. Current status is copied, and all metadata are fingerprinted.

| Source / status / context | Recorded success / expected | TermAcc | FA total/per utterance | Micro WER | All HTTP p50/p95; n | Steady HTTP p50/p95; n | Including precollection p95 |
|---|---:|---:|---:|---:|---|---|---:|
| parakeet-warm.json / failed / fresh | 0/12 | unmeasured | unmeasured | unmeasured | unmeasured; n=0 | unmeasured; n=0 | unmeasured |
| parakeet-warm.json / failed / cached | 0/12 | unmeasured | unmeasured | unmeasured | unmeasured; n=0 | unmeasured; n=0 | unmeasured |
| whisper-warm.json / failed / fresh | 0/12 | unmeasured | unmeasured | unmeasured | unmeasured; n=0 | unmeasured; n=0 | unmeasured |
| whisper-warm.json / failed / cached | 8/12 | 3/12 | 7/0.8750 | 30/84 | 417.64/14932.37; n=8 | 409.44/1285.26; n=7 | 22331.56 |

Steady whisper-warm.json/cached including measured precollection: 2610.71/12907.15; n=7.


## Artifact fingerprints

Missing result directories and empty directories establish no measurement. Cache/test artifacts are excluded from this compact index; producer reports preserve their original provenance. Historical `D:/runs` files remain separately named and are not promoted over newer source reports.

| Artifact | Bytes | Modified | SHA256 |
|---|---:|---|---|
| `D:/contextvoice-data/runs/baselines-real/acoustic-producer-compatibility.json` | 5636 | 2026-10-12T19:02:58+02:00 | `67617a709f53be1bf4314fa345e88fb0d2a105e3e08cd612a40c0bdefc219200` |
| `D:/contextvoice-data/runs/baselines-real/baseline-paused.json` | 228 | 2026-10-12T18:46:56+02:00 | `90031f6acf770d9e28b7a64e4e427334a9ca5950fedb0452a863096d5a082fad` |
| `D:/contextvoice-data/runs/baselines-real/coding-context-vocabulary-freeze.json` | 2994 | 2026-10-12T19:10:41+02:00 | `f1eba329418e962a3e60f16f15ee7dd1cdd1ff3306e6f7e2f231001201869c57` |
| `D:/contextvoice-data/runs/baselines-real/coding-dev4-producer-compatibility/report.json` | 12704 | 2026-10-12T19:02:30+02:00 | `fb747889427f01f6c9b37c42177ef759898532a3f9aff5bc254d539f94776db3` |
| `D:/contextvoice-data/runs/baselines-real/coding-dev4-producer-compatibility/synth-coding--acoustics.jsonl` | 21013 | 2026-10-12T19:02:30+02:00 | `2828ff7239f780826f9a6a2abc666ad1aa6ac251d44241abea29088cb08d7d12` |
| `D:/contextvoice-data/runs/baselines-real/coding-dev420-parakeet-gpu-acoustics/artifacts/dev-settings.json` | 45204 | 2026-10-12T19:37:28+02:00 | `fdcf60a50e04f3977301afb49d6cda24bea75f2f7c945da996400378a2ef2cc8` |
| `D:/contextvoice-data/runs/baselines-real/coding-dev420-parakeet-gpu-acoustics/report.json` | 51721 | 2026-10-12T19:48:26+02:00 | `0af28f6e684c4ab45490881c8b44f90bdef77b8fef022852bb88011c20905041` |
| `D:/contextvoice-data/runs/baselines-real/coding-dev420-parakeet-gpu-acoustics/synth-coding--acoustics.jsonl` | 2126939 | 2026-10-12T19:48:25+02:00 | `8fb822b5db6834c9a03bdb0b36e42266d66296cb2e00a410f25470eb96a6dcfb` |
| `D:/contextvoice-data/runs/baselines-real/coding-dev64/synth-coding/audit.json` | 1917 | 2026-10-12T18:51:25+02:00 | `8a7a6cbf26f53c5bd04961174cc7aa30606de405b7069da0248f51f0ea724583` |
| `D:/contextvoice-data/runs/baselines-real/coding-dev64/synth-coding/bindings.jsonl` | 288240 | 2026-10-12T18:51:25+02:00 | `31cae0519e0a8bba449ed26488792941adb69b9407450c00dd17e37f80ac8002` |
| `D:/contextvoice-data/runs/baselines-real/coding-dev64/synth-coding/build.json` | 1617 | 2026-10-12T18:51:25+02:00 | `abfd6d2d1dacad6891cc3d19d577caeb7144bcbd36743ebeb85251cb907da45c` |
| `D:/contextvoice-data/runs/baselines-real/coding-dev64/synth-coding/cohort-policy.json` | 3256 | 2026-10-12T18:51:25+02:00 | `ac53edafe4fac0feaa840f9bc44eff0ff0cb0b7e7b4cffe7b1959149e89c2613` |
| `D:/contextvoice-data/runs/baselines-real/coding-dev64/synth-coding/fingerprints.json` | 127779 | 2026-10-12T18:51:25+02:00 | `96f32e7a1aa1e351bf9136f19240f96f3aa408675fe138e8312f10e4a859568d` |
| `D:/contextvoice-data/runs/baselines-real/coding-dev64/synth-coding/freeze.json` | 8314 | 2026-10-12T18:51:25+02:00 | `db53e38d4a5e16f089446bb24587117057e2125443858e81e05b8eca4df66d0b` |
| `D:/contextvoice-data/runs/baselines-real/coding-dev64/synth-coding/manifest.jsonl` | 23809 | 2026-10-12T18:51:23+02:00 | `e9b43fd8056a02f9f9d813804cdd2f90b5cd76924a7f068434fbcb6890c2c68f` |
| `D:/contextvoice-data/runs/baselines-real/coding-dev64/synth-coding/provenance.json` | 5185 | 2026-10-12T18:51:25+02:00 | `606d302eb437d8570ff67fd67d61d3351841a32a18d92fa8abacf73e8c42bd37` |
| `D:/contextvoice-data/runs/baselines-real/coding-dev64-acoustic-ready.json` | 112611 | 2026-10-12T18:56:32+02:00 | `45f58751ebb3db2a5e556ab383bcd069eeec4c1a4d87335f75975295135c09b2` |
| `D:/contextvoice-data/runs/baselines-real/coding-dev64-gpu-acoustics/report.json` | 16814 | 2026-10-12T18:56:01+02:00 | `13876cabf061f3d0db1bdc6396fdbd80433c3e224415b2d1d0f99ae861947fd8` |
| `D:/contextvoice-data/runs/baselines-real/coding-dev64-gpu-acoustics/synth-coding--acoustics.jsonl` | 314585 | 2026-10-12T18:56:00+02:00 | `d80852310ef665b9d046f8f661dfedc20f8411f63529679c632c9baa6c7afaf0` |
| `D:/contextvoice-data/runs/baselines-real/coding-heldout171-acoustic-ready.json` | 292509 | 2026-10-12T19:26:50+02:00 | `f196c0543ab9499494e4cec7d3c4ae18140af36b4b297d5a56d6453949a1a4e7` |
| `D:/contextvoice-data/runs/baselines-real/coding-heldout171-gpu-acoustics/artifacts/dev-settings.json` | 45206 | 2026-10-12T19:12:45+02:00 | `d1e1a62b8b92d29ccf40ddd7ab6acf4ed8ec1caefd46ba9686d183c34c746a7a` |
| `D:/contextvoice-data/runs/baselines-real/coding-heldout171-gpu-acoustics/report.json` | 30894 | 2026-10-12T19:24:53+02:00 | `30614a3d1cf6592d9b086ef9025fdde0ba8fa232fa86045b3cb248830dc220c5` |
| `D:/contextvoice-data/runs/baselines-real/coding-heldout171-gpu-acoustics/synth-coding--acoustics.jsonl` | 903546 | 2026-10-12T19:24:52+02:00 | `43760f603d2682d06d58cee5320a9eed72a046853247ef9032a224efd3503b4e` |
| `D:/contextvoice-data/runs/baselines-real/coding-heldout171-parakeet-gpu-acoustics/artifacts/dev-settings.json` | 45204 | 2026-10-12T19:52:46+02:00 | `fdcf60a50e04f3977301afb49d6cda24bea75f2f7c945da996400378a2ef2cc8` |
| `D:/contextvoice-data/runs/baselines-real/coding-heldout171-parakeet-gpu-acoustics/report.json` | 30151 | 2026-10-12T19:54:29+02:00 | `2318143736d2a96637b612d56f4b4c7ad109c60d55fde270ea7c5478c435348d` |
| `D:/contextvoice-data/runs/baselines-real/coding-heldout171-parakeet-gpu-acoustics/synth-coding--acoustics.jsonl` | 910571 | 2026-10-12T19:54:29+02:00 | `b442d2167990fe61d4b14a975c18418be17f776968846d93cfde90199004e00e` |
| `D:/contextvoice-data/runs/baselines-real/coding-pinned-producer-protocol.json` | 5056 | 2026-10-12T19:09:40+02:00 | `e01d8332532a2436663808a10af8519288db610eeb039c252b56fa35224374ca` |
| `D:/contextvoice-data/runs/baselines-real/controls-dev-acoustic-ready.json` | 15291 | 2026-10-12T18:26:24+02:00 | `1b513eabad2a51ce89668a1df95d2dcad5f78047d6cf2326c1abf17e5c336959` |
| `D:/contextvoice-data/runs/baselines-real/controls-dev-clean/coding-controls-project/context_catalog.json` | 6678 | 2026-10-12T18:16:31+02:00 | `3efe513cd512c1bf15420a350917f77540bbada2537790d2360f0ecba5bc7815` |
| `D:/contextvoice-data/runs/baselines-real/controls-dev-clean/coding-controls-project/freeze.json` | 7539 | 2026-10-12T18:16:31+02:00 | `1eea361a3483a4d4950c75e095b7f44eff8d7765bbb6f8e2cb6a91d9936d955e` |
| `D:/contextvoice-data/runs/baselines-real/controls-dev-clean/coding-controls-project/manifest.jsonl` | 17582 | 2026-10-12T18:16:29+02:00 | `fd84d91431d69ddd3e0e3bac8f7aabf6f30e78194095d2d2556a72ff7dff4465` |
| `D:/contextvoice-data/runs/baselines-real/controls-dev-clean/coding-controls-project/metadata.jsonl` | 145580 | 2026-10-12T18:16:31+02:00 | `96dfc2c1159f71a1b7f68454ff115f2bc384405b0dce1617269f508d8ba1dcdc` |
| `D:/contextvoice-data/runs/baselines-real/controls-dev-clean/coding-controls-project/provenance.json` | 2559 | 2026-10-12T18:16:31+02:00 | `b62b50c189b3efed35eaa054cd144b1576f2bbe6104762b00ad220601d80e0d7` |
| `D:/contextvoice-data/runs/baselines-real/controls-dev-clean/coding-controls-project/summary.json` | 701 | 2026-10-12T18:16:31+02:00 | `2e4cffc1b07870d2936a1e0b37df1b5415d686eaa08a6d77d13c2cd16384a313` |
| `D:/contextvoice-data/runs/baselines-real/controls-dev-completion.json` | 29473 | 2026-10-12T18:37:45+02:00 | `d3bfff1ddc3124ea01a3269411ae9c683c60fbe26551eb5f3f1a2101d696ea65` |
| `D:/contextvoice-data/runs/baselines-real/controls-dev-first-gpu16/coding-controls-project--fusion.jsonl` | 50291 | 2026-10-12T18:18:22+02:00 | `3087510c5ac270b50a5578602eec47a47da21dbf8459f7083902deb4b8fd58f4` |
| `D:/contextvoice-data/runs/baselines-real/controls-dev-first-gpu16/coding-controls-project--plain.jsonl` | 44459 | 2026-10-12T18:17:58+02:00 | `3d572e86937f3a455e87f0df4cf67ca7f6f0c38b8dfaa9069833de8ec558603a` |
| `D:/contextvoice-data/runs/baselines-real/controls-dev-first-gpu16/report.json` | 20653 | 2026-10-12T18:18:22+02:00 | `beba4492641a01b3f13fd8d038f71255df71b69dd10ccfade6bdf326a8197101` |
| `D:/contextvoice-data/runs/baselines-real/controls-dev-gpu56/coding-controls-project--aliases.jsonl` | 155059 | 2026-10-12T18:24:42+02:00 | `9c30fa172d66ea11d0f7e57f9665c5371de1a0f878da7b175f0248062058f61c` |
| `D:/contextvoice-data/runs/baselines-real/controls-dev-gpu56/coding-controls-project--fusion.jsonl` | 174728 | 2026-10-12T18:25:32+02:00 | `c919788f6a480f47d870f43624b92e0872ba7ea2e0c05af8a1908ab45f8d845d` |
| `D:/contextvoice-data/runs/baselines-real/controls-dev-gpu56/coding-controls-project--plain.jsonl` | 154525 | 2026-10-12T18:24:32+02:00 | `11a48f4660f9a1ca9294aa43fb9f9b6755a5378774859841e62735d855b9b327` |
| `D:/contextvoice-data/runs/baselines-real/controls-dev-gpu56/report.json` | 37252 | 2026-10-12T18:25:32+02:00 | `1e185f1986e869cc3d220d8b6093f24f69b59c371d5faf8174d381bb36648d1b` |
| `D:/contextvoice-data/runs/baselines-real/controls-dev-no-exact-phonetic/coding-controls-project--fusion.jsonl` | 173742 | 2026-10-12T18:29:13+02:00 | `0cd20182c73b1f37428597c80e144065887bc79395da0e1536115b4bc09443c9` |
| `D:/contextvoice-data/runs/baselines-real/controls-dev-no-exact-phonetic/report.json` | 14223 | 2026-10-12T18:29:13+02:00 | `6077e83835cc6a969893052c1a06cf438fe926abc07791b6d2424ccbd0bece3e` |
| `D:/contextvoice-data/runs/baselines-real/controls-test-acoustic-ready.json` | 128819 | 2026-10-12T18:55:09+02:00 | `50069e582da97616b3e7a1c8061a9bfe3ba3a6cc4fb1b51eb60e2fab861b61ac` |
| `D:/contextvoice-data/runs/baselines-real/controls-test-clean/coding-controls-project/context_catalog.json` | 6678 | 2026-10-12T18:49:24+02:00 | `3efe513cd512c1bf15420a350917f77540bbada2537790d2360f0ecba5bc7815` |
| `D:/contextvoice-data/runs/baselines-real/controls-test-clean/coding-controls-project/freeze.json` | 9103 | 2026-10-12T18:49:24+02:00 | `4b79c2af68354250c0ac8794b28d4262c60c28016f5eaae29159ba7dc6ec6a27` |
| `D:/contextvoice-data/runs/baselines-real/controls-test-clean/coding-controls-project/manifest.jsonl` | 22103 | 2026-10-12T18:49:23+02:00 | `bb9228a1524cac432797fda3128b994d6a536dd12c84d32021431bf1e46867c2` |
| `D:/contextvoice-data/runs/baselines-real/controls-test-clean/coding-controls-project/metadata.jsonl` | 145580 | 2026-10-12T18:49:23+02:00 | `96dfc2c1159f71a1b7f68454ff115f2bc384405b0dce1617269f508d8ba1dcdc` |
| `D:/contextvoice-data/runs/baselines-real/controls-test-clean/coding-controls-project/provenance.json` | 2559 | 2026-10-12T18:49:23+02:00 | `b62b50c189b3efed35eaa054cd144b1576f2bbe6104762b00ad220601d80e0d7` |
| `D:/contextvoice-data/runs/baselines-real/controls-test-clean/coding-controls-project/summary.json` | 701 | 2026-10-12T18:49:23+02:00 | `2e4cffc1b07870d2936a1e0b37df1b5415d686eaa08a6d77d13c2cd16384a313` |
| `D:/contextvoice-data/runs/baselines-real/controls-test-completion.json` | 128819 | 2026-10-12T18:55:09+02:00 | `50069e582da97616b3e7a1c8061a9bfe3ba3a6cc4fb1b51eb60e2fab861b61ac` |
| `D:/contextvoice-data/runs/baselines-real/controls-test-frozen/coding-controls-project/context_catalog.json` | 6678 | 2026-10-12T18:37:46+02:00 | `3efe513cd512c1bf15420a350917f77540bbada2537790d2360f0ecba5bc7815` |
| `D:/contextvoice-data/runs/baselines-real/controls-test-frozen/coding-controls-project/freeze.json` | 17231 | 2026-10-12T18:37:46+02:00 | `ff0afc2dac7975241d07eeea0bda1a99f240259f18a96e10f97a889fc8c084a8` |
| `D:/contextvoice-data/runs/baselines-real/controls-test-frozen/coding-controls-project/manifest.jsonl` | 44206 | 2026-10-12T18:37:45+02:00 | `a81b90f8993f8a7c3a5d0c8194a36e40cc473458b11eb37e0cccd2c9f4882872` |
| `D:/contextvoice-data/runs/baselines-real/controls-test-frozen/coding-controls-project/metadata.jsonl` | 145580 | 2026-10-12T18:37:46+02:00 | `96dfc2c1159f71a1b7f68454ff115f2bc384405b0dce1617269f508d8ba1dcdc` |
| `D:/contextvoice-data/runs/baselines-real/controls-test-frozen/coding-controls-project/provenance.json` | 2559 | 2026-10-12T18:37:46+02:00 | `b62b50c189b3efed35eaa054cd144b1576f2bbe6104762b00ad220601d80e0d7` |
| `D:/contextvoice-data/runs/baselines-real/controls-test-frozen/coding-controls-project/summary.json` | 701 | 2026-10-12T18:37:46+02:00 | `2e4cffc1b07870d2936a1e0b37df1b5415d686eaa08a6d77d13c2cd16384a313` |
| `D:/contextvoice-data/runs/baselines-real/controls-test-gpu69-acoustics/coding-controls-project--acoustics.jsonl` | 215747 | 2026-10-12T18:54:07+02:00 | `5be429598722845f78c6cffe533897ca701976c617a7faec9c16931f661e02b2` |
| `D:/contextvoice-data/runs/baselines-real/controls-test-gpu69-acoustics/report.json` | 20076 | 2026-10-12T18:54:08+02:00 | `0d439f4cf316abe2835dd2dfe1599964b47691f80677f516c1968dfee11ac67c` |
| `D:/contextvoice-data/runs/baselines-real/controls-test-producer-protocol.json` | 4960 | 2026-10-12T18:49:24+02:00 | `d2363dd84fe30a7c02bb989b7339cab76508ca5508a990c3177b134142946065` |
| `D:/contextvoice-data/runs/baselines-real/dev-settings.json` | 1881 | 2026-10-12T17:59:14+02:00 | `642984698360fa9197a7a90cde1896b813c5b0d1e8af6a4d5038164d17e6c1b1` |
| `D:/contextvoice-data/runs/baselines-real/first-gpu-batch-complete.json` | 5026 | 2026-10-12T18:19:58+02:00 | `1c351ae3e10dbca557f5ecbd3a53e7d26f526ac8e4251ee67b15311999d779ee` |
| `D:/contextvoice-data/runs/baselines-real/freeze-controls/coding-controls-homophones/context_catalog.json` | 6678 | 2026-10-12T17:33:25+02:00 | `3efe513cd512c1bf15420a350917f77540bbada2537790d2360f0ecba5bc7815` |
| `D:/contextvoice-data/runs/baselines-real/freeze-controls/coding-controls-homophones/freeze.json` | 30360 | 2026-10-12T17:33:26+02:00 | `28dd05cb30146798edb1c189e1e298fb5d434ca192dcbbed2d11a20156578cf3` |
| `D:/contextvoice-data/runs/baselines-real/freeze-controls/coding-controls-homophones/manifest.jsonl` | 80120 | 2026-10-12T17:33:24+02:00 | `6fdb7ddd2805b99bdf12419d7192edf0f8731f0318696afddac6ebd89976e7f2` |
| `D:/contextvoice-data/runs/baselines-real/freeze-controls/coding-controls-homophones/metadata.jsonl` | 145580 | 2026-10-12T17:33:25+02:00 | `96dfc2c1159f71a1b7f68454ff115f2bc384405b0dce1617269f508d8ba1dcdc` |
| `D:/contextvoice-data/runs/baselines-real/freeze-controls/coding-controls-homophones/provenance.json` | 2559 | 2026-10-12T17:33:25+02:00 | `b62b50c189b3efed35eaa054cd144b1576f2bbe6104762b00ad220601d80e0d7` |
| `D:/contextvoice-data/runs/baselines-real/freeze-controls/coding-controls-homophones/summary.json` | 701 | 2026-10-12T17:33:25+02:00 | `2e4cffc1b07870d2936a1e0b37df1b5415d686eaa08a6d77d13c2cd16384a313` |
| `D:/contextvoice-data/runs/baselines-real/freeze-controls/coding-controls-none/context_catalog.json` | 6678 | 2026-10-12T17:33:20+02:00 | `3efe513cd512c1bf15420a350917f77540bbada2537790d2360f0ecba5bc7815` |
| `D:/contextvoice-data/runs/baselines-real/freeze-controls/coding-controls-none/freeze.json` | 30354 | 2026-10-12T17:33:21+02:00 | `faba918bdebfe0ba1d4788db80a3917db818abdfb7d79b090ddb2d41d8f41edb` |
| `D:/contextvoice-data/runs/baselines-real/freeze-controls/coding-controls-none/manifest.jsonl` | 78620 | 2026-10-12T17:33:13+02:00 | `6b15938337c167328972674e1c54fbb985e7c8ceb351a66b6530f04c1d6bb189` |
| `D:/contextvoice-data/runs/baselines-real/freeze-controls/coding-controls-none/metadata.jsonl` | 145580 | 2026-10-12T17:33:20+02:00 | `96dfc2c1159f71a1b7f68454ff115f2bc384405b0dce1617269f508d8ba1dcdc` |
| `D:/contextvoice-data/runs/baselines-real/freeze-controls/coding-controls-none/provenance.json` | 2559 | 2026-10-12T17:33:20+02:00 | `b62b50c189b3efed35eaa054cd144b1576f2bbe6104762b00ad220601d80e0d7` |
| `D:/contextvoice-data/runs/baselines-real/freeze-controls/coding-controls-none/summary.json` | 701 | 2026-10-12T17:33:20+02:00 | `2e4cffc1b07870d2936a1e0b37df1b5415d686eaa08a6d77d13c2cd16384a313` |
| `D:/contextvoice-data/runs/baselines-real/freeze-controls/coding-controls-project/context_catalog.json` | 6678 | 2026-10-12T17:33:23+02:00 | `3efe513cd512c1bf15420a350917f77540bbada2537790d2360f0ecba5bc7815` |
| `D:/contextvoice-data/runs/baselines-real/freeze-controls/coding-controls-project/freeze.json` | 30357 | 2026-10-12T17:33:24+02:00 | `42514d3203a1e71b6c26dc713bf774b199499361bb79ff280ec83a60d3afa9bc` |
| `D:/contextvoice-data/runs/baselines-real/freeze-controls/coding-controls-project/manifest.jsonl` | 79370 | 2026-10-12T17:33:22+02:00 | `a7a193cf8158970339c98c29e48a2d3717ac91ba5a460024bf800c9c2ab25a25` |
| `D:/contextvoice-data/runs/baselines-real/freeze-controls/coding-controls-project/metadata.jsonl` | 145580 | 2026-10-12T17:33:23+02:00 | `96dfc2c1159f71a1b7f68454ff115f2bc384405b0dce1617269f508d8ba1dcdc` |
| `D:/contextvoice-data/runs/baselines-real/freeze-controls/coding-controls-project/provenance.json` | 2559 | 2026-10-12T17:33:23+02:00 | `b62b50c189b3efed35eaa054cd144b1576f2bbe6104762b00ad220601d80e0d7` |
| `D:/contextvoice-data/runs/baselines-real/freeze-controls/coding-controls-project/summary.json` | 701 | 2026-10-12T17:33:23+02:00 | `2e4cffc1b07870d2936a1e0b37df1b5415d686eaa08a6d77d13c2cd16384a313` |
| `D:/contextvoice-data/runs/baselines-real/freeze-controls/coding-controls-unrelated/context_catalog.json` | 6678 | 2026-10-12T17:33:22+02:00 | `3efe513cd512c1bf15420a350917f77540bbada2537790d2360f0ecba5bc7815` |
| `D:/contextvoice-data/runs/baselines-real/freeze-controls/coding-controls-unrelated/freeze.json` | 30359 | 2026-10-12T17:33:22+02:00 | `199e941b431b9c659bb17a92e905ad96d021032138f6edbf07398b877658843b` |
| `D:/contextvoice-data/runs/baselines-real/freeze-controls/coding-controls-unrelated/manifest.jsonl` | 79870 | 2026-10-12T17:33:21+02:00 | `2784cf269f1a093bcb4a2d9582e53d64ba2f8fd95298c82b388f20ef52881a82` |
| `D:/contextvoice-data/runs/baselines-real/freeze-controls/coding-controls-unrelated/metadata.jsonl` | 145580 | 2026-10-12T17:33:21+02:00 | `96dfc2c1159f71a1b7f68454ff115f2bc384405b0dce1617269f508d8ba1dcdc` |
| `D:/contextvoice-data/runs/baselines-real/freeze-controls/coding-controls-unrelated/provenance.json` | 2559 | 2026-10-12T17:33:21+02:00 | `b62b50c189b3efed35eaa054cd144b1576f2bbe6104762b00ad220601d80e0d7` |
| `D:/contextvoice-data/runs/baselines-real/freeze-controls/coding-controls-unrelated/summary.json` | 701 | 2026-10-12T17:33:22+02:00 | `2e4cffc1b07870d2936a1e0b37df1b5415d686eaa08a6d77d13c2cd16384a313` |
| `D:/contextvoice-data/runs/baselines-real/freeze-production/synth-coding-production/bindings.jsonl` | 330840 | 2026-10-12T18:16:33+02:00 | `d2e39541e9832c4f5261680a5c9cdd2cd705bed426c5fc1a58502d3408a2d1d5` |
| `D:/contextvoice-data/runs/baselines-real/freeze-production/synth-coding-production/experiment-policy.json` | 5940 | 2026-10-12T18:16:33+02:00 | `ef6e379b307ce7e7928520d8fd635b64fed00cfe9d2912c834fe2bddb03f46be` |
| `D:/contextvoice-data/runs/baselines-real/freeze-production/synth-coding-production/fingerprints.json` | 63778 | 2026-10-12T18:16:33+02:00 | `6cf61e94f3b7c77b4f1a8d129ed0108f64fb62d064d78fc8c6c8d40acd70ebc3` |
| `D:/contextvoice-data/runs/baselines-real/freeze-production/synth-coding-production/freeze.json` | 64199 | 2026-10-12T18:16:34+02:00 | `ec91d000c191233c5798393e0860d0b85a028f75b5b31622d257c181b36d4318` |
| `D:/contextvoice-data/runs/baselines-real/freeze-production/synth-coding-production/hint-transport.json` | 48400 | 2026-10-12T18:16:33+02:00 | `4890584e51086667b54ecebcdd3c2b1926f0f2815e11083aeb469ffd2d7ceec5` |
| `D:/contextvoice-data/runs/baselines-real/freeze-production/synth-coding-production/manifest.jsonl` | 225644 | 2026-10-12T18:16:31+02:00 | `20513913139e37001bd2be92efa020168636ba518ca1e3431f187dbca641460d` |
| `D:/contextvoice-data/runs/baselines-real/freeze-production/synth-coding-production/provenance.json` | 5962 | 2026-10-12T18:16:32+02:00 | `303ccc3dcbf4fb9173038a398cd08ed121e82eb28c328cfbd4ff8d29dad1d39c` |
| `D:/contextvoice-data/runs/baselines-real/freeze-wave1/ami-technical-test/freeze.json` | 21298 | 2026-10-12T17:16:55+02:00 | `f3b7609d85bdeb24afd86e9c99c1c4ed3d87da2b2177e20571a3dafcd6a5722b` |
| `D:/contextvoice-data/runs/baselines-real/freeze-wave1/ami-technical-test/manifest.jsonl` | 61205 | 2026-10-12T17:16:54+02:00 | `3eee0c99747dd4c42e342884fd16daa78164b532a279e0c4d586a381b5187f04` |
| `D:/contextvoice-data/runs/baselines-real/freeze-wave1/ami-technical-test/provenance.json` | 1588 | 2026-10-12T17:16:54+02:00 | `7dcf02aecadf61ca4e93872b6eb4bc14db5ac22682293ac65105cdd4c0c29b28` |
| `D:/contextvoice-data/runs/baselines-real/freeze-wave1/ami-technical-test/records.jsonl` | 80067 | 2026-10-12T17:16:54+02:00 | `e27bf47bff4e8e54e2ed610fe442ca217533dc892600154249d5961244ef0138` |
| `D:/contextvoice-data/runs/baselines-real/freeze-wave1/contextasr-english/freeze.json` | 27913 | 2026-10-12T17:16:58+02:00 | `83a27bde0347c35f02831879ba4d18ce6b0da3595dd53b1e1d0233d9fa2f40da` |
| `D:/contextvoice-data/runs/baselines-real/freeze-wave1/contextasr-english/manifest.jsonl` | 127427 | 2026-10-12T17:16:55+02:00 | `d6c86e039d6329cd8cc735421f48daee332c26e0e36bcbf3be569eb479b066fc` |
| `D:/contextvoice-data/runs/baselines-real/freeze-wave1/contextasr-english/provenance.json` | 1404 | 2026-10-12T17:16:57+02:00 | `866b8d5f13d27f0100eef52525e249db5f805ce557d03dfca9228b81d0f4212c` |
| `D:/contextvoice-data/runs/baselines-real/freeze-wave1/contextasr-english/records.jsonl` | 135721 | 2026-10-12T17:16:57+02:00 | `2220c041569692ad9fc2fefc8449c4b281fe86aaa42e9a18b9bb8ad640c54f72` |
| `D:/contextvoice-data/runs/baselines-real/freeze-wave1/hearincontext-english/freeze.json` | 49596 | 2026-10-12T17:17:02+02:00 | `818e973732fe44c49f26cfd2043b3318659f1bf185037d2a9541d815caca14d4` |
| `D:/contextvoice-data/runs/baselines-real/freeze-wave1/hearincontext-english/manifest.jsonl` | 111054 | 2026-10-12T17:16:58+02:00 | `130680d36cd9d26c43e2f0ff51528ef65a9d67b79ea496e837661ab2300b98df` |
| `D:/contextvoice-data/runs/baselines-real/freeze-wave1/hearincontext-english/provenance.json` | 1390 | 2026-10-12T17:17:00+02:00 | `6fb4398d6c59835ae88733484e8fd82e4ebe954c8654c4c7b3d3a73d6b7ef8e4` |
| `D:/contextvoice-data/runs/baselines-real/freeze-wave1/hearincontext-english/records.jsonl` | 796556 | 2026-10-12T17:17:00+02:00 | `e8ab4758dba0a1b41f2742e4d4a0759cee3d1e76e1209763acd68c350ee3832c` |
| `D:/contextvoice-data/runs/baselines-real/freeze-wave1/librispeech-test-clean/freeze.json` | 26596 | 2026-10-12T17:16:54+02:00 | `96f1d2dc1d1e9d1cb8da341b9cedb2ac21f1d5547ea8044d077e2042620f891e` |
| `D:/contextvoice-data/runs/baselines-real/freeze-wave1/librispeech-test-clean/manifest.jsonl` | 82338 | 2026-10-12T17:16:51+02:00 | `b8a371f65b832a65b06ffec63ca36dc8b90aa250e8eb0ec50a893d77ca25112a` |
| `D:/contextvoice-data/runs/baselines-real/freeze-wave1/librispeech-test-clean/provenance.json` | 1009 | 2026-10-12T17:16:53+02:00 | `3db1807cb96ae23ed260bd7c47f302bbd2ca1ecdd35d47c6ab8b04c841282ed9` |
| `D:/contextvoice-data/runs/baselines-real/freeze-wave1/librispeech-test-clean/records.jsonl` | 47810 | 2026-10-12T17:16:53+02:00 | `ac6fc7c86e9bb732ff74856a54d131a628aee3c3e0ac5858594c3752ef911fd4` |
| `D:/contextvoice-data/runs/baselines-real/freeze-wave1/synth-coding/build.json` | 1617 | 2026-10-12T17:16:51+02:00 | `abfd6d2d1dacad6891cc3d19d577caeb7144bcbd36743ebeb85251cb907da45c` |
| `D:/contextvoice-data/runs/baselines-real/freeze-wave1/synth-coding/freeze.json` | 26654 | 2026-10-12T17:16:51+02:00 | `9582699d133f761ae363ceb826ba74c2ed820af86b07d3eea56078816cc6b2f5` |
| `D:/contextvoice-data/runs/baselines-real/freeze-wave1/synth-coding/manifest.jsonl` | 93104 | 2026-10-12T17:16:43+02:00 | `a28bee83eefc5d36718e872642f88d5bdf4c411bd0591bf4d023ee8061b2d248` |
| `D:/contextvoice-data/runs/baselines-real/freeze-wave1/synth-coding/provenance.json` | 5185 | 2026-10-12T17:16:50+02:00 | `606d302eb437d8570ff67fd67d61d3351841a32a18d92fa8abacf73e8c42bd37` |
| `D:/contextvoice-data/runs/baselines-real/freeze-wave1/synth-coding-pilot/audit.json` | 1367 | 2026-10-12T17:16:43+02:00 | `e386774129b5e8fb82d2ae9c11da2ad8a44aafd5009dcdfbc77b6121f5ad93ae` |
| `D:/contextvoice-data/runs/baselines-real/freeze-wave1/synth-coding-pilot/build.json` | 1592 | 2026-10-12T17:16:43+02:00 | `252564a5286d78c8149d3877b15d8197ed613812181a06ddf750e8352fee7df1` |
| `D:/contextvoice-data/runs/baselines-real/freeze-wave1/synth-coding-pilot/freeze.json` | 4778 | 2026-10-12T17:16:43+02:00 | `ef8064526204e9cb1f7d147654e5cc1669e5f571b3109d2246e7e3e7a9da38f3` |
| `D:/contextvoice-data/runs/baselines-real/freeze-wave1/synth-coding-pilot/manifest.jsonl` | 11844 | 2026-10-12T17:16:42+02:00 | `00ee2a04558eefa00f2b302ffe927c637c856212315aa91e10143e935345b0f0` |
| `D:/contextvoice-data/runs/baselines-real/freeze-wave1/synth-coding-pilot/provenance.json` | 5185 | 2026-10-12T17:16:43+02:00 | `606d302eb437d8570ff67fd67d61d3351841a32a18d92fa8abacf73e8c42bd37` |
| `D:/contextvoice-data/runs/baselines-real/freeze-wave2-full/synth-coding/audit.json` | 1917 | 2026-10-12T17:38:33+02:00 | `8a7a6cbf26f53c5bd04961174cc7aa30606de405b7069da0248f51f0ea724583` |
| `D:/contextvoice-data/runs/baselines-real/freeze-wave2-full/synth-coding/bindings.jsonl` | 288240 | 2026-10-12T17:38:33+02:00 | `31cae0519e0a8bba449ed26488792941adb69b9407450c00dd17e37f80ac8002` |
| `D:/contextvoice-data/runs/baselines-real/freeze-wave2-full/synth-coding/build.json` | 1617 | 2026-10-12T17:38:33+02:00 | `abfd6d2d1dacad6891cc3d19d577caeb7144bcbd36743ebeb85251cb907da45c` |
| `D:/contextvoice-data/runs/baselines-real/freeze-wave2-full/synth-coding/fingerprints.json` | 127779 | 2026-10-12T17:38:33+02:00 | `96f32e7a1aa1e351bf9136f19240f96f3aa408675fe138e8312f10e4a859568d` |
| `D:/contextvoice-data/runs/baselines-real/freeze-wave2-full/synth-coding/freeze.json` | 64167 | 2026-10-12T17:38:35+02:00 | `f3ed0778fe5bb67e2b2740cbdf0afb9ef0468f208d03a8d45d22ad880c94754e` |
| `D:/contextvoice-data/runs/baselines-real/freeze-wave2-full/synth-coding/manifest.jsonl` | 225644 | 2026-10-12T17:38:31+02:00 | `20513913139e37001bd2be92efa020168636ba518ca1e3431f187dbca641460d` |
| `D:/contextvoice-data/runs/baselines-real/freeze-wave2-full/synth-coding/provenance.json` | 5185 | 2026-10-12T17:38:33+02:00 | `606d302eb437d8570ff67fd67d61d3351841a32a18d92fa8abacf73e8c42bd37` |
| `D:/contextvoice-data/runs/baselines-real/full-heldout-all-dev-eligibility.json` | 490 | 2026-10-12T19:49:32+02:00 | `53e827fdadbdc63d7d6ab821f12d7e8b716367d321e181bec8b92eb90e4b4447` |
| `D:/contextvoice-data/runs/baselines-real/full-heldout-eligibility.json` | 4841 | 2026-10-12T19:10:41+02:00 | `13a921aaa2e153f53f52af0a6aae205002133e3d7b119855f5bd8eda52f73f72` |
| `D:/contextvoice-data/runs/baselines-real/hear-parakeet-cpu/companion-paired.json` | 1145067 | 2026-10-12T17:57:36+02:00 | `aba3dfa09a66fab1fe5e55177a9a6e2c9717c8ff2f1bbaead2e0d3954a511309` |
| `D:/contextvoice-data/runs/baselines-real/hear-parakeet-cpu/hearincontext-english--aliases.jsonl` | 818423 | 2026-10-12T17:51:16+02:00 | `1f587e3ea0329ff5eacbaadfd29b93875c2fedc1e10dc496ede2aefa499eade8` |
| `D:/contextvoice-data/runs/baselines-real/hear-parakeet-cpu/hearincontext-english--plain.jsonl` | 809499 | 2026-10-12T17:51:08+02:00 | `c3ab65a3a37ecfa2cfc496dbe6c3828afebe0799c8dc6f6f6434806875cd3493` |
| `D:/contextvoice-data/runs/baselines-real/hear-parakeet-cpu/report.json` | 36668 | 2026-10-12T17:51:16+02:00 | `013e530b2b7d101511169cf693abcc15e08b0892861aeaeb7b168da09682db53` |
| `D:/contextvoice-data/runs/baselines-real/holdout-production/synth-coding-production/bindings.jsonl` | 330840 | 2026-10-12T18:16:35+02:00 | `d2e39541e9832c4f5261680a5c9cdd2cd705bed426c5fc1a58502d3408a2d1d5` |
| `D:/contextvoice-data/runs/baselines-real/holdout-production/synth-coding-production/experiment-policy.json` | 5940 | 2026-10-12T18:16:35+02:00 | `ef6e379b307ce7e7928520d8fd635b64fed00cfe9d2912c834fe2bddb03f46be` |
| `D:/contextvoice-data/runs/baselines-real/holdout-production/synth-coding-production/fingerprints.json` | 63778 | 2026-10-12T18:16:35+02:00 | `6cf61e94f3b7c77b4f1a8d129ed0108f64fb62d064d78fc8c6c8d40acd70ebc3` |
| `D:/contextvoice-data/runs/baselines-real/holdout-production/synth-coding-production/freeze.json` | 18892 | 2026-10-12T18:16:35+02:00 | `350215ca233c32934675b3ce01d1e07c8854b1e6f1f6dc9677c4978af4422324` |
| `D:/contextvoice-data/runs/baselines-real/holdout-production/synth-coding-production/hint-transport.json` | 48400 | 2026-10-12T18:16:35+02:00 | `4890584e51086667b54ecebcdd3c2b1926f0f2815e11083aeb469ffd2d7ceec5` |
| `D:/contextvoice-data/runs/baselines-real/holdout-production/synth-coding-production/manifest.jsonl` | 63083 | 2026-10-12T18:16:34+02:00 | `ac84d9467c7ae71fb910a1d6f446bd7c0a46e7d4c74eb3f8bbf2fac4068ecfc1` |
| `D:/contextvoice-data/runs/baselines-real/holdout-production/synth-coding-production/provenance.json` | 5962 | 2026-10-12T18:16:35+02:00 | `303ccc3dcbf4fb9173038a398cd08ed121e82eb28c328cfbd4ff8d29dad1d39c` |
| `D:/contextvoice-data/runs/baselines-real/holdout-wave2/synth-coding/audit.json` | 1917 | 2026-10-12T17:38:36+02:00 | `8a7a6cbf26f53c5bd04961174cc7aa30606de405b7069da0248f51f0ea724583` |
| `D:/contextvoice-data/runs/baselines-real/holdout-wave2/synth-coding/bindings.jsonl` | 288240 | 2026-10-12T17:38:36+02:00 | `31cae0519e0a8bba449ed26488792941adb69b9407450c00dd17e37f80ac8002` |
| `D:/contextvoice-data/runs/baselines-real/holdout-wave2/synth-coding/build.json` | 1617 | 2026-10-12T17:38:36+02:00 | `abfd6d2d1dacad6891cc3d19d577caeb7144bcbd36743ebeb85251cb907da45c` |
| `D:/contextvoice-data/runs/baselines-real/holdout-wave2/synth-coding/fingerprints.json` | 127779 | 2026-10-12T17:38:36+02:00 | `96f32e7a1aa1e351bf9136f19240f96f3aa408675fe138e8312f10e4a859568d` |
| `D:/contextvoice-data/runs/baselines-real/holdout-wave2/synth-coding/freeze.json` | 18860 | 2026-10-12T17:38:36+02:00 | `50efdddb6e8fd7ba79f3c3954a4c3b4faed337acbd73f5bb46655e98a8ab8020` |
| `D:/contextvoice-data/runs/baselines-real/holdout-wave2/synth-coding/holdout-policy.json` | 5148 | 2026-10-12T17:38:36+02:00 | `5855d9362843786e207f596746aa2eb1b27c6f0be0e0d7cc5d8d9728f33559b4` |
| `D:/contextvoice-data/runs/baselines-real/holdout-wave2/synth-coding/manifest.jsonl` | 63083 | 2026-10-12T17:38:35+02:00 | `ac84d9467c7ae71fb910a1d6f446bd7c0a46e7d4c74eb3f8bbf2fac4068ecfc1` |
| `D:/contextvoice-data/runs/baselines-real/holdout-wave2/synth-coding/provenance.json` | 5185 | 2026-10-12T17:38:36+02:00 | `606d302eb437d8570ff67fd67d61d3351841a32a18d92fa8abacf73e8c42bd37` |
| `D:/contextvoice-data/runs/baselines-real/native-drain-final.json` | 628 | 2026-10-12T20:16:59+02:00 | `1d314664b3db443a2e37e7ea1406e7254983cfe6a07d75b7ba7d3b4ffeb31925` |
| `D:/contextvoice-data/runs/baselines-real/notes.md` | 4192 | 2026-10-12T19:32:27+02:00 | `d3772b1432c98aab3ef9a05ef047b54a13e50d7bc8617dc5b28247c4806f5ea5` |
| `D:/contextvoice-data/runs/baselines-real/paired-coding-dev-comparison.json` | 34573 | 2026-10-12T19:39:11+02:00 | `6a9ae47980a3d4c11df92bac505a870d43e91dd7e0958f908d2dbf8596ada678` |
| `D:/contextvoice-data/runs/baselines-real/paired-coding-test171-comparison.json` | 72966 | 2026-10-12T19:47:47+02:00 | `1de4e2493bfc7c4cd6b642367b1561b19fba24b6b49bacdb640da1c5ffe15ab6` |
| `D:/contextvoice-data/runs/baselines-real/paired-context-coverage.json` | 728 | 2026-10-12T18:19:09+02:00 | `c9248d847cc0636862c36d2caa2e7bff81e43a6015c7bc9f6840e2d535749bf3` |
| `D:/contextvoice-data/runs/baselines-real/paired-dev-whisper-gpu-asr/report.json` | 116904 | 2026-10-12T18:46:56+02:00 | `552043a2c2c43dbdaa6c0ec3b8c6e0804e83c58557c5c05fced0a49d01555314` |
| `D:/contextvoice-data/runs/baselines-real/paired-dev-whisper-gpu-asr/synth-coding--hints.jsonl` | 1929463 | 2026-10-12T18:37:25+02:00 | `119da4b4497ffd308375859a1644353a2f1a11512f72ac300f7b8e9e94e2ffdc` |
| `D:/contextvoice-data/runs/baselines-real/paired-dev-whisper-gpu-asr/synth-coding--plain.jsonl` | 1950747 | 2026-10-12T18:32:54+02:00 | `58f8f70ed2e92b70a92d798d5ed246d088701e1513916bb4a3b3feb2b189ae11` |
| `D:/contextvoice-data/runs/baselines-real/paired-dev-whisper-gpu-asr/synth-coding-production--hints.jsonl` | 1488194 | 2026-10-12T18:46:25+02:00 | `d773dff2d7d17fb018d3a7cd0aa30ab75905a410ccac45c774e6b7ee4b2ff291` |
| `D:/contextvoice-data/runs/baselines-real/paired-dev-whisper-gpu-asr/synth-coding-production--plain.jsonl` | 4864310 | 2026-10-12T18:44:46+02:00 | `4f3bdf03c59d0923accaa26601cf23ad4e2217238d411ca6513d93f6f9c67b7c` |
| `D:/contextvoice-data/runs/baselines-real/paired-dev-whisper-guarded-aliases/artifacts/dev-settings.json` | 45204 | 2026-10-12T19:19:22+02:00 | `fdcf60a50e04f3977301afb49d6cda24bea75f2f7c945da996400378a2ef2cc8` |
| `D:/contextvoice-data/runs/baselines-real/paired-dev-whisper-guarded-aliases/report.json` | 49128 | 2026-10-12T19:20:51+02:00 | `01e54a744e8fc2fa5a88f2f6fc839c1fc8a3154b3db521e81033d27ea8548b38` |
| `D:/contextvoice-data/runs/baselines-real/paired-dev-whisper-guarded-aliases/synth-coding--aliases.jsonl` | 1949445 | 2026-10-12T19:20:13+02:00 | `925e6221d8a9915725ece43ec2b13d7b17e996106e8dd28a994d16ff39f1c6fe` |
| `D:/contextvoice-data/runs/baselines-real/paired-dev-whisper-guarded-aliases/synth-coding-production--aliases.jsonl` | 4877865 | 2026-10-12T19:20:41+02:00 | `6ede2de7d76ab6d82f4af829c402ea85554e360fd10f5f7d572e0eee8826a90b` |
| `D:/contextvoice-data/runs/baselines-real/paired-dev420-frozen/synth-coding/audit.json` | 1917 | 2026-10-12T19:52:55+02:00 | `8a7a6cbf26f53c5bd04961174cc7aa30606de405b7069da0248f51f0ea724583` |
| `D:/contextvoice-data/runs/baselines-real/paired-dev420-frozen/synth-coding/bindings.jsonl` | 288240 | 2026-10-12T19:52:55+02:00 | `31cae0519e0a8bba449ed26488792941adb69b9407450c00dd17e37f80ac8002` |
| `D:/contextvoice-data/runs/baselines-real/paired-dev420-frozen/synth-coding/build.json` | 1617 | 2026-10-12T19:52:55+02:00 | `abfd6d2d1dacad6891cc3d19d577caeb7144bcbd36743ebeb85251cb907da45c` |
| `D:/contextvoice-data/runs/baselines-real/paired-dev420-frozen/synth-coding/fingerprints.json` | 127779 | 2026-10-12T19:52:55+02:00 | `96f32e7a1aa1e351bf9136f19240f96f3aa408675fe138e8312f10e4a859568d` |
| `D:/contextvoice-data/runs/baselines-real/paired-dev420-frozen/synth-coding/freeze.json` | 45337 | 2026-10-12T19:52:56+02:00 | `bb3306944cb5c48954323936505c9971fba609214c5cb443991111d80fc09340` |
| `D:/contextvoice-data/runs/baselines-real/paired-dev420-frozen/synth-coding/manifest.jsonl` | 158501 | 2026-10-12T19:52:53+02:00 | `64962da98472ecf8e6bacb91e52a3235c167458ff38b69edd445abe4d2d42f09` |
| `D:/contextvoice-data/runs/baselines-real/paired-dev420-frozen/synth-coding/provenance.json` | 5185 | 2026-10-12T19:52:55+02:00 | `606d302eb437d8570ff67fd67d61d3351841a32a18d92fa8abacf73e8c42bd37` |
| `D:/contextvoice-data/runs/baselines-real/paired-dev420-frozen/synth-coding-production/bindings.jsonl` | 330840 | 2026-10-12T19:52:58+02:00 | `d2e39541e9832c4f5261680a5c9cdd2cd705bed426c5fc1a58502d3408a2d1d5` |
| `D:/contextvoice-data/runs/baselines-real/paired-dev420-frozen/synth-coding-production/experiment-policy.json` | 5940 | 2026-10-12T19:52:58+02:00 | `ef6e379b307ce7e7928520d8fd635b64fed00cfe9d2912c834fe2bddb03f46be` |
| `D:/contextvoice-data/runs/baselines-real/paired-dev420-frozen/synth-coding-production/fingerprints.json` | 63778 | 2026-10-12T19:52:58+02:00 | `6cf61e94f3b7c77b4f1a8d129ed0108f64fb62d064d78fc8c6c8d40acd70ebc3` |
| `D:/contextvoice-data/runs/baselines-real/paired-dev420-frozen/synth-coding-production/freeze.json` | 45369 | 2026-10-12T19:52:59+02:00 | `42de6335d2f288f4337472abc7ebc5caae605fd6c605ffe68305cdbbf3cf9e50` |
| `D:/contextvoice-data/runs/baselines-real/paired-dev420-frozen/synth-coding-production/hint-transport.json` | 48400 | 2026-10-12T19:52:58+02:00 | `4890584e51086667b54ecebcdd3c2b1926f0f2815e11083aeb469ffd2d7ceec5` |
| `D:/contextvoice-data/runs/baselines-real/paired-dev420-frozen/synth-coding-production/manifest.jsonl` | 158501 | 2026-10-12T19:52:56+02:00 | `64962da98472ecf8e6bacb91e52a3235c167458ff38b69edd445abe4d2d42f09` |
| `D:/contextvoice-data/runs/baselines-real/paired-dev420-frozen/synth-coding-production/provenance.json` | 5962 | 2026-10-12T19:52:58+02:00 | `303ccc3dcbf4fb9173038a398cd08ed121e82eb28c328cfbd4ff8d29dad1d39c` |
| `D:/contextvoice-data/runs/baselines-real/paired-dev420-parakeet-quality/artifacts/dev-settings.json` | 45204 | 2026-10-12T19:54:22+02:00 | `fdcf60a50e04f3977301afb49d6cda24bea75f2f7c945da996400378a2ef2cc8` |
| `D:/contextvoice-data/runs/baselines-real/paired-dev420-parakeet-quality/report.json` | 72380 | 2026-10-12T19:56:29+02:00 | `b7cb85ac2740e47f1642819041f81f7ecc21a94e4af3b1a042f8fd60b96e191c` |
| `D:/contextvoice-data/runs/baselines-real/paired-dev420-parakeet-quality/synth-coding--aliases.jsonl` | 1990233 | 2026-10-12T19:54:35+02:00 | `fec57d18e48c8e087f8dccf88964064251f5e4dacd8645adf1aada320a47aafb` |
| `D:/contextvoice-data/runs/baselines-real/paired-dev420-parakeet-quality/synth-coding--fusion.jsonl` | 2135435 | 2026-10-12T19:54:42+02:00 | `ddd3a182e38f89d4167b30ec5f702b355ceb2ae91b96f0fe47cd6a9c0ab3a310` |
| `D:/contextvoice-data/runs/baselines-real/paired-dev420-parakeet-quality/synth-coding--plain.jsonl` | 1976839 | 2026-10-12T19:54:29+02:00 | `c5badfe867e60ad98e708aba8262815ff4d0085cf19cb180a2bb4890edc20bcc` |
| `D:/contextvoice-data/runs/baselines-real/paired-dev420-parakeet-quality/synth-coding-production--aliases.jsonl` | 4918424 | 2026-10-12T19:55:41+02:00 | `b3e25ac0f973b0ba7a10ee13be4098b022fc46fef93eeb03518287907d36b0d0` |
| `D:/contextvoice-data/runs/baselines-real/paired-dev420-parakeet-quality/synth-coding-production--fusion.jsonl` | 5063610 | 2026-10-12T19:56:19+02:00 | `24dc5f95947b8c933be0a918a69fd8ac460ea808b8a9ef0bda39e00f522c8ddc` |
| `D:/contextvoice-data/runs/baselines-real/paired-dev420-parakeet-quality/synth-coding-production--plain.jsonl` | 4905040 | 2026-10-12T19:54:58+02:00 | `ee4e6685f1518aff029f3a1ced88e6eab523e08afda567af0f48d9c1ec0f49ab` |
| `D:/contextvoice-data/runs/baselines-real/paired-dev420-whisper-cumulative/artifacts/dev-settings.json` | 45204 | 2026-10-12T19:58:22+02:00 | `fdcf60a50e04f3977301afb49d6cda24bea75f2f7c945da996400378a2ef2cc8` |
| `D:/contextvoice-data/runs/baselines-real/paired-dev420-whisper-cumulative/report.json` | 62138 | 2026-10-12T20:00:19+02:00 | `61c38f8b0266c5911201712b564a2328a33b34de374e62fce11aeb4e6481c60b` |
| `D:/contextvoice-data/runs/baselines-real/paired-dev420-whisper-cumulative/synth-coding--aliases.jsonl` | 1930017 | 2026-10-12T19:58:40+02:00 | `776227a7e773c51f9d936fcb9f7174fa934df714be41e2ff4c8ba0a3a5134d16` |
| `D:/contextvoice-data/runs/baselines-real/paired-dev420-whisper-cumulative/synth-coding--fusion.jsonl` | 2075419 | 2026-10-12T19:58:47+02:00 | `126e9368d14f9ba599f39c4363ed70dbec433ba0f21325b456154767ccc281bc` |
| `D:/contextvoice-data/runs/baselines-real/paired-dev420-whisper-cumulative/synth-coding-production--aliases.jsonl` | 4855563 | 2026-10-12T19:59:30+02:00 | `ee24f25ed937c93aa03bd84b728fb9269db589819a7a5481af5a530adb83444f` |
| `D:/contextvoice-data/runs/baselines-real/paired-dev420-whisper-cumulative/synth-coding-production--fusion.jsonl` | 5000844 | 2026-10-12T20:00:10+02:00 | `0cb675fe7f934e15dcbb13978197583396fc1a1f17de5ba9b2773836b233b231` |
| `D:/contextvoice-data/runs/baselines-real/paired-dev420-whisper-quality/artifacts/dev-settings.json` | 45204 | 2026-10-12T19:54:12+02:00 | `fdcf60a50e04f3977301afb49d6cda24bea75f2f7c945da996400378a2ef2cc8` |
| `D:/contextvoice-data/runs/baselines-real/paired-dev420-whisper-quality/report.json` | 72561 | 2026-10-12T19:56:24+02:00 | `f753521a8c026860fd00e6b0f507c98df2066213a6771c8380b208635d7c259b` |
| `D:/contextvoice-data/runs/baselines-real/paired-dev420-whisper-quality/synth-coding--aliases.jsonl` | 1951085 | 2026-10-12T19:54:26+02:00 | `f89ec1fbdc0612488bdbdc4f0416c732d239c182a85a2ba465687ed22d5252e0` |
| `D:/contextvoice-data/runs/baselines-real/paired-dev420-whisper-quality/synth-coding--fusion.jsonl` | 2096304 | 2026-10-12T19:54:36+02:00 | `31a2ad53eefea8005c0b205dcb6fbff1cb968ff67e0f40e03558284404c2efcc` |
| `D:/contextvoice-data/runs/baselines-real/paired-dev420-whisper-quality/synth-coding--plain.jsonl` | 1937946 | 2026-10-12T19:54:19+02:00 | `983e3360981f1a8c3731508a6e01110fe6a19bc7a24a87f8f20b47506430d301` |
| `D:/contextvoice-data/runs/baselines-real/paired-dev420-whisper-quality/synth-coding-production--aliases.jsonl` | 4879052 | 2026-10-12T19:55:35+02:00 | `b483f11444cbe787fdbe21b589f57e122eee3a526f0bca1262a3b5bd63d6e7b9` |
| `D:/contextvoice-data/runs/baselines-real/paired-dev420-whisper-quality/synth-coding-production--fusion.jsonl` | 5024343 | 2026-10-12T19:56:14+02:00 | `4fddce8a0eaf3ae7ec5f7da93723d24efa6d0a20ff2878513333f4598c91de4c` |
| `D:/contextvoice-data/runs/baselines-real/paired-dev420-whisper-quality/synth-coding-production--plain.jsonl` | 4865864 | 2026-10-12T19:54:51+02:00 | `c837fc49f11a088a9744714beff4f2296e96f2be3d65d54f07473a139f1d2b5e` |
| `D:/contextvoice-data/runs/baselines-real/paired-heldout171-parakeet-quality/artifacts/dev-settings.json` | 45204 | 2026-10-12T19:58:10+02:00 | `fdcf60a50e04f3977301afb49d6cda24bea75f2f7c945da996400378a2ef2cc8` |
| `D:/contextvoice-data/runs/baselines-real/paired-heldout171-parakeet-quality/report.json` | 56089 | 2026-10-12T19:58:52+02:00 | `5f314c7e195ab6d1d2b9124eb0f2ed17e444ac6bd34909ddc892104c5f08a324` |
| `D:/contextvoice-data/runs/baselines-real/paired-heldout171-parakeet-quality/synth-coding--aliases.jsonl` | 859684 | 2026-10-12T19:58:14+02:00 | `4351985bcb2c3fa1a2b43843d23905fb174f421668e967cc1dfa8a8407c12ec5` |
| `D:/contextvoice-data/runs/baselines-real/paired-heldout171-parakeet-quality/synth-coding--fusion.jsonl` | 918848 | 2026-10-12T19:58:16+02:00 | `a323a492cbf796f884eb58943ed51242a510dd692283065c16b9d73efa9bc8db` |
| `D:/contextvoice-data/runs/baselines-real/paired-heldout171-parakeet-quality/synth-coding--plain.jsonl` | 853998 | 2026-10-12T19:58:12+02:00 | `bc6e3cb368023b2e97932ddbcb3b731c20fcdeed3f4b5dbcd2646873e1e80be6` |
| `D:/contextvoice-data/runs/baselines-real/paired-heldout171-parakeet-quality/synth-coding-production--aliases.jsonl` | 1834388 | 2026-10-12T19:58:35+02:00 | `ef6789b5971ed468ac93210450e581117b78f54a0cabb1b4faadcf3460535feb` |
| `D:/contextvoice-data/runs/baselines-real/paired-heldout171-parakeet-quality/synth-coding-production--fusion.jsonl` | 1893528 | 2026-10-12T19:58:49+02:00 | `7ee4a87da9fff9143c278818d30d92a5a13a1bc8b538d65b086e8d79936d49da` |
| `D:/contextvoice-data/runs/baselines-real/paired-heldout171-parakeet-quality/synth-coding-production--plain.jsonl` | 1828936 | 2026-10-12T19:58:21+02:00 | `47f98a58d4575185a6a9f336ac6c490d6639dd4d463478bc4979e68f496f39fe` |
| `D:/contextvoice-data/runs/baselines-real/paired-heldout171-whisper-cumulative/artifacts/dev-settings.json` | 45204 | 2026-10-12T19:33:26+02:00 | `fdcf60a50e04f3977301afb49d6cda24bea75f2f7c945da996400378a2ef2cc8` |
| `D:/contextvoice-data/runs/baselines-real/paired-heldout171-whisper-cumulative/report.json` | 45773 | 2026-10-12T19:34:04+02:00 | `9c685744cca7bfe714b7e82e5222566b61d06232836efe2f29a28fb227180d4d` |
| `D:/contextvoice-data/runs/baselines-real/paired-heldout171-whisper-cumulative/synth-coding--aliases.jsonl` | 839382 | 2026-10-12T19:33:29+02:00 | `17b5aef49d7c627d848e1d646602c759e6d15d13d27d11a647c334e29a6a2505` |
| `D:/contextvoice-data/runs/baselines-real/paired-heldout171-whisper-cumulative/synth-coding--fusion.jsonl` | 898525 | 2026-10-12T19:33:32+02:00 | `9e347fc6e6fca393c773e631744f5b3fcf4d69142fbfc0fa7a673517f15a69ad` |
| `D:/contextvoice-data/runs/baselines-real/paired-heldout171-whisper-cumulative/synth-coding-production--aliases.jsonl` | 1814156 | 2026-10-12T19:33:45+02:00 | `56b77fd02ef56094e8cfabae7ce9a6bb4ea9cc0f67989a0e26e4b933b48adaca` |
| `D:/contextvoice-data/runs/baselines-real/paired-heldout171-whisper-cumulative/synth-coding-production--fusion.jsonl` | 1873410 | 2026-10-12T19:34:00+02:00 | `16db37094ee39a22bcc7b989693583bb2ffbdf29f121ec614d61544a2484746a` |
| `D:/contextvoice-data/runs/baselines-real/paired-heldout171-whisper-hints/artifacts/dev-settings.json` | 45204 | 2026-10-12T19:28:43+02:00 | `fdcf60a50e04f3977301afb49d6cda24bea75f2f7c945da996400378a2ef2cc8` |
| `D:/contextvoice-data/runs/baselines-real/paired-heldout171-whisper-hints/report.json` | 49941 | 2026-10-12T19:32:23+02:00 | `ac05c03cca2f9ca0057c36f59b2e797e5491cbd103ffcc67b0bb3d49bab345ba` |
| `D:/contextvoice-data/runs/baselines-real/paired-heldout171-whisper-hints/synth-coding--hints.jsonl` | 839701 | 2026-10-12T19:30:33+02:00 | `c7709497d1fd6a6cf6439a2ee8697b0a2b09bee99c12bacbe0728a264f01c7cb` |
| `D:/contextvoice-data/runs/baselines-real/paired-heldout171-whisper-hints/synth-coding-production--hints.jsonl` | 1814628 | 2026-10-12T19:32:20+02:00 | `da3f078cd4dc422b93083f8d607bd8751d1ebf708a0ceb48dc04b761ff89c89a` |
| `D:/contextvoice-data/runs/baselines-real/paired-heldout171-whisper-quality/artifacts/dev-settings.json` | 45204 | 2026-10-12T19:26:54+02:00 | `fdcf60a50e04f3977301afb49d6cda24bea75f2f7c945da996400378a2ef2cc8` |
| `D:/contextvoice-data/runs/baselines-real/paired-heldout171-whisper-quality/report.json` | 56225 | 2026-10-12T19:27:33+02:00 | `e3e0efd73d53e5858a2b9f450841ea07a50b35b15744c72a75e4ec6334eaac55` |
| `D:/contextvoice-data/runs/baselines-real/paired-heldout171-whisper-quality/synth-coding--aliases.jsonl` | 846247 | 2026-10-12T19:26:58+02:00 | `bfd6c9fc9d4f161d9bc07ef75b0c0ae6aa0cf7d8c4886f8774b6d123e45e56ac` |
| `D:/contextvoice-data/runs/baselines-real/paired-heldout171-whisper-quality/synth-coding--fusion.jsonl` | 905412 | 2026-10-12T19:27:01+02:00 | `0b8c691ab740ce52bc47da31fee55ce42acac3f0d276c948778d53380e00d0df` |
| `D:/contextvoice-data/runs/baselines-real/paired-heldout171-whisper-quality/synth-coding--plain.jsonl` | 840925 | 2026-10-12T19:26:56+02:00 | `84349a2530b9b45312f308e32e6bcd9fc403798f82d36581fc7138cb43165cd1` |
| `D:/contextvoice-data/runs/baselines-real/paired-heldout171-whisper-quality/synth-coding-production--aliases.jsonl` | 1821023 | 2026-10-12T19:27:17+02:00 | `e0c56c051d32648892c46266305c5706ac6e142f2ee030cdc88fa7658e3f2fd8` |
| `D:/contextvoice-data/runs/baselines-real/paired-heldout171-whisper-quality/synth-coding-production--fusion.jsonl` | 1880094 | 2026-10-12T19:27:30+02:00 | `e6a4b6c2ca8ac442a6d818146844245272a798aca7707dc64d26da3c7dae560a` |
| `D:/contextvoice-data/runs/baselines-real/paired-heldout171-whisper-quality/synth-coding-production--plain.jsonl` | 1815570 | 2026-10-12T19:27:05+02:00 | `0cf6b10dbc5fe986d3e9817bbad461d1f21a6e5d18e76f8150fb957100196cab` |
| `D:/contextvoice-data/runs/baselines-real/paired-overlap9-whisper-quality/artifacts/dev-settings.json` | 45204 | 2026-10-12T20:02:08+02:00 | `fdcf60a50e04f3977301afb49d6cda24bea75f2f7c945da996400378a2ef2cc8` |
| `D:/contextvoice-data/runs/baselines-real/paired-overlap9-whisper-quality/report.json` | 45731 | 2026-10-12T20:02:11+02:00 | `b6e6cca07cbe79273802e814b366219d2e549733cf86b9a6b936241e8c4dc88c` |
| `D:/contextvoice-data/runs/baselines-real/paired-overlap9-whisper-quality/synth-coding--aliases.jsonl` | 45419 | 2026-10-12T20:02:09+02:00 | `03d59cbd87db28ad073e95a9baba04f30707d7eaa6f6e999d1ac8af289ede4a9` |
| `D:/contextvoice-data/runs/baselines-real/paired-overlap9-whisper-quality/synth-coding--fusion.jsonl` | 48525 | 2026-10-12T20:02:10+02:00 | `f6be42e58e23c6700b048997db7256cbef048d79523e616ca00d660e43f65350` |
| `D:/contextvoice-data/runs/baselines-real/paired-overlap9-whisper-quality/synth-coding--plain.jsonl` | 45076 | 2026-10-12T20:02:09+02:00 | `b33cbc562629917474bb57066597ba219bbd026d55af2785008566290f1f9f93` |
| `D:/contextvoice-data/runs/baselines-real/paired-overlap9-whisper-quality/synth-coding-production--aliases.jsonl` | 96602 | 2026-10-12T20:02:11+02:00 | `c6dc1a6f1ddd4780b0cdf971e7b105c5d2ef398ba2e3769c49c4dae29c01334d` |
| `D:/contextvoice-data/runs/baselines-real/paired-overlap9-whisper-quality/synth-coding-production--fusion.jsonl` | 99706 | 2026-10-12T20:02:11+02:00 | `917ac8597d3ac82cf790269425e64f446c77f908141734222f27dfb190ab9c5d` |
| `D:/contextvoice-data/runs/baselines-real/paired-overlap9-whisper-quality/synth-coding-production--plain.jsonl` | 96318 | 2026-10-12T20:02:10+02:00 | `9da88ce034ccdcd3a893eef1e1e2b72c7df1c0cde745be2510bb1242a1a34a06` |
| `D:/contextvoice-data/runs/baselines-real/paired-overlap9-whisper-smoke-acoustics/artifacts/dev-settings.json` | 45204 | 2026-10-12T19:57:58+02:00 | `fdcf60a50e04f3977301afb49d6cda24bea75f2f7c945da996400378a2ef2cc8` |
| `D:/contextvoice-data/runs/baselines-real/paired-overlap9-whisper-smoke-acoustics/report.json` | 37861 | 2026-10-12T19:59:43+02:00 | `d76d8363ba1d968032ddd179f68ec0a19b0f28c5dc38d0f23c104ea198e40088` |
| `D:/contextvoice-data/runs/baselines-real/paired-overlap9-whisper-smoke-acoustics/synth-coding--acoustics.jsonl` | 48601 | 2026-10-12T19:59:24+02:00 | `113b6009599bc391f39ff144663a0ca0171eb9fe99d854e88ad7523f4c020977` |
| `D:/contextvoice-data/runs/baselines-real/paired-overlap9-whisper-smoke-acoustics/synth-coding--hints.jsonl` | 45326 | 2026-10-12T19:59:31+02:00 | `bc054c07b390adafe2d1ab010e42274cd6e05e657a031fdab17eb6e95da5407e` |
| `D:/contextvoice-data/runs/baselines-real/paired-overlap9-whisper-smoke-acoustics/synth-coding-production--acoustics.jsonl` | 99473 | 2026-10-12T19:59:34+02:00 | `da2f63993819fe4ca5c8cb08c34ffcdee71949baf5f484992749e46a5dbcb902` |
| `D:/contextvoice-data/runs/baselines-real/paired-overlap9-whisper-smoke-acoustics/synth-coding-production--hints.jsonl` | 96589 | 2026-10-12T19:59:42+02:00 | `6b3986a995fe7600c9a0c99c46242e79cc16387dcdfa44a4d4cc65d707147665` |
| `D:/contextvoice-data/runs/baselines-real/parakeet-pinned-producer-protocol.json` | 2326 | 2026-10-12T19:36:45+02:00 | `9613b7aecc14c609191a0d5174105317bb381a98f0feb779a51a17f0c7af460c` |
| `D:/contextvoice-data/runs/baselines-real/pause-performance-extension/lock-held.json` | 142 | 2026-10-12T18:46:25+02:00 | `ce54f8b3e5c10a8862b13f3805c20fd872ef61bdbfedb2a5203392fadf935302` |
| `D:/contextvoice-data/runs/baselines-real/pause-performance-extension/release.json` | 51 | 2026-10-12T18:46:56+02:00 | `c2ff2c0c464590b3ff1c3c9060406d8e7b213f1438f76f377dc8f48199452c91` |
| `D:/contextvoice-data/runs/baselines-real/pause-performance-extension/released.json` | 59 | 2026-10-12T18:46:56+02:00 | `45889ed0c179039c843344633199375e5a5f7a0093ef16668f86a7f876d3a949` |
| `D:/contextvoice-data/runs/baselines-real/pilot-cpu-dev/report.json` | 9074 | 2026-10-12T17:28:40+02:00 | `d010db0f94f14ee16874381b704f2083f814a6e839da154a71854c4ad7d4688d` |
| `D:/contextvoice-data/runs/baselines-real/pilot-cpu-dev/synth-coding-pilot--hints.jsonl` | 9451 | 2026-10-12T17:27:55+02:00 | `ad30a2c94862df33b8b2b19e72081cb6a2262899e4cfef44d9597813bf3d09e9` |
| `D:/contextvoice-data/runs/baselines-real/pilot-cpu-dev/synth-coding-pilot--plain.jsonl` | 70735 | 2026-10-12T17:25:59+02:00 | `f2e3702b3c650849f0bec0de68fde1f34a1b6496f7d892db6177fbc1bed0b40d` |
| `D:/contextvoice-data/runs/baselines-real/pilot-cpu-dev-aliases/report.json` | 8798 | 2026-10-12T17:26:46+02:00 | `920b90093d89563a5827a56fdc32448eaa8f8876e48bb5398672d31a87a624a7` |
| `D:/contextvoice-data/runs/baselines-real/pilot-cpu-dev-aliases/synth-coding-pilot--aliases.jsonl` | 70632 | 2026-10-12T17:26:46+02:00 | `6efe89271c92c4d0a5754c38f4198eeb944ce9846ca24bac1d3c259290d3a07d` |
| `D:/contextvoice-data/runs/baselines-real/pilot-cpu-hints16-dev/report.json` | 8969 | 2026-10-12T17:40:29+02:00 | `d6a1ccd220dae7bcf238c95fa328acadda941afa4b16d54553daf2fdc87a154c` |
| `D:/contextvoice-data/runs/baselines-real/pilot-cpu-hints16-dev/synth-coding-pilot--hints.jsonl` | 69058 | 2026-10-12T17:40:28+02:00 | `77ce3b7db290e4bcf5f6fa6e60053d16f77e383ce488a6561edcde56755bba60` |
| `D:/contextvoice-data/runs/baselines-real/pilot-cpu-hints16-smoke-test/report.json` | 8548 | 2026-10-12T17:44:07+02:00 | `2f7d2ba60d0d00843975ad637f5a0e20425e65782b6780185c67e59e8330e9d8` |
| `D:/contextvoice-data/runs/baselines-real/pilot-cpu-hints16-smoke-test/synth-coding-pilot--hints.jsonl` | 29882 | 2026-10-12T17:44:06+02:00 | `5bc5c99494c556185fb51bda86d33c6e3371a62b2cb2a93e50a3d3d1df605262` |
| `D:/contextvoice-data/runs/baselines-real/pilot-cpu-smoke-test/report.json` | 12132 | 2026-10-12T17:32:51+02:00 | `60c976fc91bf8537906bc644190917a12d3057ad00de28a774c92821839a1948` |
| `D:/contextvoice-data/runs/baselines-real/pilot-cpu-smoke-test/synth-coding-pilot--aliases.jsonl` | 29927 | 2026-10-12T17:32:51+02:00 | `7d7d6fd96d8ce0a5f56d4d0a4061e231905ade60378b5fe17b5846f8bf851988` |
| `D:/contextvoice-data/runs/baselines-real/pilot-cpu-smoke-test/synth-coding-pilot--plain.jsonl` | 29860 | 2026-10-12T17:32:48+02:00 | `e19e3b3b3a9e5980a61b446e536b3cccecd55790af5a08c9784739904f34f10d` |
| `D:/contextvoice-data/runs/baselines-real/pilot-overlap9-smoke/synth-coding/audit.json` | 1917 | 2026-10-12T19:43:05+02:00 | `8a7a6cbf26f53c5bd04961174cc7aa30606de405b7069da0248f51f0ea724583` |
| `D:/contextvoice-data/runs/baselines-real/pilot-overlap9-smoke/synth-coding/bindings.jsonl` | 288240 | 2026-10-12T19:43:05+02:00 | `31cae0519e0a8bba449ed26488792941adb69b9407450c00dd17e37f80ac8002` |
| `D:/contextvoice-data/runs/baselines-real/pilot-overlap9-smoke/synth-coding/build.json` | 1617 | 2026-10-12T19:43:05+02:00 | `abfd6d2d1dacad6891cc3d19d577caeb7144bcbd36743ebeb85251cb907da45c` |
| `D:/contextvoice-data/runs/baselines-real/pilot-overlap9-smoke/synth-coding/fingerprints.json` | 127779 | 2026-10-12T19:43:05+02:00 | `96f32e7a1aa1e351bf9136f19240f96f3aa408675fe138e8312f10e4a859568d` |
| `D:/contextvoice-data/runs/baselines-real/pilot-overlap9-smoke/synth-coding/freeze.json` | 2170 | 2026-10-12T19:43:05+02:00 | `a4413652c5f8dda27349d39dac950e180fd2fb09176581ef74eb8da406436e50` |
| `D:/contextvoice-data/runs/baselines-real/pilot-overlap9-smoke/synth-coding/manifest.jsonl` | 3460 | 2026-10-12T19:43:04+02:00 | `8d80992675fd88f530070dd25cd1c0b303e0785c32efb4d24875da64072bf2f0` |
| `D:/contextvoice-data/runs/baselines-real/pilot-overlap9-smoke/synth-coding/provenance.json` | 5185 | 2026-10-12T19:43:05+02:00 | `606d302eb437d8570ff67fd67d61d3351841a32a18d92fa8abacf73e8c42bd37` |
| `D:/contextvoice-data/runs/baselines-real/pilot-overlap9-smoke/synth-coding/smoke-policy.json` | 539 | 2026-10-12T19:43:05+02:00 | `9a9654bf8eea04802dce965e153baea1efb0fccb97f7181ba62640440ea996d8` |
| `D:/contextvoice-data/runs/baselines-real/pilot-overlap9-smoke/synth-coding-production/bindings.jsonl` | 330840 | 2026-10-12T19:43:05+02:00 | `d2e39541e9832c4f5261680a5c9cdd2cd705bed426c5fc1a58502d3408a2d1d5` |
| `D:/contextvoice-data/runs/baselines-real/pilot-overlap9-smoke/synth-coding-production/experiment-policy.json` | 5940 | 2026-10-12T19:43:05+02:00 | `ef6e379b307ce7e7928520d8fd635b64fed00cfe9d2912c834fe2bddb03f46be` |
| `D:/contextvoice-data/runs/baselines-real/pilot-overlap9-smoke/synth-coding-production/fingerprints.json` | 63778 | 2026-10-12T19:43:05+02:00 | `6cf61e94f3b7c77b4f1a8d129ed0108f64fb62d064d78fc8c6c8d40acd70ebc3` |
| `D:/contextvoice-data/runs/baselines-real/pilot-overlap9-smoke/synth-coding-production/freeze.json` | 2202 | 2026-10-12T19:43:05+02:00 | `f427f055195e7355578329f104f643d7757eddf0eaec64c2ce3c0f2baf0f7979` |
| `D:/contextvoice-data/runs/baselines-real/pilot-overlap9-smoke/synth-coding-production/hint-transport.json` | 48400 | 2026-10-12T19:43:05+02:00 | `4890584e51086667b54ecebcdd3c2b1926f0f2815e11083aeb469ffd2d7ceec5` |
| `D:/contextvoice-data/runs/baselines-real/pilot-overlap9-smoke/synth-coding-production/manifest.jsonl` | 3460 | 2026-10-12T19:43:05+02:00 | `8d80992675fd88f530070dd25cd1c0b303e0785c32efb4d24875da64072bf2f0` |
| `D:/contextvoice-data/runs/baselines-real/pilot-overlap9-smoke/synth-coding-production/provenance.json` | 5962 | 2026-10-12T19:43:05+02:00 | `303ccc3dcbf4fb9173038a398cd08ed121e82eb28c328cfbd4ff8d29dad1d39c` |
| `D:/contextvoice-data/runs/baselines-real/pilot-overlap9-smoke/synth-coding-production/smoke-policy.json` | 539 | 2026-10-12T19:43:05+02:00 | `6ecdd47a87d0590dca779ee27607f41eeaa1128f92f11a35458a9acfadb24f7d` |
| `D:/contextvoice-data/runs/baselines-real/pilot-parakeet-cpu-dev/report.json` | 16611 | 2026-10-12T17:50:05+02:00 | `5c1b12ba11bdec915f81d70e180e9d73950fee849cabfb7f58ec3cfa314614b9` |
| `D:/contextvoice-data/runs/baselines-real/pilot-parakeet-cpu-dev/synth-coding-pilot--aliases.jsonl` | 70470 | 2026-10-12T17:50:05+02:00 | `6b875a5ccdda18ceceb6ea3d007d22c1b3e37a1352d84b993e6b7d62d78e42bf` |
| `D:/contextvoice-data/runs/baselines-real/pilot-parakeet-cpu-dev/synth-coding-pilot--plain.jsonl` | 70543 | 2026-10-12T17:50:04+02:00 | `0cd63afea9ed9581554cbc21970adfd724fae55dda3eaac9b61cee5f54753474` |
| `D:/contextvoice-data/runs/baselines-real/pilot-parakeet-cpu-smoke-test/report.json` | 16399 | 2026-10-12T17:50:22+02:00 | `d1849e4d907df926517ea803f25a62709a6092a98ce650313de059690443f2ba` |
| `D:/contextvoice-data/runs/baselines-real/pilot-parakeet-cpu-smoke-test/synth-coding-pilot--aliases.jsonl` | 29979 | 2026-10-12T17:50:22+02:00 | `16a0a9b6e2d34ef88ed75f644c2236746a1f587bf83e984af0d8cf23d72d83b5` |
| `D:/contextvoice-data/runs/baselines-real/pilot-parakeet-cpu-smoke-test/synth-coding-pilot--plain.jsonl` | 29920 | 2026-10-12T17:50:21+02:00 | `f363faa5cac68662b7c7c4e1111c963b5b0f78293e38c6c01895bfed4152316a` |
| `D:/contextvoice-data/runs/baselines-real/pilot-parakeet-phones-replay-dev/artifacts/external-phones.jsonl` | 185710 | 2026-10-12T17:55:40+02:00 | `98222d4e4e34a1c91fff9af27176f58dbdcd6c2d2d0e20248c7194a097131232` |
| `D:/contextvoice-data/runs/baselines-real/pilot-parakeet-phones-replay-test/artifacts/external-phones.jsonl` | 185710 | 2026-10-12T17:55:41+02:00 | `98222d4e4e34a1c91fff9af27176f58dbdcd6c2d2d0e20248c7194a097131232` |
| `D:/contextvoice-data/runs/baselines-real/pilot-parakeet-phones-replay-v2-dev/artifacts/external-phones.jsonl` | 185710 | 2026-10-12T17:57:31+02:00 | `98222d4e4e34a1c91fff9af27176f58dbdcd6c2d2d0e20248c7194a097131232` |
| `D:/contextvoice-data/runs/baselines-real/pilot-parakeet-phones-replay-v2-dev/report.json` | 12089 | 2026-10-12T17:57:33+02:00 | `ae98e34af75622f110b024b52c3104f16a231af0cc69073853f63af7bfda8ae8` |
| `D:/contextvoice-data/runs/baselines-real/pilot-parakeet-phones-replay-v2-dev/synth-coding-pilot--fusion.jsonl` | 97508 | 2026-10-12T17:57:33+02:00 | `23ce09a0fb92140463a96ce504e995f09577fa0dc268add467b61c2366b15ea2` |
| `D:/contextvoice-data/runs/baselines-real/pilot-parakeet-phones-replay-v2-test/artifacts/external-phones.jsonl` | 185710 | 2026-10-12T17:57:33+02:00 | `98222d4e4e34a1c91fff9af27176f58dbdcd6c2d2d0e20248c7194a097131232` |
| `D:/contextvoice-data/runs/baselines-real/pilot-parakeet-phones-replay-v2-test/report.json` | 11640 | 2026-10-12T17:57:34+02:00 | `f4bd89b4acb2964cb95aecd592cc288de77c17ab9ff032d0fd8366cac9411f9f` |
| `D:/contextvoice-data/runs/baselines-real/pilot-parakeet-phones-replay-v2-test/synth-coding-pilot--fusion.jsonl` | 41571 | 2026-10-12T17:57:34+02:00 | `07ade26c5fdf6fcfbff8e46381ba32c9f21351892f4db00bf307e9935489f2bd` |
| `D:/contextvoice-data/runs/baselines-real/pilot-trie-cpu-dev/report.json` | 16978 | 2026-10-12T18:00:53+02:00 | `cab9d60069702f419071ee515f13f991775bbcb02331d7cd1f8a14814a5af7f3` |
| `D:/contextvoice-data/runs/baselines-real/pilot-trie-cpu-dev/synth-coding-pilot--decoder_trie.jsonl` | 55128 | 2026-10-12T18:00:53+02:00 | `2093e127f649edf058043a01b2884dc321a0dd433b2ace79e48e80e2a27639d1` |
| `D:/contextvoice-data/runs/baselines-real/pilot-trie-cpu-dev/synth-coding-pilot--decoder_trie_plain.jsonl` | 55400 | 2026-10-12T18:00:26+02:00 | `f31e0175503b875a15f4160011a762355c2280fa0d62995261c1ddbe93e37a71` |
| `D:/contextvoice-data/runs/baselines-real/pilot-trie-cpu-smoke-test/report.json` | 16529 | 2026-10-12T18:01:18+02:00 | `607e3c4756ee58ee295e653751147e213995ba81decbfa5dbcdfec976c045cbd` |
| `D:/contextvoice-data/runs/baselines-real/pilot-trie-cpu-smoke-test/synth-coding-pilot--decoder_trie.jsonl` | 23529 | 2026-10-12T18:01:18+02:00 | `41f870d9a897e6d3a2d873e5a2e78169d52d60f73191b732285fb6c81e07388e` |
| `D:/contextvoice-data/runs/baselines-real/pilot-trie-cpu-smoke-test/synth-coding-pilot--decoder_trie_plain.jsonl` | 23572 | 2026-10-12T18:01:06+02:00 | `633a2e15d7622dab915af45e9bedb79ed83db7f4f3e397432a84859d03baa529` |
| `D:/contextvoice-data/runs/baselines-real/pilot-whisper-hints-cumulative-dev/artifacts/external-phones.jsonl` | 185710 | 2026-10-12T18:08:16+02:00 | `98222d4e4e34a1c91fff9af27176f58dbdcd6c2d2d0e20248c7194a097131232` |
| `D:/contextvoice-data/runs/baselines-real/pilot-whisper-hints-cumulative-dev/report.json` | 18054 | 2026-10-12T18:08:18+02:00 | `34aedbf0d357d65d9fd8c9eb083cf6c6203269a4649db92751de00acc9f1d6e4` |
| `D:/contextvoice-data/runs/baselines-real/pilot-whisper-hints-cumulative-dev/synth-coding-pilot--aliases.jsonl` | 69025 | 2026-10-12T18:08:17+02:00 | `2af89637f71896b27020bebe293586ae9d41641bebfc6d5a8bd4ff5d996101c8` |
| `D:/contextvoice-data/runs/baselines-real/pilot-whisper-hints-cumulative-dev/synth-coding-pilot--fusion.jsonl` | 96063 | 2026-10-12T18:08:18+02:00 | `948be51c0b46bc9b089175259607cf381cefb7f5876cb0068ea73bea8f777ccc` |
| `D:/contextvoice-data/runs/baselines-real/pilot-whisper-hints-cumulative-test/artifacts/external-phones.jsonl` | 185710 | 2026-10-12T18:08:19+02:00 | `98222d4e4e34a1c91fff9af27176f58dbdcd6c2d2d0e20248c7194a097131232` |
| `D:/contextvoice-data/runs/baselines-real/pilot-whisper-hints-cumulative-test/report.json` | 17555 | 2026-10-12T18:08:20+02:00 | `4f93b0123f9467561a34813c6237e7a19d29d0ec7f0d4619b99853a05a8cc2c0` |
| `D:/contextvoice-data/runs/baselines-real/pilot-whisper-hints-cumulative-test/synth-coding-pilot--aliases.jsonl` | 29899 | 2026-10-12T18:08:19+02:00 | `b72ef65535414daa26849e5052014ba863f24e82ab4365504ebc4b7696808493` |
| `D:/contextvoice-data/runs/baselines-real/pilot-whisper-hints-cumulative-test/synth-coding-pilot--fusion.jsonl` | 41487 | 2026-10-12T18:08:20+02:00 | `8cd2ebc8a429fbcb9454fe42cfe0029fc00ae679969af69602734fe060c1388a` |
| `D:/contextvoice-data/runs/baselines-real/pilot-whisper-phones-replay-dev/artifacts/external-phones.jsonl` | 185710 | 2026-10-12T17:55:39+02:00 | `98222d4e4e34a1c91fff9af27176f58dbdcd6c2d2d0e20248c7194a097131232` |
| `D:/contextvoice-data/runs/baselines-real/pilot-whisper-phones-replay-test/artifacts/external-phones.jsonl` | 185710 | 2026-10-12T17:55:40+02:00 | `98222d4e4e34a1c91fff9af27176f58dbdcd6c2d2d0e20248c7194a097131232` |
| `D:/contextvoice-data/runs/baselines-real/pilot-whisper-phones-replay-v2-dev/artifacts/external-phones.jsonl` | 185710 | 2026-10-12T17:57:28+02:00 | `98222d4e4e34a1c91fff9af27176f58dbdcd6c2d2d0e20248c7194a097131232` |
| `D:/contextvoice-data/runs/baselines-real/pilot-whisper-phones-replay-v2-dev/report.json` | 12155 | 2026-10-12T17:57:30+02:00 | `ab21b5dad8f1fc5e95390140ac8bf25df55d46f60b041f761e46651985c32360` |
| `D:/contextvoice-data/runs/baselines-real/pilot-whisper-phones-replay-v2-dev/synth-coding-pilot--fusion.jsonl` | 97669 | 2026-10-12T17:57:30+02:00 | `b83e560bbaebc230aba03107b61c34a3a56a0435e06a130ed41db4882e10400d` |
| `D:/contextvoice-data/runs/baselines-real/pilot-whisper-phones-replay-v2-test/artifacts/external-phones.jsonl` | 185710 | 2026-10-12T17:57:30+02:00 | `98222d4e4e34a1c91fff9af27176f58dbdcd6c2d2d0e20248c7194a097131232` |
| `D:/contextvoice-data/runs/baselines-real/pilot-whisper-phones-replay-v2-test/report.json` | 11698 | 2026-10-12T17:57:31+02:00 | `7568be58346fcbd8258ff3284c416f4616e2d631eb73d8013891b54428c08aaf` |
| `D:/contextvoice-data/runs/baselines-real/pilot-whisper-phones-replay-v2-test/synth-coding-pilot--fusion.jsonl` | 41516 | 2026-10-12T17:57:31+02:00 | `e6f48c92e01f39dcb369b79e2f57ffc4eb0b583c898abe17c36b2df2f2edd20a` |
| `D:/contextvoice-data/runs/baselines-real/production-dev-hints-combined-summary.json` | 5420 | 2026-10-12T19:39:10+02:00 | `0690a3b433128f2b4dbce632479c07f7ac0223e43cafd29adad3a76f54d04bf2` |
| `D:/contextvoice-data/runs/baselines-real/production-dev-hints-remaining/synth-coding-production/bindings.jsonl` | 330840 | 2026-10-12T19:31:26+02:00 | `d2e39541e9832c4f5261680a5c9cdd2cd705bed426c5fc1a58502d3408a2d1d5` |
| `D:/contextvoice-data/runs/baselines-real/production-dev-hints-remaining/synth-coding-production/completion-policy.json` | 11369 | 2026-10-12T19:31:27+02:00 | `4af258d93d14df80794d5ceb7547b1dda9458be946ba5d5fd26cb28fa6764d26` |
| `D:/contextvoice-data/runs/baselines-real/production-dev-hints-remaining/synth-coding-production/experiment-policy.json` | 5940 | 2026-10-12T19:31:26+02:00 | `ef6e379b307ce7e7928520d8fd635b64fed00cfe9d2912c834fe2bddb03f46be` |
| `D:/contextvoice-data/runs/baselines-real/production-dev-hints-remaining/synth-coding-production/fingerprints.json` | 63778 | 2026-10-12T19:31:26+02:00 | `6cf61e94f3b7c77b4f1a8d129ed0108f64fb62d064d78fc8c6c8d40acd70ebc3` |
| `D:/contextvoice-data/runs/baselines-real/production-dev-hints-remaining/synth-coding-production/freeze.json` | 32052 | 2026-10-12T19:31:27+02:00 | `ec36ece1545ddf34bc3d5a4d861ae839121f017b2c842d6aa811f161d4a52d23` |
| `D:/contextvoice-data/runs/baselines-real/production-dev-hints-remaining/synth-coding-production/hint-transport.json` | 48400 | 2026-10-12T19:31:26+02:00 | `4890584e51086667b54ecebcdd3c2b1926f0f2815e11083aeb469ffd2d7ceec5` |
| `D:/contextvoice-data/runs/baselines-real/production-dev-hints-remaining/synth-coding-production/manifest.jsonl` | 110750 | 2026-10-12T19:31:21+02:00 | `b0d0a04cb987789b933e809519d16a8d7794e42fc4a55dbfa2c5583eb67d235b` |
| `D:/contextvoice-data/runs/baselines-real/production-dev-hints-remaining/synth-coding-production/provenance.json` | 5962 | 2026-10-12T19:31:26+02:00 | `303ccc3dcbf4fb9173038a398cd08ed121e82eb28c328cfbd4ff8d29dad1d39c` |
| `D:/contextvoice-data/runs/baselines-real/production-dev-whisper-hints-completion/artifacts/dev-settings.json` | 45204 | 2026-10-12T19:33:15+02:00 | `fdcf60a50e04f3977301afb49d6cda24bea75f2f7c945da996400378a2ef2cc8` |
| `D:/contextvoice-data/runs/baselines-real/production-dev-whisper-hints-completion/report.json` | 40405 | 2026-10-12T19:36:31+02:00 | `452df7800c3147b754cb766ea765a5aa1db483cb8c97f560e8c8225231bc161c` |
| `D:/contextvoice-data/runs/baselines-real/production-dev-whisper-hints-completion/synth-coding-production--hints.jsonl` | 3370896 | 2026-10-12T19:36:24+02:00 | `d75099f30f097692ceb9d1e2270c031b90a661b3e1c89560d094c9e18cfabb4f` |
| `D:/contextvoice-data/runs/baselines-real/progress.md` | 3116 | 2026-10-12T20:23:12+02:00 | `0ad6d98d92bcd50c068bba095ba8a51fa8a67b6f30b632675a113b7241fb390c` |
| `D:/contextvoice-data/runs/baselines-real/public-full-parakeet-cpu-guarded/ami-technical-test--aliases.jsonl` | 725464 | 2026-10-12T19:07:26+02:00 | `88c59699a8991fdb476c868401aa52bf36974ec46c7f33ba5081b4be41847d19` |
| `D:/contextvoice-data/runs/baselines-real/public-full-parakeet-cpu-guarded/ami-technical-test--plain.jsonl` | 725879 | 2026-10-12T19:07:20+02:00 | `bb13a2cf12f9c687c01c14393040a2eb09f4bb2c819017f3e8246befcb5df62d` |
| `D:/contextvoice-data/runs/baselines-real/public-full-parakeet-cpu-guarded/companion-ami.json` | 3738648 | 2026-10-12T19:30:44+02:00 | `deeedb9e25be89dd225cc94b1bb5b8fa9adef2f8b4153a9ac649406fd6420627` |
| `D:/contextvoice-data/runs/baselines-real/public-full-parakeet-cpu-guarded/companion-hear.json` | 4600374 | 2026-10-12T19:30:45+02:00 | `fa0caf9b8115f28ae617c33894aca4db913e4d1956fed6ff4bc843ba6a944e5e` |
| `D:/contextvoice-data/runs/baselines-real/public-full-parakeet-cpu-guarded/contextasr-english--aliases.jsonl` | 1693629 | 2026-10-12T19:18:52+02:00 | `da3b63e6d2e50f2320f077d738b92f483df01f4e0cbadf1ea683df6b41b6e71e` |
| `D:/contextvoice-data/runs/baselines-real/public-full-parakeet-cpu-guarded/contextasr-english--plain.jsonl` | 1693891 | 2026-10-12T19:17:59+02:00 | `1a451931bcd6b33260eb2781cbb7d1bfc3f06197d1d0b273e88762275883af2a` |
| `D:/contextvoice-data/runs/baselines-real/public-full-parakeet-cpu-guarded/hearincontext-english--aliases.jsonl` | 854933 | 2026-10-12T19:19:36+02:00 | `c6d5a32442a0c1a323df35d0b833f45ef40544f7f0e7fd7378d4871cc6826aa3` |
| `D:/contextvoice-data/runs/baselines-real/public-full-parakeet-cpu-guarded/hearincontext-english--plain.jsonl` | 845774 | 2026-10-12T19:19:28+02:00 | `386386bab4a54a93c759d380518929de4e297a69a3cddce4059bbfa21c9f20ba` |
| `D:/contextvoice-data/runs/baselines-real/public-full-parakeet-cpu-guarded/librispeech-test-clean--aliases.jsonl` | 1069336 | 2026-10-12T19:05:06+02:00 | `530efad2e791567d9bc46686474dbad5ce9fd57f477045584ea5ba4454836089` |
| `D:/contextvoice-data/runs/baselines-real/public-full-parakeet-cpu-guarded/librispeech-test-clean--plain.jsonl` | 1069838 | 2026-10-12T19:04:58+02:00 | `5650392cad742fa49829fa9a7f93cb3267be1d4b3389d9b46eb355a0b80be1d2` |
| `D:/contextvoice-data/runs/baselines-real/public-full-parakeet-cpu-guarded/report.json` | 95566 | 2026-10-12T19:19:36+02:00 | `ec98e96edbf346ad6793054a3ad10e475cef79a9795dafcf0b74e46058203441` |
| `D:/contextvoice-data/runs/baselines-real/public-full-whisper-gpu-acoustics-hints/artifacts/dev-settings.json` | 45204 | 2026-10-12T20:07:59+02:00 | `fdcf60a50e04f3977301afb49d6cda24bea75f2f7c945da996400378a2ef2cc8` |
| `D:/contextvoice-data/runs/baselines-real/public-full-whisper-gpu-acoustics-hints/librispeech-test-clean--acoustics.jsonl` | 162432 | 2026-10-12T20:09:04+02:00 | `70ea4ab31004cb0ba4d84bc7c7838b2de4da1290c8ba88157281853c7f7151fb` |
| `D:/contextvoice-data/runs/baselines-real/public-full-whisper-gpu-acoustics-hints/report.json` | 57013 | 2026-10-12T20:16:59+02:00 | `0d9a8d526a83491b284a375dd86e288a4e8034ca351e692a465964afdaf2b6a5` |
| `D:/contextvoice-data/runs/baselines-real/public-human-cache-ready.json` | 151927 | 2026-10-12T19:16:00+02:00 | `74ef3466e7545f0d8f53884d9aa02a0d33779749ea776a6bac223076d286364f` |
| `D:/contextvoice-data/runs/baselines-real/public-human-timing-provenance.json` | 25207 | 2026-10-12T19:25:57+02:00 | `00913e3acd7addcf66292b9449b390912c6da0491c366abf5721d3feba586d0e` |
| `D:/contextvoice-data/runs/baselines-real/public12-parakeet-cpu/ami-technical-test--aliases.jsonl` | 41612 | 2026-10-12T17:52:04+02:00 | `f7b39b68d223bc702dd78aa6d697c0e13b5b7a31d912284837425c020b250738` |
| `D:/contextvoice-data/runs/baselines-real/public12-parakeet-cpu/ami-technical-test--plain.jsonl` | 41623 | 2026-10-12T17:52:03+02:00 | `297420a45e10c3d0dcc863b4ab8388efa42369d24f7898344d7d54ec9c3f6dca` |
| `D:/contextvoice-data/runs/baselines-real/public12-parakeet-cpu/companion-ami.json` | 103259 | 2026-10-12T17:57:36+02:00 | `487d5ba56a018b05e592e882b476b23e5fd1e76cf032ba9a6e6259bd42a6b165` |
| `D:/contextvoice-data/runs/baselines-real/public12-parakeet-cpu/contextasr-english--aliases.jsonl` | 170454 | 2026-10-12T17:53:12+02:00 | `e191559037fc128b9c64c0a2e589c6a954fb3e4db7a6b27f5a21c633ea967c4e` |
| `D:/contextvoice-data/runs/baselines-real/public12-parakeet-cpu/contextasr-english--plain.jsonl` | 170452 | 2026-10-12T17:53:11+02:00 | `91cacc630ac076f96683cb5395699dc10bea2c05e30bc9362052f78d9461577b` |
| `D:/contextvoice-data/runs/baselines-real/public12-parakeet-cpu/librispeech-test-clean--aliases.jsonl` | 64899 | 2026-10-12T17:51:56+02:00 | `e76aee30f76398c0c800984e56f40e4789e5e768bffddba6640e855d3fc40749` |
| `D:/contextvoice-data/runs/baselines-real/public12-parakeet-cpu/librispeech-test-clean--plain.jsonl` | 64940 | 2026-10-12T17:51:55+02:00 | `1422d564e18bc909a55c0cc7707cd2a4513af1473b3bcf4bb15e2b8541969093` |
| `D:/contextvoice-data/runs/baselines-real/public12-parakeet-cpu/report.json` | 41555 | 2026-10-12T17:53:13+02:00 | `3fdf325a092dc6a57f8af3175f5532a024e43e7e11dcd6f95bd68df026a64c26` |
| `D:/contextvoice-data/runs/baselines-real/READY_BASELINES_REAL.json` | 2159 | 2026-10-12T20:22:20+02:00 | `56b78056e77b055b6cc6207ae1a1eabae8c7d65a609f8f9d94d687737aebd48e` |
| `D:/contextvoice-data/runs/baselines-real/results-summary.json` | 647499 | 2026-10-12T19:39:29+02:00 | `4116b70a6417014e1bcea5bf93b35ba94fffab1f501fe4856635cf86c8932bd1` |
| `D:/contextvoice-data/runs/fusion-acoustic/coding-dev64-constrained-v1.json` | 600399 | 2026-10-12T19:02:57+02:00 | `239ddc8a27de9d8a43783240018c53910c7e15db92e94dd90c4bcdf4d76883f7` |
| `D:/contextvoice-data/runs/fusion-acoustic/coding-heldout171-frozen-v2.json` | 653993 | 2026-10-12T19:28:28+02:00 | `6795bdd6bd3a92d8362d6862f1688ad78bb2d4f7d6926aab6d42ae457a54d492` |
| `D:/contextvoice-data/runs/fusion-acoustic/coding-vocabulary-release-v2.catalog/repo-click.json` | 21405 | 2026-10-12T19:11:39+02:00 | `14ad9c09d8fd3debe4aa3eca2e663021c6bd6e7f3466c56925c629ee724d93fa` |
| `D:/contextvoice-data/runs/fusion-acoustic/coding-vocabulary-release-v2.catalog/repo-express.json` | 5715 | 2026-10-12T19:11:39+02:00 | `aaef14584c498d351c429a4d485c86157041236170f99e6a01db6ed501ef756c` |
| `D:/contextvoice-data/runs/fusion-acoustic/coding-vocabulary-release-v2.catalog/repo-fastapi.json` | 23909 | 2026-10-12T19:11:39+02:00 | `1ed0534cf00fe2fb06df5bd350715e639a2a46616d7ddca382260f8777e2bed0` |
| `D:/contextvoice-data/runs/fusion-acoustic/coding-vocabulary-release-v2.catalog/repo-flask.json` | 21462 | 2026-10-12T19:11:39+02:00 | `26ae0de5b702e539e55a8677761e239f18190a67e10caa2fcc28c6001435d8d7` |
| `D:/contextvoice-data/runs/fusion-acoustic/coding-vocabulary-release-v2.catalog/repo-pydantic.json` | 22765 | 2026-10-12T19:11:39+02:00 | `fbfd6f9c9bbba30b20558965a51006667ed90674dddc96e781d1a495d33ebe8c` |
| `D:/contextvoice-data/runs/fusion-acoustic/coding-vocabulary-release-v2.catalog/repo-pytest.json` | 22326 | 2026-10-12T19:11:39+02:00 | `3724a75852775932fec4d63988d474fa712a0d50cb9423f072ebe81af89f61b6` |
| `D:/contextvoice-data/runs/fusion-acoustic/coding-vocabulary-release-v2.catalog/repo-requests.json` | 21741 | 2026-10-12T19:11:39+02:00 | `f951ac6516cd62a4b43f82a7fff8f5d002664d34841390de61e1801584d5ec60` |
| `D:/contextvoice-data/runs/fusion-acoustic/coding-vocabulary-release-v2.catalog/repo-rich.json` | 20550 | 2026-10-12T19:11:39+02:00 | `d06a9f732470412b8138c74143b6a1c0bb3bb593bd50e471b0a71798fbe74dcc` |
| `D:/contextvoice-data/runs/fusion-acoustic/coding-vocabulary-release-v2.catalog/repo-vite.json` | 23138 | 2026-10-12T19:11:39+02:00 | `c0fb45ded98e1cae07d33d52accd4f1009f9b56f7a6996714770ca83840efbb8` |
| `D:/contextvoice-data/runs/fusion-acoustic/coding-vocabulary-release-v2.catalog/repo-zod.json` | 22616 | 2026-10-12T19:11:39+02:00 | `689b3ce8962a4148a3e65651139a41744252bb7433dc8ef73495a342feedd285` |
| `D:/contextvoice-data/runs/fusion-acoustic/coding-vocabulary-release-v2.catalog/source-freeze.json` | 64167 | 2026-10-12T19:11:39+02:00 | `f3ed0778fe5bb67e2b2740cbdf0afb9ef0468f208d03a8d45d22ad880c94754e` |
| `D:/contextvoice-data/runs/fusion-acoustic/coding-vocabulary-release-v2.json` | 1685 | 2026-10-12T19:11:39+02:00 | `d28329bea1573dbcf056d1c0c048c9de23f618346bdca6f602cb6f4b454e4612` |
| `D:/contextvoice-data/runs/fusion-acoustic/controls-dev-v1.json` | 547802 | 2026-10-12T18:38:31+02:00 | `561ada89015c1a520aebb9562f20ae6af60441a6533790e7a50a75290fc2b9ba` |
| `D:/contextvoice-data/runs/fusion-acoustic/controls-dev-v2.json` | 1125584 | 2026-10-12T18:42:26+02:00 | `9936321d5188318b02e038c94de7a8a02120cf2080828e2b80955cdaa76768b2` |
| `D:/contextvoice-data/runs/fusion-acoustic/controls-dev-v3.json` | 1125584 | 2026-10-12T18:46:32+02:00 | `92bdc804784c39f21c59662839d25004bc3002c5f9e1d1564754a63a9aaeb19b` |
| `D:/contextvoice-data/runs/fusion-acoustic/controls-test-frozen-v3.json` | 172965 | 2026-10-12T18:59:35+02:00 | `475062be071dda0f468ad4ad706afb087a98b3afd23147608a3a0834ce2488da` |
| `D:/contextvoice-data/runs/fusion-acoustic/dev-coverage-suggestions.json` | 309296 | 2026-10-12T18:43:56+02:00 | `b458275606239c4d21203bd40e11e48deb722cf0ee740bc69984f7311340cdca` |
| `D:/contextvoice-data/runs/fusion-acoustic/frozen-coding-dev-v1.json` | 42205 | 2026-10-12T19:02:56+02:00 | `e8edf8d1f9d1c3f4fecc8d3fcb6f0856e3b8085b5e83da4b0b4a82e91a7732e8` |
| `D:/contextvoice-data/runs/fusion-acoustic/frozen-coding-dev-v2.json` | 45204 | 2026-10-12T19:11:39+02:00 | `fdcf60a50e04f3977301afb49d6cda24bea75f2f7c945da996400378a2ef2cc8` |
| `D:/contextvoice-data/runs/fusion-acoustic/frozen-dev-v1.json` | 16145 | 2026-10-12T18:38:31+02:00 | `4286cf884fd47b86b268cef7bee2067a1d39d78070e6050a8de5e71207456f88` |
| `D:/contextvoice-data/runs/fusion-acoustic/frozen-dev-v2.json` | 17258 | 2026-10-12T18:42:26+02:00 | `66b1cd250d1f037fa7050da8a7488976f5946d000ad89e3ccd350ccebbe79943` |
| `D:/contextvoice-data/runs/fusion-acoustic/frozen-dev-v3.json` | 17230 | 2026-10-12T18:46:32+02:00 | `7fadf5c98262ea1aef87524b475bf5256cf4373fb114922a639d7c350b6e6d77` |
| `D:/contextvoice-data/runs/fusion-calibration/controls-dev-v2.json` | 72738 | 2026-10-12T17:48:42+02:00 | `bb1c277ffe5497d5ed608d80ecb42043d3274ed979324842fd04de96ba263610` |
| `D:/contextvoice-data/runs/fusion-calibration/controls-dev-v2.source-0.jsonl` | 61385 | 2026-10-12T17:48:42+02:00 | `c20d6314b42ea1cba73d9044152482391f6ce1d40d669d0dab369774ed0e8956` |
| `D:/contextvoice-data/runs/fusion-calibration/controls-dev.json` | 71895 | 2026-10-12T17:47:43+02:00 | `9a5581d9604262fd144dbf981a204b74f87cca50cdd01b478b3d366e12972eed` |
| `D:/contextvoice-data/runs/fusion-calibration/controls-dev.source-0.jsonl` | 61385 | 2026-10-12T17:47:42+02:00 | `c20d6314b42ea1cba73d9044152482391f6ce1d40d669d0dab369774ed0e8956` |
| `D:/contextvoice-data/runs/fusion-calibration/controls-test-frozen.json` | 76526 | 2026-10-12T17:49:23+02:00 | `887052c06301cd93e54e1944bca20d3ef7cf4e74574daaa2306582691e63f3a8` |
| `D:/contextvoice-data/runs/fusion-calibration/controls-test-frozen.source-0.jsonl` | 61385 | 2026-10-12T17:49:22+02:00 | `c20d6314b42ea1cba73d9044152482391f6ce1d40d669d0dab369774ed0e8956` |
| `D:/contextvoice-data/runs/fusion-calibration/frozen-dev-v2.json` | 8316 | 2026-10-12T17:48:42+02:00 | `184b8718b24e6f10bcc855c4cdb24f7a7ab40bef337087858b7e900af4cbf792` |
| `D:/contextvoice-data/runs/fusion-calibration/frozen-dev.json` | 8292 | 2026-10-12T17:47:43+02:00 | `6256a914d7233457388e1a5ba79fbc1537f9709f638ef9f0e395d314997dd636` |
| `D:/contextvoice-data/runs/fusion-calibration/paired-test-frozen.json` | 78834 | 2026-10-12T17:50:37+02:00 | `ab09b8ad961c34defbf7a1e9e9259fa1595ed3840042bf5ca1a38f16d151f178` |
| `D:/contextvoice-data/runs/fusion-calibration/paired-test-frozen.source-0.jsonl` | 58980 | 2026-10-12T17:50:37+02:00 | `bd95e02de72a3dc43107decf37d8b2b9be9cbc158e0479d7626a622ac1720066` |
| `D:/contextvoice-data/runs/fusion-calibration/pilot-phones-frozen-ablation.json` | 140148 | 2026-10-12T17:50:38+02:00 | `0e6f5a342261982629499ea80229545614fa7c0247ff5004bd3a5a90fcef9468` |
| `D:/contextvoice-data/runs/fusion-calibration/pilot-phones-frozen-ablation.source-0.jsonl` | 71197 | 2026-10-12T17:50:37+02:00 | `42ddb8a7bf4243c680da1587ccab510514a426293a85cd9a8cf68a5e1da6ac81` |
| `D:/contextvoice-data/runs/fusion-calibration/pilot-phones-frozen.json` | 59005 | 2026-10-12T17:49:45+02:00 | `ca7274551770231ae2e47b77ac6f37bc51a79b41d1b2188b2b56684f31e44377` |
| `D:/contextvoice-data/runs/fusion-calibration/pilot-phones-frozen.source-0.jsonl` | 71197 | 2026-10-12T17:49:45+02:00 | `42ddb8a7bf4243c680da1587ccab510514a426293a85cd9a8cf68a5e1da6ac81` |
| `D:/contextvoice-data/runs/fusion-calibration/review40-frozen.json` | 61622 | 2026-10-12T17:49:33+02:00 | `7f491b25085a64b9be2669f3e707ead4f4ff3fd2608529c9d28bd8e761ae8dea` |
| `D:/contextvoice-data/runs/fusion-calibration/review40-frozen.source-0.jsonl` | 58980 | 2026-10-12T17:49:25+02:00 | `bd95e02de72a3dc43107decf37d8b2b9be9cbc158e0479d7626a622ac1720066` |
| `D:/contextvoice-data/runs/decoder-real/app-controls-test.json` | 89720 | 2026-10-12T18:07:30+02:00 | `7b0f608c771bd24613fab34fe695d2f522a28be12d3f2fe31088e7e686416665` |
| `D:/contextvoice-data/runs/decoder-real/app-pilot-test.json` | 480166 | 2026-10-12T17:59:47+02:00 | `40b77882b6ac70b26176afd507e1af7078a66afd1c340b9a5206f63468a40b2c` |
| `D:/contextvoice-data/runs/decoder-real/context-frozen.json` | 14531 | 2026-10-12T17:31:22+02:00 | `063f15da190bf336ee396ec43a91fa100daf93f69d3e66c3a27e764155a9711e` |
| `D:/contextvoice-data/runs/decoder-real/context-replay-summary.log` | 4281 | 2026-10-12T18:11:30+02:00 | `6e68bf2251ea9bb1e776023ef8106037158881a3ee577164df3c04b1bd93f481` |
| `D:/contextvoice-data/runs/decoder-real/controls-context-test-canonical.json` | 2460045 | 2026-10-12T18:03:50+02:00 | `a369d5c553ba82d1de604df821df102c0f1c0054787b65a379e6acf10f54c4ca` |
| `D:/contextvoice-data/runs/decoder-real/controls-context-test-final.json` | 2867864 | 2026-10-12T18:06:50+02:00 | `9ec2b990698bbcdc95d4a9024daa8c1d14ee31da1c02a37121554405763e8b49` |
| `D:/contextvoice-data/runs/decoder-real/controls-context-test.json` | 196747 | 2026-10-12T17:36:38+02:00 | `7ea66f1c4d229530a35b5cc7239b3db2914e9ee15f70b0921eeb95185c4d8ba7` |
| `D:/contextvoice-data/runs/decoder-real/controls-four-contexts-test.json` | 447630 | 2026-10-12T18:11:30+02:00 | `1f9c097093f4462d028a509a1a87905cdd488768ff4c42e9f7f9987aa52cbc63` |
| `D:/contextvoice-data/runs/decoder-real/controls-nbest.jsonl` | 372662 | 2026-10-12T17:50:56+02:00 | `23a3d05f6c93f6e617d80018db74b671edde201903d2f70f60a88d2c33bb2e86` |
| `D:/contextvoice-data/runs/decoder-real/controls-phone-dev-canonical.json` | 116652 | 2026-10-12T17:56:19+02:00 | `763e5758188c8e1881a5892b30e314a7548b689e45e29fc8487a9fbe42df9e59` |
| `D:/contextvoice-data/runs/decoder-real/controls-phone-subset/manifest.jsonl` | 4270 | 2026-10-12T17:54:01+02:00 | `824b1c29f6333813a61e7749c06e795ecda587db628b9f5b2be2cd964dfcf208` |
| `D:/contextvoice-data/runs/decoder-real/controls-phone-subset/selection.json` | 191 | 2026-10-12T17:54:01+02:00 | `c1874f694bcd0aa3ff47258cccbb0f663d9aff298a82f0d022c3b82afbec1bf5` |
| `D:/contextvoice-data/runs/decoder-real/controls-phone-test-canonical.json` | 117954 | 2026-10-12T17:56:20+02:00 | `700a539657679e392dac57130ddbafb06ccd0b0e18f60950be815234b68b360a` |
| `D:/contextvoice-data/runs/decoder-real/final-dev-replay.log` | 9339 | 2026-10-12T18:16:33+02:00 | `aae39a23ae34f673bf14c8a55f91b27d4146254e6c581e60009cf4403821ef35` |
| `D:/contextvoice-data/runs/decoder-real/final-test-replay.log` | 7724 | 2026-10-12T18:16:39+02:00 | `c23b3a7d07b20110765f10abd9a3b8b1b16ea081e1c1d07ba45ed0aca94a27bf` |
| `D:/contextvoice-data/runs/decoder-real/install-whisper.log` | 310 | 2026-10-12T17:51:31+02:00 | `11b9f47a72dc5c05a9c59c14c8b4384b0ee74baaa0eb214fe51562c2423b23ce` |
| `D:/contextvoice-data/runs/decoder-real/phone-frozen-canonical.json` | 41871 | 2026-10-12T17:54:11+02:00 | `e0342011d2de36b446b6bad87eee1e22e06dd0ee8a6947d125c99b28ba6dc9a1` |
| `D:/contextvoice-data/runs/decoder-real/phone-frozen-initial.json` | 14786 | 2026-10-12T17:38:46+02:00 | `ac57fc446e5b587a93cbf12aac964b1d44d35daf09eace0d50f910369871e930` |
| `D:/contextvoice-data/runs/decoder-real/phone-frozen.json` | 14784 | 2026-10-12T17:43:32+02:00 | `7cd3a2c5d3a291d7b57b9704f5a2471adbc446a9fcfd459d045ff8fd5fd0934a` |
| `D:/contextvoice-data/runs/decoder-real/pilot-context-dev-corrected.json` | 364247 | 2026-10-12T17:34:55+02:00 | `7c302cf86a935a4aa2b5334939e14472c37a622259c7117926c0b43de39b23dc` |
| `D:/contextvoice-data/runs/decoder-real/pilot-context-dev.json` | 268915 | 2026-10-12T17:32:24+02:00 | `21e6e1aba36800f066aba3b9997aa1c2668a3288f8249674dc6888dfa0f5fc3b` |
| `D:/contextvoice-data/runs/decoder-real/pilot-context-test.json` | 159222 | 2026-10-12T17:35:30+02:00 | `e78b8e56eca1a137ca34ba932f4e8f901e99711f5bf43a3722eefa710fcc5c7a` |
| `D:/contextvoice-data/runs/decoder-real/pilot-nbest.jsonl` | 71197 | 2026-10-12T17:25:02+02:00 | `42ddb8a7bf4243c680da1587ccab510514a426293a85cd9a8cf68a5e1da6ac81` |
| `D:/contextvoice-data/runs/decoder-real/pilot-phone-dev-canonical.json` | 733756 | 2026-10-12T17:54:49+02:00 | `c4f96eade95acdd744708d079e68bb12b84be99e8c97f286770f85e5ae1bc982` |
| `D:/contextvoice-data/runs/decoder-real/pilot-phone-dev-final.json` | 807475 | 2026-10-12T18:16:33+02:00 | `2f7520bd9ecc853260e71a6b37cac1e45bc0b6d8505d5107bb1de65832fc0cb9` |
| `D:/contextvoice-data/runs/decoder-real/pilot-phone-dev-initial.json` | 443325 | 2026-10-12T17:41:04+02:00 | `f228bacf9e9af640a43fea75beb44df57edec212c27b8d55da47f6ee2cb78fcc` |
| `D:/contextvoice-data/runs/decoder-real/pilot-phone-dev.json` | 443881 | 2026-10-12T17:43:40+02:00 | `71bd1d8eb7c62040c3e65fb424b1972ba7e79ac5a7500d2d152ca05e69bed594` |
| `D:/contextvoice-data/runs/decoder-real/pilot-phone-test-canonical.json` | 318055 | 2026-10-12T17:55:11+02:00 | `094c794e465611cc7ff95768fc24c7d4c5fd0d2f68ef215b59806fc6ca13972a` |
| `D:/contextvoice-data/runs/decoder-real/pilot-phone-test-final.json` | 350838 | 2026-10-12T18:16:39+02:00 | `e5894cb578dc2336916814c52e9a5dc4b4e82ffdc4cff3ea25831efb3009e957` |
| `D:/contextvoice-data/runs/decoder-real/pilot-phone-test.json` | 198062 | 2026-10-12T17:45:27+02:00 | `4b8084a1c580d1bd8d51ff23c8a10ee720affee52444a7af6eb896c5cf00e64c` |
| `D:/contextvoice-data/runs/decoder-real/trie-dev.json` | 169463 | 2026-10-12T17:55:15+02:00 | `fd29ec6dee0b33e17cdf50e6679f8c12fcf5d5ec94c2d3e39de78737bd360d8c` |
| `D:/contextvoice-data/runs/decoder-real/trie-frozen.json` | 814 | 2026-10-12T17:55:15+02:00 | `fff8c3f357c972e5cebb755714586749d12439e600bd1c83cc77d2353051dda8` |
| `D:/contextvoice-data/runs/decoder-real/trie-test.json` | 57898 | 2026-10-12T17:55:46+02:00 | `4190303f4dae66383b9286edb8f0e8b95be14234c4ed01f56769b574b2e20d12` |
| `D:/contextvoice-data/runs/decoder-controls/coding-dev64-pairs.audit.json` | 617 | 2026-10-12T18:59:25+02:00 | `e46826f9c3a1f7fdde2a630be45927c0ae8465af277fddc6768e47e54da99f53` |
| `D:/contextvoice-data/runs/decoder-controls/coding-dev64-pairs.jsonl` | 488597 | 2026-10-12T18:59:25+02:00 | `34b819c138b6be4d64e61ae245c0d913c271d26c7fa3a0e312b62a46d9ff3d2e` |
| `D:/contextvoice-data/runs/decoder-controls/coding-dev64-r8-r9-llm-app.json` | 5808342 | 2026-10-12T18:59:28+02:00 | `16f1b87be16adfe8de609467a08161cfffc338a687371fb04eb537afe4d82a03` |
| `D:/contextvoice-data/runs/decoder-controls/coding-dev64-score.log` | 14118 | 2026-10-12T18:59:30+02:00 | `0154ec35f331cd69aa5e76f0e4000339b1fdb29145262990875c5f88a87ec2ab` |
| `D:/contextvoice-data/runs/decoder-controls/coding-heldout171-pairs.audit.json` | 626 | 2026-10-12T19:35:20+02:00 | `e0f6e14371d92c9c2a6bc62feb4ccee19261e1b1d66ba637a6410bf4059489ef` |
| `D:/contextvoice-data/runs/decoder-controls/coding-heldout171-pairs.jsonl` | 1323128 | 2026-10-12T19:35:20+02:00 | `98f7b9c5b7a97e3b1d2c4487a2b74f5553bb2cb1db986209a434388be0acd1a7` |
| `D:/contextvoice-data/runs/decoder-controls/controls-dev-deterministic.json` | 1412380 | 2026-10-12T18:40:21+02:00 | `93403e4d2213bf3caf9038a072432ff78b5db9afdeef8c2e079f1e14c71b52d1` |
| `D:/contextvoice-data/runs/decoder-controls/controls-dev-frozen-r8-r9-ready.json` | 1764 | 2026-10-12T18:57:21+02:00 | `a25199a73c437967d82467d022b099c692cace0836af7886db2ac173bbe9b288` |
| `D:/contextvoice-data/runs/decoder-controls/controls-dev-frozen-ready.json` | 4945 | 2026-10-12T18:44:58+02:00 | `f9171845204aa9346246557575d7026fa093cee8723bd11e07dafb900b8ff5f3` |
| `D:/contextvoice-data/runs/decoder-controls/controls-dev-llm-app.json` | 1447542 | 2026-10-12T18:43:50+02:00 | `707825e3abfeb75168a2dbd6cb0c6c2305dd934c1778eed4d86d96dfa2ac0d7c` |
| `D:/contextvoice-data/runs/decoder-controls/controls-dev-pairs.audit.json` | 634 | 2026-10-12T18:34:56+02:00 | `2bc63653a0875f806d84a3508ca219445fe67c77d1860837e70d68624825093a` |
| `D:/contextvoice-data/runs/decoder-controls/controls-dev-pairs.jsonl` | 290274 | 2026-10-12T18:34:56+02:00 | `89415b6ec2cf043a9658d00266b2e9c83f78d001728ad93a7c56bc7ffdd342fb` |
| `D:/contextvoice-data/runs/decoder-controls/controls-dev-r8-r9-llm-app.json` | 1451892 | 2026-10-12T18:56:46+02:00 | `183719622bf9a23dd05c29eb20276853a5ba12a748e33efd1b28e8c6d57d04fd` |
| `D:/contextvoice-data/runs/decoder-controls/controls-frozen-r8-r9.json` | 82726 | 2026-10-12T18:56:45+02:00 | `6ab66c009aa62881b3c8d121e2e547f74dd8eebe306e09b410005ccceffebcf2` |
| `D:/contextvoice-data/runs/decoder-controls/controls-frozen.json` | 82401 | 2026-10-12T18:40:21+02:00 | `c963355900b6346af4f159c252bb9572432eff699d8685a875606c865aed77f8` |
| `D:/contextvoice-data/runs/decoder-controls/controls-test-pairs.audit.json` | 650 | 2026-10-12T18:58:26+02:00 | `15807aeeb97075a3e5cb27a7516a8ff61ff32f183b4f1d7dd6cffbb4de43ae0f` |
| `D:/contextvoice-data/runs/decoder-controls/controls-test-pairs.jsonl` | 367411 | 2026-10-12T18:58:26+02:00 | `968ab5370e3d681fe5b0c81ac21831dda2e7383ba638ad594dc291018964264b` |
| `D:/contextvoice-data/runs/decoder-controls/controls-test-r8-r9-llm-app.json` | 1791010 | 2026-10-12T18:58:28+02:00 | `c31387ab17f67fe9ba69204453e41cc9fdbd5e9afbc6d3602b68e3e706dd9392` |
| `D:/contextvoice-data/runs/decoder-controls/dev-llm-app-v2.log` | 14411 | 2026-10-12T18:43:50+02:00 | `3f7b75f14df9f4bc07d86b8819f8ef1d717fcc061570c18487310fccd36b459b` |
| `D:/contextvoice-data/runs/decoder-controls/dev-llm-app.log` | 0 | 2026-10-12T18:41:33+02:00 | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` |
| `D:/contextvoice-data/runs/decoder-controls/dev-r8-r9-rebind.log` | 14415 | 2026-10-12T18:56:46+02:00 | `d8339b917af8f6b899a4a42fe9329abf09f3b2989dc6384d6a2323b7b75f3f43` |
| `D:/contextvoice-data/runs/decoder-controls/full-coding-cache-inventory-after-handoff.json` | 178609 | 2026-10-12T19:01:47+02:00 | `403694c777f23ba672cf346536d67e02f13250ba59d582e0eacdd4312b0375bf` |
| `D:/contextvoice-data/runs/decoder-controls/full-coding-cache-inventory.json` | 171181 | 2026-10-12T18:44:28+02:00 | `6f9736354f6149daf205ce7b57f364449d6c4dfa98a2020f7d4cd374b8e5ae9d` |
| `D:/contextvoice-data/runs/decoder-controls/matched-controls69-llm-app.json` | 1737308 | 2026-10-12T19:37:41+02:00 | `03a8cf35659f07bc5ce0f0deec546e920ec3e9ab67a55f3e80cf9d20ecec24a4` |
| `D:/contextvoice-data/runs/decoder-controls/matched-controls69-offline-reproduction.json` | 1737427 | 2026-10-12T20:19:03+02:00 | `1fac25b8079f3808a1e54718d595ee09118c815371fae5a04ab26b424cabbf21` |
| `D:/contextvoice-data/runs/decoder-controls/matched-controls69-score.log` | 14484 | 2026-10-12T19:37:41+02:00 | `3eb6a277c0fc4a69a37fa00c03aeb333f7b5eccde70f97a8c9caf66eb82773b2` |
| `D:/contextvoice-data/runs/decoder-controls/matched-dev110/cohort.json` | 2120 | 2026-10-12T19:13:20+02:00 | `9cd6904bb98a6620c8ec2345d9a183d818f6ffbafa61306232b43994c2cea94a` |
| `D:/contextvoice-data/runs/decoder-controls/matched-dev110/manifest.jsonl` | 48064 | 2026-10-12T19:13:20+02:00 | `d993b4ba52f186b7e4aabbeb76f6ac2c6349c10d5d461ec1025de803fc96e138` |
| `D:/contextvoice-data/runs/decoder-controls/matched-dev110/pairs.jsonl` | 728714 | 2026-10-12T19:13:20+02:00 | `1560dc4ac541e767c988048d517f6010fc671e96ed7a7064db5feb9eea41564f` |
| `D:/contextvoice-data/runs/decoder-controls/matched-dev110-bounded-llm.json` | 7058294 | 2026-10-12T19:33:02+02:00 | `e6d25df709a67216dba9d9c0407053fa9f51ff54bdda2da673eca789252d8d13` |
| `D:/contextvoice-data/runs/decoder-controls/matched-dev110-bounded-llm.trial-0.json` | 739492 | 2026-10-12T19:31:17+02:00 | `69b164426a2e64cca1a616bf1a1e826e08ea79c9b2a9bcefcee94dceb7184bbf` |
| `D:/contextvoice-data/runs/decoder-controls/matched-dev110-bounded-llm.trial-1.json` | 739432 | 2026-10-12T19:31:19+02:00 | `32050bd1d99725de58f5b973e98e2e3d3fc80d15d03d2dcdec9bb00705388d5f` |
| `D:/contextvoice-data/runs/decoder-controls/matched-dev110-bounded-llm.trial-2.json` | 739462 | 2026-10-12T19:31:21+02:00 | `56aec03c8abb3463e021e1d6f8451cd8d8ede683d9ae53a1b0cc49dd2c0e9e97` |
| `D:/contextvoice-data/runs/decoder-controls/matched-dev110-bounded-llm.trial-3.json` | 740118 | 2026-10-12T19:32:40+02:00 | `0686c67c75f87126ae92a1b1c8d2da8998a8db7e3c29d79d5fcb09e39a64cbe2` |
| `D:/contextvoice-data/runs/decoder-controls/matched-dev110-bounded-llm.trial-4.json` | 740112 | 2026-10-12T19:32:57+02:00 | `561f1fce70d972c21fc8aa55117ba0843d371c2fb4b95e45478be1ad6b03db00` |
| `D:/contextvoice-data/runs/decoder-controls/matched-dev110-bounded-llm.trial-5.json` | 740788 | 2026-10-12T19:32:58+02:00 | `dc05468a56faef063f475c5b418e12e0400f9da2aed196b087de0ca8490dad8e` |
| `D:/contextvoice-data/runs/decoder-controls/matched-dev110-bounded-tune.log` | 57863 | 2026-10-12T19:33:02+02:00 | `de9937725948959ab649f44ffc7699cd21a642f2f33068ba7c8f42a53767f258` |
| `D:/contextvoice-data/runs/decoder-controls/matched-dev110-frozen-ready.json` | 11500 | 2026-10-12T19:34:06+02:00 | `05b27bf54705f8a5dc4b6e8676df33d3a0343c0d363352bd994af8bf4cf406bd` |
| `D:/contextvoice-data/runs/decoder-controls/matched-dev110-llm.trial-0.json` | 739338 | 2026-10-12T19:25:56+02:00 | `51945080da2dc4764f7dbb0afaa7b34974a7cd37cd630d8fbd00c3a08b5f4abf` |
| `D:/contextvoice-data/runs/decoder-controls/matched-dev110-tune.log` | 7247 | 2026-10-12T19:31:10+02:00 | `e13f979b75d4e5ce2825bdf7150cdb7029e43460c357cb679ebfc4e26272725e` |
| `D:/contextvoice-data/runs/decoder-controls/matched-evidence-audit.json` | 13376 | 2026-10-12T19:51:03+02:00 | `d2c88e49483ab5f0786a154bb6ac86ac8762496553e37f17b165eea94efeed66` |
| `D:/contextvoice-data/runs/decoder-controls/matched-frozen-dev110-guarded-source.json` | 66109 | 2026-10-12T20:07:28+02:00 | `6fc384f3d8d6f5f22676e228c235cec807ee0122939c6fffee1dfcd0c41b2a97` |
| `D:/contextvoice-data/runs/decoder-controls/matched-frozen-dev110-rebased-source.json` | 66229 | 2026-10-12T20:18:33+02:00 | `1d813d68faf2c5e584061aea191be77d337a7111cd54b70a450f1b64f1d0187c` |
| `D:/contextvoice-data/runs/decoder-controls/matched-frozen-dev110.json` | 65510 | 2026-10-12T19:32:58+02:00 | `680b9da45a137a29935fd8b181511d2862a825304e895537c9917c656d93236c` |
| `D:/contextvoice-data/runs/decoder-controls/matched-guard-inventory-equivalence.json` | 876 | 2026-10-12T20:07:28+02:00 | `8eb55a7601f161a92cf64515aa6a3075d771d1e4683855f77d581693e831ca37` |
| `D:/contextvoice-data/runs/decoder-controls/matched-heldout171-llm-app.json` | 17207735 | 2026-10-12T19:42:26+02:00 | `6ac1395bd846bd355c3b97f437690c27ae2747783f788cd7aca2de9058d4924d` |
| `D:/contextvoice-data/runs/decoder-controls/matched-heldout171-offline-reproduction.json` | 17209499 | 2026-10-12T20:19:17+02:00 | `6c40c99f5d9b13f366021fbef70689d743427c4eca952bc4753beb557c7e4ed7` |
| `D:/contextvoice-data/runs/decoder-controls/matched-heldout171-score.log` | 19356 | 2026-10-12T19:42:27+02:00 | `3a17de662b004a67b7613d79adeefe152a76556c7f7c8a95e5baaacf3c6c902c` |
| `D:/contextvoice-data/runs/decoder-controls/matched-rebased-inventory-equivalence.json` | 876 | 2026-10-12T20:18:33+02:00 | `8eb55a7601f161a92cf64515aa6a3075d771d1e4683855f77d581693e831ca37` |
| `D:/contextvoice-data/runs/decoder-controls/matched-rebased-replay-audit.json` | 12210 | 2026-10-12T20:19:42+02:00 | `6acfe840d4986f2dbc8f1c40ef14649881eaec67b51bb15f7108e51f2c0a7a36` |
| `D:/contextvoice-data/runs/decoder-controls/matched-rebased-replay-equivalence.json` | 640 | 2026-10-12T20:21:20+02:00 | `1f626179ac65641383c746e357462382b63c93881368270760bfa0cc3c435560` |
| `D:/contextvoice-data/runs/decoder-controls/test-r8-r9-score.log` | 15255 | 2026-10-12T18:58:28+02:00 | `5b475d7b69f97334db5dab05f39c466e1c49660e9f1b2a5c42eac0604ea912a9` |
| `D:/contextvoice-data/runs/decoder-controls/tune-v2.log` | 14503 | 2026-10-12T18:40:21+02:00 | `dd6bef5df9561aa4941564e000b4cd06c45bc7aee624f89081a0d78709826655` |
| `D:/contextvoice-data/runs/decoder-controls/tune.log` | 0 | 2026-10-12T18:39:31+02:00 | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` |
| `D:/contextvoice-data/runs/resolver-controls/audit.json` | 3851 | 2026-10-12T17:55:46+02:00 | `3afdb449c67b216d4bc25977c39ac4b2e948bf2f86c63205bc715ecc3bcb596a` |
| `D:/contextvoice-data/runs/resolver-controls/config.json` | 377 | 2026-10-12T17:38:25+02:00 | `03a654a27546c5df64ae5c346ed341e7e00754d91bf0136131515209791b3ca0` |
| `D:/contextvoice-data/runs/resolver-controls/dev-report.json` | 9415 | 2026-10-12T17:42:19+02:00 | `932db73dcb0a87988c25d96ccbb3843f776754470a9b18dc593b900b6fa0cbe1` |
| `D:/contextvoice-data/runs/resolver-controls/dev-rows.jsonl` | 402174 | 2026-10-12T17:42:19+02:00 | `88bf7eed9cd96e8d5ff8cd31ce71e83a6066e98d5bad5a80252465d551949437` |
| `D:/contextvoice-data/runs/resolver-controls/progress.md` | 2721 | 2026-10-12T17:58:28+02:00 | `6067cf922b16a13b8d2de9b673b6264d4d4d2a439801fbe769918cbb5e091931` |
| `D:/contextvoice-data/runs/resolver-controls/v2/config.json` | 377 | 2026-10-12T17:43:42+02:00 | `03a654a27546c5df64ae5c346ed341e7e00754d91bf0136131515209791b3ca0` |
| `D:/contextvoice-data/runs/resolver-controls/v2/dev-report.json` | 9707 | 2026-10-12T17:47:47+02:00 | `fa7f8bf5010e10bbaf5907e7cd5726a7bc1dee3d0907f291de880231f9c05522` |
| `D:/contextvoice-data/runs/resolver-controls/v2/dev-rows.jsonl` | 424287 | 2026-10-12T17:47:47+02:00 | `70a03b0e986b2a88e642c930761b784cf99ed5d78175acbeec26800d9518f860` |
| `D:/contextvoice-data/runs/resolver-controls/v2/progress.md` | 339 | 2026-10-12T17:47:47+02:00 | `688b9d3a8a33ed08e9c0c4f3afc54369e8aa168262a911cba1bb7835a4b0be26` |
| `D:/contextvoice-data/runs/resolver-controls/v3/config.json` | 564 | 2026-10-12T17:48:59+02:00 | `49c8dbae396f4208f69cda15ee25574bc8b7407504bde0f9ea1270d9770a78c8` |
| `D:/contextvoice-data/runs/resolver-controls/v3/dev-report.json` | 9855 | 2026-10-12T17:51:27+02:00 | `1c9a6aa2798c2c5381f119da8641b1c796cc4e4e41f45048ff1776dc6e4a1502` |
| `D:/contextvoice-data/runs/resolver-controls/v3/dev-rows.jsonl` | 428885 | 2026-10-12T17:51:27+02:00 | `f5ef45b62810531ce56a8ce9e10f7a3aed1191c90f8d264095bfa06f2de91b86` |
| `D:/contextvoice-data/runs/resolver-controls/v3/freeze.json` | 5744 | 2026-10-12T17:51:38+02:00 | `f906a31af1798f55981c99c3db00695b4e0754528d00e9d5b023327a9c802317` |
| `D:/contextvoice-data/runs/resolver-controls/v3/progress.md` | 474 | 2026-10-12T17:58:28+02:00 | `efd7b660ebf81acca850ee005ba9b4b5f572130a2f5ec9ccc1e8af37aa9072f6` |
| `D:/contextvoice-data/runs/resolver-controls/v3/test-report.json` | 10400 | 2026-10-12T17:54:08+02:00 | `ed289faa92bc262ca2fc54347167dfd050fb05667d34575a417a096bbfd55527` |
| `D:/contextvoice-data/runs/resolver-controls/v3/test-rows.jsonl` | 542757 | 2026-10-12T17:54:08+02:00 | `c4d58a14d70f309a50a87b93ea72d304013a064ddf87ab0e79ee8384ca56dbb7` |
| `D:/contextvoice-data/runs/resolver-models/audit.json` | 1730 | 2026-10-12T19:46:03+02:00 | `4758b448e57765aa55d75a2f9a00883cbbe9a4a19e743d4da2fb0de09937e7c4` |
| `D:/contextvoice-data/runs/resolver-models/candidate-coverage.json` | 28273 | 2026-10-12T19:46:03+02:00 | `94232e227f07ad104b35fd2ed69a2ba927e9866820c8e38a3e6c0a48dd7c0227` |
| `D:/contextvoice-data/runs/resolver-models/dev-report.json` | 6438 | 2026-10-12T19:19:00+02:00 | `ac05a2edb67496944b73ebeae4b234d092b2a96f104aad6358cd7abf6914cbcc` |
| `D:/contextvoice-data/runs/resolver-models/dev-rows.jsonl` | 2151314 | 2026-10-12T19:19:00+02:00 | `ca1bbf9329d2daf00cef57c815a720517e072694fe41b20cdfc0256ad44057fc` |
| `D:/contextvoice-data/runs/resolver-models/plan.json` | 54086 | 2026-10-12T19:02:31+02:00 | `750519dc8641ba805f62b3f9226cf6a64c48bcec52119b5f88c35713e15c169f` |
| `D:/contextvoice-data/runs/resolver-models/progress.md` | 87 | 2026-10-12T19:42:59+02:00 | `75e9a58fdc9c6f53eb21e9ba41632f1578f70d67998574e62b55196c5b5d68f6` |
| `D:/contextvoice-data/runs/resolver-models/test-report.json` | 6809 | 2026-10-12T19:42:59+02:00 | `fc6474f8d75790b038a5223a608acbe47aafcd274cde2f01a67b7cee0dc82c42` |
| `D:/contextvoice-data/runs/resolver-models/test-rows.jsonl` | 2711796 | 2026-10-12T19:42:59+02:00 | `ae06d0072447cbaff9f46d8bba32e22273fbb83b1498734d463265ab5ea8d31e` |
| `D:/contextvoice-data/runs/resolver-compat/dev-compat-report.json` | 2026 | 2026-10-12T20:00:42+02:00 | `e2ce6fcfd362e436f8730bcad564231c3dedc690ff8bcf6bf79ba9df442431b0` |
| `D:/contextvoice-data/runs/resolver-compat/dev-compat-rows.jsonl` | 97534 | 2026-10-12T20:00:41+02:00 | `103cd4a65c5407896381da1640ab4505464939ae9fab2de822c321f3ac6528c7` |
| `D:/contextvoice-data/runs/resolver-compat/dev-frames.json` | 39241 | 2026-10-12T20:00:41+02:00 | `d969255f4f5b4078bcffbd07d19c317c71b7a1561283241dd5f3846e9254bba0` |
| `D:/contextvoice-data/runs/resolver-compat/historical-checks.json` | 33851 | 2026-10-12T20:00:55+02:00 | `c8e554f08d457739054622cc2237370baceaccaaf1091ea68b64c7de0b56d1df` |
| `D:/contextvoice-data/runs/resolver-compat/offline-verification/dev-compat-report.json` | 2026 | 2026-10-12T20:03:34+02:00 | `5af8c152e655445890ff453df7c3415a5b98c1c5e64aed78fea9041c61e1e440` |
| `D:/contextvoice-data/runs/resolver-compat/offline-verification/dev-compat-rows.jsonl` | 97534 | 2026-10-12T20:03:34+02:00 | `103cd4a65c5407896381da1640ab4505464939ae9fab2de822c321f3ac6528c7` |
| `D:/contextvoice-data/runs/resolver-compat/offline-verification/dev-frames.json` | 39241 | 2026-10-12T20:03:34+02:00 | `d969255f4f5b4078bcffbd07d19c317c71b7a1561283241dd5f3846e9254bba0` |
| `D:/contextvoice-data/runs/resolver-compat/offline-verification/test-compat-report.json` | 1827 | 2026-10-12T20:03:36+02:00 | `e03c0aeed28cd4d35304d057f6dd626be73b313334cc7fdf9aef1ecd591ee37a` |
| `D:/contextvoice-data/runs/resolver-compat/offline-verification/test-compat-rows.jsonl` | 121125 | 2026-10-12T20:03:36+02:00 | `1a2a0b837313b05fb4274a6c8595426b23cbff88055f36d8ad0a7fb45fec5088` |
| `D:/contextvoice-data/runs/resolver-compat/offline-verification/test-frames.json` | 48602 | 2026-10-12T20:03:36+02:00 | `d248fdb8935aeadc049da0da01b09c4dcd940dbd72924c0b9b2aeea3e5766343` |
| `D:/contextvoice-data/runs/resolver-compat/repair-plan.json` | 3697 | 2026-10-12T20:00:42+02:00 | `9fe72fc543b8db965890f714bd0d220caddc4ff7bfffad2f1d2379eb0a99f5e3` |
| `D:/contextvoice-data/runs/resolver-compat/test-compat-report.json` | 1827 | 2026-10-12T20:00:55+02:00 | `8b0723fa991f3be0af8208e76e800136d698cdf1e3e59486d40d18391a0d95f2` |
| `D:/contextvoice-data/runs/resolver-compat/test-compat-rows.jsonl` | 121125 | 2026-10-12T20:00:55+02:00 | `1a2a0b837313b05fb4274a6c8595426b23cbff88055f36d8ad0a7fb45fec5088` |
| `D:/contextvoice-data/runs/resolver-compat/test-frames.json` | 48602 | 2026-10-12T20:00:55+02:00 | `d248fdb8935aeadc049da0da01b09c4dcd940dbd72924c0b9b2aeea3e5766343` |
| `D:/contextvoice-data/runs/runtime-install/cpu-first_gpu-last.json` | 2338 | 2026-10-12T18:43:42+02:00 | `454a03f05453bc7a65b54cea9d9519ab13f717f10b14588e76885745dd207169` |
| `D:/contextvoice-data/runs/runtime-install/final-audit.log` | 2498 | 2026-10-12T18:51:35+02:00 | `587ec0c7d9318e9fc52770a3713c729b04c450d0ef554bf011a4586e2304d0b8` |
| `D:/contextvoice-data/runs/runtime-install/gpu-first_cpu-last.json` | 2258 | 2026-10-12T18:43:56+02:00 | `e928ed3511f6f7f4cdbf1016427e690e4d512be253bd11d79306c53b0f07c755` |
| `D:/contextvoice-data/runs/runtime-install/repair.log` | 3056 | 2026-10-12T18:46:33+02:00 | `372fd4c8cf5942bc7f51e60390be59929e7fbd692e8ac0f0a084021aa710da28` |
| `D:/contextvoice-data/runs/performance-gpu/dev-selection.json` | 9011 | 2026-10-12T18:15:13+02:00 | `6a26b072757ebb0ffe4fb18abd93ed3e80279bcce7c42dabc9fc06828b29d124` |
| `D:/contextvoice-data/runs/performance-gpu/gpu-authorized.json` | 180 | 2026-10-12T18:35:02+02:00 | `7e835dbda6277e01f93178ab908e0e16546b17fb9214fa057c9bdf7a3e0e2321` |
| `D:/contextvoice-data/runs/performance-gpu/gpu-complete.json` | 2363 | 2026-10-12T18:48:37+02:00 | `36defd37eac797fe9ccc80aa20ce39c9386defe98cdfada9948ed5528cf3301f` |
| `D:/contextvoice-data/runs/performance-gpu/gpu-started.json` | 799 | 2026-10-12T18:37:25+02:00 | `af2adeaf02a95ae526c51cfef75daace19259fe62ca3812ca7856d861a7a36f3` |
| `D:/contextvoice-data/runs/performance-gpu/parakeet-app-pipeline-dev12.json` | 195441 | 2026-10-12T18:43:36+02:00 | `7d39899fc9b3e2de0ed43da223d8dc835e8d3d4f362d374b6306a4cc071c2e16` |
| `D:/contextvoice-data/runs/performance-gpu/parakeet-session-pipeline-dev12.json` | 93185 | 2026-10-12T18:48:37+02:00 | `844c173b889f01bddb923d480f6425d74cdc9ae729a2b4fef95af0c32f59be08` |
| `D:/contextvoice-data/runs/performance-gpu/resident-extension-authorized.json` | 368 | 2026-10-12T18:44:59+02:00 | `5250b078a734d355a7e8ae242c67d65c87be264d1a881eff36981616869039c2` |
| `D:/contextvoice-data/runs/performance-gpu/resident-extension-started.json` | 455 | 2026-10-12T18:46:48+02:00 | `bbf293426093268c10a54e9b2d3234a8307d5f9fbd8161a127f0257757812a5b` |
| `D:/contextvoice-data/runs/performance-gpu/summary-stdout.json` | 37961 | 2026-10-12T18:48:59+02:00 | `fa80ed3b937109181a7c771ddfcc40b17493efd1794db16c2778b8ca08147547` |
| `D:/contextvoice-data/runs/performance-gpu/summary.json` | 37959 | 2026-10-12T18:48:59+02:00 | `296f50ae8a395c9749ce8dcc39408060d2c49de8ad57785d8735c82ce97c5514` |
| `D:/contextvoice-data/runs/performance-gpu/whisper-app-http-dev12.json` | 81797 | 2026-10-12T18:44:29+02:00 | `7b0afcf9fe0c0617361fa802ae3befdf55d38cfd8add3d66d7e6172b126da3e2` |
| `D:/contextvoice-data/runs/performance-gpu/whisper-app-pipeline-dev12.json` | 195418 | 2026-10-12T18:39:16+02:00 | `fcba1ed66c6da60f056152e12d6b91a4bf010bd543d6988fce6a55f476118a9f` |
| `D:/contextvoice-data/runs/performance-gpu/whisper-session-pipeline-dev12.json` | 117889 | 2026-10-12T18:47:45+02:00 | `d1722d6c409763007d81ec2fb6b7e63adb813fe0ddc6488ace113b7b2279537c` |
| `D:/contextvoice-data/runs/warm-http/gpu-authorized.json` | 185 | 2026-10-12T19:07:04+02:00 | `7570ae1398dc78cd1fcbefd33ff4f31c9874a2ea3ccf3b676df21bf65bdc3c90` |
| `D:/contextvoice-data/runs/warm-http/gpu-complete.json` | 1051 | 2026-10-12T19:09:53+02:00 | `204f54dbee3151e8de5372da9aecec26d22be079454734c4f4f835f2da5eb499` |
| `D:/contextvoice-data/runs/warm-http/gpu-started.json` | 165 | 2026-10-12T19:07:52+02:00 | `7175b9831dfea4d44959253ed3003ed26ec9d4c9335df08271ad33227db28a73` |
| `D:/contextvoice-data/runs/warm-http/lock-admitted.json` | 85 | 2026-10-12T19:07:45+02:00 | `5046dea47023c6f84aa094b006e030aa051c796bb1861372c0379abf4d94bc8b` |
| `D:/contextvoice-data/runs/warm-http/parakeet-warm.json` | 4382 | 2026-10-12T19:09:52+02:00 | `ed602e6345071ede21630169f1571f04f49d906ad5b6076fbeedebf37ec8a02d` |
| `D:/contextvoice-data/runs/warm-http/parakeet-warm.log` | 795 | 2026-10-12T19:09:52+02:00 | `5614f2c5d4a5875d4d930b613439e77190a723c42ff5283c8e1c483493608fd2` |
| `D:/contextvoice-data/runs/warm-http/parakeet-warm.supervisor.json` | 175 | 2026-10-12T19:09:53+02:00 | `febca3b1f2d5fc5b1f9b79f35b0d0fb8fea4b01a23388c68770c78ecd6241643` |
| `D:/contextvoice-data/runs/warm-http/prepared.json` | 244 | 2026-10-12T18:59:55+02:00 | `6ed12ea32c487df31606f175b8aa9d22aa8ce8838d4f6b6e08870ba105df0f89` |
| `D:/contextvoice-data/runs/warm-http/pytest-final.log` | 102 | 2026-10-12T19:15:49+02:00 | `fd43bad68934223547d0a7a01cafd6c656391dfb1a43a0da99021380e7d0052e` |
| `D:/contextvoice-data/runs/warm-http/pytest-rebased-final.log` | 101 | 2026-10-12T19:16:40+02:00 | `820c62ec3b3e8c8544e6d469bf8220dc1b1625569501edf6fca1cd309646291b` |
| `D:/contextvoice-data/runs/warm-http/summary.json` | 8735 | 2026-10-12T19:15:52+02:00 | `c01ac63f12e440fc7b1e8914a57cfa4fd87fc047766aa6c9ea864d334eb5884c` |
| `D:/contextvoice-data/runs/warm-http/whisper-warm.json` | 1602621 | 2026-10-12T19:08:58+02:00 | `b2a78c4d83be386d874a69d37c31318872cb32b77d244e37d8ab2bb212004502` |
| `D:/contextvoice-data/runs/warm-http/whisper-warm.log` | 0 | 2026-10-12T19:07:52+02:00 | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` |
| `D:/contextvoice-data/runs/warm-http/whisper-warm.supervisor.json` | 175 | 2026-10-12T19:08:59+02:00 | `af8ef8ec2414ee04641ba0a81a7635523d2ca75dd976a3902c943744ef1995b3` |
| `D:/contextvoice-data/runs/context-transport/transport-audit-final.json` | 390362 | 2026-10-12T18:57:39+02:00 | `4dfd0a169fba5264a8aa131bca1e3d5e786b792c433bb3d2073971e0887b5a7e` |
| `D:/contextvoice-data/runs/context-transport/transport-audit.json` | 390362 | 2026-10-12T18:51:46+02:00 | `8516282efeba79d3471dc7ced8ba4803ee88f955eb1c90dade8670bf4527f5b8` |
| `D:/contextvoice-data/runs/error-analysis/current/dev-records.json` | 11890118 | 2026-10-12T18:56:43+02:00 | `3948fb5b2f57728befad79fc579599e2a978c25127788d037ac517c021de4677` |
| `D:/contextvoice-data/runs/error-analysis/current/report.md` | 13954 | 2026-10-12T18:57:38+02:00 | `9a3ba7c2626ad11032b4b06cc37fbb8698cc7cc7d64247b012abc29560697d2e` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/00ee2a04558eefa00f2b302ffe927c637c856212315aa91e10143e935345b0f0.jsonl` | 11844 | 2026-10-12T18:46:50+02:00 | `00ee2a04558eefa00f2b302ffe927c637c856212315aa91e10143e935345b0f0` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/013e530b2b7d101511169cf693abcc15e08b0892861aeaeb7b168da09682db53.json` | 36668 | 2026-10-12T18:45:44+02:00 | `013e530b2b7d101511169cf693abcc15e08b0892861aeaeb7b168da09682db53` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/04d18d32d15dfee3237cb36732360a46824746b1623ca8bc1acee2a880a95191.json` | 8389 | 2026-10-12T18:56:21+02:00 | `04d18d32d15dfee3237cb36732360a46824746b1623ca8bc1acee2a880a95191` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/051512e9a2c532dd2c9e99bce8f389bdd92257c526301ff839d223f20d201f12.json` | 1356 | 2026-10-12T18:46:49+02:00 | `051512e9a2c532dd2c9e99bce8f389bdd92257c526301ff839d223f20d201f12` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/05568ad446b3e998b13e919b25f9d715632f2b5b221a95b7aa7bded30fc51556.json` | 12571 | 2026-10-12T18:56:21+02:00 | `05568ad446b3e998b13e919b25f9d715632f2b5b221a95b7aa7bded30fc51556` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/073fb5c1d5304385ca7bc564361dc5c30b8d9b8103da805fce5991af74c78a14.json` | 11495 | 2026-10-12T18:56:20+02:00 | `073fb5c1d5304385ca7bc564361dc5c30b8d9b8103da805fce5991af74c78a14` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/07ade26c5fdf6fcfbff8e46381ba32c9f21351892f4db00bf307e9935489f2bd.jsonl` | 41571 | 2026-10-12T18:46:51+02:00 | `07ade26c5fdf6fcfbff8e46381ba32c9f21351892f4db00bf307e9935489f2bd` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/07c5d86856ea5ae3f6357ec12cb8173836bde92e8a2f1adee13b7f4c9c7bec91.json` | 618 | 2026-10-12T18:46:47+02:00 | `07c5d86856ea5ae3f6357ec12cb8173836bde92e8a2f1adee13b7f4c9c7bec91` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/0800b5021c8dc3818b22c1949e1911248fdc178eb152fd584d6b1d0f1d5828c5.json` | 9169 | 2026-10-12T18:56:21+02:00 | `0800b5021c8dc3818b22c1949e1911248fdc178eb152fd584d6b1d0f1d5828c5` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/0ad146418e484ee1691d7a9a4675b33cbce8c90cb2998bfb9d774a7fe1f490a0.jsonl` | 10380 | 2026-10-12T18:46:50+02:00 | `0ad146418e484ee1691d7a9a4675b33cbce8c90cb2998bfb9d774a7fe1f490a0` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/0cd20182c73b1f37428597c80e144065887bc79395da0e1536115b4bc09443c9.jsonl` | 173742 | 2026-10-12T18:45:44+02:00 | `0cd20182c73b1f37428597c80e144065887bc79395da0e1536115b4bc09443c9` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/0cd63afea9ed9581554cbc21970adfd724fae55dda3eaac9b61cee5f54753474.jsonl` | 70543 | 2026-10-12T18:46:50+02:00 | `0cd63afea9ed9581554cbc21970adfd724fae55dda3eaac9b61cee5f54753474` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/0d439f4cf316abe2835dd2dfe1599964b47691f80677f516c1968dfee11ac67c.json` | 20076 | 2026-10-12T18:54:55+02:00 | `0d439f4cf316abe2835dd2dfe1599964b47691f80677f516c1968dfee11ac67c` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/0e6f5a342261982629499ea80229545614fa7c0247ff5004bd3a5a90fcef9468.json` | 140148 | 2026-10-12T18:46:51+02:00 | `0e6f5a342261982629499ea80229545614fa7c0247ff5004bd3a5a90fcef9468` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/119da4b4497ffd308375859a1644353a2f1a11512f72ac300f7b8e9e94e2ffdc.jsonl` | 1929463 | 2026-10-12T18:46:50+02:00 | `119da4b4497ffd308375859a1644353a2f1a11512f72ac300f7b8e9e94e2ffdc` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/11a48f4660f9a1ca9294aa43fb9f9b6755a5378774859841e62735d855b9b327.jsonl` | 154525 | 2026-10-12T18:45:43+02:00 | `11a48f4660f9a1ca9294aa43fb9f9b6755a5378774859841e62735d855b9b327` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/11cc92d687b8069c99d4149e662503886e207168e20cd76dfc5a5d802d0c6b18.json` | 1013 | 2026-10-12T18:46:47+02:00 | `11cc92d687b8069c99d4149e662503886e207168e20cd76dfc5a5d802d0c6b18` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/121e79201f5a6b054375335b2773e06fbd44fe12610779f23c56d6bdac20ccbd.json` | 984 | 2026-10-12T18:46:47+02:00 | `121e79201f5a6b054375335b2773e06fbd44fe12610779f23c56d6bdac20ccbd` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/12360168c038773fa16b9acf8e99c4e651f83a4fb458de74d4c46baa7b174a09.json` | 1095 | 2026-10-12T18:46:47+02:00 | `12360168c038773fa16b9acf8e99c4e651f83a4fb458de74d4c46baa7b174a09` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/125740a15132beb701151de2b04da6598b2915b5664c4d7b1186e012d7c64aa3.json` | 781 | 2026-10-12T18:46:50+02:00 | `125740a15132beb701151de2b04da6598b2915b5664c4d7b1186e012d7c64aa3` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/130680d36cd9d26c43e2f0ff51528ef65a9d67b79ea496e837661ab2300b98df.jsonl` | 111054 | 2026-10-12T18:46:46+02:00 | `130680d36cd9d26c43e2f0ff51528ef65a9d67b79ea496e837661ab2300b98df` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/13876cabf061f3d0db1bdc6396fdbd80433c3e224415b2d1d0f99ae861947fd8.json` | 16814 | 2026-10-12T18:56:18+02:00 | `13876cabf061f3d0db1bdc6396fdbd80433c3e224415b2d1d0f99ae861947fd8` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/1422d564e18bc909a55c0cc7707cd2a4513af1473b3bcf4bb15e2b8541969093.jsonl` | 64940 | 2026-10-12T18:46:51+02:00 | `1422d564e18bc909a55c0cc7707cd2a4513af1473b3bcf4bb15e2b8541969093` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/142f5f94db918e85657475f5fb093fb570d90a872a42ec5198b7d40fd61e2f2b.json` | 2577 | 2026-10-12T18:46:48+02:00 | `142f5f94db918e85657475f5fb093fb570d90a872a42ec5198b7d40fd61e2f2b` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/148da2f705ffd446d067157cf89695f406e1391a143f8df8e31d46698beb1d8f.json` | 367774 | 2026-10-12T18:46:52+02:00 | `148da2f705ffd446d067157cf89695f406e1391a143f8df8e31d46698beb1d8f` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/14ad9c09d8fd3debe4aa3eca2e663021c6bd6e7f3466c56925c629ee724d93fa.json` | 21405 | 2026-10-12T18:46:50+02:00 | `14ad9c09d8fd3debe4aa3eca2e663021c6bd6e7f3466c56925c629ee724d93fa` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/14f0bea46bb4ffe003becadb89281c4b6e442ce4dc7c6715a1b9e623bb0e81ef.json` | 5247 | 2026-10-12T18:56:21+02:00 | `14f0bea46bb4ffe003becadb89281c4b6e442ce4dc7c6715a1b9e623bb0e81ef` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/152d7295cd29b1c915e76e43fb2bccde5c521be36e80931b9218cf2fbc85e76c.json` | 2410 | 2026-10-12T18:46:47+02:00 | `152d7295cd29b1c915e76e43fb2bccde5c521be36e80931b9218cf2fbc85e76c` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/1594cf9596812ce0c626d14c682118e40999cfa8294c3f68f96b3f6117be4ac7.json` | 5030 | 2026-10-12T18:56:21+02:00 | `1594cf9596812ce0c626d14c682118e40999cfa8294c3f68f96b3f6117be4ac7` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/16a0a9b6e2d34ef88ed75f644c2236746a1f587bf83e984af0d8cf23d72d83b5.jsonl` | 29979 | 2026-10-12T18:46:51+02:00 | `16a0a9b6e2d34ef88ed75f644c2236746a1f587bf83e984af0d8cf23d72d83b5` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/176e6068897271e6915ac9770e39a1f27371afbaa787ce18790195f807b51654.json` | 6679 | 2026-10-12T18:56:20+02:00 | `176e6068897271e6915ac9770e39a1f27371afbaa787ce18790195f807b51654` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/185593ce1dbc1244b6e357d7456dbd780e1d00d90236595dd6b26447eb4af423.json` | 134517 | 2026-10-12T18:46:50+02:00 | `185593ce1dbc1244b6e357d7456dbd780e1d00d90236595dd6b26447eb4af423` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/1a7d2ba63209314179c2575ef28d7c045da82eee60dc26d57979c9a7c8a5c366.json` | 10807 | 2026-10-12T18:56:21+02:00 | `1a7d2ba63209314179c2575ef28d7c045da82eee60dc26d57979c9a7c8a5c366` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/1c9a6aa2798c2c5381f119da8641b1c796cc4e4e41f45048ff1776dc6e4a1502.json` | 9855 | 2026-10-12T18:46:52+02:00 | `1c9a6aa2798c2c5381f119da8641b1c796cc4e4e41f45048ff1776dc6e4a1502` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/1e185f1986e869cc3d220d8b6093f24f69b59c371d5faf8174d381bb36648d1b.json` | 37252 | 2026-10-12T18:45:43+02:00 | `1e185f1986e869cc3d220d8b6093f24f69b59c371d5faf8174d381bb36648d1b` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/1e542f86e9dc4b059fc6869fe152cb5929070b8963cfecbcd477ef21ffb8cf89.json` | 7181 | 2026-10-12T18:54:55+02:00 | `1e542f86e9dc4b059fc6869fe152cb5929070b8963cfecbcd477ef21ffb8cf89` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/1ed0534cf00fe2fb06df5bd350715e639a2a46616d7ddca382260f8777e2bed0.json` | 23909 | 2026-10-12T18:46:50+02:00 | `1ed0534cf00fe2fb06df5bd350715e639a2a46616d7ddca382260f8777e2bed0` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/1f587e3ea0329ff5eacbaadfd29b93875c2fedc1e10dc496ede2aefa499eade8.jsonl` | 818423 | 2026-10-12T18:45:44+02:00 | `1f587e3ea0329ff5eacbaadfd29b93875c2fedc1e10dc496ede2aefa499eade8` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/20513913139e37001bd2be92efa020168636ba518ca1e3431f187dbca641460d.jsonl` | 225644 | 2026-10-12T18:46:50+02:00 | `20513913139e37001bd2be92efa020168636ba518ca1e3431f187dbca641460d` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/2093e127f649edf058043a01b2884dc321a0dd433b2ace79e48e80e2a27639d1.jsonl` | 55128 | 2026-10-12T18:46:51+02:00 | `2093e127f649edf058043a01b2884dc321a0dd433b2ace79e48e80e2a27639d1` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/20d037cf0530e7f12c2c048ad0fa6f7d00703e232a0de11fef1e466cbd687aa7.json` | 641 | 2026-10-12T18:46:46+02:00 | `20d037cf0530e7f12c2c048ad0fa6f7d00703e232a0de11fef1e466cbd687aa7` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/23ce09a0fb92140463a96ce504e995f09577fa0dc268add467b61c2366b15ea2.jsonl` | 97508 | 2026-10-12T18:46:51+02:00 | `23ce09a0fb92140463a96ce504e995f09577fa0dc268add467b61c2366b15ea2` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/246d1a8b8946c07a91590861da669446605ae8b9618b3d708240018e34f69a32.json` | 2391 | 2026-10-12T18:46:49+02:00 | `246d1a8b8946c07a91590861da669446605ae8b9618b3d708240018e34f69a32` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/258865422cd435c4dce846bd83a0dee9a0d78a8772a1f2cbbb20672d04173265.json` | 637 | 2026-10-12T18:46:52+02:00 | `258865422cd435c4dce846bd83a0dee9a0d78a8772a1f2cbbb20672d04173265` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/2590a25918f82dfc58d6d4e2b2b817f3eb9f08916913452f2d69cc8612397c8f.json` | 1234 | 2026-10-12T18:46:51+02:00 | `2590a25918f82dfc58d6d4e2b2b817f3eb9f08916913452f2d69cc8612397c8f` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/26ae0de5b702e539e55a8677761e239f18190a67e10caa2fcc28c6001435d8d7.json` | 21462 | 2026-10-12T18:46:50+02:00 | `26ae0de5b702e539e55a8677761e239f18190a67e10caa2fcc28c6001435d8d7` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/2826b25f843174dc30207c14678772ad26bb1e325951f1c7824e79b8efbd6171.json` | 671 | 2026-10-12T18:46:49+02:00 | `2826b25f843174dc30207c14678772ad26bb1e325951f1c7824e79b8efbd6171` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/297420a45e10c3d0dcc863b4ab8388efa42369d24f7898344d7d54ec9c3f6dca.jsonl` | 41623 | 2026-10-12T18:46:51+02:00 | `297420a45e10c3d0dcc863b4ab8388efa42369d24f7898344d7d54ec9c3f6dca` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/2a962112234716637aafb06f52f09794e1a52f4b55259a7a1450874a5c79ae80.json` | 4841 | 2026-10-12T18:56:20+02:00 | `2a962112234716637aafb06f52f09794e1a52f4b55259a7a1450874a5c79ae80` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/2af89637f71896b27020bebe293586ae9d41641bebfc6d5a8bd4ff5d996101c8.jsonl` | 69025 | 2026-10-12T18:46:51+02:00 | `2af89637f71896b27020bebe293586ae9d41641bebfc6d5a8bd4ff5d996101c8` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/2beeb4b72a3e74cf6ce8c6923356b27df43e750f80159095513666401f16dc32.json` | 8610 | 2026-10-12T18:56:21+02:00 | `2beeb4b72a3e74cf6ce8c6923356b27df43e750f80159095513666401f16dc32` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/2c5e374f3e937c47aebb7ddb5a4964281a261517c039ed3d42c140e277a5879c.json` | 1421 | 2026-10-12T18:46:51+02:00 | `2c5e374f3e937c47aebb7ddb5a4964281a261517c039ed3d42c140e277a5879c` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/2cae18d8ac7c2146861200b6a4d43e7b1b807a0871fe4d26dc8f0449c31f0b65.json` | 728 | 2026-10-12T18:46:48+02:00 | `2cae18d8ac7c2146861200b6a4d43e7b1b807a0871fe4d26dc8f0449c31f0b65` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/2e1ca29f15bd1ebdccd890f7f61463327a4a03c6ec824593644ab12936b2d67e.json` | 3867 | 2026-10-12T18:46:51+02:00 | `2e1ca29f15bd1ebdccd890f7f61463327a4a03c6ec824593644ab12936b2d67e` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/2f7520bd9ecc853260e71a6b37cac1e45bc0b6d8505d5107bb1de65832fc0cb9.json` | 807475 | 2026-10-12T18:46:51+02:00 | `2f7520bd9ecc853260e71a6b37cac1e45bc0b6d8505d5107bb1de65832fc0cb9` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/2f7d2ba60d0d00843975ad637f5a0e20425e65782b6780185c67e59e8330e9d8.json` | 8548 | 2026-10-12T18:46:50+02:00 | `2f7d2ba60d0d00843975ad637f5a0e20425e65782b6780185c67e59e8330e9d8` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/3070785bf20e9ffcdc6b2143912770fb997ae52b6af15a0cf0c7c33a0784b6fb.json` | 1693 | 2026-10-12T18:46:48+02:00 | `3070785bf20e9ffcdc6b2143912770fb997ae52b6af15a0cf0c7c33a0784b6fb` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/3087510c5ac270b50a5578602eec47a47da21dbf8459f7083902deb4b8fd58f4.jsonl` | 50291 | 2026-10-12T18:45:43+02:00 | `3087510c5ac270b50a5578602eec47a47da21dbf8459f7083902deb4b8fd58f4` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/328113f12f3b3435215c1ef96594c7a191e1f74cd397a7fdebd674bd0956dd65.json` | 7950 | 2026-10-12T18:56:20+02:00 | `328113f12f3b3435215c1ef96594c7a191e1f74cd397a7fdebd674bd0956dd65` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/3476f92cd0c99fc380babadef6f2d4c648ec536e9f2d46351def6fe890ea6452.json` | 9120 | 2026-10-12T18:56:20+02:00 | `3476f92cd0c99fc380babadef6f2d4c648ec536e9f2d46351def6fe890ea6452` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/34aedbf0d357d65d9fd8c9eb083cf6c6203269a4649db92751de00acc9f1d6e4.json` | 18054 | 2026-10-12T18:46:51+02:00 | `34aedbf0d357d65d9fd8c9eb083cf6c6203269a4649db92751de00acc9f1d6e4` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/3553fedd0490ff73004fd65c23d44b973fc93e7f5c44187b6853232fe8a23fdc.json` | 645 | 2026-10-12T18:46:47+02:00 | `3553fedd0490ff73004fd65c23d44b973fc93e7f5c44187b6853232fe8a23fdc` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/3595ac4a4bf47de61c82d26964feae9a536c7efba27219badd0df74bd58fd144.json` | 4613 | 2026-10-12T18:56:21+02:00 | `3595ac4a4bf47de61c82d26964feae9a536c7efba27219badd0df74bd58fd144` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/3724a75852775932fec4d63988d474fa712a0d50cb9423f072ebe81af89f61b6.json` | 22326 | 2026-10-12T18:46:50+02:00 | `3724a75852775932fec4d63988d474fa712a0d50cb9423f072ebe81af89f61b6` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/3a6552e592b3c55842b3218c9b367befe65dfdb0bd9c860b5d3fb3d462f1fd32.json` | 1730 | 2026-10-12T18:46:51+02:00 | `3a6552e592b3c55842b3218c9b367befe65dfdb0bd9c860b5d3fb3d462f1fd32` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/3a8d19fafef36004db784f0137e391bce0c00477e8a17fce0e4dcec7d70f9e47.json` | 136011 | 2026-10-12T18:46:52+02:00 | `3a8d19fafef36004db784f0137e391bce0c00477e8a17fce0e4dcec7d70f9e47` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/3d572e86937f3a455e87f0df4cf67ca7f6f0c38b8dfaa9069833de8ec558603a.jsonl` | 44459 | 2026-10-12T18:45:43+02:00 | `3d572e86937f3a455e87f0df4cf67ca7f6f0c38b8dfaa9069833de8ec558603a` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/3e9132fc99e1178747dc2442ab1f740ebb4aecbf7ef1eb1d6bcae55af4b45a9d.json` | 173927 | 2026-10-12T18:46:50+02:00 | `3e9132fc99e1178747dc2442ab1f740ebb4aecbf7ef1eb1d6bcae55af4b45a9d` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/3eee0c99747dd4c42e342884fd16daa78164b532a279e0c4d586a381b5187f04.jsonl` | 61205 | 2026-10-12T18:46:51+02:00 | `3eee0c99747dd4c42e342884fd16daa78164b532a279e0c4d586a381b5187f04` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/3fb8f854852ae4e17a02ddbaa6d4cfb38c44461b6e01634c2518c35831030878.json` | 2113 | 2026-10-12T18:46:47+02:00 | `3fb8f854852ae4e17a02ddbaa6d4cfb38c44461b6e01634c2518c35831030878` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/3fdf325a092dc6a57f8af3175f5532a024e43e7e11dcd6f95bd68df026a64c26.json` | 41555 | 2026-10-12T18:46:51+02:00 | `3fdf325a092dc6a57f8af3175f5532a024e43e7e11dcd6f95bd68df026a64c26` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/4190303f4dae66383b9286edb8f0e8b95be14234c4ed01f56769b574b2e20d12.json` | 57898 | 2026-10-12T18:46:51+02:00 | `4190303f4dae66383b9286edb8f0e8b95be14234c4ed01f56769b574b2e20d12` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/41f870d9a897e6d3a2d873e5a2e78169d52d60f73191b732285fb6c81e07388e.jsonl` | 23529 | 2026-10-12T18:46:51+02:00 | `41f870d9a897e6d3a2d873e5a2e78169d52d60f73191b732285fb6c81e07388e` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/42347775a1199ab9f42064f1125058da9d888e7d95f3a6613d92168c8ef29ea7.json` | 10769 | 2026-10-12T18:56:20+02:00 | `42347775a1199ab9f42064f1125058da9d888e7d95f3a6613d92168c8ef29ea7` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/424144ce6fc73c7a0136fd5d6a1a2f02a323114e0018861af5a528c81644fe0d.json` | 1949 | 2026-10-12T18:46:47+02:00 | `424144ce6fc73c7a0136fd5d6a1a2f02a323114e0018861af5a528c81644fe0d` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/4267b1cbdbcea793815a5d73217d5304263ad3c23cdba96495c2c47543d068f4.json` | 1585 | 2026-10-12T18:46:48+02:00 | `4267b1cbdbcea793815a5d73217d5304263ad3c23cdba96495c2c47543d068f4` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/42c8b056eb4c479995c08ea9b9eab3f62b5a9911ceb83dbdee531dc8f10dc6f1.json` | 11996 | 2026-10-12T18:56:20+02:00 | `42c8b056eb4c479995c08ea9b9eab3f62b5a9911ceb83dbdee531dc8f10dc6f1` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/42ddb8a7bf4243c680da1587ccab510514a426293a85cd9a8cf68a5e1da6ac81.jsonl` | 71197 | 2026-10-12T18:46:51+02:00 | `42ddb8a7bf4243c680da1587ccab510514a426293a85cd9a8cf68a5e1da6ac81` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/4303fd4bce5fc4b2034d3698e70fcac06931784563242c6b7880d302fe2a85f9.json` | 9272 | 2026-10-12T18:56:21+02:00 | `4303fd4bce5fc4b2034d3698e70fcac06931784563242c6b7880d302fe2a85f9` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/43d4d081686579a1c88123f37090fd1ae8ca2eb272a4e9f0e7f6254c0f4af071.json` | 1345 | 2026-10-12T18:46:49+02:00 | `43d4d081686579a1c88123f37090fd1ae8ca2eb272a4e9f0e7f6254c0f4af071` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/4449be0afe956bb151e1572f514035c4ef0efcb646654c6dd3990e1cbd8b39a8.json` | 10855 | 2026-10-12T18:56:20+02:00 | `4449be0afe956bb151e1572f514035c4ef0efcb646654c6dd3990e1cbd8b39a8` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/4550b49d6d649ea06202a55116f139a3de45a8bfe192c8eb0f37e54c5dddb2a8.json` | 591 | 2026-10-12T18:46:49+02:00 | `4550b49d6d649ea06202a55116f139a3de45a8bfe192c8eb0f37e54c5dddb2a8` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/45a82c6e8ced2caadd04a005cc8f4e22e6355b30f3c69c82c136ddd0994fb8e4.json` | 1768 | 2026-10-12T18:46:49+02:00 | `45a82c6e8ced2caadd04a005cc8f4e22e6355b30f3c69c82c136ddd0994fb8e4` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/46df76e56049176550d4bc82e7d694047ae8ca1a1737cf20834e1f75c7f3768f.json` | 1986 | 2026-10-12T18:46:49+02:00 | `46df76e56049176550d4bc82e7d694047ae8ca1a1737cf20834e1f75c7f3768f` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/476c3acb625c6d3e4696810a8b77c67bf301f2ed141a083def73b2044b2504ce.json` | 1026 | 2026-10-12T18:46:48+02:00 | `476c3acb625c6d3e4696810a8b77c67bf301f2ed141a083def73b2044b2504ce` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/48acab38340aabbf0f84082cf8820872216bada0da34876bf5a59291ab1c6dee.json` | 9931 | 2026-10-12T18:56:21+02:00 | `48acab38340aabbf0f84082cf8820872216bada0da34876bf5a59291ab1c6dee` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/492c809518730810382436789c8c73c8c682ed3ca7fdda97e3d1aeeadb5848c7.json` | 2517 | 2026-10-12T18:46:46+02:00 | `492c809518730810382436789c8c73c8c682ed3ca7fdda97e3d1aeeadb5848c7` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/4a53b4c48614b56e13a1144fd5813d4d52bd8d2e2af02bbccb424753eebe6c80.json` | 2656 | 2026-10-12T18:46:48+02:00 | `4a53b4c48614b56e13a1144fd5813d4d52bd8d2e2af02bbccb424753eebe6c80` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/4ab14381f661a72f4ef5fa3f270d94191fb4c40ad79bb96b5003f98027e9ec11.json` | 2122 | 2026-10-12T18:46:49+02:00 | `4ab14381f661a72f4ef5fa3f270d94191fb4c40ad79bb96b5003f98027e9ec11` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/4ad7c6d717ece3f2ba6ad2fd3347969c1be84355833f0279af63c06a38a10858.json` | 1845 | 2026-10-12T18:46:48+02:00 | `4ad7c6d717ece3f2ba6ad2fd3347969c1be84355833f0279af63c06a38a10858` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/4ceb167f24074ab284e0150aa51a7b579d208f03e77c350ec52d4ce39daf572d.json` | 2286 | 2026-10-12T18:46:48+02:00 | `4ceb167f24074ab284e0150aa51a7b579d208f03e77c350ec52d4ce39daf572d` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/4ddfd70aec7f3162005d854cb72c307f6d0d88c553e072240caedd926d684a6a.json` | 7792 | 2026-10-12T18:56:20+02:00 | `4ddfd70aec7f3162005d854cb72c307f6d0d88c553e072240caedd926d684a6a` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/4f3bdf03c59d0923accaa26601cf23ad4e2217238d411ca6513d93f6f9c67b7c.jsonl` | 4864310 | 2026-10-12T18:46:50+02:00 | `4f3bdf03c59d0923accaa26601cf23ad4e2217238d411ca6513d93f6f9c67b7c` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/4f93b0123f9467561a34813c6237e7a19d29d0ec7f0d4619b99853a05a8cc2c0.json` | 17555 | 2026-10-12T18:46:51+02:00 | `4f93b0123f9467561a34813c6237e7a19d29d0ec7f0d4619b99853a05a8cc2c0` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/51bdb6aeae8715ab26e5efe32f955fb42bd4a55ef70de96e9f0458d80fe4ccb0.json` | 1294 | 2026-10-12T18:46:47+02:00 | `51bdb6aeae8715ab26e5efe32f955fb42bd4a55ef70de96e9f0458d80fe4ccb0` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/53a5ddfb45320ad085682a0c9d55da460dc0fa6828645ddfda8bc538f1c1f6e9.json` | 4640 | 2026-10-12T18:56:21+02:00 | `53a5ddfb45320ad085682a0c9d55da460dc0fa6828645ddfda8bc538f1c1f6e9` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/549253c8313e6ffdd19ec5028effbfb5f9e8df7a0a04e21d2329c4974a1ef33d.json` | 1833 | 2026-10-12T18:46:48+02:00 | `549253c8313e6ffdd19ec5028effbfb5f9e8df7a0a04e21d2329c4974a1ef33d` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/54a715cb735b515982137543783b2b61492ae92cc0d178c25cbae13e87e31f0e.json` | 12859 | 2026-10-12T18:56:20+02:00 | `54a715cb735b515982137543783b2b61492ae92cc0d178c25cbae13e87e31f0e` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/54dc07f439ceb09298b20ec3c2c44d3cf477ea039c32bfa2440f13811cbec218.json` | 6124 | 2026-10-12T18:56:21+02:00 | `54dc07f439ceb09298b20ec3c2c44d3cf477ea039c32bfa2440f13811cbec218` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/552043a2c2c43dbdaa6c0ec3b8c6e0804e83c58557c5c05fced0a49d01555314.json` | 116904 | 2026-10-12T18:50:25+02:00 | `552043a2c2c43dbdaa6c0ec3b8c6e0804e83c58557c5c05fced0a49d01555314` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/55a30783ee6167c4a14414d451a70fc069f7ad43b076d524404bb6f835da375b.json` | 978 | 2026-10-12T18:46:49+02:00 | `55a30783ee6167c4a14414d451a70fc069f7ad43b076d524404bb6f835da375b` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/55cc0dc961067846bf700bfe780db5e2841a145bc9dacb3977e8735d6cd4aab2.json` | 9560 | 2026-10-12T18:56:20+02:00 | `55cc0dc961067846bf700bfe780db5e2841a145bc9dacb3977e8735d6cd4aab2` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/56b559ba75ccbb887ae015555819608e6b8132df745678b85ff6ce8f2144e499.json` | 8677 | 2026-10-12T18:56:20+02:00 | `56b559ba75ccbb887ae015555819608e6b8132df745678b85ff6ce8f2144e499` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/5703a05c5c5104af7cb53c65b350247146a47cee5696ae56087be57378b2613a.json` | 1406 | 2026-10-12T18:46:51+02:00 | `5703a05c5c5104af7cb53c65b350247146a47cee5696ae56087be57378b2613a` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/5855d9362843786e207f596746aa2eb1b27c6f0be0e0d7cc5d8d9728f33559b4.json` | 5148 | 2026-10-12T18:46:52+02:00 | `5855d9362843786e207f596746aa2eb1b27c6f0be0e0d7cc5d8d9728f33559b4` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/58f8f70ed2e92b70a92d798d5ed246d088701e1513916bb4a3b3feb2b189ae11.jsonl` | 1950747 | 2026-10-12T18:46:50+02:00 | `58f8f70ed2e92b70a92d798d5ed246d088701e1513916bb4a3b3feb2b189ae11` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/59dac36e596ab31b6a7a857354e409c58d7ad2e488047c121fa0d1b94a601376.json` | 2282 | 2026-10-12T18:46:48+02:00 | `59dac36e596ab31b6a7a857354e409c58d7ad2e488047c121fa0d1b94a601376` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/5ab878f743cb9cc4e1879e9963de9138eba33757b7f243ee3b1b646e51f19fd4.json` | 10327 | 2026-10-12T18:56:20+02:00 | `5ab878f743cb9cc4e1879e9963de9138eba33757b7f243ee3b1b646e51f19fd4` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/5bc5c99494c556185fb51bda86d33c6e3371a62b2cb2a93e50a3d3d1df605262.jsonl` | 29882 | 2026-10-12T18:46:50+02:00 | `5bc5c99494c556185fb51bda86d33c6e3371a62b2cb2a93e50a3d3d1df605262` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/5be429598722845f78c6cffe533897ca701976c617a7faec9c16931f661e02b2.jsonl` | 215747 | 2026-10-12T18:54:55+02:00 | `5be429598722845f78c6cffe533897ca701976c617a7faec9c16931f661e02b2` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/5c1b12ba11bdec915f81d70e180e9d73950fee849cabfb7f58ec3cfa314614b9.json` | 16611 | 2026-10-12T18:46:50+02:00 | `5c1b12ba11bdec915f81d70e180e9d73950fee849cabfb7f58ec3cfa314614b9` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/5cc83055916994c746cbf99b620391966e7ce02c1b01dbe7e33ad57c016dfce7.json` | 1795 | 2026-10-12T18:46:48+02:00 | `5cc83055916994c746cbf99b620391966e7ce02c1b01dbe7e33ad57c016dfce7` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/5d0a16122c9624aa08a3800a8aa1972735dfac43d2b046abbf0f1b711acc1466.json` | 10885 | 2026-10-12T18:56:20+02:00 | `5d0a16122c9624aa08a3800a8aa1972735dfac43d2b046abbf0f1b711acc1466` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/5d1f8cb1127d8196f688ebaa71c46924a40bd0b3d22110a7a782062465afd4a2.json` | 5031 | 2026-10-12T18:56:21+02:00 | `5d1f8cb1127d8196f688ebaa71c46924a40bd0b3d22110a7a782062465afd4a2` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/6077e83835cc6a969893052c1a06cf438fe926abc07791b6d2424ccbd0bece3e.json` | 14223 | 2026-10-12T18:45:44+02:00 | `6077e83835cc6a969893052c1a06cf438fe926abc07791b6d2424ccbd0bece3e` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/607e3c4756ee58ee295e653751147e213995ba81decbfa5dbcdfec976c045cbd.json` | 16529 | 2026-10-12T18:46:51+02:00 | `607e3c4756ee58ee295e653751147e213995ba81decbfa5dbcdfec976c045cbd` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/60c976fc91bf8537906bc644190917a12d3057ad00de28a774c92821839a1948.json` | 12132 | 2026-10-12T18:46:50+02:00 | `60c976fc91bf8537906bc644190917a12d3057ad00de28a774c92821839a1948` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/6312d0787877b9fb14137e9a5bbd429993bc042b3be58c491ae5aa9f9e4576a2.json` | 147452 | 2026-10-12T18:46:50+02:00 | `6312d0787877b9fb14137e9a5bbd429993bc042b3be58c491ae5aa9f9e4576a2` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/633a2e15d7622dab915af45e9bedb79ed83db7f4f3e397432a84859d03baa529.jsonl` | 23572 | 2026-10-12T18:46:51+02:00 | `633a2e15d7622dab915af45e9bedb79ed83db7f4f3e397432a84859d03baa529` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/6384961d6a7128397b5a3fced71a3dc169ce860f10aa51c5d5a50a93a1c6606d.json` | 11708 | 2026-10-12T18:56:21+02:00 | `6384961d6a7128397b5a3fced71a3dc169ce860f10aa51c5d5a50a93a1c6606d` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/657d97bc5c0457f05f3a49f7d5b6983f0b1612a8b0573349e1947cf887eb0f78.json` | 2527 | 2026-10-12T18:46:47+02:00 | `657d97bc5c0457f05f3a49f7d5b6983f0b1612a8b0573349e1947cf887eb0f78` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/662a73691b53eb3abf40bd5419af178b8348e5f2dff1695163200d6d45c3accd.json` | 983 | 2026-10-12T18:46:49+02:00 | `662a73691b53eb3abf40bd5419af178b8348e5f2dff1695163200d6d45c3accd` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/6653b6f7e7799f2eb1a48e2a680120fe0e8286725e56e1d2ad81531c58b962c1.json` | 629 | 2026-10-12T18:46:47+02:00 | `6653b6f7e7799f2eb1a48e2a680120fe0e8286725e56e1d2ad81531c58b962c1` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/677223262ec6657a9813a2e20b0d0f5e4603a1aa0e1bd4485b038a8181e11c43.json` | 591 | 2026-10-12T18:46:47+02:00 | `677223262ec6657a9813a2e20b0d0f5e4603a1aa0e1bd4485b038a8181e11c43` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/682e7e6f8f3d318191db134ebc109cde773e32855da37ea19d5b7afe4fa8c67f.json` | 6412 | 2026-10-12T18:56:20+02:00 | `682e7e6f8f3d318191db134ebc109cde773e32855da37ea19d5b7afe4fa8c67f` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/689b3ce8962a4148a3e65651139a41744252bb7433dc8ef73495a342feedd285.json` | 22616 | 2026-10-12T18:46:50+02:00 | `689b3ce8962a4148a3e65651139a41744252bb7433dc8ef73495a342feedd285` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/68ddc90f7cbb0b88fa3856c0401be79462b7ded0acf4d5ae05d455ae34873eb5.json` | 7542 | 2026-10-12T18:56:20+02:00 | `68ddc90f7cbb0b88fa3856c0401be79462b7ded0acf4d5ae05d455ae34873eb5` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/690a806951b525d39b0c765d32ee7580386f95d8e42257246b415ee1e88b114b.json` | 10597 | 2026-10-12T18:56:21+02:00 | `690a806951b525d39b0c765d32ee7580386f95d8e42257246b415ee1e88b114b` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/69790edc6b08da3adc4ecb199730e18ec61785336fef3b918c4d9dc234580e52.json` | 12690 | 2026-10-12T18:46:50+02:00 | `69790edc6b08da3adc4ecb199730e18ec61785336fef3b918c4d9dc234580e52` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/69acfb2bc411191e2b54d81638af1777d88b4110b5d989a721551bb064cc1fa1.json` | 131407 | 2026-10-12T18:46:50+02:00 | `69acfb2bc411191e2b54d81638af1777d88b4110b5d989a721551bb064cc1fa1` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/6a26b072757ebb0ffe4fb18abd93ed3e80279bcce7c42dabc9fc06828b29d124.json` | 9011 | 2026-10-12T18:46:52+02:00 | `6a26b072757ebb0ffe4fb18abd93ed3e80279bcce7c42dabc9fc06828b29d124` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/6b875a5ccdda18ceceb6ea3d007d22c1b3e37a1352d84b993e6b7d62d78e42bf.jsonl` | 70470 | 2026-10-12T18:46:50+02:00 | `6b875a5ccdda18ceceb6ea3d007d22c1b3e37a1352d84b993e6b7d62d78e42bf` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/6ce824b1ca1562bbd67a72b68a5e5edd59cf851173bd950d2b65cb5dd854589b.json` | 10932 | 2026-10-12T18:56:20+02:00 | `6ce824b1ca1562bbd67a72b68a5e5edd59cf851173bd950d2b65cb5dd854589b` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/6d8bfeda1bf1efba5ebb02bb7f3ac7a1214fd72acf3a57b56c859972727b95b5.json` | 2507 | 2026-10-12T18:46:47+02:00 | `6d8bfeda1bf1efba5ebb02bb7f3ac7a1214fd72acf3a57b56c859972727b95b5` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/6efe89271c92c4d0a5754c38f4198eeb944ce9846ca24bac1d3c259290d3a07d.jsonl` | 70632 | 2026-10-12T18:46:50+02:00 | `6efe89271c92c4d0a5754c38f4198eeb944ce9846ca24bac1d3c259290d3a07d` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/6f4dc889e4a5ef56dd036a0060bbacfb31a83eea5134edfebe39bcc630bf59f3.json` | 332992 | 2026-10-12T18:46:52+02:00 | `6f4dc889e4a5ef56dd036a0060bbacfb31a83eea5134edfebe39bcc630bf59f3` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/700a539657679e392dac57130ddbafb06ccd0b0e18f60950be815234b68b360a.json` | 117954 | 2026-10-12T18:46:51+02:00 | `700a539657679e392dac57130ddbafb06ccd0b0e18f60950be815234b68b360a` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/7027aedc0334c9b761a586e9e9710f9ce7b6335e32fbcfc696f1a9d6dedfe220.jsonl` | 11539 | 2026-10-12T18:46:50+02:00 | `7027aedc0334c9b761a586e9e9710f9ce7b6335e32fbcfc696f1a9d6dedfe220` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/7086d325469c06144d6b9e988fdd0d7f5761f23ff3894e84b36e444ee5c3cc34.json` | 1798 | 2026-10-12T18:46:47+02:00 | `7086d325469c06144d6b9e988fdd0d7f5761f23ff3894e84b36e444ee5c3cc34` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/719337a983693f8c24be69c3dd26cdd8760a8e3afd42b681775c5c3e0ff07585.json` | 2140 | 2026-10-12T18:46:50+02:00 | `719337a983693f8c24be69c3dd26cdd8760a8e3afd42b681775c5c3e0ff07585` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/7568be58346fcbd8258ff3284c416f4616e2d631eb73d8013891b54428c08aaf.json` | 11698 | 2026-10-12T18:46:51+02:00 | `7568be58346fcbd8258ff3284c416f4616e2d631eb73d8013891b54428c08aaf` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/758a11ed5c423cae976815904207179c5c3f6ddf91811f58323fc029f57895b0.json` | 1690 | 2026-10-12T18:46:47+02:00 | `758a11ed5c423cae976815904207179c5c3f6ddf91811f58323fc029f57895b0` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/763e5758188c8e1881a5892b30e314a7548b689e45e29fc8487a9fbe42df9e59.json` | 116652 | 2026-10-12T18:46:51+02:00 | `763e5758188c8e1881a5892b30e314a7548b689e45e29fc8487a9fbe42df9e59` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/77b98fa160f8d8484c91a3326075ad998e91a127fd3fcd436ecf49dfb5a12624.json` | 643 | 2026-10-12T18:46:49+02:00 | `77b98fa160f8d8484c91a3326075ad998e91a127fd3fcd436ecf49dfb5a12624` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/77ce3b7db290e4bcf5f6fa6e60053d16f77e383ce488a6561edcde56755bba60.jsonl` | 69058 | 2026-10-12T18:46:50+02:00 | `77ce3b7db290e4bcf5f6fa6e60053d16f77e383ce488a6561edcde56755bba60` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/7a6e98c6a6859bcb31af02b41de23a77c3ce2124d6bd39ddd55a20be79b9456a.json` | 1720 | 2026-10-12T18:46:47+02:00 | `7a6e98c6a6859bcb31af02b41de23a77c3ce2124d6bd39ddd55a20be79b9456a` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/7c6caf2ae28e1c462aa37720f30ecf75a0f3db9a13aa6bb41b96cab85eed34d9.json` | 2055 | 2026-10-12T18:46:47+02:00 | `7c6caf2ae28e1c462aa37720f30ecf75a0f3db9a13aa6bb41b96cab85eed34d9` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/7c7c84cd73572b6302ccf829f70bf783eac878913f800a91fa81966cb6e023d9.json` | 1416 | 2026-10-12T18:46:47+02:00 | `7c7c84cd73572b6302ccf829f70bf783eac878913f800a91fa81966cb6e023d9` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/7d7d6fd96d8ce0a5f56d4d0a4061e231905ade60378b5fe17b5846f8bf851988.jsonl` | 29927 | 2026-10-12T18:46:50+02:00 | `7d7d6fd96d8ce0a5f56d4d0a4061e231905ade60378b5fe17b5846f8bf851988` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/7e2641fd3646b2a9d25577949a78bc6a320a9754f6a1b0b67fe1ab0aaab45bd0.json` | 9457 | 2026-10-12T18:56:20+02:00 | `7e2641fd3646b2a9d25577949a78bc6a320a9754f6a1b0b67fe1ab0aaab45bd0` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/7ee7c5e5d1e745e1d5b2de153a1a1ecbc137fe4d6eb91cc758222a6fe469157b.json` | 1021 | 2026-10-12T18:46:50+02:00 | `7ee7c5e5d1e745e1d5b2de153a1a1ecbc137fe4d6eb91cc758222a6fe469157b` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/7efa0ee26f9e2fa8bbd20622d0f8b2b10f2ad6c18b6bd205bc7a0b030588d8c0.json` | 1217 | 2026-10-12T18:46:49+02:00 | `7efa0ee26f9e2fa8bbd20622d0f8b2b10f2ad6c18b6bd205bc7a0b030588d8c0` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/7f491b25085a64b9be2669f3e707ead4f4ff3fd2608529c9d28bd8e761ae8dea.json` | 61622 | 2026-10-12T18:46:51+02:00 | `7f491b25085a64b9be2669f3e707ead4f4ff3fd2608529c9d28bd8e761ae8dea` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/7f61334a355878865bc02f838e3b928b2882ff130f1944532eae1238bbb353be.json` | 1019 | 2026-10-12T18:46:49+02:00 | `7f61334a355878865bc02f838e3b928b2882ff130f1944532eae1238bbb353be` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/7f8bfd15d725bbbe3f830e18891d65d361b5be26e3b188afb5dfa9093c393fb9.json` | 1692 | 2026-10-12T18:46:48+02:00 | `7f8bfd15d725bbbe3f830e18891d65d361b5be26e3b188afb5dfa9093c393fb9` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/7fc2d361b1a686279dc6c97ef20ce6147ade58376070bb967e390995f14b328b.json` | 445 | 2026-10-12T18:46:49+02:00 | `7fc2d361b1a686279dc6c97ef20ce6147ade58376070bb967e390995f14b328b` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/80b718f57df107d7ac6851894bbfb57c355d54809d33ab5c3be42a955a9993f1.json` | 3204 | 2026-10-12T18:46:52+02:00 | `80b718f57df107d7ac6851894bbfb57c355d54809d33ab5c3be42a955a9993f1` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/82192c524c96ddb863324abc700fec91005ec569c2bceebb0f37e5f042454289.json` | 9309 | 2026-10-12T18:56:21+02:00 | `82192c524c96ddb863324abc700fec91005ec569c2bceebb0f37e5f042454289` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/824b1c29f6333813a61e7749c06e795ecda587db628b9f5b2be2cd964dfcf208.jsonl` | 4270 | 2026-10-12T18:46:51+02:00 | `824b1c29f6333813a61e7749c06e795ecda587db628b9f5b2be2cd964dfcf208` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/828aaff7c5b684ca4b9d45ca170bca3747c313f6a25580da95cf18d67fa3554d.json` | 10219 | 2026-10-12T18:56:20+02:00 | `828aaff7c5b684ca4b9d45ca170bca3747c313f6a25580da95cf18d67fa3554d` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/834fb16a9668535099ff3831b805c7fcf59855126760aa6f807c02e8870de2da.json` | 1145 | 2026-10-12T18:46:48+02:00 | `834fb16a9668535099ff3831b805c7fcf59855126760aa6f807c02e8870de2da` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/84ba212af9f1a91d2c897aead78d762d806211edc7a6b255c35fc1de71e6009d.json` | 1658 | 2026-10-12T18:46:47+02:00 | `84ba212af9f1a91d2c897aead78d762d806211edc7a6b255c35fc1de71e6009d` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/8679c3908624a1da23f897ca048745bb0187ef67195bfed263d17032eb1f38a8.json` | 2102 | 2026-10-12T18:46:50+02:00 | `8679c3908624a1da23f897ca048745bb0187ef67195bfed263d17032eb1f38a8` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/868ccd106e79c2063deee2e6b12cd80395fc400c7b7cd65f23fc2295ab312404.json` | 636 | 2026-10-12T18:46:48+02:00 | `868ccd106e79c2063deee2e6b12cd80395fc400c7b7cd65f23fc2295ab312404` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/887052c06301cd93e54e1944bca20d3ef7cf4e74574daaa2306582691e63f3a8.json` | 76526 | 2026-10-12T18:46:51+02:00 | `887052c06301cd93e54e1944bca20d3ef7cf4e74574daaa2306582691e63f3a8` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/8979fc8d090abdfc1de12f01e31b5f3fd9ff2f7cc0687e1d66ac76862e43ea6c.json` | 70330 | 2026-10-12T18:46:52+02:00 | `8979fc8d090abdfc1de12f01e31b5f3fd9ff2f7cc0687e1d66ac76862e43ea6c` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/89cb5dc1ba60fe9cffce7202bbcc5c109f042b3cd815a4c55e6c0ec04f917e67.json` | 176043 | 2026-10-12T18:46:50+02:00 | `89cb5dc1ba60fe9cffce7202bbcc5c109f042b3cd815a4c55e6c0ec04f917e67` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/89d2d1d5451328a0829df982cb19452d6112cde35225c615e9e84a6c342288a8.json` | 144535 | 2026-10-12T18:46:50+02:00 | `89d2d1d5451328a0829df982cb19452d6112cde35225c615e9e84a6c342288a8` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/8adb470bd50ab4550a67d5369b209938173177b1ee2a2dde912591d02a18c4cd.json` | 695 | 2026-10-12T18:46:50+02:00 | `8adb470bd50ab4550a67d5369b209938173177b1ee2a2dde912591d02a18c4cd` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/8c9d13a14f7aa14b5d196f7d715d404454c603676267f369763a5a1aa898b835.json` | 815 | 2026-10-12T18:46:47+02:00 | `8c9d13a14f7aa14b5d196f7d715d404454c603676267f369763a5a1aa898b835` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/8cd2ebc8a429fbcb9454fe42cfe0029fc00ae679969af69602734fe060c1388a.jsonl` | 41487 | 2026-10-12T18:46:51+02:00 | `8cd2ebc8a429fbcb9454fe42cfe0029fc00ae679969af69602734fe060c1388a` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/8cf0da1b6b837989ca646feb172e6b01c6a80cfbd4f834c67de7d451fec09b54.json` | 6087 | 2026-10-12T18:56:21+02:00 | `8cf0da1b6b837989ca646feb172e6b01c6a80cfbd4f834c67de7d451fec09b54` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/8e028c7c0492f1f7ce3acb5846da2ba96e078c47aed28a413a260102aa008c43.json` | 673 | 2026-10-12T18:46:48+02:00 | `8e028c7c0492f1f7ce3acb5846da2ba96e078c47aed28a413a260102aa008c43` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/8e5951cecec3723319e6ec2358bf264d0920242a0609434060cf9a3d2debc056.json` | 1657 | 2026-10-12T18:46:49+02:00 | `8e5951cecec3723319e6ec2358bf264d0920242a0609434060cf9a3d2debc056` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/8eed684171221ad1a5400ec6b9496ef75bacb22f88f5adb548f22fa09be697df.json` | 2093 | 2026-10-12T18:46:48+02:00 | `8eed684171221ad1a5400ec6b9496ef75bacb22f88f5adb548f22fa09be697df` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/8f16ea909dc64e688428a4ec422a32ea93282e5250b3d0650ccaea6039809bce.json` | 4973 | 2026-10-12T18:56:21+02:00 | `8f16ea909dc64e688428a4ec422a32ea93282e5250b3d0650ccaea6039809bce` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/8ff12b5a88f5c78ff99f7eb2cfc844b2ee3ea2a50e36a1630dd88a275690654f.json` | 11261 | 2026-10-12T18:56:20+02:00 | `8ff12b5a88f5c78ff99f7eb2cfc844b2ee3ea2a50e36a1630dd88a275690654f` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/90813a8ca202d2f0c900f395a92afd5fa85b818b15e6446ee0ed7acca73f6966.json` | 1822 | 2026-10-12T18:46:47+02:00 | `90813a8ca202d2f0c900f395a92afd5fa85b818b15e6446ee0ed7acca73f6966` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/90f758561870d2c73a7f5ae91823ac608b8e669269d4ccac86814ddd9f4087c2.json` | 1055 | 2026-10-12T18:46:48+02:00 | `90f758561870d2c73a7f5ae91823ac608b8e669269d4ccac86814ddd9f4087c2` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/91cacc630ac076f96683cb5395699dc10bea2c05e30bc9362052f78d9461577b.jsonl` | 170452 | 2026-10-12T18:46:51+02:00 | `91cacc630ac076f96683cb5395699dc10bea2c05e30bc9362052f78d9461577b` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/91e7732155cdad9f0d6cabebe55da65fcaff0b834ec94ecbe7e75fd490a87722.json` | 4617 | 2026-10-12T18:56:20+02:00 | `91e7732155cdad9f0d6cabebe55da65fcaff0b834ec94ecbe7e75fd490a87722` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/920b90093d89563a5827a56fdc32448eaa8f8876e48bb5398672d31a87a624a7.json` | 8798 | 2026-10-12T18:46:50+02:00 | `920b90093d89563a5827a56fdc32448eaa8f8876e48bb5398672d31a87a624a7` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/925623835c76368da8548b3065a8475ea89561680aad461dc9556a303b58402a.json` | 1880 | 2026-10-12T18:46:49+02:00 | `925623835c76368da8548b3065a8475ea89561680aad461dc9556a303b58402a` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/94226b127787e4127ad23d2e56d808e709608789865d8dfbd1eb211d569d4ceb.json` | 8996 | 2026-10-12T18:56:21+02:00 | `94226b127787e4127ad23d2e56d808e709608789865d8dfbd1eb211d569d4ceb` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/948be51c0b46bc9b089175259607cf381cefb7f5876cb0068ea73bea8f777ccc.jsonl` | 96063 | 2026-10-12T18:46:51+02:00 | `948be51c0b46bc9b089175259607cf381cefb7f5876cb0068ea73bea8f777ccc` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/965bcce82b6f9c3844c4499b5799eb72689b2db367e99a49508d88fc9a366954.json` | 10567 | 2026-10-12T18:56:21+02:00 | `965bcce82b6f9c3844c4499b5799eb72689b2db367e99a49508d88fc9a366954` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/971cafbb524ee9e71103adc36fa9bca49d1af37bec588d788e9f23adb2429a55.json` | 1168 | 2026-10-12T18:46:47+02:00 | `971cafbb524ee9e71103adc36fa9bca49d1af37bec588d788e9f23adb2429a55` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/98e6d97322e8c62a5fe1e216c846b7de515b885debf4b64c524f58aa8c879447.json` | 5258 | 2026-10-12T18:56:21+02:00 | `98e6d97322e8c62a5fe1e216c846b7de515b885debf4b64c524f58aa8c879447` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/990285178768d18a574797d63f444d5bcd4d1ccee17185f41f4a89ceed5d9966.json` | 1894 | 2026-10-12T18:46:49+02:00 | `990285178768d18a574797d63f444d5bcd4d1ccee17185f41f4a89ceed5d9966` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/99ae15bdc360ce1514c009b2825bc162b2036110ba58e0f574d37edbc10c189a.json` | 1822 | 2026-10-12T18:46:50+02:00 | `99ae15bdc360ce1514c009b2825bc162b2036110ba58e0f574d37edbc10c189a` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/9a5d44f619dc3d49bccd68876d4242df5ee11bba8b21233a2f560082a7b96f87.json` | 246920 | 2026-10-12T18:46:52+02:00 | `9a5d44f619dc3d49bccd68876d4242df5ee11bba8b21233a2f560082a7b96f87` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/9ac3f3a9aab676a58dbceb59e4daf44f6eb1ceb87ab632434af78a9f9827224d.json` | 5099 | 2026-10-12T18:56:21+02:00 | `9ac3f3a9aab676a58dbceb59e4daf44f6eb1ceb87ab632434af78a9f9827224d` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/9c129e6ce660f487ba911a9b247ad8612c828fa1fc3de6038568cb363fa76b58.json` | 1245 | 2026-10-12T18:46:48+02:00 | `9c129e6ce660f487ba911a9b247ad8612c828fa1fc3de6038568cb363fa76b58` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/9c30fa172d66ea11d0f7e57f9665c5371de1a0f878da7b175f0248062058f61c.jsonl` | 155059 | 2026-10-12T18:45:43+02:00 | `9c30fa172d66ea11d0f7e57f9665c5371de1a0f878da7b175f0248062058f61c` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/9d5e88f5acb244e933b5a731f67edd33a905a649c6c2cadb3f359d1a56da8f5d.json` | 1887 | 2026-10-12T18:46:48+02:00 | `9d5e88f5acb244e933b5a731f67edd33a905a649c6c2cadb3f359d1a56da8f5d` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/9d67afa0b20e3e62914d0fdde8ef1f59f4ac81671478f52174946d5feeb59b22.json` | 1645 | 2026-10-12T18:46:50+02:00 | `9d67afa0b20e3e62914d0fdde8ef1f59f4ac81671478f52174946d5feeb59b22` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/9dff2ad47d6c4550c91cf242a05f251022bd3bba7f74620c11bf642fff362ad5.json` | 1624 | 2026-10-12T18:46:48+02:00 | `9dff2ad47d6c4550c91cf242a05f251022bd3bba7f74620c11bf642fff362ad5` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/9ec2b990698bbcdc95d4a9024daa8c1d14ee31da1c02a37121554405763e8b49.json` | 2867864 | 2026-10-12T18:46:51+02:00 | `9ec2b990698bbcdc95d4a9024daa8c1d14ee31da1c02a37121554405763e8b49` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/9ec7368bf787dfcfb134afb06fc76f2bac81a5c630ba3d417a3d5b1687b2e9f5.json` | 8832 | 2026-10-12T18:56:21+02:00 | `9ec7368bf787dfcfb134afb06fc76f2bac81a5c630ba3d417a3d5b1687b2e9f5` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/a0a2e041f683a27b6f42acb3dbbf1e509610036d18be116b478b30faf2f877a2.json` | 2786 | 2026-10-12T18:46:47+02:00 | `a0a2e041f683a27b6f42acb3dbbf1e509610036d18be116b478b30faf2f877a2` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/a17ab00afcc2fec569248a03bac21abde283a64563adae8496bd0bf1f38513d5.json` | 4620 | 2026-10-12T18:56:20+02:00 | `a17ab00afcc2fec569248a03bac21abde283a64563adae8496bd0bf1f38513d5` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/a227a509668e41fc90e82d4fc9a624923a06a5fb68d4f5051bfea2f5428d0a6b.json` | 650 | 2026-10-12T18:46:48+02:00 | `a227a509668e41fc90e82d4fc9a624923a06a5fb68d4f5051bfea2f5428d0a6b` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/a2956f82e61ae9b1f8b0fa906a8a2408a26f166813f99b3d6d71fca1c079a748.json` | 7815 | 2026-10-12T18:56:21+02:00 | `a2956f82e61ae9b1f8b0fa906a8a2408a26f166813f99b3d6d71fca1c079a748` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/a42d510d06d3f06fbbb2444276bde539caa5ad8af877abeb27b8a41cca17466b.json` | 675 | 2026-10-12T18:46:50+02:00 | `a42d510d06d3f06fbbb2444276bde539caa5ad8af877abeb27b8a41cca17466b` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/a525c5d703d4e4d9711d05c83f0ba9f1dcaeba7a8e38be7b154a2d89e2b8385e.json` | 11207 | 2026-10-12T18:56:21+02:00 | `a525c5d703d4e4d9711d05c83f0ba9f1dcaeba7a8e38be7b154a2d89e2b8385e` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/a5b178de649bb1460478f5dd9cd216989a216216bcefa021f4424cc841227ff4.json` | 1553 | 2026-10-12T18:46:51+02:00 | `a5b178de649bb1460478f5dd9cd216989a216216bcefa021f4424cc841227ff4` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/a5b57a1affe339bb25d926a3d851addef9d1127df97782f411592c9b1bf94238.json` | 1794 | 2026-10-12T18:46:49+02:00 | `a5b57a1affe339bb25d926a3d851addef9d1127df97782f411592c9b1bf94238` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/a7a193cf8158970339c98c29e48a2d3717ac91ba5a460024bf800c9c2ab25a25.jsonl` | 79370 | 2026-10-12T18:46:51+02:00 | `a7a193cf8158970339c98c29e48a2d3717ac91ba5a460024bf800c9c2ab25a25` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/a7e618f5a1137bbc2fcb45adecc99839253d9bd18806fcbf8747a64244fe1d8a.json` | 2406 | 2026-10-12T18:46:48+02:00 | `a7e618f5a1137bbc2fcb45adecc99839253d9bd18806fcbf8747a64244fe1d8a` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/a8cf0167da6a3b0b5d47a4a4d181026a470ee1f4ea0878a5d8e482c757cbf155.json` | 1426 | 2026-10-12T18:46:49+02:00 | `a8cf0167da6a3b0b5d47a4a4d181026a470ee1f4ea0878a5d8e482c757cbf155` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/aaef14584c498d351c429a4d485c86157041236170f99e6a01db6ed501ef756c.json` | 5715 | 2026-10-12T18:46:50+02:00 | `aaef14584c498d351c429a4d485c86157041236170f99e6a01db6ed501ef756c` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/ab04a3e7f6fef64ec4781d624138583a120241fdbb67d5287edf3340f5dae6f9.json` | 8573 | 2026-10-12T18:56:21+02:00 | `ab04a3e7f6fef64ec4781d624138583a120241fdbb67d5287edf3340f5dae6f9` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/ab09b8ad961c34defbf7a1e9e9259fa1595ed3840042bf5ca1a38f16d151f178.json` | 78834 | 2026-10-12T18:46:51+02:00 | `ab09b8ad961c34defbf7a1e9e9259fa1595ed3840042bf5ca1a38f16d151f178` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/ab21b5dad8f1fc5e95390140ac8bf25df55d46f60b041f761e46651985c32360.json` | 12155 | 2026-10-12T18:46:51+02:00 | `ab21b5dad8f1fc5e95390140ac8bf25df55d46f60b041f761e46651985c32360` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/ab9e287604ce27da7a48327340a05a1ffbee4fbd4889ccc9013554a8ca465680.json` | 9597 | 2026-10-12T18:56:20+02:00 | `ab9e287604ce27da7a48327340a05a1ffbee4fbd4889ccc9013554a8ca465680` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/ac3530a242930259010d5c394005aa227b36caa199d1884ea02b0a2fde6cbd29.json` | 8103 | 2026-10-12T18:56:20+02:00 | `ac3530a242930259010d5c394005aa227b36caa199d1884ea02b0a2fde6cbd29` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/ac8fc408d3569da3544103b2a66e390a235009a432e0c95a65028685ef779542.json` | 1893 | 2026-10-12T18:46:48+02:00 | `ac8fc408d3569da3544103b2a66e390a235009a432e0c95a65028685ef779542` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/ad30a2c94862df33b8b2b19e72081cb6a2262899e4cfef44d9597813bf3d09e9.jsonl` | 9451 | 2026-10-12T18:46:50+02:00 | `ad30a2c94862df33b8b2b19e72081cb6a2262899e4cfef44d9597813bf3d09e9` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/ae98e34af75622f110b024b52c3104f16a231af0cc69073853f63af7bfda8ae8.json` | 12089 | 2026-10-12T18:46:51+02:00 | `ae98e34af75622f110b024b52c3104f16a231af0cc69073853f63af7bfda8ae8` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/b034091aaaa87d1c53de51db57161698d363165aa8ae0048ca9facfdfe66d09c.json` | 1213 | 2026-10-12T18:46:51+02:00 | `b034091aaaa87d1c53de51db57161698d363165aa8ae0048ca9facfdfe66d09c` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/b0c9a167a957b850d666dcf1fe608bd5667335cb9b188630e12a6e2318265f1e.json` | 2052 | 2026-10-12T18:46:48+02:00 | `b0c9a167a957b850d666dcf1fe608bd5667335cb9b188630e12a6e2318265f1e` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/b18b0f0c20c63fc4597400f2a4c65c738d5b281eee622ff642b8c6ee58c1b07c.json` | 8975 | 2026-10-12T18:56:21+02:00 | `b18b0f0c20c63fc4597400f2a4c65c738d5b281eee622ff642b8c6ee58c1b07c` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/b21b78e9d2dd5205f77a1da6b6370d1602ac3f06d263836e8e40947f7f8f3ae9.json` | 2622 | 2026-10-12T18:46:47+02:00 | `b21b78e9d2dd5205f77a1da6b6370d1602ac3f06d263836e8e40947f7f8f3ae9` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/b2327d5be9f7a646fadb3da1e2c339bf276fee4851e34e54b1957f94fb2d1f68.json` | 666 | 2026-10-12T18:46:49+02:00 | `b2327d5be9f7a646fadb3da1e2c339bf276fee4851e34e54b1957f94fb2d1f68` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/b44734f2c3d1de0d080eb83c573aefc335ddbda56b42494f64beb0441eecc7d6.json` | 1458 | 2026-10-12T18:46:51+02:00 | `b44734f2c3d1de0d080eb83c573aefc335ddbda56b42494f64beb0441eecc7d6` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/b5a6edb219c53f96a7df7df527f5ca08c941a18a3fc4e623feb83c3ad2d769d7.json` | 995 | 2026-10-12T18:46:48+02:00 | `b5a6edb219c53f96a7df7df527f5ca08c941a18a3fc4e623feb83c3ad2d769d7` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/b641443300ed20bb1be97bade45fe7edc451e8149b42476114926a0bbabcc906.json` | 632 | 2026-10-12T18:46:49+02:00 | `b641443300ed20bb1be97bade45fe7edc451e8149b42476114926a0bbabcc906` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/b72ef65535414daa26849e5052014ba863f24e82ab4365504ebc4b7696808493.jsonl` | 29899 | 2026-10-12T18:46:51+02:00 | `b72ef65535414daa26849e5052014ba863f24e82ab4365504ebc4b7696808493` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/b83e560bbaebc230aba03107b61c34a3a56a0435e06a130ed41db4882e10400d.jsonl` | 97669 | 2026-10-12T18:46:51+02:00 | `b83e560bbaebc230aba03107b61c34a3a56a0435e06a130ed41db4882e10400d` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/b8a371f65b832a65b06ffec63ca36dc8b90aa250e8eb0ec50a893d77ca25112a.jsonl` | 82338 | 2026-10-12T18:46:51+02:00 | `b8a371f65b832a65b06ffec63ca36dc8b90aa250e8eb0ec50a893d77ca25112a` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/b91c0282871336ba502872ffb151f34e15d9d8c145ddb894b9168ef132b69a0a.json` | 1633 | 2026-10-12T18:46:47+02:00 | `b91c0282871336ba502872ffb151f34e15d9d8c145ddb894b9168ef132b69a0a` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/bb1c277ffe5497d5ed608d80ecb42043d3274ed979324842fd04de96ba263610.json` | 72738 | 2026-10-12T18:46:51+02:00 | `bb1c277ffe5497d5ed608d80ecb42043d3274ed979324842fd04de96ba263610` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/bb9228a1524cac432797fda3128b994d6a536dd12c84d32021431bf1e46867c2.jsonl` | 22103 | 2026-10-12T18:50:25+02:00 | `bb9228a1524cac432797fda3128b994d6a536dd12c84d32021431bf1e46867c2` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/bba4dc837e0ab48604c0c27a60f5f9bf727f5a6253437eae632c3c9455bcd09a.json` | 1288 | 2026-10-12T18:46:47+02:00 | `bba4dc837e0ab48604c0c27a60f5f9bf727f5a6253437eae632c3c9455bcd09a` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/bc0afb97125d3ce7eb6fd197e46c5e0c99a5bae67b37a48b9d7daf3ba84e0d60.json` | 728 | 2026-10-12T18:46:48+02:00 | `bc0afb97125d3ce7eb6fd197e46c5e0c99a5bae67b37a48b9d7daf3ba84e0d60` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/bd28892ee8d8025bd81b714d622594a4f450141b0c30262ab7711df099693291.json` | 7662 | 2026-10-12T18:56:21+02:00 | `bd28892ee8d8025bd81b714d622594a4f450141b0c30262ab7711df099693291` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/bd95e02de72a3dc43107decf37d8b2b9be9cbc158e0479d7626a622ac1720066.jsonl` | 58980 | 2026-10-12T18:46:51+02:00 | `bd95e02de72a3dc43107decf37d8b2b9be9cbc158e0479d7626a622ac1720066` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/beba4492641a01b3f13fd8d038f71255df71b69dd10ccfade6bdf326a8197101.json` | 20653 | 2026-10-12T18:45:43+02:00 | `beba4492641a01b3f13fd8d038f71255df71b69dd10ccfade6bdf326a8197101` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/bf23bd3615a0dcf927a0aa18043e8d87017e84f70258f15d764891adee074acf.json` | 1560 | 2026-10-12T18:46:51+02:00 | `bf23bd3615a0dcf927a0aa18043e8d87017e84f70258f15d764891adee074acf` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/bf2661046a58f301be98df432b4641fc6b504959650c90737a7e5360f6ca4b11.json` | 1825 | 2026-10-12T18:46:48+02:00 | `bf2661046a58f301be98df432b4641fc6b504959650c90737a7e5360f6ca4b11` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/c02f1caed51508bf18bb0d5757f546d571aca1759e434a69365f11a0924a5010.json` | 1290 | 2026-10-12T18:46:51+02:00 | `c02f1caed51508bf18bb0d5757f546d571aca1759e434a69365f11a0924a5010` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/c0a44aebd90fc648c4533c6effc47197e6a80e6d22d536ad69c2695638162852.json` | 1760 | 2026-10-12T18:46:49+02:00 | `c0a44aebd90fc648c4533c6effc47197e6a80e6d22d536ad69c2695638162852` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/c0fb45ded98e1cae07d33d52accd4f1009f9b56f7a6996714770ca83840efbb8.json` | 23138 | 2026-10-12T18:46:50+02:00 | `c0fb45ded98e1cae07d33d52accd4f1009f9b56f7a6996714770ca83840efbb8` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/c176ed9108810a53e308ab504fddf974e2216c1a5344fa4c4990c70c8b35701b.json` | 8323 | 2026-10-12T18:50:25+02:00 | `c176ed9108810a53e308ab504fddf974e2216c1a5344fa4c4990c70c8b35701b` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/c20d6314b42ea1cba73d9044152482391f6ce1d40d669d0dab369774ed0e8956.jsonl` | 61385 | 2026-10-12T18:46:51+02:00 | `c20d6314b42ea1cba73d9044152482391f6ce1d40d669d0dab369774ed0e8956` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/c220264d56885838b3c71b6575984a47cf8488af3eb1046b1b589395f5dfffd7.json` | 9284 | 2026-10-12T18:56:20+02:00 | `c220264d56885838b3c71b6575984a47cf8488af3eb1046b1b589395f5dfffd7` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/c245b4cfb366b93aaea8dbb28485ec634e3ef5ed454241c3af888bb023226b14.json` | 1002 | 2026-10-12T18:46:47+02:00 | `c245b4cfb366b93aaea8dbb28485ec634e3ef5ed454241c3af888bb023226b14` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/c2ae2f43d11a9f28155f8d997d1ac2ebfc87d58bd17c23fbf5f49a39506f638b.json` | 667 | 2026-10-12T18:46:46+02:00 | `c2ae2f43d11a9f28155f8d997d1ac2ebfc87d58bd17c23fbf5f49a39506f638b` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/c3ab65a3a37ecfa2cfc496dbe6c3828afebe0799c8dc6f6f6434806875cd3493.jsonl` | 809499 | 2026-10-12T18:46:50+02:00 | `c3ab65a3a37ecfa2cfc496dbe6c3828afebe0799c8dc6f6f6434806875cd3493` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/c4d58a14d70f309a50a87b93ea72d304013a064ddf87ab0e79ee8384ca56dbb7.jsonl` | 542757 | 2026-10-12T18:46:52+02:00 | `c4d58a14d70f309a50a87b93ea72d304013a064ddf87ab0e79ee8384ca56dbb7` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/c63bdb5d9df0198c1e14c1d68f4774d7878243da5c78106e8da656065c91dc38.jsonl` | 10317 | 2026-10-12T18:46:50+02:00 | `c63bdb5d9df0198c1e14c1d68f4774d7878243da5c78106e8da656065c91dc38` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/c669d96fb874c60f536a4158ad84ff708b1fa9566e396f3d69116d432721210d.json` | 1850 | 2026-10-12T18:46:48+02:00 | `c669d96fb874c60f536a4158ad84ff708b1fa9566e396f3d69116d432721210d` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/c6e9b13c5333d62cc8c31ef719555f66937e420e3cb75ef2eb40fe3fb3909872.json` | 28464 | 2026-10-12T18:46:50+02:00 | `c6e9b13c5333d62cc8c31ef719555f66937e420e3cb75ef2eb40fe3fb3909872` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/c751799d90553ec3bc5268ac6f4bcaf6456a66778d760c40fba81968ece3f338.json` | 738 | 2026-10-12T18:46:47+02:00 | `c751799d90553ec3bc5268ac6f4bcaf6456a66778d760c40fba81968ece3f338` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/c799b34c7bdcf7e6f1b5aba3cefd70f2b7b0b07d821ca7bf26410b0e693203e5.json` | 10973 | 2026-10-12T18:56:21+02:00 | `c799b34c7bdcf7e6f1b5aba3cefd70f2b7b0b07d821ca7bf26410b0e693203e5` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/c823c36c7dbe33985e24d32d0525740ecce6a88cfa3a41e40dc0278d132ff7b6.json` | 1168 | 2026-10-12T18:46:47+02:00 | `c823c36c7dbe33985e24d32d0525740ecce6a88cfa3a41e40dc0278d132ff7b6` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/c919788f6a480f47d870f43624b92e0872ba7ea2e0c05af8a1908ab45f8d845d.jsonl` | 174728 | 2026-10-12T18:45:43+02:00 | `c919788f6a480f47d870f43624b92e0872ba7ea2e0c05af8a1908ab45f8d845d` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/caa33c46900fba6cd199cfca54c3fc14f5d0aa6ff82bbfd300aa8b91cfda71a3.json` | 661 | 2026-10-12T18:46:48+02:00 | `caa33c46900fba6cd199cfca54c3fc14f5d0aa6ff82bbfd300aa8b91cfda71a3` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/cab9d60069702f419071ee515f13f991775bbcb02331d7cd1f8a14814a5af7f3.json` | 16978 | 2026-10-12T18:46:51+02:00 | `cab9d60069702f419071ee515f13f991775bbcb02331d7cd1f8a14814a5af7f3` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/cdde82a706d1f3701d5cd6ecfd4d564c5bb6da45ec0332be6ee8d572353e868b.json` | 12491 | 2026-10-12T18:56:20+02:00 | `cdde82a706d1f3701d5cd6ecfd4d564c5bb6da45ec0332be6ee8d572353e868b` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/cfec0818bc1591ebbcf33bb2365a1b2653cb09e07e4e62f39ce4597c93a266c7.json` | 9263 | 2026-10-12T18:56:20+02:00 | `cfec0818bc1591ebbcf33bb2365a1b2653cb09e07e4e62f39ce4597c93a266c7` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/cffa0d8f9a2b68e318922f97b72b911c58133d7423226cbfd09cda53609f2faa.jsonl` | 10476 | 2026-10-12T18:46:50+02:00 | `cffa0d8f9a2b68e318922f97b72b911c58133d7423226cbfd09cda53609f2faa` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/d010db0f94f14ee16874381b704f2083f814a6e839da154a71854c4ad7d4688d.json` | 9074 | 2026-10-12T18:46:50+02:00 | `d010db0f94f14ee16874381b704f2083f814a6e839da154a71854c4ad7d4688d` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/d06a9f732470412b8138c74143b6a1c0bb3bb593bd50e471b0a71798fbe74dcc.json` | 20550 | 2026-10-12T18:46:50+02:00 | `d06a9f732470412b8138c74143b6a1c0bb3bb593bd50e471b0a71798fbe74dcc` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/d148068a2ebd51b8e28c7462cf2585269d0aca86c2290d5938c842e9daeeffb0.json` | 9487 | 2026-10-12T18:56:21+02:00 | `d148068a2ebd51b8e28c7462cf2585269d0aca86c2290d5938c842e9daeeffb0` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/d1849e4d907df926517ea803f25a62709a6092a98ce650313de059690443f2ba.json` | 16399 | 2026-10-12T18:46:50+02:00 | `d1849e4d907df926517ea803f25a62709a6092a98ce650313de059690443f2ba` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/d1fec7f2ab323fa284998059f147af92f0a205cb9f42fd1ebfa8fb244af771cd.json` | 12203 | 2026-10-12T18:56:21+02:00 | `d1fec7f2ab323fa284998059f147af92f0a205cb9f42fd1ebfa8fb244af771cd` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/d2988bfd4855af794aa612681862b09cac0387fb47274f7b45c0985e227db32a.json` | 2606 | 2026-10-12T18:46:48+02:00 | `d2988bfd4855af794aa612681862b09cac0387fb47274f7b45c0985e227db32a` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/d2ecbbf1851d86db0031f98301a1abded65799a3ea232415b3e0577e92d682fd.json` | 2626 | 2026-10-12T18:46:49+02:00 | `d2ecbbf1851d86db0031f98301a1abded65799a3ea232415b3e0577e92d682fd` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/d6a1ccd220dae7bcf238c95fa328acadda941afa4b16d54553daf2fdc87a154c.json` | 8969 | 2026-10-12T18:46:50+02:00 | `d6a1ccd220dae7bcf238c95fa328acadda941afa4b16d54553daf2fdc87a154c` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/d6b489a00869ca1c0ea73e161ff11eecae25c2b93f888058b6cbab6fff2a2b22.json` | 738 | 2026-10-12T18:46:49+02:00 | `d6b489a00869ca1c0ea73e161ff11eecae25c2b93f888058b6cbab6fff2a2b22` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/d6c86e039d6329cd8cc735421f48daee332c26e0e36bcbf3be569eb479b066fc.jsonl` | 127427 | 2026-10-12T18:46:51+02:00 | `d6c86e039d6329cd8cc735421f48daee332c26e0e36bcbf3be569eb479b066fc` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/d773dff2d7d17fb018d3a7cd0aa30ab75905a410ccac45c774e6b7ee4b2ff291.jsonl` | 1488194 | 2026-10-12T18:46:50+02:00 | `d773dff2d7d17fb018d3a7cd0aa30ab75905a410ccac45c774e6b7ee4b2ff291` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/d7ebffba2352c3415909b149364bed90fe713e0d677693b860e7b2bb6e667ed2.json` | 2014 | 2026-10-12T18:46:48+02:00 | `d7ebffba2352c3415909b149364bed90fe713e0d677693b860e7b2bb6e667ed2` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/d80852310ef665b9d046f8f661dfedc20f8411f63529679c632c9baa6c7afaf0.jsonl` | 314585 | 2026-10-12T18:56:18+02:00 | `d80852310ef665b9d046f8f661dfedc20f8411f63529679c632c9baa6c7afaf0` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/d80b164e4d772af655192dd2f119be769d77ffce9cf35c1bed0b278ffc54fbb0.json` | 939 | 2026-10-12T18:46:49+02:00 | `d80b164e4d772af655192dd2f119be769d77ffce9cf35c1bed0b278ffc54fbb0` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/d8f4229715cc64d513bc0d3d105cdcb3b73decbb9a680528c06aa1a487568bfd.json` | 1753 | 2026-10-12T18:46:48+02:00 | `d8f4229715cc64d513bc0d3d105cdcb3b73decbb9a680528c06aa1a487568bfd` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/db53be88003e38aefae863ad0e1cecbc036a9bc5a6ce3b781dd7e00ede814a0b.json` | 10481 | 2026-10-12T18:56:21+02:00 | `db53be88003e38aefae863ad0e1cecbc036a9bc5a6ce3b781dd7e00ede814a0b` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/dc60c4a01b0b3f83e527dde583b787e20ddbfb88bc3d89b0bc825346648a9ebf.json` | 1878 | 2026-10-12T18:46:48+02:00 | `dc60c4a01b0b3f83e527dde583b787e20ddbfb88bc3d89b0bc825346648a9ebf` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/dc6fcb1e7d914107ec2d0e8814b6a66f8e17e277d837941e2beefe2ae6c7c0a3.json` | 1204 | 2026-10-12T18:46:51+02:00 | `dc6fcb1e7d914107ec2d0e8814b6a66f8e17e277d837941e2beefe2ae6c7c0a3` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/dce11eaed5a4f80429108ee2f347dccc52bb09df7635ba325b90103a506a5418.json` | 58 | 2026-10-12T18:46:46+02:00 | `dce11eaed5a4f80429108ee2f347dccc52bb09df7635ba325b90103a506a5418` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/dd57ed361364b9a04dd4e84f0e839037a7f61c554321b29e297041d08ff2412b.json` | 6391 | 2026-10-12T18:56:21+02:00 | `dd57ed361364b9a04dd4e84f0e839037a7f61c554321b29e297041d08ff2412b` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/de112391c58372cd530419949dae1af87138777cd3b9029d13a3d0bf56bc8978.json` | 116407 | 2026-10-12T18:46:50+02:00 | `de112391c58372cd530419949dae1af87138777cd3b9029d13a3d0bf56bc8978` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/de4c5580e909e288cbea083d8b4663367b136205de5845a4a704cc449f8888fc.json` | 1071 | 2026-10-12T18:46:49+02:00 | `de4c5580e909e288cbea083d8b4663367b136205de5845a4a704cc449f8888fc` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/de8177adb81b9a6390112643651a17de406f4682108b0ad994e75b55089600f8.json` | 6375 | 2026-10-12T18:56:20+02:00 | `de8177adb81b9a6390112643651a17de406f4682108b0ad994e75b55089600f8` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/e001dc7ac0857a55099a7cf50b7589d4fa41b9de6e861c335ef12edfbaac03db.json` | 2585 | 2026-10-12T18:46:50+02:00 | `e001dc7ac0857a55099a7cf50b7589d4fa41b9de6e861c335ef12edfbaac03db` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/e0342011d2de36b446b6bad87eee1e22e06dd0ee8a6947d125c99b28ba6dc9a1.json` | 41871 | 2026-10-12T18:46:51+02:00 | `e0342011d2de36b446b6bad87eee1e22e06dd0ee8a6947d125c99b28ba6dc9a1` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/e0549c01722960a3bd971f9463e2c9d3f4f7a089ec160ccd8908c9ab69906441.json` | 9435 | 2026-10-12T18:56:20+02:00 | `e0549c01722960a3bd971f9463e2c9d3f4f7a089ec160ccd8908c9ab69906441` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/e1028c5cb5eb347e634e258735b41d94e860e0fd1b05336c3c75e20b0442984b.jsonl` | 10194 | 2026-10-12T18:46:50+02:00 | `e1028c5cb5eb347e634e258735b41d94e860e0fd1b05336c3c75e20b0442984b` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/e191559037fc128b9c64c0a2e589c6a954fb3e4db7a6b27f5a21c633ea967c4e.jsonl` | 170454 | 2026-10-12T18:46:51+02:00 | `e191559037fc128b9c64c0a2e589c6a954fb3e4db7a6b27f5a21c633ea967c4e` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/e19e3b3b3a9e5980a61b446e536b3cccecd55790af5a08c9784739904f34f10d.jsonl` | 29860 | 2026-10-12T18:46:50+02:00 | `e19e3b3b3a9e5980a61b446e536b3cccecd55790af5a08c9784739904f34f10d` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/e1b6d927619b6a897a4d798edcc120052cf2d0098b4a9138be81018317d608a0.json` | 646 | 2026-10-12T18:46:47+02:00 | `e1b6d927619b6a897a4d798edcc120052cf2d0098b4a9138be81018317d608a0` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/e3247716459f7fb9a81a91167f0ff2f90dcf6aac172cc5b5a9cee663d9687df5.json` | 1897 | 2026-10-12T18:46:47+02:00 | `e3247716459f7fb9a81a91167f0ff2f90dcf6aac172cc5b5a9cee663d9687df5` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855.jsonl` | 0 | 2026-10-12T18:50:25+02:00 | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/e4be0c3d4e10259ae35593979be4766998281eeb4b9fd430a4275f821ef288dd.json` | 11095 | 2026-10-12T18:56:20+02:00 | `e4be0c3d4e10259ae35593979be4766998281eeb4b9fd430a4275f821ef288dd` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/e524a0444343c3e51c4e8744ea51a4580ea391ceeed4cc5efac79f72dba5e099.json` | 8898 | 2026-10-12T18:56:20+02:00 | `e524a0444343c3e51c4e8744ea51a4580ea391ceeed4cc5efac79f72dba5e099` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/e5894cb578dc2336916814c52e9a5dc4b4e82ffdc4cff3ea25831efb3009e957.json` | 350838 | 2026-10-12T18:46:51+02:00 | `e5894cb578dc2336916814c52e9a5dc4b4e82ffdc4cff3ea25831efb3009e957` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/e5a33772e326315d6938000d55fecc5e20b40b3426cfdcdbefd7d1fa951baa84.json` | 1890 | 2026-10-12T18:46:50+02:00 | `e5a33772e326315d6938000d55fecc5e20b40b3426cfdcdbefd7d1fa951baa84` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/e5c752ccc8adb9e542cf40c9099029d4b0d53adba55247518e60ef895ef0a579.json` | 184836 | 2026-10-12T18:46:50+02:00 | `e5c752ccc8adb9e542cf40c9099029d4b0d53adba55247518e60ef895ef0a579` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/e626d4a1225012b79bab10cded660c1e686f85eccba3015efd48170e62dbf8fe.json` | 8861 | 2026-10-12T18:56:20+02:00 | `e626d4a1225012b79bab10cded660c1e686f85eccba3015efd48170e62dbf8fe` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/e6f48c92e01f39dcb369b79e2f57ffc4eb0b583c898abe17c36b2df2f2edd20a.jsonl` | 41516 | 2026-10-12T18:46:51+02:00 | `e6f48c92e01f39dcb369b79e2f57ffc4eb0b583c898abe17c36b2df2f2edd20a` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/e76aee30f76398c0c800984e56f40e4789e5e768bffddba6640e855d3fc40749.jsonl` | 64899 | 2026-10-12T18:46:51+02:00 | `e76aee30f76398c0c800984e56f40e4789e5e768bffddba6640e855d3fc40749` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/e9b43fd8056a02f9f9d813804cdd2f90b5cd76924a7f068434fbcb6890c2c68f.jsonl` | 23809 | 2026-10-12T18:54:55+02:00 | `e9b43fd8056a02f9f9d813804cdd2f90b5cd76924a7f068434fbcb6890c2c68f` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/ec4b613bd9f2d1ff22f5c5ff632fac745437606c91a67a7f1bab7e9caff9880f.json` | 2487 | 2026-10-12T18:46:47+02:00 | `ec4b613bd9f2d1ff22f5c5ff632fac745437606c91a67a7f1bab7e9caff9880f` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/ed289faa92bc262ca2fc54347167dfd050fb05667d34575a417a096bbfd55527.json` | 10400 | 2026-10-12T18:46:52+02:00 | `ed289faa92bc262ca2fc54347167dfd050fb05667d34575a417a096bbfd55527` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/ee6786d0932fb29eb9fb23b9a537366569208450e0eb434abdf5ac0dfa2d770d.json` | 9775 | 2026-10-12T18:56:20+02:00 | `ee6786d0932fb29eb9fb23b9a537366569208450e0eb434abdf5ac0dfa2d770d` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/ef60a64f1fa3b8f3dedd8f4781ffadd5b7b2d401fd6645f301d7d5a406b48954.json` | 1625 | 2026-10-12T18:46:47+02:00 | `ef60a64f1fa3b8f3dedd8f4781ffadd5b7b2d401fd6645f301d7d5a406b48954` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/f075cd3177a8bd8a3b72f4003413d4828f76667343ce434fb6762c3cf25bef6b.json` | 1876 | 2026-10-12T18:46:47+02:00 | `f075cd3177a8bd8a3b72f4003413d4828f76667343ce434fb6762c3cf25bef6b` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/f08cffb5cc0de6dfafe29465fe7831b051f5f3bb96d2c36581359e9dc578637d.json` | 753 | 2026-10-12T18:46:48+02:00 | `f08cffb5cc0de6dfafe29465fe7831b051f5f3bb96d2c36581359e9dc578637d` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/f2c45b01cee5454c751bf8a87320bc97bbb4df9cf2aac1568c3a84fb562ed36f.json` | 2532 | 2026-10-12T18:46:48+02:00 | `f2c45b01cee5454c751bf8a87320bc97bbb4df9cf2aac1568c3a84fb562ed36f` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/f2e3702b3c650849f0bec0de68fde1f34a1b6496f7d892db6177fbc1bed0b40d.jsonl` | 70735 | 2026-10-12T18:46:50+02:00 | `f2e3702b3c650849f0bec0de68fde1f34a1b6496f7d892db6177fbc1bed0b40d` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/f31e0175503b875a15f4160011a762355c2280fa0d62995261c1ddbe93e37a71.jsonl` | 55400 | 2026-10-12T18:46:51+02:00 | `f31e0175503b875a15f4160011a762355c2280fa0d62995261c1ddbe93e37a71` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/f3592e4beeb268e7260199430b6f0b52ef6d6289444762a50f9454b5523e7862.json` | 1770 | 2026-10-12T18:46:49+02:00 | `f3592e4beeb268e7260199430b6f0b52ef6d6289444762a50f9454b5523e7862` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/f363faa5cac68662b7c7c4e1111c963b5b0f78293e38c6c01895bfed4152316a.jsonl` | 29920 | 2026-10-12T18:46:51+02:00 | `f363faa5cac68662b7c7c4e1111c963b5b0f78293e38c6c01895bfed4152316a` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/f4bca0325796e9d3016bb748735d9900857c6ab1f4a3bc730fb8d0f46e85d975.json` | 10039 | 2026-10-12T18:56:21+02:00 | `f4bca0325796e9d3016bb748735d9900857c6ab1f4a3bc730fb8d0f46e85d975` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/f4bd89b4acb2964cb95aecd592cc288de77c17ab9ff032d0fd8366cac9411f9f.json` | 11640 | 2026-10-12T18:46:51+02:00 | `f4bd89b4acb2964cb95aecd592cc288de77c17ab9ff032d0fd8366cac9411f9f` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/f5ef45b62810531ce56a8ce9e10f7a3aed1191c90f8d264095bfa06f2de91b86.jsonl` | 428885 | 2026-10-12T18:46:52+02:00 | `f5ef45b62810531ce56a8ce9e10f7a3aed1191c90f8d264095bfa06f2de91b86` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/f664a246212f898436738b7828871651fd501736dbd8b6d9911790887113a8f4.json` | 2448 | 2026-10-12T18:46:50+02:00 | `f664a246212f898436738b7828871651fd501736dbd8b6d9911790887113a8f4` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/f79514bacbb21efcab07c825dfb5d3d01df05261141af900d6e33b2db75c71b5.json` | 626 | 2026-10-12T18:46:47+02:00 | `f79514bacbb21efcab07c825dfb5d3d01df05261141af900d6e33b2db75c71b5` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/f7b39b68d223bc702dd78aa6d697c0e13b5b7a31d912284837425c020b250738.jsonl` | 41612 | 2026-10-12T18:46:51+02:00 | `f7b39b68d223bc702dd78aa6d697c0e13b5b7a31d912284837425c020b250738` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/f82a19dcb08573fb6296d67a5009906855bdaac7f86ad0ddb0b9ae61afe2705c.json` | 2092 | 2026-10-12T18:46:47+02:00 | `f82a19dcb08573fb6296d67a5009906855bdaac7f86ad0ddb0b9ae61afe2705c` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/f92dcaf3e6c30a20e1dcc9d18ee06c41370a6b4c0382321f367df77f5af3f304.json` | 659 | 2026-10-12T18:46:48+02:00 | `f92dcaf3e6c30a20e1dcc9d18ee06c41370a6b4c0382321f367df77f5af3f304` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/f951ac6516cd62a4b43f82a7fff8f5d002664d34841390de61e1801584d5ec60.json` | 21741 | 2026-10-12T18:46:50+02:00 | `f951ac6516cd62a4b43f82a7fff8f5d002664d34841390de61e1801584d5ec60` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/f9573aec16554c4e62dc4b7ed5c0e4b4763a276697faf591f36e4673ebaa145a.json` | 10644 | 2026-10-12T18:56:21+02:00 | `f9573aec16554c4e62dc4b7ed5c0e4b4763a276697faf591f36e4673ebaa145a` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/f968b19efff4f03ba3f8805e771c6e1d7e9ca7f07d96413bb6861e5e4e80cbda.json` | 1906 | 2026-10-12T18:46:47+02:00 | `f968b19efff4f03ba3f8805e771c6e1d7e9ca7f07d96413bb6861e5e4e80cbda` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/fadcc06252e0a4e854ba06074296da7fcdad66871181077a88f6f24c56bcdae5.json` | 2465 | 2026-10-12T18:46:49+02:00 | `fadcc06252e0a4e854ba06074296da7fcdad66871181077a88f6f24c56bcdae5` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/faf734fb2b821e0402717934ce23537ca6ffc88da0393f357aa388d94bb4c66c.json` | 4493 | 2026-10-12T18:56:21+02:00 | `faf734fb2b821e0402717934ce23537ca6ffc88da0393f357aa388d94bb4c66c` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/fbafe4e0f0c1285ac14eddaa06389e5ce7d915ec0107eb5aecdba55e40bacb10.json` | 1832 | 2026-10-12T18:46:47+02:00 | `fbafe4e0f0c1285ac14eddaa06389e5ce7d915ec0107eb5aecdba55e40bacb10` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/fbfd6f9c9bbba30b20558965a51006667ed90674dddc96e781d1a495d33ebe8c.json` | 22765 | 2026-10-12T18:46:50+02:00 | `fbfd6f9c9bbba30b20558965a51006667ed90674dddc96e781d1a495d33ebe8c` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/fc0b8abe600e8f19cc2a797f5a5321b89ad8b38fa25924ac9902990a68de514b.json` | 2202 | 2026-10-12T18:46:48+02:00 | `fc0b8abe600e8f19cc2a797f5a5321b89ad8b38fa25924ac9902990a68de514b` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/fc3343dca47632b6fac66d7a7e8414926e6a68f4e0afd02accb2163d6795bf8f.json` | 1782 | 2026-10-12T18:46:47+02:00 | `fc3343dca47632b6fac66d7a7e8414926e6a68f4e0afd02accb2163d6795bf8f` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/fc583a590b513c238c8587ea0e0efa8e7ecea5ba332e5087210acebed0039f2d.json` | 316 | 2026-10-12T18:46:52+02:00 | `fc583a590b513c238c8587ea0e0efa8e7ecea5ba332e5087210acebed0039f2d` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/fd29ec6dee0b33e17cdf50e6679f8c12fcf5d5ec94c2d3e39de78737bd360d8c.json` | 169463 | 2026-10-12T18:46:51+02:00 | `fd29ec6dee0b33e17cdf50e6679f8c12fcf5d5ec94c2d3e39de78737bd360d8c` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/fd2eb31e4d38c27021e814001b4765b7bd553f0a7c9f070fb5f3485e4a1f22bf.json` | 9147 | 2026-10-12T18:56:21+02:00 | `fd2eb31e4d38c27021e814001b4765b7bd553f0a7c9f070fb5f3485e4a1f22bf` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/fd68494f4db8fb26082b48202c2b23303c95130e2ac47cb5a189e32833ce0d68.json` | 1362 | 2026-10-12T18:46:51+02:00 | `fd68494f4db8fb26082b48202c2b23303c95130e2ac47cb5a189e32833ce0d68` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/fd84d91431d69ddd3e0e3bac8f7aabf6f30e78194095d2d2556a72ff7dff4465.jsonl` | 17582 | 2026-10-12T18:46:46+02:00 | `fd84d91431d69ddd3e0e3bac8f7aabf6f30e78194095d2d2556a72ff7dff4465` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/fe148ac3adba7c4a7f9e6b6470b422535c28502f925fcd3ef88cf7b85936e2a0.json` | 1315 | 2026-10-12T18:46:50+02:00 | `fe148ac3adba7c4a7f9e6b6470b422535c28502f925fcd3ef88cf7b85936e2a0` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/fe160063b9eda042ad6aaaf2c1eb045f95f90eba3692bf3b339cc5c8a2ac49b6.json` | 2512 | 2026-10-12T18:46:48+02:00 | `fe160063b9eda042ad6aaaf2c1eb045f95f90eba3692bf3b339cc5c8a2ac49b6` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/fea3a3a74a15e59cd19697a85dd939548fe4d5fff190b333c2cd9a50add4818c.json` | 7254 | 2026-10-12T18:56:21+02:00 | `fea3a3a74a15e59cd19697a85dd939548fe4d5fff190b333c2cd9a50add4818c` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/ff2289e84304a4d9583939d5e859cecb9d9c2608c7efb82e8c5a572b39f7dadc.json` | 1760 | 2026-10-12T18:46:51+02:00 | `ff2289e84304a4d9583939d5e859cecb9d9c2608c7efb82e8c5a572b39f7dadc` |
| `D:/contextvoice-data/runs/error-analysis/current/sources/ff9fe831bc4a629719e30794542d2b8fba6ca1116f498da73d5be59bcd415920.json` | 7504 | 2026-10-12T18:56:21+02:00 | `ff9fe831bc4a629719e30794542d2b8fba6ca1116f498da73d5be59bcd415920` |
| `D:/contextvoice-data/runs/error-analysis/current/summary.json` | 1629582 | 2026-10-12T18:56:43+02:00 | `3590a6db94e2a93bc5193bbd2b75c4543b986ad6aefa9271bf1b98dcebada84c` |
| `D:/contextvoice-data/runs/public-human/full-cache-audit-v3/analysis.json` | 12764 | 2026-10-12T19:33:55+02:00 | `8f3c364fe9faa13de13ea2459abbb31a24a10cc5524b97b1a88e0d654e6c844c` |
| `D:/contextvoice-data/runs/public-human/full-cache-audit-v3/outputs.jsonl` | 2862664 | 2026-10-12T19:29:15+02:00 | `28b1c354ce77fd92cd4fd9a095617871fba9bb3ff24cd9b537ea0766c7827e52` |
| `D:/contextvoice-data/runs/public-human/full-cache-audit-v3/plan.json` | 1529978 | 2026-10-12T19:28:56+02:00 | `6c6821a72e427133537804857423ee642897aab3692a38f647e19af483d19a26` |
| `D:/contextvoice-data/runs/public-human/full-cache-audit-v3/READY.json` | 212 | 2026-10-12T19:29:15+02:00 | `d736b319f1ac7e63b02cfe17d58e48d411f5cba3de6478b79b43a16c9197494d` |
| `D:/contextvoice-data/runs/public-human/full-cache-audit-v3/report.json` | 11453 | 2026-10-12T19:29:15+02:00 | `c3fea0b2830b08b7a085e4ec616c3c0335ee6f6bf6811f3f9220db3dc8db827f` |
| `D:/contextvoice-data/runs/public-human/full-cache-audit-v3/scored.jsonl` | 3198571 | 2026-10-12T19:29:15+02:00 | `577eceaf2ca6aa2a2d62ee8bbded111756bcbeefd0a432206d332ce4848dbd4f` |
| `D:/contextvoice-data/runs/public-human/full-cpu2/cache-handoff-stop.json` | 325 | 2026-10-12T19:24:48+02:00 | `6d91fda4f2749ec2c6d747c69564e2c8c190ecc97521082755b2447bfd5fc1ec` |
| `D:/contextvoice-data/runs/public-human/full-cpu2/load-observations.jsonl` | 10446 | 2026-10-12T19:23:33+02:00 | `1c1879c2c326439edf1257d513d4d4eb793969b0564cae8690b8ca0cd2b3489a` |
| `D:/contextvoice-data/runs/public-human/full-cpu2/outputs.jsonl` | 1435957 | 2026-10-12T19:24:47+02:00 | `afe0fd823bed30d309a0b62b74b9210bbae9a5362892175ffcc3563bc040f3e4` |
| `D:/contextvoice-data/runs/public-human/full-cpu2/plan.json` | 1528867 | 2026-10-12T19:20:30+02:00 | `060814f64d0f7689984a62cde0956a9fe0345f0964619105a85764351cec65f6` |
| `D:/contextvoice-data/runs/public-human/full-cpu2/READY.json` | 221 | 2026-10-12T19:24:49+02:00 | `6df053a80247647c9eb477a0d46e7de13a82ce07eb6a1b09b4024c9828210b5b` |
| `D:/contextvoice-data/runs/public-human/full-cpu2/report.json` | 10843 | 2026-10-12T19:24:49+02:00 | `79f50fc32de93f95ebda0b0c28fdacb0f7250d66e0ca5d79ad02005ed79966c2` |
| `D:/contextvoice-data/runs/public-human/full-cpu2/scored.jsonl` | 1721418 | 2026-10-12T19:24:49+02:00 | `1c74310d689dd786c1134b889b617ffaf3e9e6bf175aa57307e603a399722247` |
| `D:/contextvoice-data/runs/public-human/full-cpu2/startup.json` | 147 | 2026-10-12T19:20:55+02:00 | `43e5efc8870f5f9e74e34dd56efb8df81f2a74d9651c91421ad5a98ad7601f9b` |
| `D:/contextvoice-data/runs/public-human/full-cpu2/worker.log` | 243 | 2026-10-12T19:24:39+02:00 | `356808cc15a798505e55c22aaa47ebd7c3255c096202b27385f677b8a96f9fbc` |
| `D:/contextvoice-data/runs/public-human/READY_PUBLIC_HUMAN_FULL.json` | 719 | 2026-10-12T19:35:22+02:00 | `185f5ade4b55ef377814322bca19b65bacda0c857309ef8fc77711eb50e7c25e` |
| `D:/contextvoice-data/runs/data-controls/progress.md` | 1118 | 2026-10-12T17:28:35+02:00 | `0fdb801a664e2077f7293f244ef73e0a4a75b50fa084a1221a6d79462657d37e` |
| `D:/contextvoice-data/runs/data-controls/validation.json` | 582 | 2026-10-12T17:21:43+02:00 | `e43fa9c1ac9af8cf54204a4dcf80dbc50701d53f4fdd8a9d18896a3c57c34ccd` |
| `D:/contextvoice-data/runs/data-controls/whisper-tiny-cpu/paired-report.json` | 384213 | 2026-10-12T17:27:04+02:00 | `d5bbcfddd2ce2637bb7f8bd8d04bece795cd6f8e87289ca0a5f6da24611e89c7` |
| `D:/contextvoice-data/runs/data-controls/whisper-tiny-cpu/predictions.jsonl` | 61385 | 2026-10-12T17:27:02+02:00 | `c20d6314b42ea1cba73d9044152482391f6ce1d40d669d0dab369774ed0e8956` |
| `D:/contextvoice-data/runs/data-controls/whisper-tiny-cpu/progress.json` | 127 | 2026-10-12T17:27:02+02:00 | `3527508c7b567e8bd3d9f4d5a82fe7262f740fb1f89228f5619444be70205e5f` |
| `D:/contextvoice-data/runs/data-controls/whisper-tiny-cpu/test-paired-report.json` | 165661 | 2026-10-12T17:27:35+02:00 | `24b37f7234fcf99933f0f19c1cb3ed03399bd86f23d9d2e1c48d1dec9f61794c` |
| `D:/contextvoice-data/runs/release-audit/final-1/report.json` | 4338 | 2026-10-12T19:51:36+02:00 | `1b39a18f8b4f4162d833296ad794841482970edf13b5b11260e8b4f3ba00594b` |
| `D:/contextvoice-data/runs/release-audit/pre-ui-check-2/report.json` | 3140 | 2026-10-12T19:43:22+02:00 | `95e2d54639ca71c2eb1044b45e746a5bed43f8e36fc7d693de24f06beb7e64be` |
| `D:/contextvoice-data/runs/release-audit/pre-ui-check-4/report.json` | 3703 | 2026-10-12T19:48:06+02:00 | `47637dc993742e5b371b260296eab7662f860538294fcb558337dd825beb847f` |
| `D:/contextvoice-data/runs/review-web-console/browser-report.json` | 17102 | 2026-10-12T19:57:23+02:00 | `28acb9b65876ab63a9eba745d7a5943a1279141a7fd97c1a86c3ed07128ee7d5` |
| `D:/contextvoice-data/runs/review-web-console/packaged-browser-report.json` | 8598 | 2026-10-12T19:54:31+02:00 | `8ab1a0e914bafcded84b1bab1f5463cb0c1565145b3fbe2dfd027f489167dc4d` |
| `D:/contextvoice-data/runs/review-web-console/wheel-report.json` | 1640 | 2026-10-12T19:53:32+02:00 | `d2d39976fd7e131f6a82d7cae022fc5f0b29542d542b7f1b551f18af60f079df` |
| `D:/contextvoice-data/runs/review-web-console/wheel-unpacked-50b813d63cc1/contextvoice-0.1.0.dist-info/entry_points.txt` | 54 | 2026-10-12T19:53:28+02:00 | `191d587a58172248eb3cd07a358a1a5cf96f4b81ce6c6eb722907372dcaa5746` |
| `D:/contextvoice-data/runs/web-console/browser-report.json` | 4447 | 2026-10-12T19:26:26+02:00 | `d7e32a54eb8e2d7c520f9032643636eefbd31fb7f841ce7da461be4c0562c65a` |
| `D:/contextvoice-data/runs/trie-turbo/completion.json` | 2915 | 2026-10-12T20:19:06+02:00 | `2c47c58194922edd66eec4420401bd514e0b046bffd4b3688782adf59a8e43c3` |
| `D:/contextvoice-data/runs/trie-turbo/dev-slot.log` | 0 | 2026-10-12T20:09:44+02:00 | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` |
| `D:/contextvoice-data/runs/trie-turbo/download.json` | 360 | 2026-10-12T19:55:21+02:00 | `c7242fbb37c1ab7a37b9fbf987bb058f8bb8ada0eb97de2438495d2ece74301b` |
| `D:/contextvoice-data/runs/trie-turbo/gpu-authorized.json` | 96 | 2026-10-12T20:08:39+02:00 | `8c2c2c8ec2c3c794e9942ec1db894f3266db7384d2485469437cfa4af0b46015` |
| `D:/contextvoice-data/runs/trie-turbo/original-crash-completion.json` | 902 | 2026-10-12T20:14:42+02:00 | `f590be14f8aac38a4a0d293b105e3c785d9126a8b3e32d6e597978db54446efc` |
| `D:/contextvoice-data/runs/trie-turbo/probe-slot.log` | 819 | 2026-10-12T20:14:48+02:00 | `037787ca4cec3928d232219b1aa8ac1b104f98ca1e6976a910420053fad39e91` |
| `D:/contextvoice-data/runs/trie-turbo/probe.json` | 1394 | 2026-10-12T20:14:48+02:00 | `d98f81d6b5d75d477092ff60508ca0f95b845f1b7d827e679b7ee09f8b67f92e` |
| `D:/contextvoice-data/runs/trie-turbo/protocol.json` | 5429128 | 2026-10-12T19:54:26+02:00 | `623d2005e4ef4d28ea3216fd1a9520c1ba2ce229c5f047f724788ed1290b1d45` |
| `D:/contextvoice-data/runs/review-closure/node-final.txt` | 2032 | 2026-10-12T20:15:36+02:00 | `a82f4bb918ac55881b3bafb63fa9de9fb74e239428c4ef5b0ec347311800bd3a` |
| `D:/contextvoice-data/runs/review-closure/node-webfix-final.txt` | 3388 | 2026-10-12T20:18:41+02:00 | `24ca446319277454987dd8a9437960673cac2b8ff034ec78acc6212adffdd92d` |
| `D:/contextvoice-data/runs/review-closure/pytest-final.txt` | 376 | 2026-10-12T20:15:39+02:00 | `a40fb9e1ec52150c86f0cc776065610e818ade0e82f157244fedef9116127369` |
| `D:/contextvoice-data/runs/review-closure/pytest-webfix-final.txt` | 376 | 2026-10-12T20:18:45+02:00 | `7d754addd41f9e6f67ed0e2cfc428826492a9792fc7976dfd4f92afe67652a25` |
| `D:/contextvoice-data/runs/final-app-fixes/baseline.txt` | 9982 | 2026-10-12T20:22:29+02:00 | `ca83a8c460680ed5c18be076e0b22b949dc7a407ab4b1099c038995b0530c9be` |
| `D:/contextvoice-data/runs/final-app-fixes/findings-fixed.txt` | 115 | 2026-10-12T20:26:32+02:00 | `2f7a1d6468132226a678d109c8a9fd9bcef197ba82e8ef4b62dab0a8dcc6f133` |
| `D:/contextvoice-data/runs/final-app-fixes/new-tests-fixed.txt` | 101 | 2026-10-12T20:26:01+02:00 | `b7e1b951d6bc13662367edd347734ac7fdd0fefb5f042f9f4c7beead3a66fff7` |
| `D:/contextvoice-data/runs/final-app-fixes/new-tests.txt` | 24357 | 2026-10-12T20:25:27+02:00 | `ad17d6f72e32f77a868ccc162a0542dac27157af68458bdbbe5f1410d54a3b29` |
| `D:/contextvoice-data/runs/final-app-fixes/prior-fixed.txt` | 426 | 2026-10-12T20:26:39+02:00 | `fdc8ee502e526ecc0f13625354acfec5bd115873c171b98f6a38dc9973adc8fa` |
| `D:/contextvoice-data/runs/final-app-fixes/privacy-baseline.txt` | 2073 | 2026-10-12T20:48:02+02:00 | `f849bfa505e531aa581707df01c374074f776858fc46904239dd9dc5d79ec011` |
| `D:/contextvoice-data/runs/final-app-fixes/r2-baseline.txt` | 6979 | 2026-10-12T20:39:32+02:00 | `8f3dbd053e5bf4b325a74a761b54042164ed26b2bee399c2ccdb66a617534e63` |
| `D:/contextvoice-data/runs/final-app-fixes/r2-final-combined.txt` | 507 | 2026-10-12T20:42:55+02:00 | `9c527feb7c0004972cc946bfce6d7b4f4f83e940ac58ddc061148598c459c741` |
| `D:/contextvoice-data/runs/final-app-fixes/r2-final-normal.txt` | 115 | 2026-10-12T20:42:57+02:00 | `2012aa45220b26e916bb92375cece0dd217747ab00ed49c282184b1204247fc0` |
| `D:/contextvoice-data/runs/final-app-fixes/r2-findings-fixed.txt` | 115 | 2026-10-12T20:40:51+02:00 | `dad21942b7f5f70bacac035338d1713fcbe2726328033c4bebbb492d0fab4a71` |
| `D:/contextvoice-data/runs/final-app-fixes/r2-normal-fixed.txt` | 116 | 2026-10-12T20:40:53+02:00 | `70811faca008734644eac2f7e5f084058a481c0b7be060d2ba18bac8d7aa2c5c` |
| `D:/contextvoice-data/runs/final-app-fixes/r2-rebased-combined.txt` | 507 | 2026-10-12T20:42:05+02:00 | `85601004cfb62b2f84df7e2d7540ff99f8f2899a58a84a30499344342594460c` |
| `D:/contextvoice-data/runs/final-app-fixes/r2-rebased-normal.txt` | 115 | 2026-10-12T20:42:06+02:00 | `325a8e3d7a142164d9832144b72d0277c6c6dcfd4bea57ebd00b54e88f632ff8` |
| `D:/contextvoice-data/runs/final-app-fixes/rebased-combined.txt` | 507 | 2026-10-12T20:28:45+02:00 | `edf3646a0b0b53ad6207f17235e08c59afb3dd4cf3fcbc47a7af78c0e83a24ec` |
| `D:/contextvoice-data/runs/final-app-fixes/review-fixed.txt` | 101 | 2026-10-12T20:26:42+02:00 | `df5f0bc2e75c52f6ff6af71d5bbd15156f552aed0c58a029d97956e67b8a3f0b` |
| `D:/contextvoice-data/runs/review-matched-decoder/evidence-audit.json` | 3685 | 2026-10-12T20:28:40+02:00 | `df4fd3849e8412087f8f23792682e07fa6a4c109b94755657f9bfb20b0f135f1` |
| `D:/contextvoice-data/runs/review-matched-decoder/final-evidence-audit.json` | 5225 | 2026-10-12T20:32:58+02:00 | `b53e222937664fd95d411dd39803c4edf253d4b52f61b3db407afcb698f98cc1` |
| `D:/contextvoice-data/runs/provenance-portability/audit-20261012-1826/audit.json` | 7495 | 2026-10-12T20:20:36+02:00 | `45a926a7e0bfcb4ad85bc37eedcc5725964b7d3374e6766067fd3994881ce9be` |
| `D:/contextvoice-data/runs/provenance-portability/audit-20261012-1826/compat-replay/dev-compat-report.json` | 2026 | 2026-10-12T20:20:32+02:00 | `9a08727c6b8a0b306903eeefb81ef755567c9cb5d6186212941df51028f40acd` |
| `D:/contextvoice-data/runs/provenance-portability/audit-20261012-1826/compat-replay/dev-compat-rows.jsonl` | 97534 | 2026-10-12T20:20:32+02:00 | `103cd4a65c5407896381da1640ab4505464939ae9fab2de822c321f3ac6528c7` |
| `D:/contextvoice-data/runs/provenance-portability/audit-20261012-1826/compat-replay/dev-frames.json` | 39241 | 2026-10-12T20:20:32+02:00 | `d969255f4f5b4078bcffbd07d19c317c71b7a1561283241dd5f3846e9254bba0` |
| `D:/contextvoice-data/runs/provenance-portability/audit-20261012-1826/compat-replay/test-compat-report.json` | 1827 | 2026-10-12T20:20:36+02:00 | `95f46be52cbde05e8f6e20f22435cadc07c70939624cbd4ae1a586a059ff1924` |
| `D:/contextvoice-data/runs/provenance-portability/audit-20261012-1826/compat-replay/test-compat-rows.jsonl` | 121125 | 2026-10-12T20:20:36+02:00 | `1a2a0b837313b05fb4274a6c8595426b23cbff88055f36d8ad0a7fb45fec5088` |
| `D:/contextvoice-data/runs/provenance-portability/audit-20261012-1826/compat-replay/test-frames.json` | 48602 | 2026-10-12T20:20:36+02:00 | `d248fdb8935aeadc049da0da01b09c4dcd940dbd72924c0b9b2aeea3e5766343` |
| `D:/contextvoice-data/runs/provenance-portability/audit-final-20261012/audit.json` | 7534 | 2026-10-12T20:22:51+02:00 | `c450b2088e904c9104fcaa6c1a12efddf3c300081b82a629355dbed8fc37107c` |
| `D:/contextvoice-data/runs/provenance-portability/audit-final-20261012/compat-replay/dev-compat-report.json` | 2026 | 2026-10-12T20:22:47+02:00 | `13ed35ee72b1626fbd95afe9b5733eb0940381fa7b029969a059b95bcb24682d` |
| `D:/contextvoice-data/runs/provenance-portability/audit-final-20261012/compat-replay/dev-compat-rows.jsonl` | 97534 | 2026-10-12T20:22:47+02:00 | `103cd4a65c5407896381da1640ab4505464939ae9fab2de822c321f3ac6528c7` |
| `D:/contextvoice-data/runs/provenance-portability/audit-final-20261012/compat-replay/dev-frames.json` | 39241 | 2026-10-12T20:22:47+02:00 | `d969255f4f5b4078bcffbd07d19c317c71b7a1561283241dd5f3846e9254bba0` |
| `D:/contextvoice-data/runs/provenance-portability/audit-final-20261012/compat-replay/test-compat-report.json` | 1827 | 2026-10-12T20:22:51+02:00 | `176d9ebf72d2a443b42e05b069c71358be5f120b28c5bae5b6352b81f2ec90c4` |
| `D:/contextvoice-data/runs/provenance-portability/audit-final-20261012/compat-replay/test-compat-rows.jsonl` | 121125 | 2026-10-12T20:22:51+02:00 | `1a2a0b837313b05fb4274a6c8595426b23cbff88055f36d8ad0a7fb45fec5088` |
| `D:/contextvoice-data/runs/provenance-portability/audit-final-20261012/compat-replay/test-frames.json` | 48602 | 2026-10-12T20:22:51+02:00 | `d248fdb8935aeadc049da0da01b09c4dcd940dbd72924c0b9b2aeea3e5766343` |
| `D:/contextvoice-data/runs/provenance-portability/controls-fixed-20261012.json` | 3851 | 2026-10-12T20:34:33+02:00 | `3afdb449c67b216d4bc25977c39ac4b2e948bf2f86c63205bc715ecc3bcb596a` |
| `D:/contextvoice-data/runs/provenance-portability/fixed-acceptance-20261012/acceptance.json` | 261 | 2026-10-12T20:36:09+02:00 | `7296e40e5296770e142b26df9df8b8b4706195e8b072f5bacc146cc00808a0e1` |
| `D:/contextvoice-data/runs/provenance-portability/fixed-acceptance-20261012/compat/dev-compat-report.json` | 2026 | 2026-10-12T20:36:06+02:00 | `8484b404d3f516c42cf1faec4b04724c8e2b1f2ef672dc5928ccc9cb31d50e56` |
| `D:/contextvoice-data/runs/provenance-portability/fixed-acceptance-20261012/compat/dev-compat-rows.jsonl` | 97534 | 2026-10-12T20:36:06+02:00 | `103cd4a65c5407896381da1640ab4505464939ae9fab2de822c321f3ac6528c7` |
| `D:/contextvoice-data/runs/provenance-portability/fixed-acceptance-20261012/compat/dev-frames.json` | 39241 | 2026-10-12T20:36:06+02:00 | `d969255f4f5b4078bcffbd07d19c317c71b7a1561283241dd5f3846e9254bba0` |
| `D:/contextvoice-data/runs/provenance-portability/fixed-acceptance-20261012/compat/test-compat-report.json` | 1827 | 2026-10-12T20:36:09+02:00 | `a4bdcbf4b51528a92b3789ca68f65beb7835ba2b9d5d1d4eee0dc2ac000cbc89` |
| `D:/contextvoice-data/runs/provenance-portability/fixed-acceptance-20261012/compat/test-compat-rows.jsonl` | 121125 | 2026-10-12T20:36:09+02:00 | `1a2a0b837313b05fb4274a6c8595426b23cbff88055f36d8ad0a7fb45fec5088` |
| `D:/contextvoice-data/runs/provenance-portability/fixed-acceptance-20261012/compat/test-frames.json` | 48602 | 2026-10-12T20:36:09+02:00 | `d248fdb8935aeadc049da0da01b09c4dcd940dbd72924c0b9b2aeea3e5766343` |
| `D:/contextvoice-data/runs/provenance-portability/fixed-acceptance-20261012/controls.json` | 3851 | 2026-10-12T20:35:36+02:00 | `3afdb449c67b216d4bc25977c39ac4b2e948bf2f86c63205bc715ecc3bcb596a` |
| `D:/contextvoice-data/runs/provenance-portability/fixed-acceptance-20261012/human/outputs.jsonl` | 2862057 | 2026-10-12T20:35:58+02:00 | `ee7ef0658d1c6abd779a49055dd54d303526804c271d4ce85a9cae60a65a0465` |
| `D:/contextvoice-data/runs/provenance-portability/fixed-acceptance-20261012/human/plan.json` | 1535904 | 2026-10-12T20:35:36+02:00 | `53959294bbae34993d04e11c30a7fce7c9280d11567a905fa80684c144877c5c` |
| `D:/contextvoice-data/runs/provenance-portability/fixed-acceptance-20261012/human/READY.json` | 212 | 2026-10-12T20:35:59+02:00 | `9448e6baf6adbe08af1a64a1245111e112a44b8b78dfe438b84674b98c0c6e03` |
| `D:/contextvoice-data/runs/provenance-portability/fixed-acceptance-20261012/human/report.json` | 11451 | 2026-10-12T20:35:59+02:00 | `4f6207156a434e2a114f0d8eabd32212b51ad3e02c589272817f5d4b8d4da08e` |
| `D:/contextvoice-data/runs/provenance-portability/fixed-acceptance-20261012/human/scored.jsonl` | 3197964 | 2026-10-12T20:35:59+02:00 | `a256a5a776802bc1b204a49ebc71f211a0b060866593e5e7db088d9a598450c2` |
| `D:/contextvoice-data/runs/provenance-portability/fixed-after-lint-20261012/acceptance.json` | 261 | 2026-10-12T20:39:37+02:00 | `89a901a0beb2468ecef3746b846415de9b5393971553ea817e42cbe44212e39f` |
| `D:/contextvoice-data/runs/provenance-portability/fixed-after-lint-20261012/compat/dev-compat-report.json` | 2026 | 2026-10-12T20:39:33+02:00 | `e608c6deb481ec9a9511d694621b4a151905d3a7e25aed2648fe245585c9d0f7` |
| `D:/contextvoice-data/runs/provenance-portability/fixed-after-lint-20261012/compat/dev-compat-rows.jsonl` | 97534 | 2026-10-12T20:39:33+02:00 | `103cd4a65c5407896381da1640ab4505464939ae9fab2de822c321f3ac6528c7` |
| `D:/contextvoice-data/runs/provenance-portability/fixed-after-lint-20261012/compat/dev-frames.json` | 39241 | 2026-10-12T20:39:33+02:00 | `d969255f4f5b4078bcffbd07d19c317c71b7a1561283241dd5f3846e9254bba0` |
| `D:/contextvoice-data/runs/provenance-portability/fixed-after-lint-20261012/compat/test-compat-report.json` | 1827 | 2026-10-12T20:39:37+02:00 | `269fa27108514cc3e91b6e73dbc02fefad645bec7e83bb57442026467bb419ca` |
| `D:/contextvoice-data/runs/provenance-portability/fixed-after-lint-20261012/compat/test-compat-rows.jsonl` | 121125 | 2026-10-12T20:39:37+02:00 | `1a2a0b837313b05fb4274a6c8595426b23cbff88055f36d8ad0a7fb45fec5088` |
| `D:/contextvoice-data/runs/provenance-portability/fixed-after-lint-20261012/compat/test-frames.json` | 48602 | 2026-10-12T20:39:37+02:00 | `d248fdb8935aeadc049da0da01b09c4dcd940dbd72924c0b9b2aeea3e5766343` |
| `D:/contextvoice-data/runs/provenance-portability/fixed-after-lint-20261012/controls.json` | 3851 | 2026-10-12T20:39:02+02:00 | `3afdb449c67b216d4bc25977c39ac4b2e948bf2f86c63205bc715ecc3bcb596a` |
| `D:/contextvoice-data/runs/provenance-portability/fixed-after-lint-20261012/human/outputs.jsonl` | 2862021 | 2026-10-12T20:39:25+02:00 | `c6c59c3dd36ca3446cecca407c370b9f59852cf82b97fc5590df27e88c56a7c0` |
| `D:/contextvoice-data/runs/provenance-portability/fixed-after-lint-20261012/human/plan.json` | 1535904 | 2026-10-12T20:39:02+02:00 | `e2e526f89cdaa6230fb0e2179bc4decb8f056faad1cfceb8311372a3777ce54e` |
| `D:/contextvoice-data/runs/provenance-portability/fixed-after-lint-20261012/human/READY.json` | 212 | 2026-10-12T20:39:26+02:00 | `18febd523d3d35122dae954b6f59ba75152f09ec459c0bebc911c2c00a668d66` |
| `D:/contextvoice-data/runs/provenance-portability/fixed-after-lint-20261012/human/report.json` | 11446 | 2026-10-12T20:39:26+02:00 | `a719ac71c183358e0a5fec4a4d3d50a0bcc19cb140394867c53dcf33f17b69d9` |
| `D:/contextvoice-data/runs/provenance-portability/fixed-after-lint-20261012/human/scored.jsonl` | 3197928 | 2026-10-12T20:39:26+02:00 | `36f7b05ca9e88b439b85f8aaf25999d36c31e27650d571c04ee6303d5642a78e` |
| `D:/contextvoice-data/runs/provenance-portability/fixed-final-main-20261012/acceptance.json` | 261 | 2026-10-12T20:38:33+02:00 | `f72cb4079cb8d0c7eef1656f4fe3bb6370e8304fce32030ef1c45133f582d752` |
| `D:/contextvoice-data/runs/provenance-portability/fixed-final-main-20261012/compat/dev-compat-report.json` | 2026 | 2026-10-12T20:38:29+02:00 | `7f1bf1b4cd1d9c604197dbe8fc41005fa7c14f08b9d0fdc07935414a96863d2a` |
| `D:/contextvoice-data/runs/provenance-portability/fixed-final-main-20261012/compat/dev-compat-rows.jsonl` | 97534 | 2026-10-12T20:38:29+02:00 | `103cd4a65c5407896381da1640ab4505464939ae9fab2de822c321f3ac6528c7` |
| `D:/contextvoice-data/runs/provenance-portability/fixed-final-main-20261012/compat/dev-frames.json` | 39241 | 2026-10-12T20:38:29+02:00 | `d969255f4f5b4078bcffbd07d19c317c71b7a1561283241dd5f3846e9254bba0` |
| `D:/contextvoice-data/runs/provenance-portability/fixed-final-main-20261012/compat/test-compat-report.json` | 1827 | 2026-10-12T20:38:33+02:00 | `50d4a50db4ac10c85716bbbc56c0f5912e15b97fe6e8a19ff6fcbbd54a3e602b` |
| `D:/contextvoice-data/runs/provenance-portability/fixed-final-main-20261012/compat/test-compat-rows.jsonl` | 121125 | 2026-10-12T20:38:33+02:00 | `1a2a0b837313b05fb4274a6c8595426b23cbff88055f36d8ad0a7fb45fec5088` |
| `D:/contextvoice-data/runs/provenance-portability/fixed-final-main-20261012/compat/test-frames.json` | 48602 | 2026-10-12T20:38:33+02:00 | `d248fdb8935aeadc049da0da01b09c4dcd940dbd72924c0b9b2aeea3e5766343` |
| `D:/contextvoice-data/runs/provenance-portability/fixed-final-main-20261012/controls.json` | 3851 | 2026-10-12T20:38:00+02:00 | `3afdb449c67b216d4bc25977c39ac4b2e948bf2f86c63205bc715ecc3bcb596a` |
| `D:/contextvoice-data/runs/provenance-portability/fixed-final-main-20261012/human/outputs.jsonl` | 2862020 | 2026-10-12T20:38:21+02:00 | `301631534170f50ba7df77ca0ae53eea40f2ce589cf78f803aae578b3f359e66` |
| `D:/contextvoice-data/runs/provenance-portability/fixed-final-main-20261012/human/plan.json` | 1535904 | 2026-10-12T20:38:01+02:00 | `b8cd4876656a52df02eaf01eacce6947bc6e33f6888761b6180d695154e72645` |
| `D:/contextvoice-data/runs/provenance-portability/fixed-final-main-20261012/human/READY.json` | 212 | 2026-10-12T20:38:22+02:00 | `99b0e92f653f30cd2dc1a73eda327a519c39c9041c10526927f4a49e7f817f56` |
| `D:/contextvoice-data/runs/provenance-portability/fixed-final-main-20261012/human/report.json` | 11448 | 2026-10-12T20:38:22+02:00 | `7d43a4d73771c3c2e1639cd242cd4356f46bb9aa7305c0c850fee2a082fe9769` |
| `D:/contextvoice-data/runs/provenance-portability/fixed-final-main-20261012/human/scored.jsonl` | 3197927 | 2026-10-12T20:38:22+02:00 | `2bd0dbcf8ffb22811f13270b50abcadf42b313cc927ddea317a0ec906cc5e3f5` |
| `D:/contextvoice-data/runs/provenance-portability/implementation-human-20261012/outputs.jsonl` | 2861994 | 2026-10-12T20:32:43+02:00 | `5c3d171e7a4cf04345e6bbecb098ba6a2adac0ca76f90c264f268e0254e999c1` |
| `D:/contextvoice-data/runs/provenance-portability/implementation-human-20261012/plan.json` | 1535904 | 2026-10-12T20:32:17+02:00 | `5f87df5694e8bc258593f162a68dd42a463ff6aa6c5ea797f581c1b1daeb31cb` |
| `D:/contextvoice-data/runs/provenance-portability/implementation-human-20261012/READY.json` | 212 | 2026-10-12T20:32:44+02:00 | `79dc861cce530d53f7ea071337ba19620cb9909bbd188b24aabfd9d73d43acfa` |
| `D:/contextvoice-data/runs/provenance-portability/implementation-human-20261012/report.json` | 11450 | 2026-10-12T20:32:44+02:00 | `b6e1420d9fa13965fdab5b30f7304b778a92ab84a08411a46da7036879256b17` |
| `D:/contextvoice-data/runs/provenance-portability/implementation-human-20261012/scored.jsonl` | 3197901 | 2026-10-12T20:32:44+02:00 | `a2d858845523b3817a7f350741ff2189ac1f0763847ca96a496de043270f02d4` |
| `D:/contextvoice-data/runs/provenance-portability/verified-20261012/audit.json` | 7534 | 2026-10-12T20:25:32+02:00 | `c450b2088e904c9104fcaa6c1a12efddf3c300081b82a629355dbed8fc37107c` |
| `D:/contextvoice-data/runs/provenance-portability/verified-20261012/compat-replay/dev-compat-report.json` | 2026 | 2026-10-12T20:25:28+02:00 | `76106177896ef92984cdf659d920d13e159866389aa1039a16dcd7b8bb2ed250` |
| `D:/contextvoice-data/runs/provenance-portability/verified-20261012/compat-replay/dev-compat-rows.jsonl` | 97534 | 2026-10-12T20:25:28+02:00 | `103cd4a65c5407896381da1640ab4505464939ae9fab2de822c321f3ac6528c7` |
| `D:/contextvoice-data/runs/provenance-portability/verified-20261012/compat-replay/dev-frames.json` | 39241 | 2026-10-12T20:25:28+02:00 | `d969255f4f5b4078bcffbd07d19c317c71b7a1561283241dd5f3846e9254bba0` |
| `D:/contextvoice-data/runs/provenance-portability/verified-20261012/compat-replay/test-compat-report.json` | 1827 | 2026-10-12T20:25:32+02:00 | `e190b91dd8ddce146a58cbe93ef94588c98ef4e614ba3c9183ce4d86047f23c1` |
| `D:/contextvoice-data/runs/provenance-portability/verified-20261012/compat-replay/test-compat-rows.jsonl` | 121125 | 2026-10-12T20:25:32+02:00 | `1a2a0b837313b05fb4274a6c8595426b23cbff88055f36d8ad0a7fb45fec5088` |
| `D:/contextvoice-data/runs/provenance-portability/verified-20261012/compat-replay/test-frames.json` | 48602 | 2026-10-12T20:25:32+02:00 | `d248fdb8935aeadc049da0da01b09c4dcd940dbd72924c0b9b2aeea3e5766343` |
| `D:/contextvoice-data/runs/provenance-portability/verified-20261012/historical-source-check.json` | 2958 | 2026-10-12T20:26:06+02:00 | `cee89d22bb54864a427eb515f9b6ef5fef5c206ec696f7f43d1c122bbef1678d` |
| `D:/runs/baselines-real/first-gpu-batch-complete.json` | 5026 | 2026-10-12T18:19:58+02:00 | `1c351ae3e10dbca557f5ecbd3a53e7d26f526ac8e4251ee67b15311999d779ee` |
| `D:/runs/baselines-real/progress.md` | 7129 | 2026-10-12T18:19:59+02:00 | `e379a23d00c474e6f9bd11fd81d975f86c4cbace6f89ed6ac4fbc056265dca60` |
| `D:/runs/noise-ablation/cache-audit.json` | 3171 | 2026-10-12T18:34:45+02:00 | `f25c112086835d5ff2dcb878a6de73a8499b281e2eef951c4186175e03683fdb` |
| `D:/runs/noise-ablation/dev-acoustic-scan.json` | 53129 | 2026-10-12T18:33:30+02:00 | `b4f12e4f5e6ff98f5c23cf6f3aea5a545638b46b58791e7d8551cc485ed9615f` |
| `D:/runs/noise-ablation/parakeet-cpu-replay/report.json` | 313150 | 2026-10-12T18:33:28+02:00 | `2ced6ce91adfe3248567c09bee82829e4a1c26feaf25a9b5595db14acd40a9eb` |
| `D:/runs/noise-ablation/parakeet-cpu-replay/rows.jsonl` | 878103 | 2026-10-12T18:33:28+02:00 | `53eac5b82cc16853fe83350fa25a48989d5e08ef85762b30b3074c44c4026c6f` |
| `D:/runs/noise-ablation/phone-stream-diagnostic.json` | 2659 | 2026-10-12T18:28:47+02:00 | `cda502a7f79e4c6bcc487c6c0f49b5aa0b2c6422dcd1bfd9195c61ced0ab34dd` |
| `D:/runs/noise-ablation/progress.md` | 2344 | 2026-10-12T18:34:44+02:00 | `f57903ab63c6d276f126a535df6cab3284dbd6a0c075011f9ce0b495e2f44207` |
| `D:/runs/noise-ablation/whisper-cpu-replay/report.json` | 53950 | 2026-10-12T18:33:29+02:00 | `02c0c14cfeba5b1b7989f9e930b99a4b6a3389a67826ceed096a5881ffaf49b3` |
| `D:/runs/noise-ablation/whisper-cpu-replay/rows.jsonl` | 372968 | 2026-10-12T18:33:29+02:00 | `352ff9c2c0c5cc0762c3010d66ba226d68341cc9451c97980dda6c13710cce03` |
| `D:/runs/performance-release/delivery.json` | 316 | 2026-10-12T18:28:31+02:00 | `fc583a590b513c238c8587ea0e0efa8e7ecea5ba332e5087210acebed0039f2d` |
| `D:/runs/performance-release/dev-selection.json` | 9011 | 2026-10-12T18:15:13+02:00 | `6a26b072757ebb0ffe4fb18abd93ed3e80279bcce7c42dabc9fc06828b29d124` |
| `D:/runs/performance-release/progress.md` | 6796 | 2026-10-12T18:28:31+02:00 | `c1792e036fe70af42f2becd057602501c55adcdc2f6ff72f3d5de00c499f8b37` |
| `D:/runs/performance-release/tiny-cli-smoke.json` | 3204 | 2026-10-12T18:18:50+02:00 | `80b718f57df107d7ac6851894bbfb57c355d54809d33ab5c3be42a955a9993f1` |
| `D:/runs/performance-release/tiny-final-http-check.json` | 70330 | 2026-10-12T18:25:25+02:00 | `8979fc8d090abdfc1de12f01e31b5f3fd9ff2f7cc0687e1d66ac76862e43ea6c` |
| `D:/runs/performance-release/tiny-http-smoke.json` | 246920 | 2026-10-12T18:21:22+02:00 | `9a5d44f619dc3d49bccd68876d4242df5ee11bba8b21233a2f560082a7b96f87` |
| `D:/runs/performance-release/tiny-native-lifecycle.json` | 637 | 2026-10-12T18:20:28+02:00 | `258865422cd435c4dce846bd83a0dee9a0d78a8772a1f2cbbb20672d04173265` |
| `D:/runs/performance-release/tiny-pipeline-session-dev12.json` | 367774 | 2026-10-12T18:24:10+02:00 | `148da2f705ffd446d067157cf89695f406e1391a143f8df8e31d46698beb1d8f` |
| `D:/runs/performance-release/tiny-pipeline-smoke.json` | 332992 | 2026-10-12T18:19:36+02:00 | `6f4dc889e4a5ef56dd036a0060bbacfb31a83eea5134edfebe39bcc630bf59f3` |
| `D:/runs/phonetics-real/acoustic-cpu-ready.json` | 2905 | 2026-10-12T17:50:54+02:00 | `df80b22c33f118940e5f9c77fa11491ab6d3fae36783f1704630496875930ea3` |
| `D:/runs/phonetics-real/controls-phones.index.json` | 1707 | 2026-10-12T17:50:54+02:00 | `2156233e762191e9ac93b62396f98279674a584404736601532731c43b3fa94a` |
| `D:/runs/phonetics-real/controls-phones.jsonl` | 40446 | 2026-10-12T17:50:54+02:00 | `d67dbae239916bf859ed9d894fe7199e999110da63d8d2594cb49c9d40ef3657` |
| `D:/runs/phonetics-real/gpu-complete.json` | 770 | 2026-10-12T18:11:04+02:00 | `1820113358fa7a123d3e0fff9048a68320f54b5b13eceadc11c7bdb23efe8b5f` |
| `D:/runs/phonetics-real/pilot-phones.index.json` | 3375 | 2026-10-12T17:50:51+02:00 | `90d3e74bee6f5b466dd20c7b93f77310ef7a0e0925453ae113fa2813dc954780` |
| `D:/runs/phonetics-real/pilot-phones.jsonl` | 185710 | 2026-10-12T17:50:51+02:00 | `98222d4e4e34a1c91fff9af27176f58dbdcd6c2d2d0e20248c7194a097131232` |
| `D:/runs/phonetics-real/progress.md` | 2534 | 2026-10-12T18:13:22+02:00 | `51b258d06df421de8b4bab4da45247596762104d7fdfaf4c04e68c34503c9be3` |
| `D:/runs/pronunciations/pilot-dev/candidate-coverage.json` | 16460 | 2026-10-12T18:21:47+02:00 | `28508c4aa40e651d636eac6695b1a4764a5a6f7e4f73e9b5c34b36c9e033d822` |
| `D:/runs/pronunciations/pilot-dev/ranking-examples.jsonl` | 87072 | 2026-10-12T18:21:49+02:00 | `1547871f8f9b3a990c54ed6283e018ce3de461f24f39c260166dcae7049941fe` |
| `D:/runs/pronunciations/pilot-dev/saved-asr-replay.json` | 129995 | 2026-10-12T18:21:49+02:00 | `68ec7eb6e750dc1d2e010c57360b974e972ba57f712dad6d3e59dfd0121692d7` |
| `D:/runs/pronunciations/pilot-dev/summary.json` | 1897 | 2026-10-12T18:21:49+02:00 | `31ef78f0b661ab0ff60276096e8d93c58b7e571e96c4c446fba0904e48d8541b` |
| `D:/runs/pronunciations/production-dev/candidate-coverage.json` | 42785 | 2026-10-12T18:21:50+02:00 | `14760c816101db18d000c7153a01c11b7fabb6ba9248a599ee5c8a2bc7131042` |
| `D:/runs/pronunciations/production-dev/ranking-examples.jsonl` | 77495 | 2026-10-12T18:21:57+02:00 | `129aecee3ab9bacc488ba9be54fcbc240795e4fa4a90e806ace5f91baa29af45` |
| `D:/runs/pronunciations/production-dev/saved-asr-replay.json` | 130067 | 2026-10-12T18:21:58+02:00 | `c930212741ad2544c4ee0b286c988388b1e6cb6ebdff4e2bbe51f456d9f13812` |
| `D:/runs/pronunciations/production-dev/summary.json` | 1889 | 2026-10-12T18:21:58+02:00 | `97d93c8e41c131e0d743837eaf2450f898d34b971fd6d3f3b67f862d99a3feeb` |
| `D:/contextvoice-data/runs/report-draft/alias-lexical-audit-1926.json` | 1222 | 2026-10-12T19:26:35+02:00 | `36ca7b18642a1246ea6f815110575e30ba8ca97e7836fe49779a2aa176757f01` |
| `D:/contextvoice-data/runs/report-draft/arithmetic-audit-1924.json` | 37019 | 2026-10-12T19:24:21+02:00 | `1ddc8186d0f73a86892440b5969d8a7ed7e70b287b79f5fee432dd7c24bc8d4d` |
| `D:/contextvoice-data/runs/report-draft/holdout-audit-1930.json` | 852 | 2026-10-12T19:30:21+02:00 | `0ac765c38089c69715309222c685a91b95352e13df8f13513f0b67d8c58ab8f4` |
| `D:/contextvoice-data/runs/report-draft/matched-decoder-audit-2026.json` | 12109 | 2026-10-12T20:25:28+02:00 | `5b49710af88e518ee67a762588272cac107c0e4b49e5fee664cff8f92a56b6ca` |
| `D:/contextvoice-data/runs/report-draft/matched-decoder-paired-audit-2040.json` | 353 | 2026-10-12T20:40:19+02:00 | `393944c2ad7540dd0ffa48b7b3ebf10625c213de13a5e42cc5912986c4b40ca3` |
| `D:/contextvoice-data/runs/report-draft/paired-audit-1945.json` | 8138 | 2026-10-12T19:45:44+02:00 | `d6920da417039e85b7823d444e953fe3d7954eba7680ee29ad230c5ab09ac865` |
| `D:/contextvoice-data/runs/report-draft/paired-audit-1951.json` | 8365 | 2026-10-12T19:52:02+02:00 | `55ede682f432243da253993bb2bdd54ae4db253324aa3a80aca6a1dec6b93a56` |
| `D:/contextvoice-data/runs/report-draft/parakeet-audit-2022.json` | 73766 | 2026-10-12T20:18:00+02:00 | `d90489d0094afaca874a91327d2ef2ec748aded643cb440d6eb014e2846ca04f` |
| `D:/contextvoice-data/runs/report-draft/resolver-compat-audit-2024.json` | 1187 | 2026-10-12T20:23:42+02:00 | `0ff594df81ae892d50ff7ac33d58c57c22439649378fb48c44146efe9971c29c` |
