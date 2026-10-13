"""Cheap DEV-only oracle-located speech-span/audio-to-term retrieval diagnostic.

Labels locate spans and score ranks, never enter embedding inputs. This optimistic
span-location diagnostic is not an automatic correction system or a TEST result.
"""

from __future__ import annotations

import argparse
import gc
import json
from datetime import UTC, datetime
from difflib import SequenceMatcher
from pathlib import Path
from time import perf_counter

import numpy as np
from context_theory_s2 import ROOT, RUN, digest, load, write

from contextvoice.context import spoken_candidates as spoken
from contextvoice.types import as_mono16k
from contextvoice.util import gpu_lock


def prepare(limit):
    examples = []
    for item, tr, ctx, _, lexical in load("dev"):
        if not lexical:
            continue
        rt, ht = list(spoken.TOKEN.finditer(item["text"])), list(spoken.TOKEN.finditer(tr.text))
        rn, hn = [m.group().casefold() for m in rt], [m.group().casefold() for m in ht]
        terms = [t.text for t in ctx.terms]
        alignments = SequenceMatcher(None, rn, hn, autojunk=False).get_opcodes()
        word_chars, cursor = [], 0
        for word in tr.words:
            label = word.text.strip()
            start = tr.text.find(label, cursor)
            if start < 0:
                word_chars = []
                break
            word_chars.append((start, start + len(label), word))
            cursor = start + len(label)
        if not word_chars:
            continue
        for target in item["target_terms"]:
            if target not in terms:
                continue
            target_tokens = spoken.normal(target).split()
            occurrences = [
                a for a in range(len(rn)) if rn[a : a + len(target_tokens)] == target_tokens
            ]
            if not occurrences:
                continue
            first, last = occurrences[0], occurrences[0] + len(target_tokens)
            chunks = [
                (c, d)
                for op, a, b, c, d in alignments
                if a < last and b > first and op == "replace" and 0 < d - c <= 3
            ]
            if not chunks:
                continue
            c, d = chunks[0]
            start, end = ht[c].start(), ht[d - 1].end()
            words = [word for a, b, word in word_chars if a < end and b > start]
            if not words or words[0].start < 0 or words[-1].end <= words[0].start:
                continue
            examples.append(
                {
                    "id": item["id"],
                    "target": target,
                    "heard": tr.text[start:end],
                    "audio": str((ROOT / item["audio"]).resolve()),
                    "start": max(0, words[0].start - 0.12),
                    "end": words[-1].end + 0.12,
                    "terms": terms,
                }
            )
    # Balanced diagnostic: first example of each term, then remaining clips.
    chosen, deferred, seen = [], [], set()
    for example in examples:
        if example["target"] not in seen:
            chosen.append(example)
            seen.add(example["target"])
        else:
            deferred.append(example)
    return (chosen + deferred)[:limit]


def summarize(rows):
    return {
        "examples": len(rows),
        "distinct_terms": len({r["target"] for r in rows}),
        "by_method": {
            method: {
                "recall_at_k": {
                    str(k): sum(r[method + "_rank"] <= k for r in rows) for k in (1, 3, 5)
                },
                "mrr": float(np.mean([1 / r[method + "_rank"] for r in rows])),
            }
            for method in ("audio", "phone")
        },
        "chance_at_k": {
            str(k): float(sum(min(k, r["inventory_size"]) / r["inventory_size"] for r in rows))
            for k in (1, 3, 5)
        },
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=RUN / "audio-dev-v1")
    p.add_argument("--limit", type=int, default=24)
    p.add_argument("--window-seconds", type=int, default=90)
    args = p.parse_args()
    if args.output.exists() or args.output.resolve().drive.upper() != "D:":
        p.error("choose new D: output")
    args.output.mkdir(parents=True)
    examples = prepare(args.limit)
    write(
        args.output / "selection.json",
        {
            "created_utc": datetime.now(UTC).isoformat(),
            "scope": "DEV oracle target-aligned raw-word timestamps; 120 ms padding; no TEST",
            "examples": examples,
            "model_path": "D:/contextvoice-data/models/embeddinggemma-2",
            "checkpoint_revision": "914f7f89142e33e77833254d9c9b90c3cef7303b",
            "script_sha256": digest(__file__, source=True),
        },
    )
    import soundfile as sf
    import torch
    from transformers import AutoConfig, AutoModel, AutoTokenizer
    from transformers.models.gemma4.feature_extraction_gemma4 import Gemma4AudioFeatureExtractor
    from transformers.utils import logging

    logging.set_verbosity_error()
    logging.disable_progress_bar()
    torch.set_num_threads(2)
    path = Path("D:/contextvoice-data/models/embeddinggemma-2")
    cfg = AutoConfig.from_pretrained(path, local_files_only=True)
    cfg.vision_config = None
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    feature_extractor = Gemma4AudioFeatureExtractor.from_pretrained(path, local_files_only=True)
    model = AutoModel.from_pretrained(
        path, config=cfg, local_files_only=True, dtype=torch.bfloat16
    ).eval()
    terms = sorted({t for example in examples for t in example["terms"]})
    vectors, finished = {}, []

    def encode(inputs):
        batch = inputs.to("cuda")
        if "input_features" in batch:
            batch["input_features"] = batch["input_features"].to(torch.bfloat16)
        with torch.inference_mode():
            hidden = model(**batch).last_hidden_state.float()
            mask = batch.attention_mask.unsqueeze(-1).float()
            pooled = (hidden * mask).sum(1) / mask.sum(1).clamp(min=1)
            return torch.nn.functional.normalize(pooled, dim=-1).cpu().numpy()

    # Always return model/VRAM before releasing each short GPU lease.
    while len(finished) < len(examples):
        with gpu_lock(timeout=30):
            began = perf_counter()
            try:
                model.to("cuda")
                while len(vectors) < len(terms) and perf_counter() - began < args.window_seconds:
                    batch_terms = [t for t in terms if t not in vectors][:24]
                    encoded = encode(
                        tokenizer(
                            text=["title: none | text: " + t for t in batch_terms],
                            padding=True,
                            return_tensors="pt",
                        )
                    )
                    vectors.update(zip(batch_terms, encoded))
                while (
                    len(vectors) == len(terms)
                    and len(finished) < len(examples)
                    and perf_counter() - began < args.window_seconds
                ):
                    example = examples[len(finished)]
                    audio, sr = sf.read(example["audio"], dtype="float32")
                    audio = as_mono16k(audio, sr)
                    crop = audio[int(example["start"] * 16000) : int(example["end"] * 16000)]
                    # Equivalent to EmbeddingGemma2Processor.replace_audio_token:
                    # two stride-2 convolutions determine valid soft-token count.
                    # A batched waveform also avoids the upstream singleton-shape
                    # bug in Gemma4AudioFeatureExtractor.__call__ in 5.19.0.
                    features = feature_extractor([crop], return_tensors="pt")
                    mask = features["input_features_mask"][0]
                    for _ in range(2):
                        length = (len(mask) + 2 - 3) // 2 + 1
                        mask = mask[::2][:length]
                    placeholder = (
                        tokenizer.boa_token
                        + tokenizer.audio_token * int(mask.sum())
                        + tokenizer.eoa_token
                    )
                    batch = tokenizer(placeholder, return_tensors="pt")
                    batch.update(features)
                    vector = encode(batch)[0]
                    corpus = np.stack([vectors[t] for t in example["terms"]])
                    scores = corpus @ vector
                    order = sorted(
                        range(len(scores)), key=lambda i: (-float(scores[i]), example["terms"][i])
                    )
                    ranked = [example["terms"][i] for i in order]
                    phone_ranks = sorted(
                        example["terms"],
                        key=lambda t: (
                            min(
                                spoken.proxy_distance(example["heard"], f)
                                for f in spoken.spoken_forms(t)
                            ),
                            t,
                        ),
                    )
                    row = {
                        **example,
                        "inventory_size": len(ranked),
                        "audio_rank": ranked.index(example["target"]) + 1,
                        "phone_rank": phone_ranks.index(example["target"]) + 1,
                        "audio_top5": ranked[:5],
                        "phone_top5": phone_ranks[:5],
                        "crop_duration_s": len(crop) / 16000,
                    }
                    finished.append(row)
                    write(args.output / "rows.json", finished)
                    write(args.output / "summary.json", summarize(finished))
                    print(f"audio DEV {len(finished)}/{len(examples)}", flush=True)
            finally:
                model.to("cpu")
                gc.collect()
                torch.cuda.empty_cache()
        print("GPU lease released", flush=True)
    write(args.output / "summary.json", summarize(finished))
    print(json.dumps(summarize(finished)), flush=True)


if __name__ == "__main__":
    main()
