"""One-clip-at-a-time audio JSON latency experiment; private artifacts stay on D:."""
from __future__ import annotations

import argparse
import base64
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
import io
import json
import math
from pathlib import Path
import re
import shutil
import subprocess
import time
import wave
import sys

import httpx
import numpy as np
import soundfile as sf

from contextvoice import llm
from contextvoice.eval.metrics import score_text

sys.path.insert(0, str(Path(__file__).resolve().parent))
import group_c_speed_contract as contract

ROOT = Path("D:/contextvoice-data/sprint3-groups/C")
OUT = ROOT / "speed"
TAG = "s3-gc-speed"
BUDGET = 2.0
MODELS = ["google/gemini-3.1-flash-lite", "openai/gpt-audio-mini"]
LEGACY_SCHEMA = {"type": "object", "additionalProperties": False,
          "properties": {"heard_text": {"type": "string"}, "final_text": {"type": "string"},
                         "uncertain_spans": {"type": "array", "items": {
                             "type": "object", "additionalProperties": False,
                             "properties": {"heard": {"type": "string"},
                                            "start": {"type": "integer"}, "end": {"type": "integer"},
                                            "candidates": {"type": "array", "items": {"type": "string"}},
                                            "confidence": {"type": "number"}},
                             "required": ["heard", "start", "end", "candidates", "confidence"]}}},
          "required": ["heard_text", "final_text", "uncertain_spans"]}
SCHEMA = contract.SCHEMA
# Canonical model-worker contract avoids emitting the whole transcript twice.
SHORT = contract.SYSTEM
LONG = SHORT + ' Never summarize, answer the speaker, or continue prior conversation. Preserve every negation, number and language switch. Prefer context spellings only with acoustic support.'


def read_rows(path):
    return [json.loads(s) for s in Path(path).read_text(encoding="utf-8-sig").splitlines() if s.strip()]


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def private_path(path):
    result = Path(path).resolve()
    if not result.is_relative_to(ROOT.resolve()):
        raise ValueError("outputs must stay under Group C data root")
    return result


def write(path, obj):
    path = private_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8")


def parse(text):
    obj = json.loads(text)
    if isinstance(obj, dict) and set(obj) == {"text", "spans"}:
        contract.parse_response(text)
        return obj
    if not isinstance(obj, dict) or set(obj) != set(LEGACY_SCHEMA["required"]):
        raise ValueError("invalid root")
    if any(not isinstance(obj[k], str) or not obj[k].strip() for k in ["heard_text", "final_text"]):
        raise ValueError("missing text")
    spans = obj["uncertain_spans"]
    if not isinstance(spans, list) or len(spans) > 32:
        raise ValueError("invalid spans")
    previous = 0
    for span in sorted(spans, key=lambda x: x.get("start", -1) if isinstance(x, dict) else -1):
        if not isinstance(span, dict) or set(span) != set(LEGACY_SCHEMA["properties"]["uncertain_spans"]["items"]["required"]):
            raise ValueError("invalid span")
        start, end = span["start"], span["end"]
        if type(start) is not int or type(end) is not int or not previous <= start < end <= len(obj["heard_text"]):
            raise ValueError("invalid anchor")
        if not isinstance(span["heard"], str) or obj["heard_text"][start:end] != span["heard"]:
            raise ValueError("anchor mismatch")
        candidates = span["candidates"]
        if (not isinstance(candidates, list) or not 1 <= len(candidates) <= 4
                or any(not isinstance(c, str) or not c.strip() or len(c) > 128 or
                       any(char in c for char in "[]\n\r|") for c in candidates)
                or len(set(candidates)) != len(candidates)):
            raise ValueError("invalid candidates")
        confidence = span["confidence"]
        if type(confidence) not in (int, float) or not math.isfinite(confidence) or not 0 <= confidence <= 1:
            raise ValueError("invalid confidence")
        previous = end
    return obj


def render(obj, mode):
    if "text" in obj:
        return contract.parse_response(json.dumps(obj)).render(mode)
    if mode == "corrected":
        return obj["final_text"]
    text = obj["heard_text"]
    if mode == "plain":
        return text
    if mode != "annotated":
        raise ValueError("invalid render mode")
    for span in sorted(obj["uncertain_spans"], key=lambda x: x["start"], reverse=True):
        text = text[:span["end"]] + " [maybe: " + " | ".join(span["candidates"]) + "]" + text[span["end"]:]
    return text


def trim_edges(audio, *, threshold=0.003, pad_ms=180):
    """Edge-only 20ms RMS gate, conservative padding; never remove interior pauses."""
    if audio.ndim != 1 or not len(audio) or not np.isfinite(audio).all():
        raise ValueError("invalid audio")
    frame = 320
    rms = np.array([np.sqrt(np.mean(audio[i:i+frame].astype(np.float64)**2))
                    for i in range(0, len(audio), frame)])
    active = np.flatnonzero(rms >= threshold)
    if not len(active):
        return audio, 0, 0  # Never manufacture an empty payload from quiet speech.
    pad = int(pad_ms * 16)
    start = max(0, int(active[0]) * frame - pad)
    end = min(len(audio), (int(active[-1]) + 1) * frame + pad)
    return audio[start:end], start, len(audio)-end


def wav_bytes(audio):
    output = io.BytesIO()
    with wave.open(output, "wb") as writer:
        writer.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        writer.writeframes((np.clip(audio, -1, 1) * 32767).astype("<i2").tobytes())
    return output.getvalue()


def load_audio(path):
    audio, rate = sf.read(path, dtype="float32", always_2d=False)
    if rate != 16000 or audio.ndim != 1 or not len(audio) or not np.isfinite(audio).all():
        raise ValueError("requires finite 16k mono")
    return audio


def context_prefix(context, provenance=None):
    if provenance is not None:
        cutoff = datetime.fromisoformat(provenance["cutoff_at"].replace("Z", "+00:00"))
        messages = provenance.get("messages", [])
        if not messages or any(datetime.fromisoformat(m["created_at"].replace("Z", "+00:00")) >= cutoff for m in messages):
            raise ValueError("not strictly preceding context")
        if provenance.get("sent_text_as_reference"):
            raise ValueError("sent label prohibited")
    ranked = sorted(context.get("terms", []), key=lambda term: -float(term.get("weight", 1)))
    terms = list(dict.fromkeys(term["text"] for term in ranked if isinstance(term.get("text"), str)))[:16]
    snippets = "\n".join(context.get("snippets", []))[-2400:]
    prefix = "Ranked spellings: " + json.dumps(terms, ensure_ascii=False) + "\nPrior messages: " + snippets
    # Conservative UTF-8 byte bound prevents a large multilingual context sneaking through.
    while len(prefix.encode("utf-8")) > 5000 and snippets:
        snippets = snippets[100:]
        prefix = "Ranked spellings: " + json.dumps(terms, ensure_ascii=False) + "\nPrior messages: " + snippets
    if len(prefix.encode("utf-8")) > 5000:
        raise ValueError("context too large")
    return prefix


def messages(prefix, payload, *, short=True, cache=False):
    system = {"type": "text", "text": (SHORT if short else LONG) + "\n" + prefix}
    if cache:
        system["cache_control"] = {"type": "ephemeral"}
    return [{"role": "system", "content": [system]},
            {"role": "user", "content": [{"type": "input_audio", "input_audio": {
                "format": "wav", "data": base64.b64encode(payload).decode("ascii")}}]}]


def safe_usage(usage):
    def clean(obj, depth=0):
        if depth > 4:
            return None
        if isinstance(obj, dict):
            return {k: clean(v, depth+1) for k,v in obj.items() if isinstance(k,str) and
                    (type(v) in (int,float,bool) or isinstance(v,dict) or v is None)}
        if type(obj) in (int,float) and math.isfinite(obj):
            return obj
        return None
    return clean(usage)


def cached_tokens(usage):
    details = usage.get("prompt_tokens_details", {})
    return details.get("cached_tokens") if isinstance(details, dict) else None


def call_one(model, request, client):
    started = time.perf_counter()
    metadata = {"model": model}
    try:
        result = llm.chat(request, model, tag=TAG, budget_usd=BUDGET, temperature=0,
                          max_tokens=1200, response_schema=SCHEMA, schema_name="group_c_audio",
                          reasoning={"effort": "low", "exclude": True} if model.startswith("google/") else None,
                          timeout=45, http_client=client)
        metadata.update(model=result.model, cost_usd=result.cost_usd, provider=result.provider,
                        service_tier=result.service_tier, request_latency_ms=result.request_latency_ms,
                        usage=safe_usage(result.usage), cached_tokens=cached_tokens(result.usage))
        metadata["raw_response"] = result.text  # Private D: output only, never printed.
        try:
            parsed = parse(result.text)
        except (ValueError, TypeError) as exc:
            metadata["parse_failure"] = str(exc) if isinstance(exc,contract.ResponseError) else "invalid_legacy_json"
            raise
        metadata.update(status="ok", response=parsed)
    except Exception as exc:  # Never print provider exception bodies or response text.
        metadata.update(status="failure:" + type(exc).__name__)
    metadata["call_parse_ms"] = (time.perf_counter()-started)*1000
    return metadata


def race(request, models, client):
    started = time.perf_counter()
    outcomes, winner, first_valid_ms = [], None, None
    with ThreadPoolExecutor(max_workers=len(models)) as executor:
        futures = [executor.submit(call_one, model, request, client) for model in models]
        for future in as_completed(futures):
            outcome = future.result()
            outcomes.append(outcome)
            if winner is None and outcome["status"] == "ok":
                winner, first_valid_ms = outcome, (time.perf_counter()-started)*1000
    # Both paid calls are joined and settled. Never cancel a dispatched loser.
    return winner, outcomes, first_valid_ms, (time.perf_counter()-started)*1000


def select():
    output = OUT / "selection.json"
    if output.exists():
        raise ValueError("immutable selection exists")
    selected = []
    specs = [("balanced", "s2-hard-human-balanced-technical-v1", {"dev": (6,2), "test": (12,4)}),
             ("fresh", "s2-hard-human-fresh-performance-v1", {"test": (12,4)})]
    for name, dataset, splits in specs:
        directory = Path("D:/contextvoice-data/datasets") / dataset
        rows = read_rows(directory / "manifest.jsonl")
        inventory = {row["id"]: row for row in read_rows(directory / "fa-inventory.jsonl")}
        for split, (n_hard,n_controls) in splits.items():
            for cohort,n in [("lexical",n_hard),("negative_control",n_controls)]:
                pool = [r for r in rows if r["split"]==split and inventory[r["id"]]["cohort"]==cohort]
                pool.sort(key=lambda r: hashlib.sha256(("C-speed-20261014"+r["id"]).encode()).hexdigest())
                for row in pool[:n]:
                    selected.append({"id":row["id"],"dataset":name,"split":split,"cohort":cohort,
                                     "manifest":str(directory/"manifest.jsonl"),"audio_path":str(directory/row["audio"]),
                                     "context_path":str(directory/"contexts"/(row["context_id"]+".json"))})
    source = Path("D:/contextvoice-data/datasets/user-dictation-s3/manifest.jsonl")
    u_items = read_rows("D:/contextvoice-data/runs/s3-u-eval/items.jsonl")
    for row in u_items:
        if row.get("has_prior_context"):
            selected.append({"id":row["id"],"dataset":"private","split":row["split"],
                             "cohort":"provisional_control" if row["control_candidate"] else "contextual",
                             "manifest":str(source),"audio_path":str(source.parent/row["audio"]),
                             "context_path":str(source.parent/"contexts"/(row["context_id"]+".json"))})
    hashes = {str(path):digest(path) for path in {Path(row["manifest"]) for row in selected}}
    write(output, {"created_at":datetime.now(timezone.utc).isoformat(),"selection":"metadata-only sha256 order, no outcomes; all U private prior-context rows",
                   "manifest_hashes":hashes,"items":selected})
    print(json.dumps({"selected":len(selected),"dev":sum(r["split"]=="dev" for r in selected),"test":sum(r["split"]=="test" for r in selected)}))


def offline():
    selection = json.loads((OUT/"selection.json").read_text(encoding="utf-8"))
    directory = OUT/"transport"
    directory.mkdir(parents=True,exist_ok=True)
    records = []
    ffmpeg = shutil.which("ffmpeg")
    for item in selection["items"]:
        audio = load_audio(item["audio_path"])
        t0 = time.perf_counter()
        trimmed,start,end = trim_edges(audio)
        trim_ms = (time.perf_counter()-t0)*1000
        pcm = wav_bytes(trimmed)
        output = directory/(hashlib.sha256((item["dataset"]+item["id"]).encode()).hexdigest()[:20]+".ogg")
        t0 = time.perf_counter()
        if not ffmpeg:
            raise ValueError("ffmpeg unavailable")
        proc = subprocess.run([ffmpeg,"-hide_banner","-benchmark","-f","wav","-i","pipe:0",
                               "-threads","1","-c:a","libopus","-b:a","16k","-ac","1","-ar","16000","-application","voip",
                               "-y",str(output)],input=pcm,capture_output=True,check=False)
        encode_ms = (time.perf_counter()-t0)*1000
        if proc.returncode:
            raise RuntimeError("opus encode failed")
        benchmark = re.search(rb"utime=([0-9.]+)s stime=([0-9.]+)s",proc.stderr)
        records.append({"id":item["id"],"dataset":item["dataset"],"split":item["split"],
                        "duration_s":len(audio)/16000,"trimmed_s":len(trimmed)/16000,
                        "removed_s":(start+end)/16000,"trim_ms":trim_ms,
                        "original_wav_bytes":len(wav_bytes(audio)),"trimmed_wav_bytes":len(pcm),
                        "opus_bytes":output.stat().st_size,"opus_encode_ms":encode_ms,
                        "opus_cpu_ms":1000*sum(float(x) for x in benchmark.groups()) if benchmark else None})
        write(directory/"metrics.partial.json",records)
    write(directory/"metrics.json",records)
    print(json.dumps({"offline_clips":len(records),"opus_live":"blocked by shared WAV-only validator"}))


def run(args):
    if not args.allow_cloud:
        raise ValueError("cloud consent required")
    selection_path = OUT/"selection.json"
    selection = json.loads(selection_path.read_text(encoding="utf-8"))
    if any(digest(path)!=expected for path,expected in selection["manifest_hashes"].items()):
        raise ValueError("manifest changed")
    params = {"models":args.models,"short":not args.long,"trim":args.trim,"cache":args.cache}
    if args.split == "test":
        policy=json.loads((OUT/"policy.json").read_text(encoding="utf-8"))
        if (params != policy["params"] or policy["source_sha256"]!=digest(__file__)
                or policy["contract_sha256"]!=digest(contract.__file__)
                or policy["selection_sha256"]!=digest(selection_path)):
            raise ValueError("TEST policy mismatch")
    directory=private_path(OUT/args.arm)
    directory.mkdir(parents=True,exist_ok=True)
    record_path=directory/"records.jsonl"
    if record_path.exists():
        raise ValueError("no reruns/retries of existing arm")
    items=[row for row in selection["items"] if row["split"]==args.split and (not args.dataset or row["dataset"] in args.dataset)]
    if args.limit:
        items=items[:args.limit]
    write(directory/"preflight.json",{"params":params,"items":items,"selection_sha256":digest(selection_path),"source_sha256":digest(__file__),
                                     "started_at":datetime.now(timezone.utc).isoformat(),"latency_scope":"audio file read through JSON parser; context prepared before Stop; composer excluded"})
    sources={path:{r["id"]:r for r in read_rows(path)} for path in {row["manifest"] for row in items}}
    prepared=[]
    for item in items:
        row=sources[item["manifest"]][item["id"]]
        ctx=json.loads(Path(item["context_path"]).read_text(encoding="utf-8"))
        prefix=context_prefix(ctx,row["context_provenance"] if item["dataset"]=="private" else None)
        if item["dataset"]=="private":
            recorded=datetime.fromisoformat(row["recorded_at"].replace("Z","+00:00"))
            cutoff=datetime.fromisoformat(row["context_provenance"]["cutoff_at"].replace("Z","+00:00"))
            if (recorded-cutoff).total_seconds()+0.001 < row["duration_s"]+5:
                raise ValueError("unsafe cutoff")
        prepared.append((item,prefix))
    with httpx.Client() as client:
        for item,prefix in prepared:
            # Hard build stop Amsterdam 22:45 == UTC 20:45.
            if datetime.now(timezone.utc)>=datetime(2026,10,14,20,45,tzinfo=timezone.utc):
                raise RuntimeError("build stop reached")
            started=time.perf_counter()
            record={**{k:item[k] for k in ["id","dataset","split","cohort"]},"arm":args.arm,"params":params,
                    "prefix_sha256":hashlib.sha256(prefix.encode()).hexdigest(),"text":"","response":None}
            try:
                audio=load_audio(item["audio_path"])
                trimmed,start,end=trim_edges(audio) if args.trim else (audio,0,0)
                payload=wav_bytes(trimmed)
                request=messages(prefix,payload,short=not args.long,cache=args.cache)
                pre_ms=(time.perf_counter()-started)*1000
                winner,outcomes,valid_ms,settled_ms=race(request,args.models,client)
                record.update(status="ok" if winner else "failure:no_valid_json",calls=outcomes,
                              preprocessing_ms=pre_ms,client_latency_ms=pre_ms+valid_ms if valid_ms is not None else None,
                              attempt_elapsed_ms=(time.perf_counter()-started)*1000,
                              all_calls_settled_ms=pre_ms+settled_ms,removed_s=(start+end)/16000,
                              wav_bytes=len(payload),duration_s=len(audio)/16000)
                if winner:
                    record.update(response=winner["response"],text=render(winner["response"],"corrected"),model=winner["model"],
                                  request_latency_ms=winner.get("request_latency_ms"))
                    record["rendered"]={mode:render(winner["response"],mode) for mode in ["plain","corrected","annotated"]}
            except Exception as exc:
                record.update(status="failure:"+type(exc).__name__,client_latency_ms=None,
                              attempt_elapsed_ms=(time.perf_counter()-started)*1000,calls=[])
            with record_path.open("a",encoding="utf-8") as handle:
                handle.write(json.dumps(record,ensure_ascii=False,allow_nan=False)+"\n")
            print(json.dumps({"arm":args.arm,"completed":len(read_rows(record_path)),"status":record["status"]}),flush=True)


def freeze(args):
    path=OUT/"policy.json"
    if path.exists():
        raise ValueError("policy immutable")
    pre=json.loads((OUT/args.arm/"preflight.json").read_text(encoding="utf-8"))
    if any(r["split"]!="dev" for r in read_rows(OUT/args.arm/"records.jsonl")):
        raise ValueError("only DEV policy may freeze")
    write(path,{"params":pre["params"],"source_sha256":digest(__file__),"contract_sha256":digest(contract.__file__),"selection_sha256":digest(OUT/"selection.json"),
                "frozen_at":datetime.now(timezone.utc).isoformat(),"dev_arm":args.arm,"reason":args.reason})


def summarize():
    summaries=[]
    for record_path in OUT.glob("*/records.jsonl"):
        rows=read_rows(record_path)
        for dataset in sorted({r["dataset"] for r in rows}):
            chosen=[r for r in rows if r["dataset"]==dataset]
            times=[r["client_latency_ms"] for r in chosen if r["client_latency_ms"] is not None]
            attempts=[r["attempt_elapsed_ms"] for r in chosen if r.get("attempt_elapsed_ms") is not None]
            usage=[c.get("cached_tokens") for r in chosen for c in r.get("calls",[]) if c.get("status")=="ok"]
            item={"arm":record_path.parent.name,"dataset":dataset,"attempts":len(chosen),
                  "valid":sum(r["status"]=="ok" for r in chosen),"valid_latency_n":len(times),
                  "p50_ms":float(np.percentile(times,50)) if times else None,
                  "p95_ms":float(np.percentile(times,95)) if times else None,
                  "attempt_elapsed_p50_ms":float(np.percentile(attempts,50)) if attempts else None,
                  "attempt_elapsed_p95_ms":float(np.percentile(attempts,95)) if attempts else None,
                  "cache_hit_calls":sum(bool(x) for x in usage),"cache_metadata_calls":sum(x is not None for x in usage),
                  "calls":sum(len(r.get("calls",[])) for r in chosen),
                  "reported_cost_usd":sum(c.get("cost_usd",0) for r in chosen for c in r.get("calls",[]))}
            if dataset!="private":
                directory=Path("D:/contextvoice-data/datasets")/("s2-hard-human-balanced-technical-v1" if dataset=="balanced" else "s2-hard-human-fresh-performance-v1")
                refs={r["id"]:r for r in read_rows(directory/"manifest.jsonl")}
                inventory={r["id"]:r for r in read_rows(directory/"fa-inventory.jsonl")}
                metrics=[score_text(refs[r["id"]]["text"],r["text"],refs[r["id"]]["target_terms"],inventory[r["id"]]["context_terms"]) for r in chosen]
                item.update(target_hits=sum(m.target_hits for m in metrics),target_count=sum(m.target_count for m in metrics),
                            word_errors=sum(m.word_errors for m in metrics),reference_words=sum(m.reference_words for m in metrics),
                            strict_term_fa_successful=sum(m.term_fa for m,r in zip(metrics,chosen) if r["status"]=="ok"),
                            strict_term_fa_unknown_rows=sum(r["status"]!="ok" for r in chosen))
            summaries.append(item)
    write(OUT/"summary.json",summaries)
    print(json.dumps(summaries))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest="command",required=True)
    sub.add_parser("select"); sub.add_parser("offline"); sub.add_parser("summarize")
    run_parser=sub.add_parser("run")
    run_parser.add_argument("--arm",required=True)
    run_parser.add_argument("--split",choices=["dev","test"],required=True)
    run_parser.add_argument("--models",nargs="+",choices=MODELS,default=[MODELS[0]])
    run_parser.add_argument("--dataset",nargs="+",choices=["balanced","fresh","private"])
    run_parser.add_argument("--limit",type=int,default=0)
    run_parser.add_argument("--long",action="store_true"); run_parser.add_argument("--trim",action="store_true")
    run_parser.add_argument("--cache",action="store_true"); run_parser.add_argument("--allow-cloud",action="store_true")
    freeze_parser=sub.add_parser("freeze"); freeze_parser.add_argument("--arm",required=True); freeze_parser.add_argument("--reason",required=True)
    args=parser.parse_args()
    if args.command=="select": select()
    elif args.command=="offline": offline()
    elif args.command=="summarize": summarize()
    elif args.command=="freeze": freeze(args)
    else:
        if len(args.models)>2 or len(set(args.models))!=len(args.models): raise ValueError("one clip, at most two distinct models")
        run(args)


if __name__=="__main__":
    try:
        main()
    except Exception as exc:
        raise SystemExit("speed experiment stopped: "+type(exc).__name__+"; no private error details emitted") from None
