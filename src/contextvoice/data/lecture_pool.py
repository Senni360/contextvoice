"""All eligible publisher-caption groups, frozen before any ASR error selection.

CPU-only. Targets retain caption spelling; contexts contain abstract and strictly
preceding captions only. Publisher transcripts are not independently verified.
"""
from __future__ import annotations

import json
import re
import shutil
import subprocess
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path

from contextvoice.data.public import atomic_build, file_hash, write_json, write_jsonl
from contextvoice.data.tech_human import Cue, LICENSE_URL, SOURCES, TERMS_URL, parse_vtt
from contextvoice.eval.manifest import load_context, load_manifest


@dataclass(frozen=True)
class PoolSource:
    id: str
    page: str
    media: str
    captions: str
    speaker: str
    split: str
    abstract: str
    family: str
    vocabulary: tuple[str, ...]


# Annotation vocabularies are fixed source-family inventories. Matching current
# reference determines scoring targets only; it NEVER adds terms to context.
PYTHON = ("Python", "Anaconda", "Google", "ALU", "IDE", "IDLE", "MATLAB",
          "Java", "C++", "Ana Bell", "Eric Grimson", "John Guttag", "Booleans")
ALGORITHMS = ("Python", "RSA", "Rubik", "Facebook", "Erik Demaine", "Eric",
              "Srini Devadas", "Chase", "Greedy Ascent", "binary search",
              "divide and conquer", "peak finding")
WEB = ("JavaScript", "HTML", "CSS", "HTTP", "HTTPS", "DNS", "DOM", "XML",
       "URL", "URLs", "IP", "AJAX", "API", "IE", "JPEG", "CNN", "Unix",
       "MIME", "Gmail", "CSRF", "TurboTax", "ASCII", "Facebook", "Google",
       "Django", "Shellshock", "CGI", "Bash", "Markdown", "AWS", "JAR",
       "GIF", "GET", "CSP", "VM", "XSS", "SQL", "ZIP", "OS", "DELETE",
       "TABLE", "Amazon", "Java", "Python", "Apache", "Lifehacker", "GIFAR",
       "Heartbleed", "JSON", "XHTML", "UTF", "GUI", "RPC", "Haskell",
       "Ur/Web", "Ur", "ID", "IDs", "SML", "OCaml", "PHP", "Scala",
       "jQuery", "iPad", "postMessage", "document.domain", "index.html",
       "foo.com", "bar.com", "attacker.com", "victim.com", "google.com",
       "Facebook.com", "quirksmode.org", "publicsuffix.org", "Amazon.com",
       "cookiestealer.js", "googleusercontent.com")
CRYPTO = ("HTTPS", "HTTP", "URL", "URLs", "Kerberos", "KDC", "KDCs", "CA",
          "CAs", "DNS", "Amazon", "SSL", "Chrome", "TLS", "CRL", "OCSP",
          "RSA", "Google", "IP", "SHA", "Gmail", "UI", "DNSSEC",
          "JavaScript", "VeriSign", "DigiNotar", "X.509", "AES", "jQuery",
          "jquery.com", "amazon.com", "foo.com", "index.html", "mit.edu")
NEURAL = ("Hinton", "Jeff Hinton", "Paul Werbos", "Werbos", "Raamon", "Cahal",
          "Toronto", "Harvard", "back propagation", "neural nets",
          "sigmoid", "gradient ascent", "gradient descent")
ARCHITECTURES = ("SOAR", "GPS", "Brooks", "Marvin", "Minsky", "Newell",
                 "Herbert", "Andrew", "Carnegie Mellon", "MBTA", "Roomba",
                 "AI", "Emotion Machine", "Genesis", "Subsumption",
                 "General Problem Solver", "John", "Cannell", "Harvard")
BASE_SOURCES = tuple(PoolSource(**asdict(s), family=family, vocabulary=vocab)
                     for s, family, vocab in zip(SOURCES, ("python", "algorithms"),
                                                 (PYTHON, ALGORITHMS)))
SEC = "https://ocw.mit.edu/courses/6-858-computer-systems-security-fall-2014/"
AI = "https://ocw.mit.edu/courses/6-034-artificial-intelligence-fall-2010/"


def _advanced(uid, course, slug, video, caption, speaker, split, abstract, family, vocab):
    return PoolSource(uid, course + "resources/" + slug + "/",
                      "https://archive.org/download/" + video, course + caption,
                      speaker, split, abstract, family, vocab)


ADVANCED_SOURCES = (
    _advanced("mit-security-l8", SEC, "lecture-8-web-security-model",
              "MIT6.858F14/MIT6_858F14_lec08_300k.mp4",
              "53081f735984520e98fd8c5d04af7d31_eRJ_r8WF1Y0.vtt", "James Mickens", "dev",
              "Professor Mickens introduces web security, client-side applications and web browser security models.", "security", WEB),
    _advanced("mit-security-l9", SEC, "lecture-9-securing-web-applications",
              "MIT6.858F14/MIT6_858F14_lec09_300k.mp4",
              "9bd8bb6b1ab2502ebf250270f173e8db_WlmKwIe9z1Q.vtt", "James Mickens", "dev",
              "Professor Mickens continues looking at how to build secure web applications.", "security", WEB),
    _advanced("mit-security-l11", SEC, "lecture-11-ur-web",
              "MIT6.858F14/MIT6_858F14_lec11_300k.mp4",
              "ffe65596a0e25882a3c5da2600273882_XMEFdofERLI.vtt", "Adam Chlipala", "dev",
              "Professor Chlipala discusses Ur/Web, the programming language he created for modern web applications.", "security", WEB),
    _advanced("mit-security-l14", SEC, "lecture-14-ssl-and-https",
              "MIT6.858F14/MIT6_858F14_lec14_300k.mp4",
              "5f3b6b186cda5d29a92e8813c98670e3_q1OF_0ICt9A.vtt", "Nickolai Zeldovich", "dev",
              "Professor Zeldovich discusses cryptographic protection of network communications and integration into the web security model. Lecture 14: SSL and HTTPS.", "security", CRYPTO),
    _advanced("mit-ai-l12a", AI, "lecture-12a-neural-nets",
              "MIT6.034F10/MIT6_034F10_lec12A_300k.mp4",
              "4ba6f3e177fa506cb50bca51344e4df7_uXt8qF2Zzfo.vtt", "Patrick H. Winston", "test",
              "Professor Winston introduces neural nets and back propagation.", "ai", NEURAL),
    _advanced("mit-ai-l19", AI, "lecture-19-architectures-gps-soar-subsumption-society-of-mind",
              "MIT6.034F10/MIT6_034F10_lec19_300k.mp4",
              "d8ce003d5df45f9587e6978a42043bb4_PimSbFGrwXM.vtt", "Patrick H. Winston", "test",
              "Cognitive architectures including General Problem Solver, SOAR, Emotion Machine, Subsumption and Genesis; hypotheses about human intelligence, language and stories. Lecture 19: Architectures: GPS, SOAR, Subsumption, Society of Mind.", "ai", ARCHITECTURES),
)
ALL_SOURCES = BASE_SOURCES + ADVANCED_SOURCES

# Supplemental TEST-only family, selected before ASR. Never extend ALL_SOURCES:
# existing builder defaults and the original v3 inventory remain unchanged.
PERFORMANCE = "https://ocw.mit.edu/courses/6-172-performance-engineering-of-software-systems-fall-2018/"
ASSEMBLY = ("C", "C++", "Clang", "LLVM", "LLVM IR", "GCC", "Intel", "AMD",
            "x86", "x86-64", "x87", "ISA", "ALU", "ILP", "RISC", "CISC",
            "SSE", "AVX", "AVX2", "AVX3", "AVX-512", "SIMD", "MIMD",
            "XMM", "XMM2", "YMM", "RFLAGS", "EFLAGS", "ZF", "ABI", "GPR",
            "IR", "NSW", "i1", "i64", "r12", "r14", "r15", "rax", "rbx",
            "rcx", "rdx", "rsi", "rdi", "rsp", "rbp", "rip", "eax", "ebx",
            "movq", "movl", "leaq", "pushq", "popq", "retq", "jmp", "jne",
            "getelementptr", "alloca", "Fibonacci", "fib", "Haswell", "Xeon",
            "AWS", "Amazon", "Moore's law", "von Neumann", "assembly language",
            "machine code", "instruction set", "stack pointer", "base pointer",
            "instruction pointer", "program counter", "cache line", "cache lines",
            "floating point", "floating-point", "static single assignment",
            "phi function", "pointer arithmetic", "branch prediction",
            "superscalar", "pipelining", "out-of-order", "register allocation")
PARALLEL = ("C", "C++", "Cilk", "Cilk Plus", "Cilk5", "Cilk-5", "OpenMP",
            "pthread", "pthreads", "POSIX", "TBB", "GCC", "ICC", "LLVM",
            "LLVM IR", "Clang", "Intel", "AMD", "ANSI", "IEEE", "API", "L3",
            "CMP", "MSI", "MESI", "MOESI", "DAG", "DFS", "BFS", "Fibonacci",
            "cilk_spawn", "cilk_sync", "cilk_for", "cilk_fors", "parallel_for",
            "parallel_reduce", "pthread_t", "pthread_attr_t", "pthread_create",
            "pthread_join", "thread_args", "thread_func", "set_ref_count",
            "spawn_and_wait_for_all", "spawn_root_and_wait", "REDUCER_VIEW",
            "CILK_C_REDUCER_OPADD", "CILK_C_REGISTER_REDUCER",
            "CILK_C_UNREGISTER_REDUCER", "malloc", "RBP", "RSP", "RIP",
            "RTS", "spawn_bar", "stack pointer", "base pointer", "return address",
            "work stealing", "work-stealing", "work-first", "race condition",
            "race conditions", "data race", "data races", "false sharing",
            "cache coherence", "cache line", "cache lines", "fork-join",
            "fork join", "serial elision", "continuation passing", "tail recursion",
            "compare-and-swap", "compare and swap", "activation record",
            "activation records", "call stack", "spawn tree", "Amdahl", "Tapir")
TEST_EXPANSION_SOURCES = (
    _advanced("mit-performance-l4", PERFORMANCE, "lecture-4-assembly-language-computer-architecture",
              "MIT6.172F18/MIT6_172F18_lecture_04_300k.mp4",
              "cb638d7831d955cf9e6b2330f7a950fd_L1ung0wil9Y.vtt", "Charles Leiserson", "test",
              "Lecture 4: Assembly Language and Computer Architecture. Source code compilation, machine code, hardware interpretation and execution.",
              "performance-systems", ASSEMBLY),
    _advanced("mit-performance-l5", PERFORMANCE, "lecture-5-c-to-assembly",
              "MIT6.172F18/MIT6_172F18_lecture_05_300k.mp4",
              "12710d95dd4051829c17871868dd9929_wt7a5BOztuM.vtt", "Tao B. Schardl", "test",
              "Lecture 5: C to Assembly. C code implementation in x86-64 assembly, via C to LLVM IR and LLVM IR to assembly.",
              "performance-systems", ASSEMBLY),
    _advanced("mit-performance-l6", PERFORMANCE, "lecture-6-multicore-programming",
              "MIT6.172F18/MIT6_172F18_lecture_06_300k.mp4",
              "ea314a908b7655189db1934d9a4726c1_dx98pqJvZVk.vtt", "Julian Shun", "test",
              "Lecture 6: Multicore Programming. Modern multicore processors and Cilk abstractions for processor cores, synchronization, communication protocols and efficient load balancing.",
              "performance-systems", PARALLEL),
    _advanced("mit-performance-l13", PERFORMANCE, "lecture-13-the-cilk-runtime-system",
              "MIT6.172F18/MIT6_172F18_lecture_13_300k.mp4",
              "74068e9599d459ca84adb1849534f29d_Z7r4aAZ9Vqo.vtt", "Tao B. Schardl", "test",
              "Lecture 13: The Cilk Runtime System. The work-first principle optimizes ordinary serial execution at the expense of extra computation in steals. Performance models and parallel runtime systems.",
              "performance-systems", PARALLEL),
)


def terms_in(text: str, vocabulary: tuple[str, ...]) -> list[str]:
    pattern = re.compile(r"(?<!\w)(?:" + "|".join(re.escape(t) for t in
                         sorted(vocabulary, key=len, reverse=True)) + r")(?!\w)", re.I)
    return list(dict.fromkeys(m.group() for m in pattern.finditer(text)))


def sentence_groups(cues: list[Cue]) -> list[Cue]:
    """Every non-overlapping 4–20s complete sentence group, without target sampling.

    Speaker-labelled cues, stage directions, long sentences and short final tails
    are excluded. No guessed label removal, timing splits, or partial references.
    """
    result, pending = [], []
    blocked = False
    for cue in cues:
        if not pending:
            blocked = False
        pending.append(cue)
        blocked |= bool(re.search(r"\[[^]]*\]|\b[A-Z][A-Z .-]{2,}:", cue.text))
        if re.search(r"[.!?][\"']?$", cue.text) and cue.end - pending[0].start >= 4:
            text = " ".join(c.text for c in pending)
            if cue.end - pending[0].start <= 20 and not blocked and not shared_intro(text, pending[0].start):
                result.append(Cue(pending[0].start, cue.end, text))
            pending = []
    return result


def shared_intro(text: str, start: float) -> bool:
    """Exclude MIT's common license/donation announcer across lecturer splits."""
    return start < 20 and bool(re.search(
        r"Creative Commons|Your support|make a donation|ocw\.mit\.edu|fsae@mit\.edu", text, re.I))


def frozen_context(source: PoolSource, cues: list[Cue], start: float) -> tuple[dict, list[Cue]]:
    previous = [c for c in cues if c.end <= start]
    # Labels/stage directions are not spoken context terms either.
    history = " ".join(re.sub(r"\[[^]]*\]|\b[A-Z][A-Z .-]{2,}:", "", c.text).strip()
                       for c in previous)
    terms = terms_in(source.abstract + " " + history, source.vocabulary)
    return {"summary": source.abstract, "snippets": [history] if history else [],
            "terms": [{"text": t, "spoken_forms": [], "weight": 1.0,
                       "kind": "jargon", "source": source.page + "#abstract-and-all-prior-captions"}
                      for t in terms]}, previous


def _check_splits(sources):
    for attribute in ("speaker", "family", "id"):
        seen = {}
        for source in sources:
            key = getattr(source, attribute)
            if source.split not in {"dev", "test"} or seen.get(key, source.split) != source.split:
                raise ValueError(f"Invalid or leaking {attribute} split")
            seen[key] = source.split


def download_sources(directory: Path, sources=ADVANCED_SOURCES, workers: int = 3) -> None:
    """Bounded concurrent downloads; at most 250 MiB/file, 3 active media requests."""
    directory.mkdir(parents=True, exist_ok=True)
    def download(source):
        for suffix, url in ((".html", source.page), (".vtt", source.captions), (".mp4", source.media)):
            destination = directory / (source.id + suffix)
            if destination.exists():
                continue
            part = destination.with_suffix(suffix + ".part")
            with urllib.request.urlopen(url, timeout=60) as response, part.open("wb") as out:
                size = 0
                while chunk := response.read(1024 * 1024):
                    size += len(chunk)
                    if size > 250 * 1024**2:
                        raise ValueError("Source exceeds 250 MiB download bound")
                    out.write(chunk)
            part.replace(destination)
    with ThreadPoolExecutor(max_workers=max(1, min(workers, 3))) as executor:
        list(executor.map(download, sources))


@atomic_build
def build_pool(root: Path, source_directories: list[Path], *, sources=BASE_SOURCES,
               ffmpeg: str = "ffmpeg", reuse_pool: Path | None = None,
               split_policy: str = "Fixed before extraction: Python/security DEV, algorithms/AI TEST; source, speaker and family disjoint.") -> dict:
    import soundfile as sf
    _check_splits(sources)
    root.mkdir(parents=True, exist_ok=True)
    rows, records, source_records = [], [], []
    reusable = {}
    if reuse_pool is not None:
        prior = json.loads((reuse_pool / "provenance.json").read_text(encoding="utf-8"))
        if prior.get("context_policy") != "Frozen abstract plus ALL strictly preceding complete captions; no current/future text or target injection.":
            raise ValueError("Reuse pool must have full frozen preceding contexts")
        reusable = {s["id"]: s for s in prior["sources"]}
        prior_rows = [json.loads(line) for line in (reuse_pool / "manifest.jsonl").read_text(encoding="utf-8").splitlines()]
        prior_records = [json.loads(line) for line in (reuse_pool / "records.jsonl").read_text(encoding="utf-8").splitlines()]
    for source in sources:
        if source.id in reusable:
            prior_source = reusable[source.id]
            expected = json.loads(json.dumps(asdict(source)))
            if any(prior_source.get(k) != v for k, v in expected.items() if k != "vocabulary"):
                raise ValueError("Reuse source definition differs from current frozen source")
            selected_rows = [r for r in prior_rows if r["source"] == source.id]
            selected_records = [r for r in prior_records if r["source_id"] == source.id]
            record_by_id = {r["id"]: r for r in selected_records}
            selected_rows = [r for r in selected_rows if not shared_intro(r["text"], record_by_id[r["id"]]["start_s"])]
            retained_ids = {r["id"] for r in selected_rows}
            selected_records = [r for r in selected_records if r["id"] in retained_ids]
            changed_vocab = prior_source["vocabulary"] != expected["vocabulary"]
            for row in selected_rows:
                for relative in (row["audio"], "contexts/" + row["context_id"] + ".json"):
                    output = root / relative
                    output.parent.mkdir(exist_ok=True)
                    shutil.copyfile(reuse_pool / relative, output)
                if changed_vocab:
                    context_path = root / "contexts" / (row["context_id"] + ".json")
                    ctx = json.loads(context_path.read_text(encoding="utf-8"))
                    # Re-annotation uses ONLY already frozen preceding evidence.
                    # The scoring reference below cannot enter this inventory.
                    evidence = ctx["summary"] + " " + " ".join(ctx["snippets"])
                    ctx["terms"] = [{"text": t, "spoken_forms": [], "weight": 1.0,
                                     "kind": "jargon", "source": source.page + "#abstract-and-all-prior-captions"}
                                    for t in terms_in(evidence, source.vocabulary)]
                    write_json(context_path, ctx)
                    targets = terms_in(row["text"], source.vocabulary)
                    row["target_terms"] = targets
                    known = {t["text"] for t in ctx["terms"]}
                    record_by_id[row["id"]].update({
                        "covered_targets": [t for t in targets if t in known],
                        "missing_targets": [t for t in targets if t not in known],
                        "target_case_profile": {t: "acronym" if t.isupper() else
                                                "mixed/title" if t != t.lower() else "lower"
                                                for t in targets}})
            rows.extend(selected_rows)
            records.extend(selected_records)
            source_records.append({**prior_source, **expected, "clips": len(selected_rows)})
            (root / "sources").mkdir(exist_ok=True)
            shutil.copyfile(reuse_pool / "sources" / (source.id + ".vtt"), root / "sources" / (source.id + ".vtt"))
            print(f"Reused {source.id}: {len(selected_rows)} frozen clips", flush=True)
            continue
        directory = next((p for p in source_directories if (p / (source.id + ".mp4")).exists()
                          and (p / (source.id + ".vtt")).exists()), None)
        if directory is None:
            raise FileNotFoundError(f"Missing media/captions: {source.id}")
        captions, media = directory / (source.id + ".vtt"), directory / (source.id + ".mp4")
        cues = parse_vtt(captions.read_text(encoding="utf-8-sig"))
        clips = sentence_groups(cues)
        decoded = root / (source.id + ".wav")
        subprocess.run([ffmpeg, "-nostdin", "-v", "error", "-i", str(media), "-vn",
                        "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", str(decoded)],
                       check=True, capture_output=True, timeout=180)
        with sf.SoundFile(decoded) as audio:
            for clip in clips:
                uid = f"{source.id}-{round(clip.start * 1000):07d}"
                ctx, previous = frozen_context(source, cues, clip.start)
                targets = terms_in(clip.text, source.vocabulary)
                output = root / "audio" / (uid + ".wav")
                output.parent.mkdir(exist_ok=True)
                start, end = round(clip.start * 16000), round(clip.end * 16000)
                audio.seek(start)
                samples = audio.read(end - start, dtype="int16")
                if len(samples) != end - start:
                    raise ValueError("Caption extends beyond source audio")
                sf.write(output, samples, 16000, subtype="PCM_16")
                write_json(root / "contexts" / (uid + ".json"), ctx)
                rows.append({"id": uid, "audio": "audio/" + output.name, "text": clip.text,
                             "spoken": "", "context_id": uid, "target_terms": targets,
                             "source": source.id, "speaker": source.speaker, "split": source.split})
                known = {t["text"] for t in ctx["terms"]}
                records.append({"id": uid, "source_id": source.id, "family": source.family,
                                "start_s": clip.start, "end_s": clip.end,
                                "prior_cue_count": len(previous),
                                "context_prior_end_s": previous[-1].end if previous else None,
                                "covered_targets": [t for t in targets if t in known],
                                "missing_targets": [t for t in targets if t not in known],
                                "target_case_profile": {t: "acronym" if t.isupper() else
                                                        "mixed/title" if t != t.lower() else "lower"
                                                        for t in targets},
                                "case_only_error": "not measured; compare prediction before admitting hard clips"})
        decoded.unlink()
        (root / "sources").mkdir(exist_ok=True)
        shutil.copyfile(captions, root / "sources" / captions.name)
        source_records.append({**asdict(source), "license": "CC-BY-NC-SA-4.0",
                               "license_url": LICENSE_URL, "terms_url": TERMS_URL,
                               "media_bytes": media.stat().st_size, "captions_sha256": file_hash(captions),
                               "clips": len(clips), "caption_status": "publisher-provided; manual creation unverified; publisher error risk"})
        print(f"Built {source.id}: {len(clips)} clips", flush=True)
    write_jsonl(root / "manifest.jsonl", rows)
    write_jsonl(root / "records.jsonl", records)
    write_json(root / "sources.json", source_records)
    summary = {"dataset": "MIT OCW lecture candidate pool", "license": "CC-BY-NC-SA-4.0",
               "license_url": LICENSE_URL, "terms_url": TERMS_URL, "sources": source_records,
               "context_policy": "Frozen abstract plus ALL strictly preceding complete captions; no current/future text or target injection.",
               "selection": "All eligible non-overlapping 4-20s complete sentence groups; shared license/donation announcer excluded; no ASR selection.",
               "split_policy": split_policy,
               "reference_limitations": "Publisher captions, manual creation unverified, spelling errors possible; no independent listening. Speaker labels/stage directions excluded from clips.",
               "changes": "Grouping/excerpting; markup/whitespace normalization; mono PCM16 16kHz; no spelling changes.",
               "asr_quality": "not measured", "llm_spend_usd": 0,
               "manifest_sha256": file_hash(root / "manifest.jsonl"), **validate_pool(root)}
    write_json(root / "provenance.json", summary)
    (root / "ATTRIBUTION.md").write_text("MIT OpenCourseWare lecture excerpts. No endorsement implied.\n"
        + f"CC BY-NC-SA 4.0: {LICENSE_URL}\nMIT terms: {TERMS_URL}\n"
        + "Changes: " + summary["changes"] + "\n\n"
        + "\n".join(f"{s.speaker}: {s.page}\nMedia: {s.media}\nCaptions: {s.captions}" for s in sources), encoding="utf-8")
    return summary


def validate_pool(root: Path) -> dict:
    import soundfile as sf
    dataset = load_manifest(root / "manifest.jsonl")
    source_vocab = {s["id"]: tuple(s["vocabulary"]) for s in
                    json.loads((root / "sources.json").read_text(encoding="utf-8"))}
    splits, source_counts, speakers = Counter(), Counter(), {}
    seconds = targets = covered = negatives = 0
    for row in dataset:
        ctx, info = load_context(row.context_path), sf.info(row.audio_path)
        if (info.samplerate, info.channels, info.subtype) != (16000, 1, "PCM_16") or not 4 <= info.duration <= 20.001:
            raise ValueError("Invalid candidate WAV")
        if speakers.get(row.speaker, row.split) != row.split:
            raise ValueError("Speaker crosses splits")
        speakers[row.speaker] = row.split
        evidence = ctx.summary + " " + " ".join(ctx.snippets)
        known = {t.text for t in ctx.terms}
        if known != set(terms_in(evidence, source_vocab[row.source])):
            raise ValueError("Unevidenced context term")
        targets += len(row.target_terms)
        covered += sum(t in known for t in row.target_terms)
        negatives += not row.target_terms
        seconds += info.duration
        splits[row.split] += 1
        source_counts[row.source] += 1
    return {"clips": len(dataset), "splits": dict(splits), "source_counts": dict(source_counts),
            "speakers": len(speakers), "audio_seconds": round(seconds, 3),
            "target_entries": targets, "covered_target_entries": covered, "negative_clips": negatives,
            "dataset_bytes": sum(p.stat().st_size for p in root.rglob("*") if p.is_file())}


def write_ready(root: Path, marker: Path) -> dict:
    summary = json.loads((root / "provenance.json").read_text(encoding="utf-8"))
    info = {"status": "ready", "manifest": str((root / "manifest.jsonl").resolve()),
            "manifest_path": str((root / "manifest.jsonl").resolve()),
            "contexts": str((root / "contexts").resolve()),
            "records": str((root / "records.jsonl").resolve()),
            "sources": str((root / "sources.json").resolve()),
            "provenance": str((root / "provenance.json").resolve()),
            "manifest_sha256": file_hash(root / "manifest.jsonl"),
            "real_human_audio": True, "license": "CC-BY-NC-SA-4.0",
            "context_frozen_before_mining": True,
            **{key: summary[key] for key in ("clips", "splits", "audio_seconds", "target_entries", "covered_target_entries", "negative_clips", "source_counts", "speakers", "dataset_bytes")}}
    info["dataset_bytes"] = sum(p.stat().st_size for p in root.rglob("*") if p.is_file())
    marker.parent.mkdir(parents=True, exist_ok=True)
    part = marker.with_suffix(".json.part")
    write_json(part, info)
    part.replace(marker)
    return info
