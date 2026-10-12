"""Public dataset CLI. Run with PYTHONPATH=<worktree>/src and shared Python."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from contextvoice.data.public import (
    AMI_REPO,
    CONTEXTASR_REPO,
    HEAR_REPO,
    LIBRI_URL,
    build_ami,
    build_contextasr,
    build_hearincontext,
    build_librispeech,
    download,
    hf_url,
    require_fresh_root,
    validate,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "dataset", choices=["librispeech", "ami", "contextasr", "hearincontext", "validate"]
    )
    parser.add_argument("--data-root", type=Path, default=Path("D:/contextvoice-data/datasets"))
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--input", type=Path, help="Existing local archive/parquet/JSONL; avoids metadata download"
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Clip count, or paired parent group count for HearInContext",
    )
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument(
        "--revision", default="main", help="HF commit hash recommended for reproducibility"
    )
    parser.add_argument("--domain", action="append", default=[])
    parser.add_argument("--archive", help="ContextASR local TAR path or HTTPS TAR URL")
    parser.add_argument(
        "--ami-shards",
        type=int,
        choices=range(1, 5),
        default=1,
        help="Number of AMI IHM test shards to search (1-4)",
    )
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    if args.workers < 1:
        parser.error("--workers must be positive")
    cache = args.data_root / "_public_sources"
    names = {
        "librispeech": "librispeech-test-clean",
        "ami": "ami-technical-test",
        "contextasr": "contextasr-english",
        "hearincontext": "hearincontext-english",
    }
    if args.dataset == "validate":
        if not args.output:
            parser.error("validate requires --output DATASET_DIR")
        result = validate(args.output)
    else:
        root = args.output or args.data_root / names[args.dataset]
        require_fresh_root(root)  # Refuse before any source download.
        if args.dataset == "librispeech":
            source = args.input or download(LIBRI_URL, cache / "librispeech-test-clean.tar.gz")
            result = build_librispeech(root, source, limit=args.limit or 240)
        elif args.dataset == "ami":
            source = args.input or download(
                hf_url(AMI_REPO, "ihm/test-00000-of-00004.parquet", args.revision),
                cache / "ami-ihm-test-0.parquet",
            )
            extra = [
                download(
                    hf_url(AMI_REPO, f"ihm/test-{i:05d}-of-00004.parquet", args.revision),
                    cache / f"ami-ihm-test-{i}.parquet",
                )
                for i in range(1, args.ami_shards)
            ]
            result = build_ami(root, source, limit=args.limit or 160, extra_parquets=extra)
            result["revision"] = args.revision
            result["download_url"] = hf_url(
                AMI_REPO, "ihm/test-00000-of-00004.parquet", args.revision
            )
            from contextvoice.data.public import write_json

            write_json(root / "provenance.json", result)
        elif args.dataset == "contextasr":
            source = args.input or download(
                hf_url(CONTEXTASR_REPO, "ContextASR-Speech_English.jsonl", args.revision),
                cache / "contextasr-english.jsonl",
            )
            archive = args.archive or hf_url(
                CONTEXTASR_REPO,
                "audio/ContextASR-Speech/English/ContextASR-Speech_English_1.tar",
                args.revision,
            )
            result = build_contextasr(
                root, source, archive, limit=args.limit or 120, domains=args.domain
            )
        else:
            source = args.input or download(
                hf_url(HEAR_REPO, "test.jsonl", args.revision), cache / "hearincontext-test.jsonl"
            )
            result = build_hearincontext(
                root,
                source,
                cache / "hearincontext-audio",
                groups=args.limit or 20,
                workers=args.workers,
                revision=args.revision,
            )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
