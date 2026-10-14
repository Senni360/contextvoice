"""Private, local-only real dictation corpus builder. Console is aggregate-only."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from contextvoice.data.user_dictation import build, inventory, snapshot_t3, validate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["inventory", "snapshot-t3", "build", "validate"])
    parser.add_argument("--copies", type=Path, default=Path("D:/contextvoice-data/user-dictation"))
    parser.add_argument("--root", type=Path, default=Path("D:/contextvoice-data/datasets/user-dictation-s3"))
    parser.add_argument("--t3-source", type=Path, default=Path.home() / ".t3/userdata/statev2.sqlite")
    parser.add_argument("--verify-audio", action="store_true", help="Recheck every saved WAV SHA256")
    args = parser.parse_args()
    try:
        if args.action == "snapshot-t3":
            result = snapshot_t3(args.t3_source, args.copies / "t3")
        elif args.action == "inventory":
            inventory(args.copies)
            result = {"status": "inventory_saved", "private_schema_output": "inventory-schema.json"}
        elif args.action == "validate":
            result = validate(args.root, verify_audio=args.verify_audio)
        else:
            result = build(args.copies, args.root)
        print(json.dumps(result, ensure_ascii=True))
    except Exception as exc:
        # Exception messages can include private paths/text. Never echo them.
        print(json.dumps({"status": "failed", "error_type": type(exc).__name__}))
        raise SystemExit(1) from None


if __name__ == "__main__":
    main()
