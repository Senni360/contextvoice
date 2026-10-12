"""Compatibility CLI entry point; prefer python -m contextvoice.eval."""

from contextvoice.eval.__main__ import main

if __name__ == "__main__":
    raise SystemExit(main())
