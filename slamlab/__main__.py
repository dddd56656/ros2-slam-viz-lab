"""Allow `python -m slamlab ...` invocation."""

from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())
