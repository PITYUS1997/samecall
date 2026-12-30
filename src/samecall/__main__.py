"""Entry point of ``python -m samecall``."""
import sys

from .cli import main

if __name__ == "__main__":  # examples may start worker processes, which import this
    sys.exit(main())
