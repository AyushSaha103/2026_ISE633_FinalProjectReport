"""Convenience entry point; install the package first (see README.md)."""
import sys
from ise633_eval.cli import main

if __name__ == "__main__":
    raise SystemExit(main(["export-geo2sim", *sys.argv[1:]]))
