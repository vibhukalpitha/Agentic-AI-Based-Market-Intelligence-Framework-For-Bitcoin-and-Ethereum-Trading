"""S1: build the Bar Store. Same options as `python -m c03 barstore`."""
import sys

from c03.cli import main

if __name__ == "__main__":
    sys.exit(main(["barstore", *sys.argv[1:]]))
