"""S4: fused score and Integrity Score. Same options as `python -m c03 score`."""
import sys

from c03.cli import main

if __name__ == "__main__":
    sys.exit(main(["score", *sys.argv[1:]]))
