"""S2: synthetic events and real pump events. Same options as `python -m c03 synth`."""
import sys

from c03.cli import main

if __name__ == "__main__":
    sys.exit(main(["synth", *sys.argv[1:]]))
