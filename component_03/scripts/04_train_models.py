"""S3: train and compare the detectors. Same options as `python -m c03 models`."""
import sys

from c03.cli import main

if __name__ == "__main__":
    sys.exit(main(["models", *sys.argv[1:]]))
