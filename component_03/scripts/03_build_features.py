"""S3: normalised features. Same options as `python -m c03 features`."""
import sys

from c03.cli import main

if __name__ == "__main__":
    sys.exit(main(["features", *sys.argv[1:]]))
