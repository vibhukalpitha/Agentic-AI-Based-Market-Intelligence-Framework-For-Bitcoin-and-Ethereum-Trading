"""One log format for every command."""
import logging
import sys


def setup(level="INFO"):
    logging.basicConfig(level=level, stream=sys.stdout, format="%(asctime)s %(levelname)s %(name)s %(message)s")
