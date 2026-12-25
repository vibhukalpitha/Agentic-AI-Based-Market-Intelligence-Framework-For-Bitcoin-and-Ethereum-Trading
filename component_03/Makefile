PYTHON ?= python

.PHONY: install test info

install:
	$(PYTHON) -m pip install -e ".[dev]"

test:
	$(PYTHON) -m c03 test

info:
	$(PYTHON) -m c03 info
