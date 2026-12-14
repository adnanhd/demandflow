# python writes no bytecode into the checkout, so make docs and make test leave the tree clean
export PYTHONDONTWRITEBYTECODE = 1

PREFIX ?= $(HOME)/.local
MAN7DIR ?= $(PREFIX)/share/man/man7
# The recipes read these paths from the environment, so a path is never part of a command's text
export PREFIX MAN7DIR

# A library has no binary and no completions: its man page, section 7, is all that is installed.
install: man/demandflow.7
	install -Dm644 man/demandflow.7 "$$MAN7DIR/demandflow.7"
	! command -v makewhatis >/dev/null || makewhatis "$$PREFIX/share/man"

# Writes man/demandflow.7 and site/demandflow/index.html; pandoc renders both from docs/demandflow.rst.
# The Sphinx project of docs/ is built by `sphinx-build docs docs/_build`.
docs:
	DEMANDFLOW_WRITE_DOCS=1 python3 -m pytest -q tests/test_pages.py

test:
	python3 -m pytest -q tests

.PHONY: install docs test
