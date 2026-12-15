PYTHON ?= python3
VENV ?= .venv
VENV_PY := $(VENV)/bin/python
HOST ?= 127.0.0.1
PORT ?= 8000
MCP_PORT ?= 8765

.PHONY: help venv install dev run test eval mcp-stdio mcp-http build-exe check-syntax clean

help:
	@echo "FinEco Agent — Available Commands:"
	@echo "  make venv          Create a fresh Python virtual environment in .venv"
	@echo "  make install       Install dependencies into .venv (or active Python)"
	@echo "  make dev           Start FastAPI web UI with auto-reload (http://$(HOST):$(PORT))"
	@echo "  make run           Start FastAPI web UI in production mode"
	@echo "  make test          Run full pytest verification suite"
	@echo "  make eval          Run offline Agentic Harness eval suite (k=3 vs baseline)"
	@echo "  make mcp-stdio     Run FinEco Agent MCP Server over stdio transport"
	@echo "  make mcp-http      Run FinEco Agent MCP Server over streamable_http (port $(MCP_PORT))"
	@echo "  make build-exe     Build standalone one-click executable in dist/FinEco-Agent"
	@echo "  make check-syntax  Compile-check all Python modules"
	@echo "  make clean         Remove Python bytecode and pytest caches"

venv:
	$(PYTHON) -m venv $(VENV)
	$(VENV_PY) -m pip install --upgrade pip

install:
	@if [ -x "$(VENV_PY)" ]; then \
		$(VENV_PY) -m pip install -r requirements.txt; \
	else \
		$(PYTHON) -m pip install -r requirements.txt; \
	fi

dev:
	@if [ -x "$(VENV_PY)" ]; then \
		$(VENV_PY) -m uvicorn app.main:app --host $(HOST) --port $(PORT) --reload; \
	else \
		$(PYTHON) -m uvicorn app.main:app --host $(HOST) --port $(PORT) --reload; \
	fi

run:
	@if [ -x "$(VENV_PY)" ]; then \
		$(VENV_PY) -m app.main --host $(HOST) --port $(PORT); \
	else \
		$(PYTHON) -m app.main --host $(HOST) --port $(PORT); \
	fi

test:
	@if [ -x "$(VENV_PY)" ]; then \
		$(VENV_PY) -m pytest -q; \
	else \
		$(PYTHON) -m pytest -q; \
	fi

eval:
	@if [ -x "$(VENV_PY)" ]; then \
		$(VENV_PY) -m evals.run_eval --k 3 --baseline evals/baseline.json; \
	else \
		$(PYTHON) -m evals.run_eval --k 3 --baseline evals/baseline.json; \
	fi

mcp-stdio:
	@if [ -x "$(VENV_PY)" ]; then \
		$(VENV_PY) mcp_server.py --transport stdio; \
	else \
		$(PYTHON) mcp_server.py --transport stdio; \
	fi

mcp-http:
	@if [ -x "$(VENV_PY)" ]; then \
		$(VENV_PY) mcp_server.py --transport streamable_http --host $(HOST) --port $(MCP_PORT); \
	else \
		$(PYTHON) mcp_server.py --transport streamable_http --host $(HOST) --port $(MCP_PORT); \
	fi

build-exe:
	@if [ -x "$(VENV_PY)" ]; then \
		$(VENV_PY) packaging/build.py --clean; \
	else \
		$(PYTHON) packaging/build.py --clean; \
	fi

check-syntax:
	$(PYTHON) -m compileall -q app evals launcher.py mcp_server.py packaging skills tests

clean:
	find . -maxdepth 5 -type d -name "__pycache__" -not -path "./.venv/*" -exec rm -rf {} +
	rm -rf .pytest_cache .mypy_cache .ruff_cache
