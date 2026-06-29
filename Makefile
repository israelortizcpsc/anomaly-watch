# Order-Pattern Anomaly Watch — developer entrypoints.
# Uses a local virtualenv at .venv so `make setup && make test && make lint` is green
# from a clean checkout.

VENV    := .venv
PY      := $(VENV)/bin/python
PIP     := $(VENV)/bin/pip
DATA    := data/orders.csv

.DEFAULT_GOAL := help

.PHONY: help
help: ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) \
		| awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-12s\033[0m %s\n", $$1, $$2}'

$(PY): ## Create the virtualenv
	python3 -m venv $(VENV)
	$(PIP) install --upgrade pip

.PHONY: setup
setup: $(PY) ## Create venv and install the package with dev + app extras
	$(PIP) install -e ".[dev,app]"

.PHONY: data
data: $(DATA) ## Simulate seeded, labeled order/return data

$(DATA): data/simulate.py
	$(PY) -m data.simulate --out $(DATA)

.PHONY: report
report: data ## Run both detectors, evaluate, and write report.md + assets
	$(PY) -m aw.report --data $(DATA) --out report.md --assets assets

.PHONY: pages
pages: data ## Export the static HTML report to docs/ for GitHub Pages
	$(PY) -m aw.pages --data $(DATA) --docs docs

.PHONY: app
app: ## Launch the optional Streamlit view
	$(VENV)/bin/streamlit run app/streamlit_app.py

.PHONY: test
test: ## Run the test suite
	$(PY) -m pytest

.PHONY: lint
lint: ## Lint with ruff (check only)
	$(PY) -m ruff check .

.PHONY: format
format: ## Auto-format and apply lint fixes with ruff
	$(PY) -m ruff format .
	$(PY) -m ruff check --fix .

.PHONY: all
all: setup data report test lint ## Full pipeline from scratch

.PHONY: clean
clean: ## Remove generated artifacts (keeps the venv)
	rm -f $(DATA) report.md assets/screen-anomalies.png assets/screen-metrics.png
	rm -rf docs/assets docs/index.html docs/.nojekyll
	rm -rf .pytest_cache .ruff_cache **/__pycache__
