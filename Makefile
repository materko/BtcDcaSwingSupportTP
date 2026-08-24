# Convenience targets. Optional - every command is a plain one-liner you
# can also run by hand (see README).
#
# Windows: run these from Git Bash with `make` installed, or use
# scripts/setup.ps1 + the raw commands from the README.

SHELL := /bin/bash
STRATEGY := BtcDcaSwingSupportTP
CONFIG := user_data/config.json
USERDIR := user_data
TIMERANGE ?= 20200101-
TIMEFRAMES ?= 1h 1d 1w
# BTC/EUR is fetched as well: it has far more history than the newer
# BTC/EURC listing, and EURC is 1:1 with EUR, so it is the better series
# for long backtests. Override with e.g. `make download-data PAIRS=BTC/EURC`.
PAIRS ?= BTC/EURC BTC/EUR

ifeq ($(OS),Windows_NT)
	VENV_BIN := .venv/Scripts
else
	VENV_BIN := .venv/bin
endif

PY := $(VENV_BIN)/python
FT := $(PY) -m freqtrade

.DEFAULT_GOAL := help
.PHONY: help setup config test lint format download-data backtest backtest-report \
        hyperopt plot dry-run clean docker-build docker-up docker-down docker-logs \
        docker-test docker-backtest docker-download-data

help: ## Show this help
	@grep -hE '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | \
		awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-22s\033[0m %s\n", $$1, $$2}'

# ----------------------------------------------------------------------
# LOCAL VENV
# ----------------------------------------------------------------------
setup: ## Create .venv and install runtime + dev dependencies
	python -m venv .venv
	$(PY) -m pip install --upgrade pip wheel
	$(PY) -m pip install -r requirements.txt -r requirements-dev.txt
	@$(MAKE) config
	@echo ""
	@echo "Done. Activate with:  source $(VENV_BIN)/activate"

config: ## Create user_data/config.json and .env from the examples
	@test -f $(CONFIG) || (cp user_data/config.example.json $(CONFIG) && echo "created $(CONFIG)")
	@test -f .env || (cp .env.example .env && echo "created .env")

test: ## Run the unit tests
	$(PY) -m pytest

lint: ## Lint with ruff
	$(PY) -m ruff check .

format: ## Format with black and auto-fix with ruff
	$(PY) -m black .
	$(PY) -m ruff check --fix .

# ----------------------------------------------------------------------
# FREQTRADE
# ----------------------------------------------------------------------
download-data: ## Download OHLCV data (PAIRS="BTC/EURC BTC/EUR" TIMERANGE=20180101-)
	$(FT) download-data --userdir $(USERDIR) --config $(CONFIG) \
		--pairs $(PAIRS) -t $(TIMEFRAMES) --timerange $(TIMERANGE)

backtest: ## Backtest the strategy (TIMERANGE=20200101-)
	$(FT) backtesting --userdir $(USERDIR) --config $(CONFIG) \
		--strategy $(STRATEGY) --timerange $(TIMERANGE) --breakdown month

backtest-report: ## Show the last backtest result
	$(FT) backtesting-show --userdir $(USERDIR) --config $(CONFIG)

hyperopt: ## Hyperopt the buy+sell spaces (EPOCHS=200)
	$(FT) hyperopt --userdir $(USERDIR) --config $(CONFIG) \
		--strategy $(STRATEGY) --hyperopt-loss SharpeHyperOptLoss \
		--spaces buy sell --epochs $(or $(EPOCHS),200) --timerange $(TIMERANGE)

plot: ## Render the strategy plot into user_data/plot
	$(FT) plot-dataframe --userdir $(USERDIR) --config $(CONFIG) \
		--strategy $(STRATEGY) --timerange $(TIMERANGE)

dry-run: ## Start the bot locally (dry-run per config.json)
	$(FT) trade --userdir $(USERDIR) --config $(CONFIG) --strategy $(STRATEGY)

clean: ## Remove caches and compiled files
	rm -rf .pytest_cache .ruff_cache htmlcov .coverage
	find . -name '__pycache__' -type d -prune -exec rm -rf {} +

# ----------------------------------------------------------------------
# DOCKER
# ----------------------------------------------------------------------
docker-build: ## Build the local image
	docker compose build

docker-up: config ## Start the bot in the background
	docker compose up -d

docker-down: ## Stop the bot
	docker compose down

docker-logs: ## Follow the bot logs
	docker compose logs -f freqtrade

docker-test: ## Run the unit tests inside the container
	docker compose --profile dev run --rm tests

docker-download-data: config ## Download OHLCV data via the container
	docker compose run --rm freqtrade download-data \
		--pairs $(PAIRS) -t $(TIMEFRAMES) --timerange $(TIMERANGE)

docker-backtest: config ## Backtest via the container
	docker compose run --rm freqtrade backtesting \
		--strategy $(STRATEGY) --timerange $(TIMERANGE) --breakdown month
