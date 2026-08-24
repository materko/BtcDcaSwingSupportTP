# Convenience targets. Optional - every command is a plain one-liner you
# can also run by hand (see README).
#
# Windows: run these from Git Bash with `make` installed, or use
# scripts/setup.ps1 + the raw commands from the README.
#
# Everything is per-pair. PAIR=... selects
# user_data/config.<BASE>_<QUOTE>.json:
#
#   make backtest PAIR=BTC/EUR
#   make dry-run  PAIR=BTC/USDT
#
# Create a config for a new pair with:
#   make new-config PAIR=ETH/USDC

SHELL := /bin/bash
STRATEGY := BtcDcaSwingSupportTP
USERDIR := user_data

PAIR ?= BTC/EURC
SLUG := $(subst /,_,$(PAIR))
CONFIG := user_data/config.$(SLUG).json

TIMERANGE ?= 20200101-
TIMEFRAMES ?= 1h 1d 1w
# BTC/EUR is fetched as well: it has far more history than the newer
# BTC/EURC listing, and EURC is 1:1 with EUR, so it is the better series
# for long backtests. Override with e.g. `make download-data PAIRS=BTC/USDT`.
PAIRS ?= BTC/EURC BTC/EUR BTC/USDT

ifeq ($(OS),Windows_NT)
	VENV_BIN := .venv/Scripts
else
	VENV_BIN := .venv/bin
endif

PY := $(VENV_BIN)/python
FT := $(PY) -m freqtrade

.DEFAULT_GOAL := help
.PHONY: help setup env configs new-config list-configs test lint format \
        download-data backtest backtest-report hyperopt plot dry-run clean \
        docker-build docker-up docker-down docker-logs docker-test \
        docker-backtest docker-download-data

help: ## Show this help
	@grep -hE '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | \
		awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-22s\033[0m %s\n", $$1, $$2}'
	@echo ""
	@echo "  Current PAIR=$(PAIR) -> $(CONFIG)"

# ----------------------------------------------------------------------
# LOCAL VENV
# ----------------------------------------------------------------------
setup: ## Create .venv and install runtime + dev dependencies
	python -m venv .venv
	$(PY) -m pip install --upgrade pip wheel
	$(PY) -m pip install -r requirements.txt -r requirements-dev.txt
	@$(MAKE) env
	@echo ""
	@echo "Done. Activate with:  source $(VENV_BIN)/activate"

env: ## Create .env from .env.example
	@test -f .env || (cp .env.example .env && echo "created .env")

# ----------------------------------------------------------------------
# CONFIGS
# ----------------------------------------------------------------------
configs: ## (Re)generate the default configs: BTC/EURC, BTC/EUR, BTC/USDT
	python scripts/new-config.py BTC/EURC --port 8080 --force
	python scripts/new-config.py BTC/EUR  --port 8081 --force
	python scripts/new-config.py BTC/USDT --port 8082 --force \
		--base-buy 17 --base-buy-pump 6 --reserve-add 9

new-config: ## Create a config for a new pair (PAIR=ETH/USDC)
	python scripts/new-config.py $(PAIR)

list-configs: ## List the generated per-pair configs
	python scripts/new-config.py --list

# ----------------------------------------------------------------------
# QUALITY
# ----------------------------------------------------------------------
test: ## Run the unit tests
	$(PY) -m pytest

lint: ## Lint with ruff
	$(PY) -m ruff check .

format: ## Format with black and auto-fix with ruff
	$(PY) -m black .
	$(PY) -m ruff check --fix .

# ----------------------------------------------------------------------
# FREQTRADE (all honour PAIR=...)
# ----------------------------------------------------------------------
download-data: ## Download OHLCV for PAIRS (default: all three) TIMERANGE=20180101-
	$(FT) download-data --userdir $(USERDIR) --config $(CONFIG) \
		--pairs $(PAIRS) -t $(TIMEFRAMES) --timerange $(TIMERANGE)

backtest: ## Backtest PAIR (TIMERANGE=20200101-)
	$(FT) backtesting --userdir $(USERDIR) --config $(CONFIG) \
		--strategy $(STRATEGY) --timerange $(TIMERANGE) --breakdown month

backtest-report: ## Show the last backtest result
	$(FT) backtesting-show --userdir $(USERDIR) --config $(CONFIG)

hyperopt: ## Hyperopt the buy+sell spaces for PAIR (EPOCHS=200)
	$(FT) hyperopt --userdir $(USERDIR) --config $(CONFIG) \
		--strategy $(STRATEGY) --hyperopt-loss SharpeHyperOptLoss \
		--spaces buy sell --epochs $(or $(EPOCHS),200) --timerange $(TIMERANGE)

plot: ## Render the strategy plot for PAIR into user_data/plot
	$(FT) plot-dataframe --userdir $(USERDIR) --config $(CONFIG) \
		--strategy $(STRATEGY) --timerange $(TIMERANGE)

dry-run: ## Start the bot locally for PAIR (dry-run per config)
	$(FT) trade --userdir $(USERDIR) --config $(CONFIG) --strategy $(STRATEGY)

clean: ## Remove caches and compiled files
	rm -rf .pytest_cache .ruff_cache htmlcov .coverage
	find . -name '__pycache__' -type d -prune -exec rm -rf {} +

# ----------------------------------------------------------------------
# DOCKER (FT_CONFIG in .env selects the pair for `docker compose up`)
# ----------------------------------------------------------------------
docker-build: ## Build the local image
	docker compose build

docker-up: env ## Start the bot in the background
	docker compose up -d

docker-down: ## Stop the bot
	docker compose down

docker-logs: ## Follow the bot logs
	docker compose logs -f freqtrade

docker-test: ## Run the unit tests inside the container
	docker compose --profile dev run --rm tests

docker-download-data: env ## Download OHLCV for PAIRS via the container
	docker compose run --rm freqtrade download-data \
		--config /freqtrade/$(CONFIG) \
		--pairs $(PAIRS) -t $(TIMEFRAMES) --timerange $(TIMERANGE)

docker-backtest: env ## Backtest PAIR via the container
	docker compose run --rm freqtrade backtesting \
		--config /freqtrade/$(CONFIG) \
		--strategy $(STRATEGY) --timerange $(TIMERANGE) --breakdown month
