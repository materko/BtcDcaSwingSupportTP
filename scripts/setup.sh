#!/usr/bin/env bash
#
# One-shot development setup for BtcDcaSwingSupportTP (Linux/macOS/Git Bash).
#
#   ./scripts/setup.sh            # create .venv and install everything
#   ./scripts/setup.sh --force    # recreate .venv from scratch
#
set -euo pipefail

PYTHON="${PYTHON:-python3}"
FORCE=0

for arg in "$@"; do
    case "$arg" in
        --force) FORCE=1 ;;
        *) echo "Unknown option: $arg" >&2; exit 2 ;;
    esac
done

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
echo "Project root: $ROOT"

command -v "$PYTHON" >/dev/null 2>&1 || PYTHON=python

version="$("$PYTHON" -c 'import sys; print("%d.%d" % sys.version_info[:2])')"
echo "Python $version detected."
"$PYTHON" - <<'PY'
import sys
if sys.version_info < (3, 11):
    sys.exit("Freqtrade requires Python 3.11 or newer.")
PY

if [ -d .venv ] && [ "$FORCE" -eq 1 ]; then
    echo "Removing the existing .venv ..."
    rm -rf .venv
fi

if [ ! -d .venv ]; then
    echo "Creating .venv ..."
    "$PYTHON" -m venv .venv
else
    echo ".venv already exists (use --force to recreate)."
fi

if [ -x .venv/bin/python ]; then
    VENV_PY=.venv/bin/python
else
    VENV_PY=.venv/Scripts/python.exe   # Git Bash on Windows
fi

echo "Installing dependencies (this pulls in TA-Lib, it can take a while) ..."
"$VENV_PY" -m pip install --upgrade pip wheel
"$VENV_PY" -m pip install -r requirements.txt -r requirements-dev.txt

echo "Generating per-pair configs ..."
"$VENV_PY" scripts/new-config.py BTC/EURC --port 8080 --force
"$VENV_PY" scripts/new-config.py BTC/EUR  --port 8081 --force
"$VENV_PY" scripts/new-config.py BTC/USDT --port 8082 --force     --base-buy 17 --base-buy-pump 6 --reserve-add 9
[ -f .env ] || {
    cp .env.example .env
    echo "Created .env"
}

echo
echo "Verifying the strategy loads ..."
"$VENV_PY" -m freqtrade list-strategies --userdir user_data

echo
echo "Running the unit tests ..."
"$VENV_PY" -m pytest

cat <<'EOF'

Setup complete.

  Activate the venv :  source .venv/bin/activate
  Download data     :  make download-data
  Backtest          :  make backtest PAIR=BTC/EUR
  Dry run           :  make dry-run  PAIR=BTC/EURC
  New pair          :  make new-config PAIR=ETH/USDC
  Tests             :  make test

In PyCharm: File > Open > this folder, then set the interpreter to .venv/bin/python
EOF
