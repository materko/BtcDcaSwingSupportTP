# BtcDcaSwingSupportTP

Freqtrade spot accumulation strategy for **BTC/EURC** on Binance spot — one
pair, one never-closing trade, ~100 EURC/month.

EURC (Circle's euro stablecoin) is the quote currency because it carries more
volume than BTC/EUR on Binance. It is pegged 1:1 to EUR, so every amount below
reads the same as it would in euros.

---

## Quick start

### Option A — local virtualenv (PyCharm-friendly)

Windows / PowerShell:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\setup.ps1
```

Linux / macOS / Git Bash:

```bash
./scripts/setup.sh
```

The script creates `.venv`, installs Freqtrade + dev tooling, copies
`user_data/config.example.json` → `user_data/config.json` and
`.env.example` → `.env`, then runs a smoke test and the unit tests.

### Option B — Docker only (no local Python needed)

```bash
cp user_data/config.example.json user_data/config.json && cp .env.example .env
```

```bash
docker compose up -d --build
```

Logs, data and the SQLite DB all land in `./user_data`, which is bind-mounted
into the container.

---

## PyCharm

1. `File → Open` → select this folder. The committed `.idea/` gives you the
   module layout, source/test roots and ready-made run configurations.
2. `File → Settings → Project → Python Interpreter` → *Add Local Interpreter*
   → *Existing* → `.venv\Scripts\python.exe` (or `.venv/bin/python`).
   PyCharm names it `Python 3.12 (BtcDcaSwingSupportTP)`, which is exactly what
   the committed `.iml`/`misc.xml` expect.
3. Pick a run configuration from the toolbar dropdown (folder **Freqtrade**):

| Run configuration | What it does |
| --- | --- |
| `1 Download data` | Fetches 1h/1d/1w OHLCV for BTC/EURC + BTC/EUR from 2018 |
| `2 Backtest` | Backtest with a monthly breakdown |
| `3 Backtest show` | Re-prints the last backtest report |
| `4 Hyperopt` | Optimises the `buy` + `sell` spaces, 200 epochs |
| `5 Plot dataframe` | Renders the indicators into `user_data/plot` |
| `6 Dry run` | Starts the bot locally (dry-run per config) |
| `7 List strategies` | Sanity check that the strategy loads |
| `8 Tests (pytest)` | Runs the unit tests |

`user_data/strategies` is marked as a **source root** and `tests` as a **test
root**, so imports and the pytest runner resolve without any extra setup.

---

## Everyday commands

With `make` (optional — every target is a plain one-liner, run `make help`):

| Command | Description |
| --- | --- |
| `make setup` | Create `.venv` and install everything |
| `make test` / `make docker-test` | Run the unit tests |
| `make lint` / `make format` | ruff / black |
| `make download-data` | Download OHLCV (`TIMERANGE=20180101-`) |
| `make backtest` | Backtest (`TIMERANGE=20200101-`) |
| `make hyperopt` | Hyperopt (`EPOCHS=200`) |
| `make dry-run` | Start the bot locally |
| `make docker-up` / `docker-down` / `docker-logs` | Manage the container |

Without `make`, from an activated venv:

```bash
freqtrade backtesting --userdir user_data --config user_data/config.json --strategy BtcDcaSwingSupportTP --timerange 20200101-
```

Any one-off Freqtrade command works through the container too:

```bash
docker compose run --rm freqtrade download-data -t 1h 1d 1w --timerange 20180101-
```

---

## Layout

```
.
├── docker-compose.yml        bot service + a dev "tests" profile
├── Dockerfile                freqtradeorg/freqtrade:stable + pytest/ruff/black
├── Makefile                  every common task
├── pyproject.toml            pytest / ruff / black configuration
├── requirements.txt          freqtrade (local venv only)
├── requirements-dev.txt      pytest, ruff, black
├── .env.example              secrets template (real .env is git-ignored)
├── scripts/
│   ├── setup.ps1             Windows one-shot setup
│   └── setup.sh              Linux/macOS/Git Bash one-shot setup
├── tests/                    unit tests + conftest that wires sys.path
├── user_data/
│   ├── config.example.json   committed template
│   ├── config.json           your real config (git-ignored)
│   ├── strategies/
│   │   └── BtcDcaSwingSupportTP.py
│   ├── data/  logs/  backtest_results/  hyperopt_results/  plot/
└── .idea/                    PyCharm module + run configurations
```

Secrets never enter git: `.env` and `user_data/config.json` are ignored, and
Docker injects credentials as `FREQTRADE__EXCHANGE__KEY` style environment
variables that override `config.json` at runtime.

---

## Strategy

| Block | What it does |
| --- | --- |
| Weekly budget | 23 EURC/week from Monday 10:00 Europe/Vienna: 15 EURC base buy (5 EURC during a pump), the rest to a virtual EURC reserve. Catch-up if the slot is missed |
| Support buys | Reserve tranches at the last confirmed **daily** (S1) and **weekly** (S2) swing low; a support counts as hit when price wicks into it and holds |
| Discount ladder | The further BTC trades below the 200D SMA, the bigger the tranche (up to 2×) |
| Pump protection | Smaller base buy and no support buys while BTC is stretched above the 200D SMA |
| Stress regime | Deep drawdowns do not reduce buying — they only require a 1h stabilisation first |
| Idle fallback | If the reserve is not deployed for 8 weeks, a tranche goes in anyway |
| Take profit | Partial exits (10% / 15% of the **position**) in overheat/mania, max 35% per cycle; proceeds split between a profit bank and the buy reserve |

### Requirements and caveats

- `max_open_trades: 1` and `position_stacking: false` — the reserve and TP
  accounting live on a single trade. `bot_start()` enforces/warns about this.
- `startup_candle_count = 5000` (≈200 days of 1h candles) because the slowest
  indicator is the 200-day SMA on the 1d informative. **Backtests need that
  much history before the requested timerange**, so download from 2018 even if
  you only backtest from 2020.
- **Backtest on BTC/EUR, trade live on BTC/EURC.** BTC/EURC is a much newer
  Binance listing and does not have enough history for a 200-day SMA plus a
  multi-year backtest. EURC is pegged 1:1 to EUR, so BTC/EUR is the right
  proxy series. `make download-data` fetches both pairs; to backtest the long
  series, temporarily set `pair_whitelist` to `["BTC/EUR"]` and
  `stake_currency` to `"EUR"` in `user_data/config.json`, then switch back
  before going live.
- The EURC reserve is **virtual**: the strategy assumes 23 EURC/week is actually
  deposited. Every order is capped by the real free balance, and the reserve is
  mirrored to `user_data/btc_dca_swing_state.json` so it survives a trade being
  closed or reset.
- Spot only, dry-run first. This is an accumulation and risk-management system,
  not a promise of returns.
