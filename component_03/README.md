# C03 AI-Based Market Integrity Intelligence Engine
Short name in code and reports: IntegritySense.

Per-minute Integrity Score (0-100, 100 = calm) for BTCUSDT and ETHUSDT on Binance Spot, plus what
happened to the market after each alert. Monitor-only, public data. Every output is a statistical
flag, not an accusation.

## Start (PowerShell, inside `component_03`)
```
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
copy .env.example .env
python -m c03 test
python -m c03 info
```
`make test` does the same as `python -m c03 test` where `make` is installed.

## Commands
| Command | Use |
|---|---|
| `python -m c03 info` | configs, their hashes, and the data folders |
| `python -m c03 test` | all tests (`-k name` runs a part) |
| `python -m c03 barstore check / day / run / recheck / verify` | Bar Store v2 |
| `python -m c03 synth plan / days [--extra] / pumps / realism / pack` | synthetic events and protocol S-R1 |
| `python -m c03 features history / injected` | normalised features |
| `python -m c03 models train / unseen / pumps / report / oof / pack` | detectors, protocols M1 and M2 (`pip install -e ".[dev,models]"`) |
| `python -m c03 score dev / test / report / pack` | fused score and Integrity Score, protocol S4; `test` opens TEST once |
| `python -m c03 pack-1m` | one small zip for the laptop |

## Layout
| Folder | Content |
|---|---|
| `configs/` | every setting; `status: proposal` means a later stage freezes it |
| `src/c03/` | code; each package says in its first line what it holds and which stage builds it |
| `protocols/` | pre-registered experiments, written before results |
| `tests/` | unit, integration, contract, leakage |
| `docs/` | decisions, API contract, data dictionary, Colab, viva map |
| `colab/` | one file per Colab job, pasted into one cell |
| `results/` | one `.md` per stage; no data, no weights |

Raw data is downloaded on Colab only (`docs/COLAB.md`). Data and models live outside git, in `C03_DATA_DIR`.
