# Colab: big downloads and model training only

Each job is one plain Python file in `colab/`. Open a notebook with the author's Colab account, paste the whole file
into one cell and run it. Every file can be run again after a disconnect; finished work is skipped.

| File | Job | Runtime |
|---|---|---|
| `colab/s1_build_barstore.py` | download raw trades, build all days (BTC then ETH) | CPU |
| `colab/s1_finish_barstore.py` | repair days with repeated rows, exact klines check, make `bars_1m.zip` | CPU |
| `colab/s2_build_injected.py` | add synthetic events to 140 days, build real pump events, protocol S-R1, make `injected.zip` | CPU |

The code itself comes from GitHub, so push before running a cell. Data goes to `MyDrive/integritysense_data`.
The laptop downloads only `bars_1m.zip` and `injected.zip`, never `bars_1s`.
