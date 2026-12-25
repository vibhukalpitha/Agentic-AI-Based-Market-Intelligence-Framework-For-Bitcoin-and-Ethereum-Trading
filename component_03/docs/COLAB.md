# Colab: big downloads and model training only

Put the project zip in Drive as `MyDrive/c03/c03_s0.zip`. Use a CPU runtime for downloads, so GPU quota is kept for training.

## The launcher cell
```
from google.colab import drive
drive.mount('/content/drive')
import os
os.environ['C03_RUNTIME'] = 'colab'
os.environ['C03_DATA_DIR'] = '/content/drive/MyDrive/integritysense_data'
!mkdir -p /content/app && unzip -oq /content/drive/MyDrive/c03/c03_s0.zip -d /content/app
%cd /content/app/component_03
!pip install -q -e .
!python -m c03 barstore check
!python -m c03 barstore run --symbols BTCUSDT --start 2021-11-01 --end 2026-12-24 --raw-dir /content
```
- If the check line does not end in `CHECK OK`, stop the cell.
- If Colab disconnects, run the same cell again. Finished days are skipped.
- ETH: the same cell with `--symbols ETHUSDT`, after BTC or in a second notebook at the same time. Never run the same symbol twice at once.

## When both symbols are done
```
!python -m c03 barstore verify --symbols BTCUSDT ETHUSDT --start 2021-11-01 --end 2026-12-24
!python -m c03 pack-1m
```
`verify` must end with `problems: 0`. Then download the one file `integritysense_data/bars_1m.zip`. Never download `bars_1s`.
