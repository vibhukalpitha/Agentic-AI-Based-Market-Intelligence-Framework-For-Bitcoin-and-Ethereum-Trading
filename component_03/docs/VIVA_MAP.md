# Viva map: where to find what
| Question | Code | Test |
|---|---|---|
| How are bars computed from raw trades? | `src/c03/data/barstore.py` `compute_bars` | `tests/unit/test_barstore.py` (slow reference for every column) |
| How do you know the data is right? | `barstore.py` `crosscheck`, `cmd_verify` | `tests/integration/test_store.py` |
| What does each column mean? | `docs/DATA_DICTIONARY.md` | `test_columns_match_dictionary` |
| Where are the settings? | `configs/`, `src/c03/common/config.py` | `tests/unit/test_config.py` |
| Why was this choice made? | `docs/DECISIONS.md` | |
| What was fixed before seeing results? | `protocols/` | |

New rows are added at the end of every stage.
