# C03 API contract v1.1 (DRAFT, until the team confirms it)

REST prefix `/api/c03`, WebSocket `/ws/c03/stream`, port 8003. JSON, times in UTC as `2026-09-02T12:29:00Z`.
Adding fields is allowed in v1.x. Removing or renaming a field or route needs v2.0.

## Rules for every consumer
- `state` is `NORMAL`, `WATCH`, `ALERT` or `NO_DATA`. With `NO_DATA`, `integrity_score` and `p_value` are `null`. Never read it as normal.
- `integrity_score`: 0-100, 100 = calm. Use `state` for decisions, not a cut-off on the score.
- Errors: `{"error": {"code": "BAD_REQUEST", "message": "..."}}` with a 4xx or 5xx status. Codes: `BAD_REQUEST`, `NOT_FOUND`, `NOT_READY`, `INTERNAL`.
- The score is a statistical flag. It does not prove manipulation and does not predict price.

## Common query parameters
`symbol` = `BTCUSDT` or `ETHUSDT`; `at` = one minute; `start`, `end` = range (start included, end excluded).

## Routes
| Route | Parameters | Returns |
|---|---|---|
| GET `/health` | | `{status, version, contract_version, live}` |
| GET `/status` | `symbol`, `at` (optional, default latest) | one Minute |
| GET `/bars` | `symbol`, `start`, `end` | `{symbol, items: [{ts, open, high, low, close, volume, n_trades}]}` |
| GET `/windows` | `symbol`, `start`, `end` | `{symbol, items: [Minute]}` |
| GET `/alerts` | `symbol` (optional), `start`, `end` | `{items: [Episode]}` |
| GET `/day` | `symbol`, `date` | `{symbol, date, minutes: [Minute], episodes: [Episode]}` |
| GET `/reliability` | `symbol`, `at` | `{evidence_level, checks: {rare, lasting, models_agree, data_clean}, decision, p_value}` |
| GET `/explain` | `symbol`, `at` | `{groups: [{id, label, contribution, share}], models: [{id, share}]}` |
| GET `/pattern` | `alert_id` | `{alert_id, pattern, label, at}`; new in 1.1; `pattern` is `null` and `label` is `No clear match` when the alert looks like none of the known patterns or like several |
| GET `/similar` | `symbol`, `at`, `k` (default 5, at most 20) | `{items: [{start, end, closeness, highest_state, followed: {return, volatility, recovery_minutes}}]}` |
| GET `/model-info` | | `{model_version, config_hash, trained_until, limitations: [text]}` |
| GET `/impact` | `alert_id` | `{alert_id, level, recovered, recovery_minutes, indicators: [Indicator]}` |
| GET `/impact/summary` | `symbol` | `{median_recovery_minutes, share_recovered: {"15", "30", "60"}, share_censored, n_alerts, curve: [{minute, share}]}` |
| POST `/confirm` | body `{alert_id, answer, note}`, `answer` = `manipulation`, `normal` or `unclear` | `{alert_id, answer}` |
| POST `/replay/start` | body `{date, symbol, speed}` | `{replay_id, state}` |
| POST `/replay/stop` | body `{replay_id}` | `{replay_id, state}` |
| GET `/replay/status` | `replay_id` | `{replay_id, state, current_ts}` |

## Objects
- **Minute**: `{symbol, ts, state, integrity_score, p_value, source}`; `source` is `trades` or `trades_and_book`
- **Episode**: `{alert_id, symbol, start, end, state, lowest_score, evidence_level, recovered, recovery_minutes, impact_level}`; `impact_level` is `low`, `medium`, `high` or `null`; `end` is `null` while it is open
- **Indicator**: `{id, peak_change, recovered, recovery_minutes, series: [{minute, value, usual}]}`; `id` is `volatility`, `volume`, `price_move`, `spread` or `depth`. Spread and depth exist only from 2025-06-28
- `evidence_level`: `LIMITED`, `MODERATE`, `STRONG`; `decision`: `normal`, `cannot_tell`, `abnormal`
- `recovered: false` with `recovery_minutes: null` means recovery was not seen in the horizon, or a new alert started

- `pattern`: `F1_pump_dump`, `F2_wash`, `F3_rush_burst`, `F4_sweep`, `F5_contextual`, `F6_drift` or `null`; show it as "Closest known pattern: `label`" with the line "Closest of six known patterns. The real cause can be different." It never means "is": a pattern the system does not know usually gets the name of the closest one. `at` is the minute that was looked at; while an alert is open the answer can change

## WebSocket
One message per finished minute and symbol: `{"type": "minute", "data": Minute}`. When an episode opens, changes or closes: `{"type": "episode", "data": Episode}`.
Messages of a replay also carry `replay_id`; live messages do not.

## Limits
`/bars`, `/windows`: at most 31 days in one request. `/explain`, `/pattern`, `/similar` and `/impact` are computed once per minute or alert and then kept. `NOT_READY` (503): the data for the answer is still being built, ask again later.
The series of `/impact` is a ratio: 1 = usual for this market and this hour, so `usual` is always 1. The machine-readable form of this contract is `/api/c03/openapi.json`; a copy is kept in `tests/contract/openapi_v1.json` and a test compares them.
