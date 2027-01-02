"""What the rehearsal left open (docs/REAL_DATA_PLAN.md, step 2): python -m c03 validate level. Only the pumps of July to December 2019.

  1 fewer false alerts: with the usual two per day almost every detector finds almost every pump
  2 the ALERT level of the product: a p-value against the coin's own past week, not a limit made for the test
"""
import logging
import os
import time

import numpy as np
import pandas as pd

from c03.common import config, paths
from c03.common.hashing import sha256_config
from c03.models import evaluate, pump_check, train
from c03.models.base import read_json, write_json
from c03.scoring import integrity
from c03.synth import build, pumps
from c03.validate import real_pumps

log = logging.getLogger("c03.validate")
DAYS, FIRST = 16, 5                     # days per pump; scores start at this day, so the 3 quiet days have a scored week before them
SHOWN = ("fused", "price_only")


def limits_table(scores, announced, budgets):
    """Found pumps when fewer false episodes are allowed; how many quiet minutes share the largest value, and how empty the 96 minutes before them were."""
    out = {}
    empty = lambda x: pd.Series(np.isnan(x[real_pumps.FIRST_DAY:len(x) - 1440])).rolling(real_pumps.STRETCH, min_periods=1).mean().to_numpy()
    for n in scores[0]:
        s = [x[n] for x in scores]
        quiet = np.concatenate([x[real_pumps.FIRST_DAY:len(x) - 1440] for x in s])
        ok, before = ~np.isnan(quiet), np.concatenate([empty(x) for x in s])
        top = ok & (np.nan_to_num(quiet, nan=-np.inf) >= quiet[ok].max() - 1e-6)
        found = {str(b): round(float(np.mean([np.isfinite(real_pumps.found_at(x, a, real_pumps.limit_of(s, b))) for x, a in zip(s, announced)])), 3) for b in budgets}
        out[n] = {"found": found, "at_the_largest_value": round(float(top[ok].mean()), 4), "empty_before_them": round(float(before[top].mean()), 3), "empty_before_others": round(float(before[ok & ~top].mean()), 3) if (ok & ~top).any() else None}
    return out


def long_file(f):
    return paths.injected_dir() / "pumps_long" / f.name


def download(files, events=None):
    """The same pumps with 15 days before them. A pump without complete files is left out and named."""
    raw, note = os.path.join(os.environ.get("C03_RAW_DIR") or paths.injected_dir(), "raw_long"), real_pumps.folder() / "long_not_complete.json"
    os.makedirs(raw, exist_ok=True)
    long_file(files[0]).parent.mkdir(parents=True, exist_ok=True)
    lost, wanted = read_json(note.parent, note.name) if note.exists() else [], {f.stem for f in files}
    events = [e for e in (pumps.load_events() if events is None else events).itertuples() if build._pump_file(paths.injected_dir(), e).stem in wanted]
    todo = [e for e in events if not long_file(build._pump_file(paths.injected_dir(), e)).exists() and build._pump_file(paths.injected_dir(), e).stem not in lost]
    for i, (e, days) in enumerate(build._prefetch(todo, lambda e: build._fetch_pump(raw, e, first=DAYS - 1), 4), start=1):
        f = build._pump_file(paths.injected_dir(), e)
        if days is None:
            write_json(note.parent, note.name, lost := [*lost, f.stem])
        else:
            build.barstore.write_parquet_atomic(pumps.event_bars(days, e.pair), str(long_file(f)), {"announced_minute": e.announced_minute})
        if i % 10 == 0 or i == len(todo):
            log.info("downloaded %d of %d pumps with a longer history", i, len(todo))
    return [long_file(f) for f in files if long_file(f).exists()], [x for x in lost if x in wanted]


def states_of(scores, levels, min_share):
    """State of every minute of one coin, as the live service would give it. min_share: part of the week that must have trades."""
    p = integrity.p_values(scores, min_share=min_share)
    level = integrity.level_path(p, levels["alert"], levels["adaptive"])
    return integrity.states(p, level, level * levels["watch"] / levels["alert"])


def level_rows(scores, announced, levels, min_share):
    """One row per pump: ALERT and WATCH at the pumps and at the same time of the quiet days, and the burden of the quiet days."""
    a, b = pump_check.WINDOW
    gap, quiet = config.load("models")["evaluation"]["episode_gap_minutes"], [d * 1440 for d in range(DAYS - 4, DAYS - 1)]
    rows = []
    for s, at in zip(scores, announced):
        state, traded = states_of(s, levels, min_share), ~np.isnan(s)
        hit = lambda m, words: bool(np.isin(state[max(m + a, 0):m + b], words).any())
        calm = slice(quiet[0], quiet[-1] + 1440)
        rows.append({"alert": hit(at, ["ALERT"]), "watch_or_alert": hit(at, ["ALERT", "WATCH"]), "chance": np.mean([hit(at % 1440 + d, ["ALERT"]) for d in quiet]),
                     "episodes_per_day": len(integrity.episodes(state[calm] == "ALERT", gap)) / 3, "no_answer": float((state[calm][traded[calm]] == "NO_DATA").mean()) if traded[calm].any() else np.nan})
    return pd.DataFrame(rows).astype(float)


def means(rows):
    return {k: round(float(v), 3) for k, v in rows.mean().items()}


def level_table(scores, announced, levels, min_share):
    return means(level_rows(scores, announced, levels, min_share))


def measure():
    name = "result_level.json"
    scorer, old, minutes, _ = real_pumps.ready()
    c = config.load("rehearsal")
    stamp = {**real_pumps.judged(scorer), "rehearsal": sha256_config(c)[:12]}
    if (real_pumps.folder() / name).exists() and {k: read_json(real_pumps.folder(), name).get(k) for k in stamp} == stamp:
        return read_json(real_pumps.folder(), name)
    short = [real_pumps.kept_scores(f, scorer, old, minutes) for f in train.pump_files("realism")]
    files, lost = download(train.pump_files("realism"))
    if not files:
        raise ValueError("no pump of 2019 has complete files for a longer history")
    scored, t0, new = [], time.time(), 0
    for i, f in enumerate(files, 1):
        before = real_pumps.is_kept(f, scorer, FIRST * 1440)
        scored.append(real_pumps.kept_scores(f, scorer, {}, minutes, FIRST * 1440))
        new += not before
        if not before and (new % 10 == 0 or i == len(files)):
            log.info("scored %d of %d pumps with a longer history, about %.0f minutes left", i, len(files), (time.time() - t0) / new * (len(files) - i) / 60)
    announced, limits = [a for _, a in scored], limits_table([s for s, _ in short], [a for _, a in short], c["budgets_per_day"])
    hard = [b for b in c["budgets_per_day"] if limits["price_only"]["found"][str(b)] <= c["rule_is_too_easy_above"]]
    r = {**stamp, "events": len(files), "lost": lost, "limits": limits, "budget_for_h_v2": hard[0] if hard else None,
         "level": {n: {k: level_table([s[n] for s, _ in scored], announced, scorer.levels, v) for k, v in c["shares_of_the_week"].items()} for n in SHOWN}}
    write_json(real_pumps.folder(), name, r)
    return r


def product_level(files, events, scorer, old_minutes):
    """H-V6: the released ALERT level at the pumps, against the same time on the quiet days."""
    share = real_pumps.cfg()["product_level_min_share"]
    longer, lost = download(files, events)
    if not longer:
        return {"events": 0, "without_longer_history": lost, "above_chance_ci95": None, "pass": False}
    scored = [real_pumps.kept_scores(f, scorer, {}, old_minutes, FIRST * 1440) for f in longer]
    t = level_rows([s["fused"] for s, _ in scored], [a for _, a in scored], scorer.levels, share)
    ci = evaluate.bootstrap_days(t["alert"] - t["chance"], [f.stem.split("_")[-3] for f in longer], config.load("models")["evaluation"]["bootstrap"])
    return {"events": len(longer), "without_longer_history": lost, **means(t), "above_chance_ci95": ci, "pass": ci[0] > 0}


def markdown(r):
    budgets = list(r["limits"]["fused"]["found"])
    lines = ["# Real pumps of 2019, second rehearsal (development data, no validation)", "", f"Model version {r['model_version']}, settings {r['settings']}. {r['events']} pumps with a longer history; without complete files: {', '.join(r['lost']) or '-'}", "",
             "## Fewer false alerts allowed (episodes per coin-day)", "| Detector | " + " | ".join(budgets) + " | quiet minutes at the largest value | empty minutes before them | before the others |", "|---" * (len(budgets) + 4) + "|"]
    lines += [f"| {n} | " + " | ".join(f"{v:.3f}" for v in d["found"].values()) + f" | {d['at_the_largest_value']:.2%} | {d['empty_before_them']:.0%} | {'-' if d['empty_before_others'] is None else format(d['empty_before_others'], '.0%')} |" for n, d in r["limits"].items()]
    lines += ["", f"Budget for H-V2 (the largest where price only finds at most {config.load('rehearsal')['rule_is_too_easy_above']:.0%}): {r['budget_for_h_v2'] or 'none, the question cannot be decided with pumps'}"]
    lines += ["", "## The ALERT level of the product", "| Score | Share of the week with trades that is asked for | ALERT at the pump | WATCH or ALERT | Chance | ALERT episodes per quiet day | No answer |", "|---|---|---|---|---|---|---|"]
    lines += [f"| {n} | {k} | {d['alert']:.3f} | {d['watch_or_alert']:.3f} | {d['chance']:.3f} | {d['episodes_per_day']:.2f} | {d['no_answer']:.1%} |" for n, v in r["level"].items() for k, d in v.items()]
    return "\n".join(lines)
