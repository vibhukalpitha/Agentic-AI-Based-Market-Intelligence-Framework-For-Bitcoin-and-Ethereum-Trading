"""After the opening of protocol V2: is price only weak on real pumps, or only capped? python -m c03 validate price-check.

Our features are cut at 20 (configs/features.yaml), and so was the price rule. Here the same rule is also measured without the cut.
Nothing is trained, chosen or decided; the result of protocol V2 stays as it is.
"""
import numpy as np
import pandas as pd

from c03.common import config
from c03.features import normalise, trade_features
from c03.models import evaluate, pump_check
from c03.models.base import read_json, write_json
from c03.validate import lists, real_pumps

NAME, FREE = "result_price_check.json", "price_only, not cut"
SHOWN = ("fused", "xgboost", "sequence_known", "price_only", FREE)


def free_price(file):
    """Size of the one-minute return in units of the coin's own past week, without the upper limit."""
    bars = pd.read_parquet(file)
    return normalise.normalise(trade_features.compute(bars), pump_check.MIN_VALID_SHARE, clip=np.inf)["ret_1m"].abs().to_numpy(np.float64)


def scores_of(file, scorer):
    """The stored scores of the opening, and the free price rule on exactly the same minutes."""
    if not real_pumps.is_kept(file, scorer):
        raise ValueError(f"{file.stem} has no stored scores: `validate open` was made with another model version or folder")
    s, announced = real_pumps.kept_scores(file, scorer, None, None)
    return {n: s[n] for n in SHOWN if n in s} | {FREE: np.where(np.isnan(s["price_only"]), np.nan, free_price(file))}, announced


def compare(scores, announced, coins, budgets):
    """Found pumps per detector and budget, the score minus each price rule, and how many quiet minutes sit at the largest value."""
    shown = [n for n in SHOWN if n in scores[0]]
    draws, out = config.load("models")["evaluation"]["bootstrap"], {"pumps": len(scores), "found": {n: {} for n in shown}, "minus": {n: {} for n in ("price_only", FREE)}, "at_the_largest_value": {}}
    for n in shown:
        quiet = np.concatenate([x[n][real_pumps.FIRST_DAY:len(x[n]) - 1440] for x in scores])
        quiet = quiet[~np.isnan(quiet)]
        out["at_the_largest_value"][n] = int((quiet >= quiet.max() - 1e-6).sum())
    for b in budgets:
        hit = {}
        for n in shown:
            limit = real_pumps.limit_of([x[n] for x in scores], b)
            hit[n] = np.array([np.isfinite(real_pumps.found_at(x[n], a, limit)) for x, a in zip(scores, announced)], float)
            out["found"][n][str(b)] = round(float(hit[n].mean()), 3)
        for n in out["minus"]:
            out["minus"][n][str(b)] = evaluate.bootstrap_days(hit["fused"] - hit[n], coins, draws)
    return out


def measure():
    home = real_pumps.folder()
    if (home / NAME).exists():
        return read_json(home, NAME)
    if not (home / "result_pumps.json").exists():
        raise ValueError("the real pumps were not opened yet")
    scorer, opened = real_pumps.ready()[0], read_json(home, "result_pumps.json")
    if opened["model_version"] != scorer.about["version"]:
        raise ValueError("the pumps were opened with another model version")
    events, _ = lists.hold_out()
    files = [f for f in (real_pumps.build._pump_file(real_pumps.paths.injected_dir(), e) for e in events.itertuples()) if f.exists()]
    main, budgets = lists.for_the_verdict(real_pumps.lists_of(files, events)), config.load("rehearsal")["budgets_per_day"]
    r = {"model_version": opened["model_version"], "opened": opened["opened"]}
    for name, m, was in (("main list", main, opened), ("other lists", ~main, opened["other_lists"])):
        if m.any():
            part = [f for f, x in zip(files, m) if x]
            if len(part) != was["events"]:
                raise ValueError(f"{len(part)} pumps instead of {was['events']} in the opening")
            got = [scores_of(f, scorer) for f in part]
            r[name] = compare([s for s, _ in got], [a for _, a in got], [f.stem.split("_")[-3] for f in part], budgets)
    write_json(home, NAME, r)
    return r


def markdown(r):
    lines = [f"# After the opening: the price rule without the cut (decides nothing), model version {r['model_version']}"]
    for name in ("main list", "other lists"):
        if name in r:
            x = r[name]
            budgets, ci = list(x["found"]["fused"]), lambda c: f"[{c[0]:+.3f}, {c[1]:+.3f}]"
            lines += ["", f"## {name}, {x['pumps']} pumps, found at so many false episodes per coin-day", "", "| | " + " | ".join(budgets) + " | quiet minutes at the largest value |", "|---" * (len(budgets) + 2) + "|"]
            lines += [f"| {n} | " + " | ".join(f"{v[b]:.3f}" for b in budgets) + f" | {x['at_the_largest_value'][n]} |" for n, v in x["found"].items()]
            lines += [f"| score minus {n} | " + " | ".join(ci(v[b]) for b in budgets) + " | |" for n, v in x["minus"].items()]
    return "\n".join(lines)
