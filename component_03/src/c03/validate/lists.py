"""Three public lists of announced pumps as one list, each pump once (protocol V2, "More lists"). No price is read here.

Everything from 2020 onward is only given to `validate open`. python -m c03 validate lists tries the new lists on late 2019.
"""
import csv
import io
from urllib.parse import quote

import pandas as pd

from c03.common import config
from c03.models.base import read_json, write_json
from c03.synth import pumps

HOLD_OUT = "2020-01-01"


def cfg():
    return config.load("pump_lists")


def fetch(name, file):
    import requests
    c = cfg()[name]
    r = requests.get(f"https://raw.githubusercontent.com/{c['source']}/{c['commit']}/{quote(file)}", timeout=120)
    r.raise_for_status()
    return r.content.decode("utf-8", errors="replace")


# ------------------------------------------------------------------ every list as (symbol, at in UTC, source)
def sapienza():
    t = pumps._table()
    t = t[t["exchange"].str.lower().str.strip() == cfg()["exchange"]]
    return pd.DataFrame({"symbol": t["symbol"].str.upper().str.strip(), "at": pd.to_datetime(t["date"] + " " + t["hour"].str.strip(), utc=True), "source": "sapienza"})


def hu():
    t = pd.read_csv(io.StringIO(fetch("hu", cfg()["hu"]["file"])), sep="\t")
    t = t[(t["exchange"].str.lower() == cfg()["exchange"]) & (t["pair"].str.upper() == cfg()["quote"])]
    return pd.DataFrame({"symbol": t["coin"].str.upper().str.strip(), "at": pd.to_datetime(t["timestamp"], utc=True), "source": "hu"})


def pumpsense():
    c, rows = cfg()["pumpsense"], []
    csv.field_size_limit(10**9)
    for channel, hours in c["hours_ahead"].items():
        for x in csv.DictReader(io.StringIO(fetch("pumpsense", f"chat_data/{channel}/result11.csv"), newline="")):
            coin, _, other = (x["Coin"] or "").strip().upper().partition("/")
            if x["Pump"] not in ("1", "1.0") or (x["Exchange"] or "").strip().lower() != cfg()["exchange"] or other != cfg()["quote"] or any(w in (x["Notes"] or "").lower() for w in c["not_a_pump"]):
                continue
            rows.append((coin.strip(), pd.Timestamp(x["date"], tz="UTC") - pd.Timedelta(hours=hours), "pumpsense"))
    return pd.DataFrame(rows, columns=["symbol", "at", "source"])


READERS = {"sapienza": sapienza, "hu": hu, "pumpsense": pumpsense}


# ------------------------------------------------------------------ one list
def merge(rows):
    """Messages -> pumps. The time comes from the first list of READERS that holds the pump (its middle message), to the minute."""
    rows, gap = rows.assign(at=rows["at"].astype("datetime64[ns, UTC]")).sort_values(["symbol", "at"], ignore_index=True), pd.Timedelta(minutes=cfg()["same_pump_minutes"])
    new = (rows["symbol"] != rows["symbol"].shift()) | (rows["at"].diff() > gap)
    out = []
    for _, g in rows.groupby(new.cumsum()):
        by = [n for n in READERS if (g["source"] == n).any()]
        times = g.loc[g["source"] == by[0], "at"]
        out.append({"symbol": g["symbol"].iloc[0], "at": times.iloc[len(times) // 2].round("min"), "lists": "+".join(by)})
    t = pd.DataFrame(out)
    before = t["at"] - t.groupby("symbol")["at"].shift()
    t["alone"] = ~(before <= pd.Timedelta(days=cfg()["quiet_days"]))                          # the first pump of a series has no earlier one
    return t


def events(first, last, period, hold_out=False):
    """(pumps with quiet days before them, number left out). Dates from 2020 onward are refused without `hold_out`."""
    if last >= HOLD_OUT and not hold_out:
        raise ValueError("the pumps from 2020 onward stay closed until protocol V2 is final")
    rows = pd.concat([READERS[n]() for n in cfg()["use"]], ignore_index=True)
    day = rows["at"].dt.strftime("%Y-%m-%d")
    early = f"{pd.Timestamp(first) - pd.Timedelta(days=cfg()['quiet_days'] + 1):%Y-%m-%d}"
    t = merge(rows[(day >= early) & (day <= last)])
    t = t[t["at"].dt.strftime("%Y-%m-%d") >= first]
    kept = t[t["alone"]].sort_values(["at", "symbol"], ignore_index=True)
    return kept.assign(pair=kept["symbol"] + cfg()["quote"], date=kept["at"].dt.strftime("%Y-%m-%d"), announced_minute=kept["at"].dt.hour * 60 + kept["at"].dt.minute, period=period), int((~t["alone"]).sum())


def for_the_verdict(held):
    """True for the pumps that decide H-V1 to H-V6. The others are judged apart (H-V7), because their lists missed the rule of the check."""
    return pd.Series(held).str.split("+").map(lambda x: cfg()["verdict_on"] in x).to_numpy(bool)


def hold_out():
    """All pumps from 2020 onward. Called by `validate open` only."""
    return events(HOLD_OUT, "9999-12-31", "v2_holdout", hold_out=True)


# ------------------------------------------------------------------ are the new lists good enough? Late 2019 only
def check():
    from c03.validate import real_pumps
    from c03.validate.level import product_level
    name, c = "result_lists.json", cfg()
    scorer, old, minutes, trained = real_pumps.ready()
    stamp = real_pumps.judged(scorer)
    if (real_pumps.folder() / name).exists() and {k: read_json(real_pumps.folder(), name).get(k) for k in stamp} == stamp:
        return read_json(real_pumps.folder(), name)
    t, series = events(c["check"]["first"], c["check"]["last"], "extra")
    new = t[~t["lists"].str.contains("sapienza")].reset_index(drop=True)
    files, lost = real_pumps.download(new, "lists_not_complete.json")
    if not files:
        raise ValueError("no pump of the new lists has complete files")
    r = {**stamp, "in_all_lists": len(t), "by_lists": t["lists"].value_counts().to_dict(), "left_out_as_series": series, "listed": len(new), "without_complete_files": lost,
         **real_pumps.judge(files, scorer, old, minutes, trained, real_pumps.lists_of(files, new)), "H-V6": product_level(files, new, scorer, minutes)}
    r["good_enough"] = {n: x["price_only"] >= c["check"]["min_price_only"] for n, x in r["by_list"].items()}
    write_json(real_pumps.folder(), name, r)
    return r


def markdown(r):
    from c03.validate import real_pumps
    lines = ["# New lists on the pumps of late 2019", "", f"{r['in_all_lists']} pumps in the lists together ({', '.join(f'{n} {k}' for n, k in r['by_lists'].items())}); {r['left_out_as_series']} more left out, the coin had a pump in the {cfg()['quiet_days']} days before.",
             f"{r['listed']} are not in the Sapienza list, so nothing was ever trained or chosen with them; {r['events']} have complete files.", ""]
    return "\n".join(lines + real_pumps.table(r) + ["", f"Good enough to be used (price only finds at least {cfg()['check']['min_price_only']:.0%}): " + ", ".join(f"{n} {'yes' if v else 'NO'}" for n, v in r["good_enough"].items())])
