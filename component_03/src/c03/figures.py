"""`figures`: draw the stored results as pictures for the report and the panel.

Nothing is computed again and nothing is decided here: every number comes from a result file or from the stored scores. A picture of TEST is only
drawn after TEST was opened by `score test`, and one of the order book only after its placebo check passed.
"""
import argparse

import numpy as np
import pandas as pd

from c03.common import config, paths
from c03.common import logging as c03_logging
from c03.data import barstore
from c03.models.base import read_json
from c03.scoring import integrity

INK, SOFT, GRID, OTHER = "#191919", "#666666", "#e4e4e4", "#b3b3b3"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"                    # validated for colour-blind readers in this order
WATCH, ALERT = "#f2a600", "#d03b3b"
LABEL = {"fused": "Integrity Score (fused)", "without_refresh": "Fused, no monthly refresh", "sequence_known": "Transformer, known patterns", "sequence_unknown": "Transformer, unknown patterns", "xgboost": "XGBoost",
         "autoencoder": "Autoencoder", "comovement": "Co-movement", "feature_graph": "T-GNN", "max_z": "Rule: largest z", "price_only": "Rule: price only", "one_liner": "Rule: one line", "isolation_forest": "Isolation forest",
         "F1_pump_dump": "Pump and dump", "F2_wash": "Wash trading", "F3_rush_burst": "Rush burst", "F4_sweep": "Sweep", "F5_contextual": "Contextual", "F6_drift": "Drift",
         "O1_spoof": "Spoofing", "O2_layer": "Layering", "O3_pull": "Liquidity pull",
         "volatility": "Volatility", "volume": "Volume", "price_move": "Price move"}
EVENTS = {"2024-08-05": "worldwide sell-off", "2025-02-21": "theft at the Bybit exchange", "2025-10-10": "record wave of liquidations"}       # protocol S4, "Illustration"; the five TRAIN days need models of their own
AT_BUDGET = "Events found at 2 false alerts per coin and day"


def name(x):
    return LABEL.get(x, x)


# ------------------------------------------------------------------ drawing
def canvas(rows=1, columns=1, size=(7.5, 4.2), **k):
    import matplotlib
    matplotlib.use("Agg")
    matplotlib.set_loglevel("warning")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "text.color": INK, "axes.labelcolor": SOFT, "xtick.color": SOFT, "ytick.color": INK, "axes.edgecolor": GRID, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True, "legend.frameon": False, "axes.titlesize": 10, "axes.titlelocation": "left", "xtick.major.size": 0, "ytick.major.size": 0})
    return plt.subplots(rows, columns, figsize=size, layout="constrained", squeeze=False, **k)


def heading(fig, title, note):
    fig.suptitle(f"{title}\n\n", x=0.01, ha="left", fontsize=11.5, fontweight="bold")
    fig.text(0.01, 0.985 - 0.30 / fig.get_figheight(), note, ha="left", va="top", fontsize=9, color=SOFT)


def bars(ax, groups, series, percent=True):
    """Grouped bars, one colour per series, the value above each bar. series: {name: (colour, values)}"""
    wide = 0.8 / len(series)
    for k, (label, (colour, values)) in enumerate(series.items()):
        x = np.arange(len(groups)) + (k - (len(series) - 1) / 2) * wide
        for b, v in zip(ax.bar(x, values, wide * 0.9, color=colour, label=label), values):
            ax.annotate(f"{100 * v:.0f}" if percent else f"{v:.2f}", (b.get_x() + b.get_width() / 2, v), (0, 2), textcoords="offset points", ha="center", fontsize=8)
    ax.set_xticks(range(len(groups)), [name(g) for g in groups])
    ax.grid(axis="x", visible=False)
    share_axis(ax.yaxis, ax.set_ylim)
    if len(series) > 1:
        ax.legend(loc="lower left", bbox_to_anchor=(0, 1), ncols=len(series), borderaxespad=0.2)


def share_axis(axis, limit):
    axis.set_ticks([0, 0.25, 0.5, 0.75, 1], ["0%", "25%", "50%", "75%", "100%"])
    limit(0, 1.08)


# ------------------------------------------------------------------ the pictures: each gives a figure or None when its result is not there yet
def test_detectors(r):
    """Recall with intervals on the planted TEST events, and on the pattern nobody was shown."""
    names = list(r["detectors"])[::-1]
    fig, axes = canvas(1, 2, (10, 0.34 * len(names) + 1.7), sharey=True)
    for ax, v, title in ((axes[0, 0], "A", "Six known kinds of manipulation"), (axes[0, 1], "F8 A", "Fake breakout, never shown in training")):
        for y, n in enumerate(names):
            x = r["detectors"][n][v]
            colour = BLUE if n == "fused" else OTHER
            ax.plot(x["ci95"], [y, y], color=colour, lw=2, solid_capstyle="round")
            ax.plot(x["recall"], y, "o", color=colour, ms=8, mec="white", mew=1.5)
            ax.annotate(f"{100 * x['recall']:.0f}%", (1.1, y), va="center", fontsize=8, annotation_clip=False)
        ax.set_yticks(range(len(names)), [name(n) for n in names])
        ax.grid(axis="y", visible=False)
        share_axis(ax.xaxis, ax.set_xlim)
        ax.set_title(title)
    heading(fig, "Final test: how many planted events are found", f"{AT_BUDGET}. Dot = share found, line = 95% interval.")
    return fig


def test_families(r):
    """Every family: found when it was shown, found when it was left out of training, and by the best simple rule."""
    f = r["H-S8"]["families"]
    fig, axes = canvas(size=(10, 4.4))
    bars(axes[0, 0], list(f), {"Kind was shown in training": (BLUE, [r["detectors"]["fused"]["A"]["by_family"][x] for x in f]), "Kind was never shown": (ORANGE, [v["unseen"] for v in f.values()]),
                               "Best simple rule": (AQUA, [v["best_rule"] for v in f.values()])})
    heading(fig, "Final test: known and never shown kinds of manipulation", f"{AT_BUDGET}, in percent.")
    return fig


def test_months(r):
    """Does the number of alerts stay where it was set?"""
    months = pd.Series(r["burden"]["months"])
    keys = months.index.str.split(" ", expand=True)
    fig, axes = canvas(1, 2, (10, 3.6), sharey=True)
    for ax, symbol in zip(axes[0], config.load("data")["symbols"]):
        v = months[keys.get_level_values(0) == symbol]
        x = [k.split(" ")[1] for k in v.index]
        ax.axhspan(0.7, 1.3, color=BLUE, alpha=0.10, lw=0)
        ax.axhline(1, color=SOFT, lw=1)
        ax.plot(x, v.to_numpy(), "-o", color=BLUE, lw=2, ms=6, mec="white")
        ax.set_xticks(x[::3] if len(x) > 6 else x)
        ax.set_ylim(0, max(2, 1.1 * months.max()))
        ax.set_title(symbol)
    heading(fig, "Final test: alerts per month on untouched real days", "Alert minutes against the planned number (1 = as planned). Shaded: the range that was allowed before the test.")
    return fig


def test_alerts(r):
    a = r["alert_recall"]
    fig, axes = canvas(size=(8, 4))
    bars(axes[0, 0], ["Known kinds,\nplanted one way", "Known kinds,\nplanted another way", "Fake breakout,\nplanted one way", "Fake breakout,\nplanted another way"][: len(a)],
         {"Reaches ALERT": (ALERT, [x["ALERT"] for x in a.values()]), "Reaches WATCH or ALERT": (WATCH, [x["WATCH or ALERT"] for x in a.values()])})
    heading(fig, "Final test: planted events a user would see", "Share of events that reach a level of the Integrity Score, in percent.")
    return fig


def refresh_gain(static, fresh):
    """The candidates of DEV with and without the monthly refresh."""
    names = [n for n in fresh["candidates"] if n in static["candidates"]][::-1]
    fig, axes = canvas(1, 2, (10, 0.4 * len(names) + 1.9), sharey=True)
    for ax, part, title in ((axes[0, 0], "seen", "Kinds shown in training"), (axes[0, 1], "unseen", "Kinds never shown")):
        for y, n in enumerate(names):
            a, b = static["candidates"][n][part], fresh["candidates"][n][part]
            ax.plot([a, b], [y, y], color=OTHER, lw=2, zorder=1)
            for v, colour, label in ((a, ORANGE, "Without refresh"), (b, BLUE, "Refreshed every month")):
                ax.plot(v, y, "o", color=colour, ms=9, mec="white", mew=1.5, label=label if y == 0 else None)
            ax.annotate(f"{100 * a:.0f} → {100 * b:.0f}", (1.1, y), va="center", fontsize=8, annotation_clip=False)
        ax.set_yticks(range(len(names)), [f"{n} (chosen)" if n == fresh["chosen"] else n for n in names])
        ax.grid(axis="y", visible=False)
        share_axis(ax.xaxis, ax.set_xlim)
        ax.set_title(title)
    axes[0, 0].legend(loc="upper left", bbox_to_anchor=(0, -0.12), ncols=2)
    heading(fig, "Learning again every month keeps the score up to date", f"{AT_BUDGET}, days used for choosing (DEV).")
    return fig


def placebo_check(r, fresh):
    """Found and found by chance for a tiny, a small and a full event."""
    sets = sorted(r["sets"].values(), key=lambda s: s["strength"])
    fig, axes = canvas(size=(7.5, 4))
    full = fresh["candidates"][fresh["chosen"]]["seen"]
    bars(axes[0, 0], [f"{100 * s['strength']:g}% of a usual minute" for s in sets] + ["Full event"], {"Found": (BLUE, [s["recall"] for s in sets] + [full])})
    ax = axes[0, 0]
    ax.axhline(sets[0]["chance"], color=SOFT, lw=1, ls="--")
    ax.annotate(f"found by chance: {100 * sets[0]['chance']:.1f}%", (-0.45, sets[0]["chance"]), (0, 16), textcoords="offset points", fontsize=8, color=SOFT)
    heading(fig, "The score sees the pattern, not that something was planted", f"{AT_BUDGET}, in percent (DEV).") if r["pass"] else heading(fig, "Placebo check: failed", f"{AT_BUDGET}, in percent (DEV).")
    return fig


def order_book(frozen, test):
    """Recall by pattern on TEST, or on TUNE while TEST is closed."""
    r = test or frozen["tune"]
    patterns, d = list(r["detectors"]["chosen"]["by_pattern"]), r["detectors"]
    fig, axes = canvas(size=(8, 4.2))
    bars(axes[0, 0], patterns, {f"Chosen detector ({frozen['chosen']})": (BLUE, [d["chosen"]["by_pattern"][p] for p in patterns]), "XGBoost": (ORANGE, [d["xgboost"]["by_pattern"][p] for p in patterns]),
                                "Best simple rule": (AQUA, [d[frozen["best_rule"]]["by_pattern"][p] for p in patterns])})
    heading(fig, "Order book: spoofing, layering and liquidity pulls", f"{AT_BUDGET}, in percent, {'final test' if test else 'days used for choosing (TUNE)'}.")
    return fig


# ------------------------------------------------------------------ impact and recovery (protocol R1)
def impact_size(r):
    """How much larger is the peak of an alert than that of its quiet moments?"""
    x = r["H-R1"]["indicators"]
    fig, axes = canvas(size=(7.5, 2.6))
    ax, names = axes[0, 0], list(x)[::-1]
    for y, n in enumerate(names):
        low, high = np.exp(x[n]["ci95"])
        ax.plot([low, high], [y, y], color=BLUE, lw=2, solid_capstyle="round")
        ax.plot(x[n]["times_larger"], y, "o", color=BLUE, ms=8, mec="white", mew=1.5)
        ax.annotate(f"{x[n]['times_larger']:.2f} times", (x[n]["times_larger"], y), (0, 8), textcoords="offset points", ha="center", fontsize=8)
    ax.axvline(1, color=SOFT, lw=1)
    ax.set(ylim=(-0.5, len(names) - 0.3), xlim=(0, None), xlabel="Peak around the alert, compared with a quiet moment of the same hour (1 = no difference)")
    ax.set_yticks(range(len(names)), [name(n) for n in names])
    ax.grid(axis="y", visible=False)
    heading(fig, "The market moves more around an alert", f"{r['H-R1']['indicators'][names[0]]['n']} alerts on real days of the final test. Dot = mean, line = 95% interval.")
    return fig


def impact_recovery(r):
    """Kaplan-Meier curves: share of markets that are back to usual."""
    fig, axes = canvas(size=(7.5, 3.8))
    ax = axes[0, 0]
    for n, colour, label in (("controls", OTHER, "Quiet moments of the same hour"), ("alerts", BLUE, "Alerts")):
        v, m = r["curves"][n], r["recovery"][n]["median_recovery_minutes"]
        ax.step(range(len(v)), v, where="post", color=colour, lw=2, label=f"{label}: half after {m} min" if m is not None else label)
    ax.set(xlim=(0, len(v) - 1), xlabel="Minutes after the end")
    share_axis(ax.yaxis, ax.set_ylim)
    ax.legend(loc="lower right")
    heading(fig, "How long until the market is back to usual?", "Share that is calm again in volatility, volume and price move (Kaplan-Meier; a new alert or missing data is counted as open).")
    return fig


# ------------------------------------------------------------------ known market events
def scored_day(symbol, date, levels):
    """Minutes of one day: move of the price since midnight in percent, Integrity Score and state."""
    files = [f for f in (paths.data_dir() / "scores").glob(f"{symbol}_*.parquet") if f.stem.split("_")[1] <= date <= f.stem.split("_")[2]]
    if not files:
        raise FileNotFoundError(f"no stored scores of {symbol} on {date}")
    t = pd.read_parquet(files[0], columns=["ts_utc", "p"])
    alert = integrity.level_path(t["p"].to_numpy(), levels["alert"], levels["adaptive"])
    watch = alert * levels["watch"] / levels["alert"]
    here = (t["ts_utc"].dt.strftime("%Y-%m-%d") == date).to_numpy()
    p = t["p"].to_numpy()[here]
    bar = pd.read_parquet(barstore.paths(str(paths.data_dir() / "barstore_v2"), symbol, date)[0], columns=["ts_utc", "close"]).set_index("ts_utc")["close"].reindex(t["ts_utc"][here]).ffill().bfill()
    score = [integrity.display_score(x, a, w).item() for x, a, w in zip(p, alert[here], watch[here])] if levels["adaptive"] else integrity.display_score(p, levels["alert"], levels["watch"])
    return pd.DataFrame({"hour": np.arange(here.sum()) / 60, "move": 100 * (bar.to_numpy() / bar.iloc[0] - 1), "score": score, "state": integrity.states(p, alert[here], watch[here])})


def known_event(date, title, levels):
    """Price and Integrity Score of both coins on the day, beside the same weekday one week before."""
    before = (pd.Timestamp(date) - pd.Timedelta(days=7)).strftime("%Y-%m-%d")
    fig, axes = canvas(3, 2, (11, 6.6), sharex=True, sharey="row", height_ratios=[1.3, 1.3, 0.35])
    bands = config.load("scoring")["display_score"]["colour_bands"]
    for k, symbol in enumerate(config.load("data")["symbols"]):
        price, score, strip = axes[:, k]
        old, day = (scored_day(symbol, d, levels) for d in (before, date))
        price.plot(old.hour, old.move, color=OTHER, lw=1.2, label=f"{before}, one week before")
        price.plot(day.hour, day.move, color=BLUE, lw=1.6, label=date)
        price.set_title(symbol)
        for t, colour, width in ((old, OTHER, 0.8), (day, BLUE, 1.0)):
            score.plot(t.hour, t.score, color=colour, lw=width)
        for y, colour, word in ((bands["watch_below"], WATCH, "WATCH"), (bands["alert_below"], ALERT, "ALERT")):
            score.axhline(y, color=colour, lw=1.2, ls="--")
            score.annotate(f"below: {word}", (24, y), (4, 0), textcoords="offset points", fontsize=8, va="center", annotation_clip=False)
        score.set_ylim(0, 102)
        for y, t in ((1, old), (0, day)):
            for state, colour in (("WATCH", WATCH), ("ALERT", ALERT)):
                at = t.hour[t.state == state]
                strip.vlines(at, y - 0.36, y + 0.36, color=colour, lw=1.4)
            strip.annotate(f"{(t.state == 'ALERT').sum()} ALERT min", (24, y), (4, 0), textcoords="offset points", fontsize=8, va="center", annotation_clip=False)
        strip.set(ylim=(-0.6, 1.6), xlim=(0, 24), xticks=range(0, 25, 4), xlabel="Hour of the day (UTC)")
        strip.set_yticks([0, 1], ["this day", "week before"])
        strip.grid(axis="y", visible=False)
    axes[0, 0].set_ylabel("Price since midnight, %")
    axes[1, 0].set_ylabel("Integrity Score (0 to 100)")
    axes[0, 0].legend(loc="best", fontsize=8)
    heading(fig, f"{date}: {title}", "A known market event, not proven manipulation. Lower score = more unusual minute. Bottom: minutes in WATCH (yellow) and ALERT (red).")
    return fig


# ------------------------------------------------------------------ all of them
def plan():
    """[(file name, function that draws it, or the reason why it cannot be drawn yet)]"""
    s4, book = integrity.folder(), paths.models_dir()
    stored = lambda folder, file: read_json(folder, file) if (folder / file).exists() else None
    static, fresh, placebo, test = (stored(s4, f"{n}.json") for n in ("frozen", "refresh", "placebo", "result_test"))
    out = [("dev_refresh", (lambda: refresh_gain(static, fresh)) if static and fresh else "the monthly refresh is not decided yet"),
           ("dev_placebo", (lambda: placebo_check(placebo, fresh)) if placebo and fresh else "`score placebo` has not run")]
    closed = "TEST is not opened yet"
    out += [(n, (lambda draw=draw: draw(test)) if test else closed) for n, draw in (("test_detectors", test_detectors), ("test_families", test_families), ("test_alerts_per_month", test_months), ("test_alert_levels", test_alerts))]
    from c03.orderbook import detector
    place = detector.place()
    frozen, opened = stored(place, "frozen.json"), stored(place, "result_test.json")
    passed = bool(frozen and frozen.get("check", {}).get("placebo", {}).get("pass"))
    out.append(("order_book", (lambda: order_book(frozen, opened)) if passed else "the order-book detector has not passed its placebo check"))
    impact = stored(book / "impact", "result_test.json")
    out += [(n, (lambda draw=draw: draw(impact)) if impact else "`impact test` has not run") for n, draw in (("impact_size", impact_size), ("impact_recovery", impact_recovery))]
    s = config.load("splits")["splits"]
    for date, title in EVENTS.items():
        if date >= s["TEST"]["start"] and not test:
            out.append((f"event_{date}", closed))
        else:
            levels = integrity.active()["levels"]
            out.append((f"event_{date}", lambda date=date, title=title: known_event(date, title, levels)))
    return out


def months_outside(r):
    """Text beside the picture of the alerts per month: which months left the allowed range of H-S7, and to which side."""
    high = {m: x for m, x in r["burden"]["months"].items() if x > 1.3}
    low = {m: x for m, x in r["burden"]["months"].items() if x < 0.7}
    show = lambda d: ", ".join(f"{m} {x:.2f}" for m, x in d.items()) or "none"
    return f"H-S7, alert minutes over the planned number, {len(r['burden']['months'])} symbol-months\n  too many alerts (above 1.3): {show(high)}\n  too few alerts (below 0.7): {show(low)}"


def event_ranks(date):
    """Text: how unusual was the most unusual minute of a known day for every detector? 3 = one of 1,000 normal minutes."""
    lines = []
    for symbol in config.load("data")["symbols"]:
        t = next((pd.read_parquet(f) for f in sorted((paths.data_dir() / "scores").glob(f"{symbol}_*.parquet")) if f.stem.split("_")[1] <= date <= f.stem.split("_")[2]), None)
        score = integrity.active()
        if t is None or "fused" not in t or "adopted" not in score:                                     # only the refreshed score is stored as ranks
            continue
        day, inputs = t["ts_utc"].dt.strftime("%Y-%m-%d"), [n for c in score["candidates"][score["chosen"]].get("channels", []) for n in c]
        here, week = t[day == date], t[(day < date) & (t["ts_utc"] >= pd.Timestamp(date, tz="UTC") - pd.Timedelta(days=7))]
        above = int((week["fused"] >= here["fused"].max()).sum())
        lines.append(f"{date} {symbol}: fused {here['fused'].max():.2f} (reached by {above} minutes of the week before, smallest p {here['p'].min():.5f}); " + ", ".join(f"{n} {here[n].max():.1f}" for n in inputs))
    return "\n".join(lines)


def cmd_figures(a):
    import matplotlib.pyplot as plt
    folder = paths.data_dir() / "figures"
    folder.mkdir(parents=True, exist_ok=True)
    failed = 0
    for file, draw in plan():
        if isinstance(draw, str):
            print(f"later   {file}: {draw}")
            continue
        try:
            fig = draw()
        except FileNotFoundError as e:
            print(f"MISSING {file}: {e}")
            failed += 1
            continue
        fig.savefig(folder / f"{file}.png", dpi=200, facecolor="white")
        plt.close(fig)
        print(f"drawn   {file}.png")
        if file.startswith("event_"):
            print(event_ranks(file[6:]))
    if (integrity.folder() / "result_test.json").exists():
        print(months_outside(read_json(integrity.folder(), "result_test.json")))
    print(f"folder: {folder}")
    return 2 if failed else 0


def main(argv=None):
    argparse.ArgumentParser(prog="c03 figures", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args(argv)
    c03_logging.setup()
    return cmd_figures(None)
