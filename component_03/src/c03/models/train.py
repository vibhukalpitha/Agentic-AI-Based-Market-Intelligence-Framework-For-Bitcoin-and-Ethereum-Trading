"""Commands: python -m c03 models <train | unseen | relations | refresh | scan | pumps | report | oof | pack>.

  train   protocol M1: choose the window, train all detectors, baselines and checks (GPU)
  unseen  protocol M2: the detectors for unseen kinds of manipulation (GPU)
  relations  protocol M3: co-movement of the features and the temporal graph network (GPU)
  refresh  protocol M4: every month of DEV and CAL the models learn from the last 30 days (GPU)
  scan    protocol M5: usual values of the scan, for TRAIN and for every month of DEV and CAL (no GPU)
  pumps   rehearsal of V2: the trained models on real pumps of late 2019
  report  results/S3.md from the saved result
  oof     out-of-fold scores for S4, once the models are final (GPU)
  pack    models and results in one small zip for the laptop

Every trained model is saved at once, so a disconnected run continues where it stopped.
"""
import argparse
import logging
import shutil
import time
import zipfile

import numpy as np
import pandas as pd

from c03.common import config, paths
from c03.common import logging as c03_logging
from c03.common.hashing import sha256_config
from c03.common.versions import libraries
from c03.features import build
from c03.models import evaluate, pump_check
from c03.models.base import read_json, write_json
from c03.models.dataset import Data

log = logging.getLogger("c03.models")
MAIN = ("autoencoder", "xgboost", "transformer")
SUPERVISED = ("xgboost", "transformer")
BASELINES = ("max_z", "one_liner", "isolation_forest")


def detector_class(name):
    if name == "autoencoder":
        from c03.models.autoencoder import Autoencoder as D
    elif name == "xgboost":
        from c03.models.xgb import XGBoost as D
    elif name == "transformer":
        from c03.models.transformer import Transformer as D
    else:
        from c03.models import baselines
        D = {"max_z": baselines.MaxZ, "one_liner": baselines.OneLiner, "isolation_forest": baselines.IsolationForest}[name]
    return D


def settings():
    """Everything a trained model depends on."""
    return sha256_config({"models": config.load("models"), "features": build.settings_hash(), "synth": config.load("synth"), "extension": config.load("extension"), "splits": config.load("splits")})


def load_model(folder):
    """Load one saved detector. Refuses models trained with other settings."""
    m = read_json(folder, "manifest.json")
    if m["settings"] != settings():
        raise ValueError(f"{folder} was trained with other settings")
    return detector_class(m["detector"]).load(folder)


def round_folder():
    """Every repair round keeps its own models and results; round 0 stays in m1."""
    r = config.load("models")["repair_round"]
    return paths.models_dir() / (f"m1_round{r}" if r else "m1")


def model_folder(folder, arm, tag, name, minutes, seed):
    """Models that never see an event are the same in both arms and live in `shared`."""
    return folder / (arm if detector_class(name).supervised else "shared") / tag / f"{name}_w{minutes}_s{seed}"


class Run:
    def __init__(self, data, folder, arm):
        self.data, self.folder, self.arm = data, folder, arm
        self.cfg, self.ev = config.load("models"), config.load("models")["evaluation"]
        self.version = self.cfg["train_version"]
        i = data.info
        self.train_days = sorted(i.date[(i.version == self.version) & (i.split == "TRAIN")].unique())
        self.dev_days = sorted(i.date[(i.version == self.version) & (i.split == "DEV")].unique())
        clean = i[i.clean & (i.split == "DEV")]
        self.dev_clean = clean.index.to_numpy()
        self.n_clean_days = clean[["symbol", "date"]].drop_duplicates().shape[0]
        self.events = {v: e[e.split == "DEV"].reset_index(drop=True) for v in ("A", "B") for e in [data.events(v)]}
        self._limits = {}

    # ------------------------------------------------------------ training
    def model(self, name, minutes, seed, tag="main", days=None, drop_family=None, clean_dates=None):
        folder = model_folder(self.folder, self.arm, tag, name, minutes, seed)
        if (folder / "manifest.json").exists():
            if read_json(folder, "manifest.json")["settings"] == settings():
                return load_model(folder)
            shutil.rmtree(folder)                         # trained with older settings
        cls, t0 = detector_class(name), time.time()
        ends, y, w, date = self.data.training_set(days or self.train_days, minutes, self.version, drop_family=drop_family,
                                                  supervised=cls.supervised, clean_dates=clean_dates,
                                                  stress=self.cfg["data"]["stress_arms"][self.arm])
        all_days = np.unique(date)
        val = np.isin(date, all_days[:: self.cfg["data"]["validation_every"]])
        x = self.data.windows(ends, minutes)
        part = lambda a, m: None if a is None else a[m]
        m = cls().fit(x[~val], part(y, ~val), part(w, ~val), x[val], part(y, val), part(w, val), seed)
        m.save(folder)
        write_json(folder, "manifest.json", {"detector": name, "window_minutes": minutes, "seed": seed, "tag": tag, "arm": self.arm if cls.supervised else "shared", "settings": settings(),
                                             "windows": int(len(ends)), "event_windows": int(y.sum()) if y is not None else 0,
                                             "features": config.load("features")["groups"], "seconds": round(time.time() - t0, 1)})
        log.info("trained %s in %.0f s", folder.relative_to(self.folder), time.time() - t0)
        return m

    # ------------------------------------------------------------ scoring
    def score(self, model, ends, minutes):
        out, own = np.full(len(ends), np.nan), getattr(model, "minutes", None)                 # models over long stretches bring their own length
        if own:
            ok, part = self.data.usable_stretches(ends, own), 16_384
            s = [model.score(self.data.x[self.data.rows_of(ok[k:k + part], own)]) for k in range(0, len(ok), part)]
        else:
            ok = self.data.usable(ends, minutes)
            s = [model.score(self.data.windows(ok[k:k + 100_000], minutes)) for k in range(0, len(ok), 100_000)]
        out[np.searchsorted(ends, ok)] = np.concatenate(s) if s else []
        return out

    def dev_result(self, model, minutes, version="A"):
        """{budget: (found, delay)} on the injected DEV days, plus PR-AUC over minutes."""
        from sklearn.metrics import average_precision_score
        key = id(model)
        if key not in self._limits:
            s = self.score(model, self.dev_clean, minutes)
            ok = ~np.isnan(s)
            self._limits[key] = model, {b: evaluate.threshold(s[ok], self.dev_clean[ok], self.n_clean_days, b, self.ev["episode_gap_minutes"]) for b in self.ev["budgets_per_day"]}
        limits, i = self._limits[key][1], self.data.info
        rows = np.flatnonzero(((i.version == version) & (i.split == "DEV")).to_numpy())
        s = self.score(model, rows, minutes)
        days = {(sym, d): g for (sym, d), g in pd.Series(s).groupby([i.symbol.to_numpy()[rows], i.date.to_numpy()[rows]])}
        days = {k: g.to_numpy() for k, g in days.items()}
        y, use = i.event_id.notna().to_numpy()[rows], ~np.isnan(s) & ~i["tail"].to_numpy(bool)[rows]
        out = {b: evaluate.detected(self.events[version], days, lim, self.ev["grace_minutes"]) for b, lim in limits.items()}
        return out, float(average_precision_score(y[use], s[use]))

    def found(self, models, minutes, version="A", budget=None):
        """[seeds, events] of 0/1 at one budget."""
        return np.array([self.dev_result(m, minutes, version)[0][budget or self.ev["primary_budget"]][0] for m in models], float)

    # ------------------------------------------------------------ protocol M1
    def protocol(self):
        seeds, B, boot = self.cfg["seeds"], self.ev["primary_budget"], self.ev["bootstrap"]
        out = {"protocol": "M1", "settings": settings(), "libraries": libraries(), "dev": {"clean_symbol_days": self.n_clean_days, "events": {v: len(e) for v, e in self.events.items()}}}

        choice = {W: {n: float(self.found([self.model(n, W, seeds[0])], W).mean()) for n in MAIN} for W in self.cfg["window_candidates"]}
        W = max(choice, key=lambda k: np.mean(list(choice[k].values())))
        out["window_choice"], out["window_minutes"] = {str(k): {n: round(r, 3) for n, r in v.items()} for k, v in choice.items()}, W
        log.info("window: %d minutes", W)

        models = {n: [self.model(n, W, s) for s in (seeds if n in MAIN + ("isolation_forest",) else seeds[:1])] for n in MAIN + BASELINES}
        ev, found, out["detectors"] = self.events, {}, {}
        for n, ms in models.items():
            res = {v: [self.dev_result(m, W, v) for m in ms] for v in ev}
            found[n] = {v: np.array([r[0][B][0] for r in res[v]], float) for v in ev}
            out["detectors"][n] = {v: {**evaluate.summary(found[n][v], ev[v], boot), "pr_auc": round(float(np.mean([r[1] for r in res[v]])), 3),
                                       "recall_by_seed": [round(float(f.mean()), 3) for f in found[n][v]],
                                       "median_delay": round(float(np.nanmedian([r[0][B][1] for r in res[v]])), 1) if found[n][v].any() else None,
                                       "recall_by_budget": {str(b): round(float(np.mean([r[0][b][0].mean() for r in res[v]])), 3) for b in self.ev["budgets_per_day"]}} for v in ev}
        base = max(BASELINES, key=lambda n: found[n]["A"].mean())
        verdict = {"best_baseline": base, "H-M1": {}, "H-M2": {}, "H-M3": {}}
        for n in SUPERVISED:
            diff = found[n]["A"].mean(axis=0) - found[base]["A"].mean(axis=0)
            ci = evaluate.bootstrap_days(diff, ev["A"]["date"], boot)
            verdict["H-M1"][n] = {"difference": round(float(diff.mean()), 3), "ci95": ci, "pass": ci[0] > 0}
            drop = float(found[n]["A"].mean() - found[n]["B"].mean())
            verdict["H-M2"][n] = {"recall_A_minus_B": round(drop, 3), "pass": drop <= 0.10}

        families = sorted(ev["A"]["family"].unique())
        for n in SUPERVISED:
            rows = {}
            for f in families:
                here = (ev["A"]["family"] == f).to_numpy()
                r = float(self.found([self.model(n, W, seeds[0], tag=f"without_{f}", drop_family=f)], W)[:, here].mean())
                best = max(float(found[b]["A"][:, here].mean()) for b in BASELINES)
                rows[f] = {"unseen": round(r, 3), "seen": round(float(found[n]["A"][:, here].mean()), 3), "best_baseline": round(best, 3), "above": r > best}
            verdict["H-M3"][n] = {"families": rows, "above_baseline": sum(v["above"] for v in rows.values()), "pass": sum(v["above"] for v in rows.values()) >= 4}

        curve = {n: {"1.0": round(float(found[n]["A"].mean()), 3)} for n in SUPERVISED}
        for share in self.cfg["learning_curve"]:
            order = np.random.default_rng(0).permutation(len(self.train_days))             # nested: the smaller set is part of the larger
            days = sorted(np.array(self.train_days)[order[: max(int(share * len(order)), 2)]].tolist())
            for n in SUPERVISED:
                curve[n][str(share)] = round(float(self.found([self.model(n, W, s, tag=f"share_{share}", days=days) for s in seeds], W).mean()), 3)
        gain = float(np.mean([curve[n]["1.0"] - curve[n]["0.5"] for n in SUPERVISED])) if 0.5 in self.cfg["learning_curve"] else None
        out["learning_curve"] = curve
        verdict["H-M4"] = {"gain_from_half_to_full": None if gain is None else round(gain, 3), "pass": None if gain is None else gain < 0.03}
        ae, forest = (float(found[n]["A"].mean()) for n in ("autoencoder", "isolation_forest"))
        verdict["H-M5"] = {"autoencoder": round(ae, 3), "isolation_forest": round(forest, 3), "pass": ae > forest}
        out["hypotheses"] = verdict
        return out

    def out_of_fold(self, minutes):
        """Scores of the three detectors on days their models never saw (input of the S4 stacker)."""
        cfg, i = self.cfg["out_of_fold"], self.data.info
        dates = np.array(sorted(i.date[(i.split != "")].unique()))
        rng, parts = np.random.default_rng(11), []
        pool = self.data.usable(np.sort(rng.choice(self.data.clean_minutes(dates), cfg["clean_windows"], replace=False)), minutes)
        injected = np.flatnonzero(((i.version == self.version) & (i.split != "")).to_numpy())
        for k, block in enumerate(np.array_split(dates, cfg["folds"])):
            far = pd.Timedelta(days=cfg["embargo_days"])
            lo, hi = ((pd.Timestamp(str(d)) + s * far).strftime("%Y-%m-%d") for d, s in ((block[0], -1), (block[-1], 1)))
            outside = dates[(dates < lo) | (dates > hi)]
            days = [d for d in self.train_days + self.dev_days if d < lo or d > hi]
            rows = np.r_[pool, self.data.usable(injected, minutes)]
            rows = np.sort(rows[np.isin(i.date.to_numpy()[rows], block)])
            part = i.loc[rows, ["ts_utc", "symbol", "version", "event_id", "tail", "stress"]].assign(fold=k)
            for n, rule in (("max_z", detector_class("max_z")()), ("price_only", pump_check.PriceOnly())):      # need no training
                part[n] = self.score(rule, rows, minutes)
            for n in MAIN:
                for s in self.cfg["seeds"]:
                    m = self.model(n, minutes, s, tag=f"fold_{k}", days=days, clean_dates=outside)
                    part[f"{n}_s{s}"] = self.score(m, rows, minutes)
            parts.append(part)
            log.info("out-of-fold block %d of %d done", k + 1, cfg["folds"])
        return pd.concat(parts, ignore_index=True)


def choose_arm(data, folder):
    """Should the most volatile hours be normal examples? Highest mean of DEV recall and real-pump recall (decided in round 1, one arm is left)."""
    cfg, out = config.load("models"), {}
    W, files = cfg["window_candidates"][0], pump_files()
    for arm in cfg["data"]["stress_arms"]:
        run = Run(data, folder, arm)
        models = {n: [run.model(n, W, s) for s in cfg["seeds"]] for n in SUPERVISED}
        dev = {n: round(float(run.found(ms, W).mean()), 3) for n, ms in models.items()}
        real = {n: v["recall"] for n, v in pump_check.run(files, models, W, cfg["evaluation"])["detectors"].items() if n in models}
        out[arm] = {"dev_recall_A": dev, "real_pump_recall": real, "mean": round(float(np.mean([*dev.values(), *real.values()])), 4)}
        log.info("%s: %s", arm, out[arm])
    return max(out, key=lambda a: out[a]["mean"]), out


def cmd_train(a):
    folder, data = round_folder(), load_data()
    extra = data.info.event_id.dropna()
    built, wanted = extra[extra.str.startswith("EXTRA")].str.rsplit("-", n=2).str[0].nunique(), config.load("extension")["train_days"]
    if built != wanted:
        raise ValueError(f"{built} of {wanted} extra TRAIN days found: run the cell that builds the extra days first")
    arm, arms = choose_arm(data, folder)
    result = {**Run(data, folder, arm).protocol(), "arm": arm, "arms": arms}
    write_json(folder, "result_M1.json", result)
    print_result(result)
    return 0


def cmd_unseen(a):
    from c03.models import unseen
    unseen.train_all(load_data())
    print("detectors for unseen kinds are trained")
    return 0


def cmd_relations(a):
    from c03.models import relations
    relations.train_all(load_data())
    print("detectors for relations between features are trained")
    return 0


def cmd_refresh(a):
    from c03.models import refresh
    s = config.load("splits")["splits"]
    refresh.train_all(load_data(), s["CAL"]["end"], [(s["DEV"]["start"], s["DEV"]["end"])])
    print("the models of every month are trained")
    return 0


def cmd_test_months(a):
    """Protocol T1: only the detectors of the chosen score. The first month after TEST is for the live service."""
    from c03.models import refresh, scan
    from c03.scoring import integrity
    from c03.scoring.fusion import detectors_of
    score, s = integrity.active(), config.load("splits")["splits"]
    if not score.get("adopted"):
        raise ValueError("the monthly refresh was not adopted: TEST needs no models of its own months")
    names, data = detectors_of(score["candidates"][score["chosen"]]["channels"]), load_data()
    periods = [(s[x]["start"], s[x]["end"]) for x in ("DEV", "TEST")]
    refresh.train_all(data, s["LIVE_T"]["start"], periods, names)
    if "scan" in names:
        scan.fit_all(data, s["TEST"]["start"], s["LIVE_T"]["start"])
    print("the models of every TEST month and of the live version are trained")
    return 0


def cmd_scan(a):
    from c03.models import scan
    s = config.load("splits")["splits"]
    print(f"scan: {scan.fit_all(load_data(), s['DEV']['start'], s['CAL']['end'])} fits, the others were ready")
    return 0


def cmd_oof(a):
    folder = round_folder()
    result = read_json(folder, "result_M1.json")
    if result["settings"] != settings():
        raise ValueError("result_M1.json belongs to other settings: run `models train` first")
    oof = Run(load_data(), folder, result["arm"]).out_of_fold(result["window_minutes"])
    oof.to_parquet(folder / "out_of_fold.parquet")
    print(f"out-of-fold scores: {len(oof)} minutes")
    return 0


def load_data():
    return Data(paths.data_dir() / "features", pump_files=pump_files("calibration"))


def pump_files(period="realism"):
    """Real pumps: `calibration` = before 2019-07 (training), `realism` = July to December 2019 (rehearsal)."""
    files = sorted((paths.injected_dir() / "pumps").glob(f"{period}_*.parquet"))
    if not files:
        raise FileNotFoundError("no real pump files: run the S2 cell first")
    return files


def cmd_pumps(a):
    folder, cfg = round_folder(), config.load("models")
    r = read_json(folder, "result_M1.json")
    W = r["window_minutes"]
    models = {n: [load_model(model_folder(folder, r["arm"], "main", n, W, s)) for s in (cfg["seeds"] if n in MAIN + ("isolation_forest",) else cfg["seeds"][:1])]
              for n in MAIN + BASELINES}
    result = pump_check.run(pump_files(), models, W, cfg["evaluation"], {pump_check.coin(f) for f in pump_files("calibration")})
    write_json(folder, "result_pumps.json", {"settings": settings(), **result})
    print(pump_markdown(result))
    return 0


def pump_markdown(r):
    lines = ["", "## Rehearsal on real pumps, July to December 2019", f"{r['events']} pumps on {r['coins']} coins, none of these pumps in training; {r['events_on_new_coins']} are on coins without any pump in training. Same burden: 2 false episodes per coin-day. These pumps also helped to "
             "choose the training arm of round 1 and led to round 2, so this is development data, not the V2 result; the pumps from 2020 onward stay closed until S6.", "", "| Detector | Recall (95% CI) | On new coins | Chance | Minus price-only rule |", "|---|---|---|---|---|"]
    lines += [f"| {n} | {v['recall']:.3f} [{v['ci95'][0]:.3f}, {v['ci95'][1]:.3f}] | {'-' if v['recall_new_coins'] is None else format(v['recall_new_coins'], '.3f')} | {v['chance']:.3f} | {v['above_price_only']:+.3f} |" for n, v in r["detectors"].items()]
    return "\n".join(lines + [""] + [f"H-M6 {n}: {'passed' if p else '**FAILED**'}" for n, p in r["H-M6"].items()]) + "\n"


def print_result(r):
    print(markdown(r))


def markdown(r):
    d, h = r["detectors"], r["hypotheses"]
    word = lambda p: "not measured" if p is None else "passed" if p else "**FAILED**"
    lines = ["# S3 Models: result of protocol M1 (DEV)", "", f"Window: {r['window_minutes']} minutes. Clean DEV days: {r['dev']['clean_symbol_days']} symbol-days. "
             f"Injected DEV events: {r['dev']['events']['A']} (A), {r['dev']['events']['B']} (B). Settings {r['settings'][:12]}. Libraries: " + ", ".join(f"{k} {v}" for k, v in r["libraries"].items()) + ".", "",
             "## Event recall at 2 false episodes per symbol-day", "| Detector | Version A (95% CI) | Version B | at 1 / 4 per day (A) | Median delay, min | PR-AUC (A) |", "|---|---|---|---|---|---|"]
    for n, v in d.items():
        b = v["A"]["recall_by_budget"]
        lines.append(f"| {n} | {v['A']['recall']:.3f} [{v['A']['ci95'][0]:.3f}, {v['A']['ci95'][1]:.3f}] | {v['B']['recall']:.3f} | {b['1']:.3f} / {b['4']:.3f} | {v['A']['median_delay']} | {v['A']['pr_auc']:.3f} |")
    families, levels = list(next(iter(d.values()))["A"]["by_family"]), ["weak", "medium", "strong"]
    lines += ["", "## Recall by family and level (A)", "| Detector | " + " | ".join(families + levels) + " |", "|---" * (len(families) + 4) + "|"]
    lines += [f"| {n} | " + " | ".join(f"{v['A']['by_family'][f]:.2f}" for f in families) + " | " + " | ".join(f"{v['A']['by_level'].get(x, float('nan')):.2f}" for x in levels) + " |" for n, v in d.items()]
    lines += ["", "## Hypotheses", "| ID | Model | Measured | Verdict |", "|---|---|---|---|"]
    for n in SUPERVISED:
        x = h["H-M1"][n]
        lines.append(f"| H-M1 | {n} | {x['difference']:+.3f} [{x['ci95'][0]:+.3f}, {x['ci95'][1]:+.3f}] against {h['best_baseline']} | {word(x['pass'])} |")
    lines += [f"| H-M2 | {n} | recall A - B = {h['H-M2'][n]['recall_A_minus_B']:+.3f} | {word(h['H-M2'][n]['pass'])} |" for n in SUPERVISED]
    lines += [f"| H-M3 | {n} | {h['H-M3'][n]['above_baseline']} of {len(families)} unseen families above the best baseline | {word(h['H-M3'][n]['pass'])} |" for n in SUPERVISED]
    lines.append(f"| H-M4 | both | recall gain from half to all TRAIN days {h['H-M4']['gain_from_half_to_full']} | {word(h['H-M4']['pass'])} |")
    lines.append(f"| H-M5 | autoencoder | {h['H-M5']['autoencoder']:.3f} against {h['H-M5']['isolation_forest']:.3f} | {word(h['H-M5']['pass'])} |")
    lines += ["", "## Unseen families (leave one out)", "| Family | " + " | ".join(f"{n} unseen / seen" for n in SUPERVISED) + " | best baseline |", "|---|---|---|---|"]
    lines += [f"| {f} | " + " | ".join(f"{h['H-M3'][n]['families'][f]['unseen']:.2f} / {h['H-M3'][n]['families'][f]['seen']:.2f}" for n in SUPERVISED) + f" | {h['H-M3']['xgboost']['families'][f]['best_baseline']:.2f} |" for f in families]
    lines += ["", f"Learning curve (share of TRAIN days: recall): {r['learning_curve']}", "", f"Window choice (seed 0): {r['window_choice']}"]
    if len(r["arms"]) > 1:
        lines += ["", "## Volatile hours as normal examples?", "| Arm | DEV recall (A), xgboost / transformer | Real 2019 pumps, xgboost / transformer | Mean |", "|---|---|---|---|"]
        lines += [f"| {n}{' (chosen)' if n == r['arm'] else ''} | " + " | ".join(" / ".join(f"{v[k][m]:.3f}" for m in SUPERVISED) for k in ("dev_recall_A", "real_pump_recall")) + f" | {v['mean']:.3f} |" for n, v in r["arms"].items()]
    return "\n".join(lines) + "\n"


def cmd_report(a):
    folder = round_folder()
    text = markdown(read_json(folder, "result_M1.json"))
    if (folder / "result_pumps.json").exists():
        text += pump_markdown(read_json(folder, "result_pumps.json"))
    (paths.COMPONENT_ROOT / "results" / "S3.md").write_text(text, encoding="utf-8")
    print(text)
    return 0


def cmd_pack(a):
    """The chosen main models, result and out-of-fold scores. Models of the checks stay in Drive."""
    folder = round_folder()
    r, out = read_json(folder, "result_M1.json"), paths.data_dir() / "models_m1.zip"
    files = [f for f in (folder / "result_M1.json", folder / "result_pumps.json", folder / "out_of_fold.parquet") if f.exists()]
    files += [f for arm in ("shared", r["arm"]) for f in sorted((folder / arm / "main").rglob("*")) if f.is_file() and f"_w{r['window_minutes']}_" in f.parent.name]
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for f in files:
            z.write(f, f.relative_to(paths.models_dir()))
    print(f"packed {len(files)} files, {out.stat().st_size / 1e6:.0f} MB: {out}")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(prog="c03 models", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["train", "unseen", "relations", "refresh", "test_months", "scan", "pumps", "report", "oof", "pack"])
    a = ap.parse_args(argv)
    c03_logging.setup()
    return {"train": cmd_train, "unseen": cmd_unseen, "relations": cmd_relations, "refresh": cmd_refresh, "test_months": cmd_test_months, "scan": cmd_scan, "pumps": cmd_pumps, "report": cmd_report, "oof": cmd_oof, "pack": cmd_pack}[a.cmd](a)
