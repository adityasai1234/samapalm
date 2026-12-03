"""Re-fit the live irregular flag (palmppg/rhythm/live.py) whenever new data lands (RHYTHM_PLAN.md Step 3).

    python tools/tune_rhythm.py --source cinc2017 --root work/public/cinc2017 [--folds 5] [--win 30 60]

Every window goes through `live.analyse()` once (the same code as live), keeping its Dash scores; the grid
only re-applies `live.irregular_flag`, so no beats are cached. Thresholds are fitted on k-1 folds by a rule
fixed before any test fold is seen: maximise AF sensitivity subject to false flags on Normal <= --max-fpr,
ties to the lowest Normal false-flag rate. The held-out fold is then scored, and the per-fold table and
mean +/- SD are the headline. The proposed thresholds are the same rule applied to every window.

Folds group by subject where the source gives IDs; CinC 2017 does not, so its folds are by record and one
person may sit in more than one fold (stated in the report). Window labels are inherited from the record.

Outputs under work/rhythm/<source>/<date>/: results.json, results.md, proposed_rhythm_live.yaml. Configs are
never edited: a person copies the proposal in and records a D-###.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from palmppg.rhythm import live

GRID = {
    "rmssd_ratio_min": np.round(np.arange(0.04, 0.1601, 0.01), 2),
    "shannon_min": np.round(np.arange(0.40, 0.8001, 0.05), 2),
    "tp_z_max": np.array([1.96, 2.24, 2.58, 2.81, 3.29, 4.0, np.inf]),
}
POLARITY_STRIPS = 200


# --------------------------------------------------------------------------- sources
def read_cinc2017(root: Path) -> list[dict]:
    """CinC 2017 Kardia strips (300 Hz): class N, A or O; the Noisy class is dropped. No subject IDs."""
    from tools.ecgfounder_public_eval import CLASSES, read_cinc

    sigs, labels = read_cinc(root)
    return [{"record": r, "group": r, "cls": CLASSES[c], "mv": sigs[r], "fs": 300.0}
            for r, c in sorted(labels.items()) if CLASSES[c] in ("N", "A", "O")]


SOURCES = {"cinc2017": read_cinc2017}
GROUPED = {"cinc2017": False}


# --------------------------------------------------------------------------- windows and folds
def window_scores(records: list[dict], win_s: float, cfg: live.RhythmConfig) -> pd.DataFrame:
    rows = []
    for rec in records:
        n = round(win_s * rec["fs"])
        for i in range(0, rec["mv"].size - n + 1, n):
            rr = live.beats(rec["mv"][i:i + n], rec["fs"], cfg)["rr_s"]     # analyse() = beats() + label()
            a = live.label(rr, cfg)
            rows.append({"record": rec["record"], "group": rec["group"], "cls": rec["cls"], "start_s": i / rec["fs"],
                         "n_rr": int(rr.size), "rmssd_ratio": a["rmssd_ratio"], "tp_z": a["tp_z"],
                         "shannon": a["shannon"], "rr": rr})
    return pd.DataFrame(rows)


def assign_folds(records: list[dict], k: int, seed: int = 0) -> dict[str, int]:
    """Fold per group, stratified by the group's class (a group's records share a fold)."""
    from sklearn.model_selection import StratifiedKFold

    by_group = {}
    for r in records:
        by_group.setdefault(r["group"], r["cls"])
    groups = sorted(by_group)
    fold = {}
    skf = StratifiedKFold(n_splits=k, shuffle=True, random_state=seed)
    for f, (_, test) in enumerate(skf.split(groups, [by_group[g] for g in groups])):
        for i in test:
            fold[groups[i]] = f
    return fold


# --------------------------------------------------------------------------- grid
def flag_cube(df: pd.DataFrame) -> np.ndarray:
    """Boolean (windows, rmssd, shannon, tp_z) flag for every grid point; windows without scores never flag."""
    r = df["rmssd_ratio"].to_numpy(float)
    s = df["shannon"].to_numpy(float)
    z = df["tp_z"].to_numpy(float)
    ok = np.isfinite(r)
    with np.errstate(invalid="ignore"):
        R = (r[:, None] >= GRID["rmssd_ratio_min"][None, :]) & ok[:, None]
        S = s[:, None] >= GRID["shannon_min"][None, :]
        Z = z[:, None] <= GRID["tp_z_max"][None, :]
    return R[:, :, None, None] & S[:, None, :, None] & Z[:, None, None, :]


def rates(cube: np.ndarray, cls: np.ndarray, rows: np.ndarray) -> dict[str, np.ndarray]:
    """Flag rate per class over `rows` for every grid point (NaN when the class has no rows)."""
    out = {}
    for c in ("A", "N", "O"):
        m = rows & (cls == c)
        out[c] = cube[m].mean(axis=0) if m.any() else np.full(cube.shape[1:], np.nan)
        out[c + "_flags"] = cube[m].sum(axis=0)
    return out


def pick(tr: dict[str, np.ndarray], max_fpr: float) -> tuple[int, int, int] | None:
    """Grid index with the highest AF sensitivity among Normal false-flag rate <= max_fpr; ties to lowest FPR."""
    sens, fpr = tr["A"], tr["N"]
    feasible = np.isfinite(sens) & (fpr <= max_fpr)
    if not feasible.any():
        return None
    key = np.where(feasible, sens * 1e6 - fpr, -np.inf)
    return tuple(int(v) for v in np.unravel_index(int(np.argmax(key)), key.shape))


def thresholds(ix: tuple[int, int, int]) -> dict:
    return {"rmssd_ratio_min": float(GRID["rmssd_ratio_min"][ix[0]]), "shannon_min": float(GRID["shannon_min"][ix[1]]),
            "tp_z_max": float(GRID["tp_z_max"][ix[2]])}


def full_flags(df: pd.DataFrame, rows: np.ndarray, th: dict, base: live.RhythmConfig) -> np.ndarray:
    """Operator flag (pattern irregular, after the relabel) at thresholds `th`, on `rows`; False elsewhere."""
    cfg = replace(base, **th)
    out = np.zeros(len(df), bool)
    for i in np.flatnonzero(rows):
        out[i] = live.label(df["rr"].iat[i], cfg)["irregular_flag"]
    return out


def score(cube: np.ndarray, cls: np.ndarray, rows: np.ndarray, ix: tuple[int, int, int], f=None, suffix: str = "") -> dict:
    f = cube[(slice(None),) + ix] if f is None else f
    out = {}
    for c in ("A", "N", "O"):
        m = rows & (cls == c)
        out[{"A": "sens_af", "N": "fpr_normal", "O": "fpr_other"}[c] + suffix] = float(f[m].mean()) if m.any() else None
    flagged = rows & f
    out["ppv" + suffix] = float((cls[flagged] == "A").mean()) if flagged.any() else None
    return out


def index_of(th: dict) -> tuple[int, int, int]:
    return tuple(int(np.argmin(np.abs(np.nan_to_num(GRID[k], posinf=1e9) - min(th[k], 1e9)))) for k in GRID)


def cross_validate(df: pd.DataFrame, fold_of: dict[str, int], k: int, max_fpr: float, min_rr: int,
                   base: live.RhythmConfig | None = None) -> dict:
    base = base or live.RhythmConfig()
    cls = df["cls"].to_numpy()
    scored = (df["n_rr"].to_numpy() >= min_rr)
    fold = df["group"].map(fold_of).to_numpy()
    cube = flag_cube(df)
    folds = []
    for f in range(k):
        test = fold == f
        ix = pick(rates(cube, cls, scored & ~test), max_fpr)
        row = {"fold": f, "n_windows": int(test.sum()),
               "coverage": {c: float(scored[test & (cls == c)].mean()) if (test & (cls == c)).any() else None
                            for c in ("A", "N", "O")}}
        if ix is None:
            row.update(thresholds=None, **{k + s: None for k in ("sens_af", "fpr_normal", "fpr_other", "ppv")
                                           for s in ("", "_full")})
        else:
            th = thresholds(ix)
            row.update(thresholds=th, **score(cube, cls, scored & test, ix),
                       **score(cube, cls, scored & test, ix, full_flags(df, scored & test, th, base), "_full"))
        folds.append(row)
    summary = {}
    for key in ("sens_af", "fpr_normal", "fpr_other", "ppv", "sens_af_full", "fpr_normal_full", "fpr_other_full",
                "ppv_full"):
        v = np.array([r[key] for r in folds if r[key] is not None], float)
        summary[key] = {"mean": float(v.mean()) if v.size else None, "sd": float(v.std(ddof=1)) if v.size > 1 else None}
    full = pick(rates(cube, cls, scored), max_fpr)
    default_ix = index_of(asdict(live.RhythmConfig()))
    return {"folds": folds, "summary": summary, "proposed": thresholds(full) if full else None,
            "proposed_all_data": score(cube, cls, scored, full) if full else None,
            "default_all_data": {"thresholds": thresholds(default_ix), **score(cube, cls, scored, default_ix)},
            "n_scored": {c: int((scored & (cls == c)).sum()) for c in ("A", "N", "O")},
            "n_windows": {c: int((cls == c).sum()) for c in ("A", "N", "O")}}


def polarity_check(records: list[dict], cfg: live.RhythmConfig, n: int = POLARITY_STRIPS, seed: int = 0) -> dict:
    """Growing-buffer calls every 1 s from 10 s on, as live; a strip flips if any call's polarity differs."""
    rng = np.random.default_rng(seed)
    pick_ = [records[i] for i in rng.choice(len(records), size=min(n, len(records)), replace=False)]
    flipped = []
    for rec in pick_:
        fs, x = rec["fs"], rec["mv"]
        seen = {live.analyse(None, x[:e], fs, cfg)["polarity"] for e in range(int(10 * fs), x.size + 1, int(fs))}
        if len(seen) > 1:
            flipped.append(rec["record"])
    return {"strips": len(pick_), "strips_with_flip": len(flipped), "flip_rate": len(flipped) / max(len(pick_), 1),
            "records": flipped}


# --------------------------------------------------------------------------- report
def _pct(v) -> str:
    return "n/a" if v is None else f"{100 * v:.1f}%"


def _ms(s: dict) -> str:
    if s["mean"] is None:
        return "n/a"
    return f"{100 * s['mean']:.1f}%" + ("" if s["sd"] is None else f" ± {100 * s['sd']:.1f}")


def report_md(res: dict) -> str:
    L = [f"# Live irregular flag: {res['source']} ({res['date']})", "",
         (f"Rule: maximise AF sensitivity subject to Normal false flags <= {100 * res['max_fpr']:.0f}% on the training "
         f"folds, ties to the lowest Normal rate; scored on the held-out fold. {res['folds']}-fold, seed 0, windows with "
         f">= {res['min_rr']} RR intervals."), ""]
    if not res["grouped"]:
        L += [("**No subject IDs:** folds are by record, so one person may sit in more than one fold; the CV figures "
              "may be optimistic."), ""]
    L += [("Window labels are inherited from the record (label noise lowers measured sensitivity). Dash's 0.1 / 0.7 "
          "defaults were fitted on 128-beat MIT-BIH segments; at about 32 RR the 16-bin entropy is biased low and "
          "the turning-point band is about ±4.5, hence the re-fit."), ""]
    for w, r in res["windows"].items():
        g = r["cv"]
        L += [f"## {w} s windows", "",
              (f"Windows (scored / all): AF {g['n_scored']['A']}/{g['n_windows']['A']}, "
              f"Normal {g['n_scored']['N']}/{g['n_windows']['N']}, Other {g['n_scored']['O']}/{g['n_windows']['O']}"), "",
              "| fold | rmssd_ratio_min | shannon_min | tp_z_max | AF sens | Normal FPR | Other FPR | PPV | coverage A/N/O |",
              "|---|---|---|---|---|---|---|---|---|"]
        for f in g["folds"]:
            t = f["thresholds"] or {}
            cov = "/".join(_pct(f["coverage"][c]) for c in ("A", "N", "O"))
            L.append(f"| {f['fold']} | {t.get('rmssd_ratio_min', '-')} | {t.get('shannon_min', '-')} | "
                     f"{t.get('tp_z_max', '-')} | {_pct(f['sens_af'])} | {_pct(f['fpr_normal'])} | "
                     f"{_pct(f['fpr_other'])} | {_pct(f['ppv'])} | {cov} |")
        s = g["summary"]
        L += [(f"| **mean ± SD** | | | | **{_ms(s['sens_af'])}** | **{_ms(s['fpr_normal'])}** | {_ms(s['fpr_other'])} | "
              f"{_ms(s['ppv'])} | |"), "",
              ("Operator flag (after the alternating / frequent-early relabel, D-048), same folds and thresholds: AF "
               f"{_ms(s['sens_af_full'])}, Normal {_ms(s['fpr_normal_full'])}, Other {_ms(s['fpr_other_full'])}, PPV "
               f"{_ms(s['ppv_full'])}."), ""]
        d = g["default_all_data"]
        L += [(f"Config defaults {d['thresholds']} on all windows: AF {_pct(d['sens_af'])}, Normal "
              f"{_pct(d['fpr_normal'])}, Other {_pct(d['fpr_other'])}."),
              f"Proposed (rule on all windows): {g['proposed']}; on all windows {g['proposed_all_data']}.",
              (f"D-048 gate, part judged on this source ({r['gate_rule']}): "
               f"**{'PASS' if r['gate'] else 'FAIL'}**"), ""]
    p = res.get("polarity")
    if p:
        L += ["## Polarity", "", (f"{p['strips_with_flip']} of {p['strips']} strips changed polarity across growing-buffer "
              f"calls ({_pct(p['flip_rate'])}): {', '.join(p['records']) or 'none'}."), ""]
    return "\n".join(L)


def proposed_yaml(res: dict, win: str) -> str:
    p = res["windows"][win]["cv"]["proposed"]
    lines = [f"# PROPOSED by tools/tune_rhythm.py on {res['source']} ({res['date']}, {win} s windows). Not applied:",
             "# copy into configs/pipeline.yaml and record a D-### before use.", "rhythm_live:"]
    if p is None:
        return "\n".join(lines + ["  # no grid point met the Normal false-flag limit"]) + "\n"
    for k, v in p.items():
        lines.append(f"  {k}: {'.inf' if np.isinf(v) else v}")
    return "\n".join(lines) + "\n"


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", choices=sorted(SOURCES), required=True)
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--win", type=float, nargs="+", default=[30.0, 60.0])
    ap.add_argument("--max-fpr", type=float, default=0.05)
    ap.add_argument("--min-sens", type=float, default=0.85, help="gate only; not used for fitting")
    ap.add_argument("--polarity-strips", type=int, default=POLARITY_STRIPS)
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args(argv)

    cfg = live.RhythmConfig()
    records = SOURCES[a.source](a.root)
    fold_of = assign_folds(records, a.folds)
    date = dt.date.today().isoformat()
    res = {"source": a.source, "date": date, "folds": a.folds, "max_fpr": a.max_fpr, "min_rr": cfg.min_rr,
           "grouped": GROUPED[a.source], "grid": {k: [float(x) for x in v] for k, v in GRID.items()},
           "n_records": {c: sum(r["cls"] == c for r in records) for c in ("A", "N", "O")}, "windows": {}}
    for w in a.win:
        df = window_scores(records, w, cfg)
        cv = cross_validate(df, fold_of, a.folds, a.max_fpr, cfg.min_rr)
        s = cv["summary"]
        # D-048: CinC labels whole records, so it judges only the Normal false flags of the operator flag;
        # AF sensitivity (>= --min-sens) is judged on a source with episode labels.
        fpr = s["fpr_normal_full"]["mean"]
        if GROUPED[a.source]:
            rule = f"operator flag: AF sens >= {a.min_sens:.0%}, Normal false flags <= {a.max_fpr:.0%}"
            gate = (s["sens_af_full"]["mean"] or 0) >= a.min_sens and fpr is not None and fpr <= a.max_fpr
        else:
            rule = f"operator flag: Normal false flags <= {a.max_fpr:.0%}; sensitivity is judged on CPSC 2021"
            gate = fpr is not None and fpr <= a.max_fpr
        res["windows"][f"{w:g}"] = {"cv": cv, "gate": bool(gate), "gate_rule": rule}
    if a.polarity_strips > 0:
        res["polarity"] = polarity_check(records, cfg, a.polarity_strips)
    out = a.out or ROOT / "work" / "rhythm" / a.source / date
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps(res, indent=1, default=lambda o: None if o is None else str(o)))
    (out / "results.md").write_text(report_md(res))
    (out / "proposed_rhythm_live.yaml").write_text(proposed_yaml(res, f"{a.win[0]:g}"))
    print(report_md(res))
    print(f"\nwritten to {out}")
    return res


if __name__ == "__main__":
    main()
