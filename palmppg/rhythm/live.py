"""Stateless beat-interval irregularity on a lead-I ECG buffer, the same call live and offline.

`analyse(ecg_t_ns, ecg_mv, fs, cfg)` is a pure function of the buffer: live, the caller keeps the last
`cfg.buffer_s` seconds and calls it every second; offline, it is called on the saved phone ECG. Nothing is
carried between calls, so live equals offline whenever both see the same buffer.

* Gaps arrive as NaN (`ecg/run.py::read_phone_ecg` already masks the app's zero-filled BLE holes; a live
  caller masks them the same way). Beats are detected on each finite stretch, so no interval spans a gap.
* Polarity is decided once per call from the first clean 10 s of the buffer, band-passed on its own so the
  decision does not move as the buffer grows (the band-pass is zero-phase over the whole input). Every beat
  in the buffer is then put on that sign.
* Irregularity is the Dash et al. (2009) triple from `quality/onsite.py::_irregularity`, with the
  turning-point test as a tunable z-limit (1.96 reproduces the onsite flag). Thresholds are PROVISIONAL.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np

from palmppg.beats.pat import local_median_deviation
from palmppg.quality import onsite


@dataclass(frozen=True)
class RhythmConfig:
    """PROVISIONAL (D-048). Dash thresholds from 5-fold CV on CinC 2017; tp_z_max 1.96 reproduces the onsite flag."""
    rmssd_ratio_min: float = 0.1            # Dash et al. 2009 (fitted on 128-beat segments)
    shannon_min: float = 0.7
    tp_z_max: float = 2.58                  # turning points: |n_tp - mean| / sd under randomness (CinC CV)
    min_rr: int = 32
    # relabel (D-048, PROVISIONAL; no paper or measurement fixes these values)
    early_frac: float = 0.8                 # early interval: < this x its local median ...
    # ... followed by one over its local median (compensatory)
    min_early_pairs: int = 3                # flag on and this many early pairs: remove them and re-score the rest
    min_rest_rr: int = 16                   # re-score only with this many intervals left (tuning target)
    alternating_ratio: float = 0.8          # short / long below this ...
    alternating_pairs: int = 6              # ... for this many consecutive pairs: alternating
    polarity_window_s: float = 10.0
    polarity_min_beats: int = 8
    min_stretch_s: float = 2.0              # finite stretches shorter than this give no beats
    flat_ptp_mv: float = 0.05               # as EcgQualityConfig: a 1 s window below this is flat


def tp_z(tpr: float, n: int) -> float:
    """z of the turning-point count of `n` intervals against its mean (2n-4)/3 and SD sqrt((16n-29)/90)."""
    n_tp = round(tpr * (n - 2))
    return abs(n_tp - (2.0 * n - 4.0) / 3.0) / math.sqrt((16.0 * n - 29.0) / 90.0)


def irregular_flag(scores: dict, cfg: RhythmConfig) -> bool:
    """Dash triple, AND-combined as in `onsite._ecg_analyse`, with the turning-point limit as a z."""
    if scores.get("rmssd_ratio") is None:
        return False
    return bool(scores["rmssd_ratio"] >= cfg.rmssd_ratio_min and scores["tp_z"] <= cfg.tp_z_max
                and scores["shannon"] >= cfg.shannon_min)


def _stretches(x: np.ndarray, min_len: int) -> list[tuple[int, int]]:
    """[start, stop) of each run of finite samples at least `min_len` long."""
    ok = np.concatenate([[0], np.isfinite(x).astype(np.int8), [0]])
    edges = np.flatnonzero(np.diff(ok))
    return [(int(a), int(b)) for a, b in zip(edges[::2], edges[1::2], strict=True) if b - a >= min_len]


def _flat(x: np.ndarray, fs: float, ptp_mv: float) -> bool:
    w = onsite._rhu(fs)
    nw = x.size // w
    seg = x[:nw * w].reshape(nw, w)
    return bool(nw == 0 or np.any(seg.max(axis=1) - seg.min(axis=1) < ptp_mv))


def _polarity(x: np.ndarray, spans: list[tuple[int, int]], fs: float, cfg: RhythmConfig) -> tuple[bool, str]:
    """(inverted, how): from the first clean `polarity_window_s` of the buffer, else from the longest stretch."""
    w, step = round(cfg.polarity_window_s * fs), round(fs)
    for a, b in spans:
        for s in range(a, b - w + 1, step):
            seg = x[s:s + w]
            if _flat(seg, fs, cfg.flat_ptp_mv):
                continue
            r, inv = onsite._detect_on_filtered(onsite.ecg_bandpass(seg, fs), fs, with_polarity=True)
            if r.size >= cfg.polarity_min_beats:
                return bool(inv), "first_clean_window"
    if not spans:
        return False, "none"
    a, b = max(spans, key=lambda s: s[1] - s[0])
    return bool(onsite._detect_on_filtered(onsite.ecg_bandpass(x[a:b], fs), fs, with_polarity=True)[1]), "longest_stretch"


def _snap(y: np.ndarray, fs: float, r: np.ndarray, inverted: bool) -> np.ndarray:
    """Move each R to the extreme of the given sign within +/-75 ms, de-duplicate within 250 ms, drop edge beats.

    `ponytail:` mirrors onsite._refine with the sign fixed; fold into onsite.py at the Kotlin round (editing it
    now forces fixture regeneration).
    """
    n = y.size
    rw, refr = onsite._rhu(0.075 * fs), onsite._rhu(0.25 * fs)
    sy = -y if inverted else y
    moved = []
    for q in r:
        lo = max(0, int(q) - rw)
        moved.append(lo + int(np.argmax(sy[lo:min(n, int(q) + rw + 1)])))
    out: list[int] = []
    for p in sorted(moved):
        if out and p - out[-1] < refr:
            if sy[p] > sy[out[-1]]:
                out[-1] = p
        else:
            out.append(p)
    return np.asarray([p for p in out if rw <= p <= n - 1 - rw], dtype=np.int64)


def beats(ecg_mv, fs: float, cfg: RhythmConfig = RhythmConfig()) -> dict:
    """R-peak sample indices per finite stretch, on the buffer's single polarity, and the intervals (s)."""
    x = np.asarray(ecg_mv, dtype=float)
    spans = _stretches(x, round(cfg.min_stretch_s * fs))
    inverted, how = _polarity(x, spans, fs, cfg)
    peaks, rr = [], []
    for a, b in spans:
        y = onsite.ecg_bandpass(x[a:b], fs)
        r, inv = onsite._detect_on_filtered(y, fs, with_polarity=True)
        if inv != inverted:
            r = _snap(y, fs, r, inverted)
        peaks.append(r + a)
        rr.append(np.diff(r) / fs)                 # within the stretch only: no interval spans a gap
    cat = (lambda v, dt: np.concatenate(v) if v else np.zeros(0, dt))
    return {"r_idx": cat(peaks, np.int64), "rr_s": cat(rr, float), "inverted": inverted, "polarity_from": how,
            "n_stretches": len(spans)}


def analyse(ecg_t_ns, ecg_mv, fs: float, cfg: RhythmConfig = RhythmConfig()) -> dict:
    """Heart rate and the irregular flag of one buffer. Pure: same input, same output; no state between calls."""
    b = beats(ecg_mv, fs, cfg)
    rr = b["rr_s"]
    t0 = None if ecg_t_ns is None or len(ecg_t_ns) == 0 else int(ecg_t_ns[0])
    out = {"buffer_start_ns": t0, "n_rr": int(rr.size), "hr_bpm": 60.0 / float(np.median(rr)) if rr.size else None,
           "polarity": "inverted" if b["inverted"] else "upright", "polarity_from": b["polarity_from"]}
    out.update(label(rr, cfg))
    out["config"] = asdict(cfg)
    return out


def scores(rr: np.ndarray) -> dict:
    """Dash scores of an interval series (s), with the turning-point count as a z."""
    rmssd_ratio, tpr, shannon, _tp_random = onsite._irregularity(rr)
    return {"rmssd_ratio": rmssd_ratio, "tpr": tpr, "tp_z": tp_z(tpr, rr.size), "shannon": shannon}


def alternating(rr: np.ndarray, cfg: RhythmConfig) -> bool:
    """A run of `alternating_pairs` consecutive (short, long) pairs with short/long < `alternating_ratio`."""
    for s in (0, 1):
        pairs = rr[s:s + 2 * ((rr.size - s) // 2)].reshape(-1, 2)
        run = 0
        for short, long_ in pairs:
            run = run + 1 if short < cfg.alternating_ratio * long_ else 0
            if run >= cfg.alternating_pairs:
                return True
    return False


def early_pairs(rr: np.ndarray, cfg: RhythmConfig) -> list[int]:
    """Index i of each (early, compensatory) pair: rr[i] < early_frac x local median, rr[i+1] > its local median."""
    dev = local_median_deviation(rr)
    out, i = [], 0
    while i < rr.size - 1:
        if dev[i] < cfg.early_frac - 1.0 and dev[i + 1] > 0:
            out.append(i)
            i += 2
        else:
            i += 1
    return out


def label(rr: np.ndarray, cfg: RhythmConfig = RhythmConfig()) -> dict:
    """Pattern of one interval series (RHYTHM_PLAN Step 1.2-1.4): insufficient_beats, alternating, regular,
    irregular or frequent_early, plus the raw Dash scores. `irregular_flag` is the operator flag (pattern
    irregular); `dash_flag` is the bare Dash triple before the relabel."""
    rr = np.asarray(rr, dtype=float)
    out = {"rmssd_ratio": None, "tpr": None, "tp_z": None, "shannon": None, "dash_flag": False,
           "early_pairs": None, "pattern": "insufficient_beats"}
    if rr.size < cfg.min_rr:
        out["irregular_flag"] = False
        return out
    out.update(scores(rr))
    out["dash_flag"] = irregular_flag(out, cfg)
    if alternating(rr, cfg):
        out["pattern"] = "alternating"
    elif not out["dash_flag"]:
        out["pattern"] = "regular"
    else:
        out["pattern"] = "irregular"
        pairs = early_pairs(rr, cfg)
        out["early_pairs"] = len(pairs)
        if len(pairs) >= cfg.min_early_pairs:
            keep = np.ones(rr.size, bool)
            for i in pairs:
                keep[i:i + 2] = False
            rest = rr[keep]
            if rest.size >= cfg.min_rest_rr and not irregular_flag(scores(rest), cfg):
                out["pattern"] = "frequent_early"
    out["irregular_flag"] = out["pattern"] == "irregular"
    return out
