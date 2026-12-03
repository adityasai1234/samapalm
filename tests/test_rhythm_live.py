"""palmppg/rhythm/live.py and tools/tune_rhythm.py on simulated strips (no torch, no public data)."""
import numpy as np
import scipy.io

import tools.tune_rhythm as tune
from palmppg.quality import onsite
from palmppg.rhythm import live
from palmppg.synth.ecg_synth import ecg_waveform

FS = 300.0
ONSITE = live.RhythmConfig(tp_z_max=1.96)          # the onsite.py flag, before the CinC re-fit


def _r_times(kind: str, dur: float, rng) -> np.ndarray:
    t, out, k = 0.4, [], 0
    while t < dur - 0.6:
        out.append(t)
        if kind == "sinus":
            ibi = 0.8 + 0.04 * np.sin(2 * np.pi * 0.25 * t) + rng.normal(0, 0.01)
        elif kind == "af":
            ibi = float(np.clip(rng.lognormal(np.log(0.7), 0.22), 0.35, 1.4))
        else:                                       # sinus with an early beat about every 7th beat
            ibi = 0.8 + rng.normal(0, 0.01)
            if k % 7 == 3:
                ibi *= 0.6
            elif k % 7 == 4:
                ibi *= 1.4
        t += ibi
        k += 1
    return np.asarray(out)


def strip(kind: str, dur: float = 60.0, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    t = np.arange(int(dur * FS)) / FS
    return ecg_waveform(t, _r_times(kind, dur, rng), rng, p_wave=kind != "af")


def test_default_flag_matches_onsite_flag():
    for kind, seed in (("sinus", 1), ("af", 2), ("ectopy", 3)):
        mv = strip(kind, seed=seed)
        m, _irr, _ = onsite._ecg_analyse(mv, FS, onsite.EcgQualityConfig())
        a = live.analyse(None, mv, FS, ONSITE)
        assert a["n_rr"] >= 32
        assert a["dash_flag"] == bool(m["irregular_flag"]), kind
    assert live.analyse(None, strip("af", seed=2), FS)["irregular_flag"]
    assert not live.analyse(None, strip("sinus", seed=1), FS)["irregular_flag"]


def test_tp_z_reproduces_the_fixed_turning_point_test():
    rng = np.random.default_rng(5)
    for _ in range(200):
        rr = rng.lognormal(np.log(0.8), rng.uniform(0.01, 0.3), size=int(rng.integers(32, 90)))
        _, tpr, _, tp_random = onsite._irregularity(rr)
        assert (live.tp_z(tpr, rr.size) <= 1.96) == tp_random


def test_analyse_is_stateless_and_polarity_holds_on_a_growing_buffer():
    mv = strip("af", dur=40.0, seed=4)
    mv[int(12 * FS):] *= -1.0                       # inverted from 12 s: a per-call whole-buffer decision flips
    ends = range(int(10 * FS), mv.size + 1, int(FS))
    old = {onsite._detect_on_filtered(onsite.ecg_bandpass(mv[:e], FS), FS, with_polarity=True)[1] for e in ends}
    assert old == {False, True}                     # the strip really does trip the old rule
    assert live.analyse(None, mv, FS) == live.analyse(None, mv, FS)
    seen = {live.analyse(None, mv[:e], FS)["polarity"] for e in range(int(10 * FS), mv.size + 1, int(FS))}
    assert len(seen) == 1
    assert live.analyse(None, mv, FS)["polarity_from"] == "first_clean_window"


def test_no_interval_spans_a_gap():
    mv = strip("sinus", dur=60.0, seed=6)
    mv[int(20 * FS):int(23 * FS)] = np.nan
    b = live.beats(mv, FS)
    assert b["n_stretches"] == 2
    assert b["rr_s"].max() < 1.2


def test_tuner_runs_end_to_end_on_a_tiny_cinc_folder(tmp_path):
    root = tmp_path / "cinc"
    (root / "training2017").mkdir(parents=True)
    rows = []
    for i, (kind, cls) in enumerate([("sinus", "N"), ("sinus", "N"), ("af", "A"), ("af", "A"),
                                     ("ectopy", "O"), ("ectopy", "O"), ("sinus", "~")]):
        rec = f"A{i:05d}"
        scipy.io.savemat(root / "training2017" / f"{rec}.mat", {"val": np.round(strip(kind, 35.0, i) * 1000)[None, :]})
        rows.append(f"{rec},{cls}")
    (root / "REFERENCE-v3.csv").write_text("\n".join(rows) + "\n")
    res = tune.main(["--source", "cinc2017", "--root", str(root), "--folds", "2", "--win", "30",
                     "--polarity-strips", "2", "--out", str(tmp_path / "out")])
    assert res["n_records"] == {"A": 2, "N": 2, "O": 2}          # the noisy class is dropped
    cv = res["windows"]["30"]["cv"]
    assert len(cv["folds"]) == 2 and cv["n_windows"] == {"A": 2, "N": 2, "O": 2}
    for f in ("results.json", "results.md", "proposed_rhythm_live.yaml"):
        assert (tmp_path / "out" / f).is_file()
    assert "No subject IDs" in (tmp_path / "out" / "results.md").read_text()


# --------------------------------------------------------------------------- relabel (D-048)
LOOSE = live.RhythmConfig(rmssd_ratio_min=0.05, shannon_min=0.3, tp_z_max=float("inf"))


def _sinus_with_early(n=48, at=(5, 14, 23, 33, 41), seed=0):
    rr = 0.8 + np.random.default_rng(seed).normal(0, 0.01, n)
    for i in at:
        rr[i], rr[i + 1] = 0.5, 1.1                  # early beat then compensatory pause
    return rr


def test_af_intervals_stay_irregular_after_the_re_score():
    for seed in range(10):
        rr = np.clip(np.random.default_rng(seed).lognormal(np.log(0.7), 0.22, 60), 0.35, 1.4)
        lab = live.label(rr)
        assert lab["early_pairs"] >= 3                  # the relabel branch really runs on AF
        assert lab["pattern"] == "irregular" and lab["irregular_flag"], seed


def test_frequent_early_beats_are_relabelled_not_flagged():
    lab = live.label(_sinus_with_early(), LOOSE)
    assert lab["dash_flag"] and lab["early_pairs"] == 5
    assert lab["pattern"] == "frequent_early" and not lab["irregular_flag"]


def test_too_few_intervals_left_keeps_the_flag():
    lab = live.label(_sinus_with_early(), live.RhythmConfig(**{**LOOSE.__dict__, "min_rest_rr": 1000}))
    assert lab["pattern"] == "irregular"


def test_bigeminy_is_alternating_and_never_flagged():
    rr = np.tile([0.55, 1.05], 20) + np.random.default_rng(3).normal(0, 0.01, 40)
    lab = live.label(rr, LOOSE)
    assert lab["pattern"] == "alternating" and not lab["irregular_flag"]


def test_short_series_is_insufficient():
    assert live.label(np.full(31, 0.8))["pattern"] == "insufficient_beats"
