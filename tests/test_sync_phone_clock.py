"""ECG on the reference clock through the phone clock (D-047): BLE Kardia samples and camera frames share the
phone's CLOCK_BOOTTIME, the PTS bridge ties container PTS to those frame stamps, and the LED/beep phone map does
the rest. Built on the fully simulated sets of test_sync_timeline."""
import numpy as np
import pytest

from palmppg.ingest.sync import build_timeline, sync_feature_row
from palmppg.ingest.timestamps import pts_to_sensor_offset
from tests.test_sync_timeline import FPS, make_set

S0 = 9_000_000_000_000          # phone CLOCK_BOOTTIME of the first captured frame
PRE_ROLL = 5                    # frames captured before the encoder wrote its first one
LATENCY = 0.025                 # true BLE transport delay of the ECG stamps
DROPPED = [200, 201, 650, 1200]  # encoder drops: captured (frames.csv) but absent from the mp4


def _phone_ecg(s, latency=LATENCY):
    """frames.csv stamps and the ECG t0 stamp a real phone would write for set `s`."""
    t_ph = np.asarray(s["phone_pts"], dtype=float)
    captures = np.concatenate([t_ph[0] - np.arange(PRE_ROLL, 0, -1) / FPS, t_ph])
    sensor_ns = S0 + np.round((captures - captures[0]) * 1e9).astype(np.int64)
    tr = s["truth"]
    pts_ecg0 = (tr["ecg_offset"] - tr["phone_offset"]) / (1 + tr["phone_drift"])   # phone time of ECG sample 0
    ecg_t0_ns = S0 + round((pts_ecg0 - captures[0] + latency) * 1e9)
    pts = {i: float(t) for i, t in enumerate(t_ph) if i not in DROPPED}
    return {"ecg_t0_ns": ecg_t0_ns, "sensor_ts_ns": sensor_ns}, pts


def _run(cfg, s, phone_ecg, pts, art=True):
    if not art:
        s["ecg"]["artefact_t_ecg_s"] = None
    meta = {"exposure_ns": round(0.9 / FPS * 1e9), "fps_nominal": FPS, "capture_mode": "simultaneous"}
    return build_timeline("x", "clip1", s["pi_meta"], s["pts"], s["events"], s["led_pi"], s["led_phone"], pts,
                          s["audio"], s["thumb"], s["ecg"], s["ppg"], cfg, "simultaneous", phone_meta=meta,
                          phone_ecg=phone_ecg)


def test_bridge_matches_by_time_through_drops_and_pre_roll():
    gen = np.random.default_rng(0)
    pts = np.arange(1800) / 30.0 + gen.uniform(-5e-4, 5e-4, 1800)
    sensor = np.concatenate([pts[0] - np.arange(5, 0, -1) / 30.0, pts])
    sensor_ns = 7_000_000_000 + np.round((sensor - sensor[0]) * 1e9).astype(np.int64)
    b = pts_to_sensor_offset(np.delete(pts, [10, 11, 900]), sensor_ns)
    assert b["accepted"] and b["match_frac"] == 1.0
    assert b["offset_s"] == pytest.approx(5 / 30.0 - pts[0], abs=1e-6)     # sensor_s = pts_s + offset
    bad = pts_to_sensor_offset(pts * 1.01, sensor_ns)      # a PTS clock that is not the sensor clock
    assert not bad["accepted"]


def test_phone_clock_map_grades_fine_and_measures_ble_latency(cfg):
    s = make_set(cfg, seed=51)
    pe, pts = _phone_ecg(s)
    tl, rep = _run(cfg, s, pe, pts)
    e = tl.maps["ecg"]
    assert e.method == "phone_clock" and rep["grade"] == "fine"
    pv = tl.maps["phone_video"]
    # exact composition of the fitted phone map (default config subtracts no latency) ...
    c = (pe["ecg_t0_ns"] - pe["sensor_ts_ns"][0]) / 1e9
    bridge = PRE_ROLL / FPS - s["phone_pts"][0]
    assert e.offset_s == pytest.approx((c - bridge) * (1 + pv.drift) + pv.offset_s, abs=1e-5)
    # ... which is the true ECG offset, late by the BLE delay, within the phone map's error
    assert abs(e.offset_s - (s["truth"]["ecg_offset"] + LATENCY)) < 0.006
    # the independent artefact anchor recovers the delay to within its half-frame resolution
    assert rep["ecg"]["ble_latency_estimate_s"] == pytest.approx(LATENCY, abs=0.5 / FPS + 0.006)
    assert "ble_latency_outside_tolerance" not in rep["flags"]
    assert sync_feature_row(rep)["sync__ecg_ble_latency_estimate_s"] == rep["ecg"]["ble_latency_estimate_s"]
    # with the bench-measured delay configured, the map lands on the truth
    tl2, _ = _run(cfg.with_overrides({"sync": {"ble_ecg": {"latency_s": LATENCY}}}), make_set(cfg, seed=51), pe, pts)
    assert abs(tl2.maps["ecg"].offset_s - s["truth"]["ecg_offset"]) < 0.006


def test_phone_clock_needs_no_thumb_artefact(cfg):
    s = make_set(cfg, seed=52)
    pe, pts = _phone_ecg(s)
    tl, rep = _run(cfg, s, pe, pts, art=False)
    assert tl.maps["ecg"].method == "phone_clock" and rep["grade"] == "fine"
    assert rep["ecg"]["ble_latency_estimate_s"] is None


def test_rejected_bridge_falls_back_to_existing_anchors(cfg):
    s = make_set(cfg, seed=53)
    pe, pts = _phone_ecg(s)
    pe["sensor_ts_ns"] = pe["sensor_ts_ns"][::3]          # stamps that do not line up with the PTS
    tl, rep = _run(cfg, s, pe, pts)
    assert tl.maps["ecg"].method == "artefact_lift"
    assert "phone_clock_bridge_rejected" in rep["flags"] and not rep["ecg"]["phone_clock"]["used"]


def test_without_phone_ecg_report_is_unchanged(cfg):
    s1, s2 = make_set(cfg, seed=54), make_set(cfg, seed=54)
    _, pts = _phone_ecg(s1)
    _, a = _run(cfg, s1, None, pts)
    _, b = _run(cfg, s2, None, pts)
    assert a == b and a["ecg"]["phone_clock"] is None and a["offsets"]["ecg"]["method"] == "artefact_lift"
