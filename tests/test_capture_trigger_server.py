"""Tests for the Pi start/stop trigger service (palmppg.capture.trigger_server).

The pure argv/out_dir builders are checked directly. The HTTP state machine and the subprocess
lifecycle (start -> status recording -> stop -> finalise, natural finish, auth, single-session lock)
are checked against a stub capture command, so they do not depend on the Linux-only CLOCK_BOOTTIME that
the real capture_pi needs. A separate test runs the real capture_pi via --simulate, skipped where that
clock is absent (dev machines).
"""
from __future__ import annotations

import json
import os
import signal
import sys
import threading
import time
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

import pytest

from palmppg.capture import trigger_server as ts

TOKEN = "test-token-123"


# --------------------------------------------------------------------------- pure builders
def test_build_capture_argv_required_and_optional():
    argv = ts.build_capture_argv("py", {"study_id": "S1", "clip_id": "clip1", "operator": "AR",
                                         "video_seconds": 5, "simulate": True, "min_free_gb": 0}, "/out")
    assert argv[:3] == ["py", "-m", "palmppg.capture.capture_pi"]
    assert "--study-id" in argv and argv[argv.index("--study-id") + 1] == "S1"
    assert argv[argv.index("--out-dir") + 1] == "/out"
    assert argv[argv.index("--video-seconds") + 1] == "5"
    assert "--simulate" in argv
    assert argv[argv.index("--min-free-gb") + 1] == "0"


def test_build_capture_argv_needs_study_id():
    with pytest.raises(ValueError):
        ts.build_capture_argv("py", {"clip_id": "clip1"}, "/out")


def test_compose_out_dir_precedence_and_composition():
    assert ts.compose_out_dir({"out_dir": "/explicit"}, "/data/study") == "/explicit"
    got = ts.compose_out_dir({"study_id": "S1", "participant_id": "P7"}, "/data/study")
    assert got == str(Path("/data/study") / "S1" / "participants" / "P7" / "pi")
    with pytest.raises(ValueError):
        ts.compose_out_dir({"study_id": "S1"}, "/data/study")


# --------------------------------------------------------------------------- HTTP harness
def _stub_builder(script_path: str):
    """Return an argv_builder that runs our stub instead of capture_pi."""
    def build(python_exe, params, out_dir):
        argv = [python_exe, script_path, out_dir, params.get("clip_id", "clip1"),
                str(params.get("run_s", 30))]
        return argv
    return build


STUB = r'''
import json, os, signal, sys, time
out_dir, clip, run_s = sys.argv[1], sys.argv[2], float(sys.argv[3])
os.makedirs(out_dir, exist_ok=True)
open(os.path.join(out_dir, clip + ".raw"), "wb").write(b"\0" * 16)
stop = {"v": False}
signal.signal(signal.SIGTERM, lambda *a: stop.__setitem__("v", True))
t0 = time.monotonic()
n = 0
while time.monotonic() - t0 < run_s and not stop["v"]:
    time.sleep(0.02); n += 1
print(json.dumps({"clip_id": clip, "n_frames_written": n, "out_dir": out_dir, "stopped_early": stop["v"]}))
sys.exit(0)
'''


class _Server:
    def __init__(self, tmp_path, run_builder):
        self.session = ts.CaptureSession(sys.executable, str(tmp_path), argv_builder=run_builder)
        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), ts.make_handler(TOKEN, self.session))
        self.port = self.httpd.server_address[1]
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.thread.start()

    def close(self):
        self.httpd.shutdown(); self.httpd.server_close()

    def req(self, method, path, body=None, token=TOKEN):
        data = None if body is None else json.dumps(body).encode()
        r = urllib.request.Request(f"http://127.0.0.1:{self.port}{path}", data=data, method=method)
        if token is not None:
            r.add_header("X-Sama-Token", token)
        if data is not None:
            r.add_header("Content-Type", "application/json")
        try:
            with urllib.request.urlopen(r, timeout=10) as resp:
                return resp.status, json.loads(resp.read().decode())
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read().decode())


@pytest.fixture
def server(tmp_path):
    script = tmp_path / "stub_capture.py"
    script.write_text(STUB)
    srv = _Server(tmp_path, _stub_builder(str(script)))
    yield srv
    srv.close()


def test_health_needs_no_auth(server):
    code, body = server.req("GET", "/health", token=None)
    assert code == 200 and body["ok"] is True


def test_status_requires_token(server):
    code, body = server.req("GET", "/status", token="wrong")
    assert code == 401 and body["ok"] is False


def test_start_status_stop_lifecycle(server, tmp_path):
    code, body = server.req("POST", "/start", {"study_id": "S1", "out_dir": str(tmp_path / "p1" / "pi"),
                                               "clip_id": "clip1", "run_s": 30})
    assert code == 200 and body["ok"] is True and body["pid"] > 0

    time.sleep(0.3)
    code, st = server.req("GET", "/status")
    assert code == 200 and st["state"] == "recording" and st["clip_id"] == "clip1"
    assert st["elapsed_s"] >= 0 and "started_ref_ns" in st

    code, stopped = server.req("POST", "/stop")
    assert code == 200 and stopped["ok"] is True and stopped["returncode"] == 0
    assert stopped["result"]["stopped_early"] is True             # SIGTERM reached the stub
    assert (tmp_path / "p1" / "pi" / "clip1.raw").exists()

    code, st = server.req("GET", "/status")
    assert st["state"] == "idle"


def test_single_session_lock(server, tmp_path):
    code, _ = server.req("POST", "/start", {"study_id": "S1", "out_dir": str(tmp_path / "a"), "run_s": 30})
    assert code == 200
    code, body = server.req("POST", "/start", {"study_id": "S1", "out_dir": str(tmp_path / "b"), "run_s": 30})
    assert code == 409 and "already running" in body["error"]
    server.req("POST", "/stop")


def test_natural_finish_reports_result(server, tmp_path):
    code, _ = server.req("POST", "/start", {"study_id": "S1", "out_dir": str(tmp_path / "c" / "pi"),
                                            "clip_id": "clip1", "run_s": 0.2})
    assert code == 200
    time.sleep(0.8)
    code, st = server.req("GET", "/status")
    assert code == 200 and st["state"] == "finished" and st["returncode"] == 0
    assert st["result"]["stopped_early"] is False and st["result"]["n_frames_written"] >= 1


def test_start_missing_study_id_is_400(server):
    code, body = server.req("POST", "/start", {"out_dir": "/tmp/x"})
    assert code == 400 and body["ok"] is False


# --------------------------------------------------------------------------- real capture_pi (Linux only)
@pytest.mark.skipif(not hasattr(time, "CLOCK_BOOTTIME"),
                    reason="capture_pi needs CLOCK_BOOTTIME (Linux); dev machines lack it")
def test_real_capture_pi_via_trigger(tmp_path):
    # Clock-sync row for today so the preflight passes; min_free_gb=0 for the tmp volume.
    clock = tmp_path / "clock_sync_log.csv"
    today = time.strftime("%Y-%m-%d", time.gmtime())
    clock.write_text("date,time_utc,device,offset_ms_vs_phone,method,operator\n"
                     f"{today},00:00:00,pi_unit_01,0.0,chronyd_makestep,AR\n")
    session = ts.CaptureSession(sys.executable, str(tmp_path))
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), ts.make_handler(TOKEN, session))
    port = httpd.server_address[1]
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    try:
        out = str(tmp_path / "p1" / "pi")
        req = urllib.request.Request(f"http://127.0.0.1:{port}/start", method="POST",
                                     data=json.dumps({"study_id": "SWHT-PP-003-0001", "out_dir": out,
                                                      "simulate": True, "video_seconds": 3,
                                                      "min_free_gb": 0, "clock_log": str(clock),
                                                      "today": today}).encode())
        req.add_header("X-Sama-Token", TOKEN); req.add_header("Content-Type", "application/json")
        with urllib.request.urlopen(req, timeout=15) as r:
            assert json.loads(r.read().decode())["ok"] is True
        time.sleep(5)
        s = urllib.request.Request(f"http://127.0.0.1:{port}/status")
        s.add_header("X-Sama-Token", TOKEN)
        with urllib.request.urlopen(s, timeout=10) as r:
            st = json.loads(r.read().decode())
        assert st["state"] == "finished" and st["returncode"] == 0
        assert (Path(out) / "clip1.raw").exists() and (Path(out) / "clip1_meta.json").exists()
    finally:
        httpd.shutdown(); httpd.server_close()
