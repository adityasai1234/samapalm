"""Networked start/stop trigger for the recording Pi (operator drives it from the phone).

The SamaPalm app and the Pi record the same palm at the same time. Until now the operator started
each device by hand; this service lets the phone start and stop the Pi capture over the hotspot, so one
button on the phone coordinates both streams. It does NOT replace the optical LED/buzzer marker: fine
alignment is still done post-hoc from the marker (CONTRACTS 3.4, D-036). The trigger only removes the
two-handed start and the "did the Pi actually record?" uncertainty.

Transport is plain HTTP on the hotspot LAN, guarded by a shared token header (``X-Sama-Token``). One
capture runs at a time. The service shells out to ``python -m palmppg.capture.capture_pi`` exactly as the
operator would on the command line, so every preflight gate (free space, clock-sync row) still applies and
a refusal comes straight back to the phone.

Endpoints:
  GET  /health            liveness, no auth
  GET  /status            current session state (auth)
  POST /start   {json}    begin a capture (auth); 409 if one is already running
  POST /stop              finalise the running capture early (auth); the clip is written up to the stop

/start body (JSON): ``study_id`` (required) and either ``out_dir`` or ``participant_id`` (composed under
``study_root``). Optional: ``clip_id``, ``operator``, ``dept``, ``stream``, ``video_seconds``, ``simulate``,
``overwrite``, ``config``, and the gate overrides ``min_free_gb``/``clock_log``/``today``/``seed`` that
capture_pi.py already exposes for bench use.

Run it (no sudo needed):
    python -m palmppg.capture.trigger_server --host 0.0.0.0 --port 8787 --token <shared-secret>
    # or set SAMA_TRIGGER_TOKEN in the environment instead of --token
"""
from __future__ import annotations

import argparse
import json
import os
import secrets
import shutil
import signal
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

APP_VERSION = "trigger_server/0.1.0"

# capture_pi.py CLI flags the phone may override. Kept to the ones capture_pi already documents for bench
# use, so the network surface never grows past the command line an operator could already type.
OVERRIDE_FLAGS: dict[str, str] = {
    "min_free_gb": "--min-free-gb",
    "clock_log": "--clock-log",
    "today": "--today",
    "seed": "--seed",
}
DEFAULT_STUDY_ROOT = "/data/study"


def compose_out_dir(params: dict, study_root: str) -> str:
    """The pi/ directory for this clip: explicit ``out_dir`` wins, else composed from ``participant_id``."""
    if params.get("out_dir"):
        return str(params["out_dir"])
    pid = params.get("participant_id")
    if not pid:
        raise ValueError("start needs either out_dir or participant_id")
    study_id = params.get("study_id")
    if not study_id:
        raise ValueError("start needs study_id")
    return str(Path(study_root) / str(study_id) / "participants" / str(pid) / "pi")


def build_capture_argv(python_exe: str, params: dict, out_dir: str) -> list[str]:
    """Translate a /start body into the capture_pi.py argv. Pure, so it is unit-tested directly."""
    if not params.get("study_id"):
        raise ValueError("start needs study_id")
    argv = [python_exe, "-m", "palmppg.capture.capture_pi",
            "--study-id", str(params["study_id"]), "--out-dir", out_dir]
    if params.get("config"):
        argv += ["--config", str(params["config"])]
    argv += ["--clip-id", str(params.get("clip_id", "clip1"))]
    if params.get("operator"):
        argv += ["--operator", str(params["operator"])]
    if params.get("dept"):
        argv += ["--dept", str(params["dept"])]
    if params.get("stream"):
        argv += ["--stream", str(params["stream"])]
    if params.get("video_seconds") is not None:
        argv += ["--video-seconds", str(params["video_seconds"])]
    if params.get("simulate"):
        argv += ["--simulate"]
    if params.get("overwrite"):
        argv += ["--overwrite"]
    for key, flag in OVERRIDE_FLAGS.items():
        if params.get(key) is not None:
            argv += [flag, str(params[key])]
    return argv


class CaptureSession:
    """Owns at most one capture_pi subprocess. All public methods are safe to call from handler threads."""

    def __init__(self, python_exe: str, study_root: str, argv_builder=build_capture_argv):
        self.python_exe = python_exe
        self.study_root = study_root
        self.argv_builder = argv_builder  # seam: tests inject a stub capture command
        self._lock = threading.Lock()
        self._proc: subprocess.Popen | None = None
        self._info: dict = {}

    def _running(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    def start(self, params: dict) -> dict:
        with self._lock:
            if self._running():
                raise RuntimeError("a capture is already running; stop it first")
            if not params.get("study_id"):
                raise ValueError("start needs study_id")
            out_dir = compose_out_dir(params, self.study_root)
            Path(out_dir).mkdir(parents=True, exist_ok=True)
            argv = self.argv_builder(self.python_exe, params, out_dir)
            log_path = Path(out_dir) / f"{params.get('clip_id', 'clip1')}_trigger.log"
            logf = open(log_path, "w", encoding="utf-8")
            # New session so stop can signal the whole process group, not just the shell.
            proc = subprocess.Popen(argv, stdout=logf, stderr=subprocess.STDOUT,
                                    start_new_session=True, cwd=str(_repo_root()))
            self._proc = proc
            self._logf = logf
            self._info = {
                "clip_id": params.get("clip_id", "clip1"),
                "study_id": params.get("study_id"),
                "out_dir": out_dir,
                "log": str(log_path),
                "argv": argv,
                "pid": proc.pid,
                "started_wall_ns": time.time_ns(),
                "started_ref_ns": _boottime_ns(),
                "simulate": bool(params.get("simulate")),
            }
            return {"ok": True, **{k: self._info[k] for k in ("clip_id", "study_id", "out_dir", "pid")}}

    def stop(self, timeout_s: float = 20.0) -> dict:
        with self._lock:
            if self._proc is None:
                raise RuntimeError("no capture has been started")
            proc = self._proc
            if proc.poll() is None:
                # SIGTERM reaches capture_pi's handler, which breaks the loop and finalises the clip.
                _signal_group(proc, signal.SIGTERM)
                deadline = time.monotonic() + timeout_s
                while proc.poll() is None and time.monotonic() < deadline:
                    time.sleep(0.1)
                if proc.poll() is None:
                    _signal_group(proc, signal.SIGKILL)
                    proc.wait(timeout=5)
            return self._finish_locked()

    def _finish_locked(self) -> dict:
        proc = self._proc
        rc = proc.poll() if proc is not None else None
        try:
            self._logf.flush(); self._logf.close()
        except Exception:
            pass
        result = _parse_result(self._info.get("log")) if self._info else None
        out = {"ok": rc == 0, "returncode": rc, "result": result, **self._info}
        self._proc = None
        return out

    def status(self) -> dict:
        with self._lock:
            running = self._running()
            if self._proc is not None and not running:
                # The capture ended on its own (reached video_seconds, or a preflight refusal).
                finished = self._finish_locked()
                finished["state"] = "finished"
                finished["free_gb"] = _free_gb(self.study_root)
                return finished
            state = "recording" if running else "idle"
            base = {"state": state, "free_gb": _free_gb(self.study_root), "app_ver": APP_VERSION}
            if running:
                base.update({k: self._info[k] for k in ("clip_id", "study_id", "out_dir", "pid", "started_ref_ns")})
                base["elapsed_s"] = (time.time_ns() - self._info["started_wall_ns"]) / 1e9
            return base


# --------------------------------------------------------------------------- helpers
def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _boottime_ns() -> int:
    # The study reference clock (CONTRACTS 3.2). Linux-only; absent on dev machines.
    clk = getattr(time, "CLOCK_BOOTTIME", None)
    return time.clock_gettime_ns(clk) if clk is not None else time.monotonic_ns()


def _free_gb(path: str) -> float | None:
    try:
        target = path if os.path.isdir(path) else os.path.dirname(path) or "/"
        return round(shutil.disk_usage(target).free / 1e9, 3)
    except Exception:
        return None


def _signal_group(proc: subprocess.Popen, sig: int) -> None:
    try:
        os.killpg(os.getpgid(proc.pid), sig)
    except Exception:
        try:
            proc.send_signal(sig)
        except Exception:
            pass


def _parse_result(log_path: str | None) -> dict | None:
    """capture_pi prints one JSON summary line on success; return the last JSON object in the log."""
    if not log_path or not os.path.exists(log_path):
        return None
    found = None
    try:
        for line in open(log_path, encoding="utf-8"):
            line = line.strip()
            if line.startswith("{") and line.endswith("}"):
                try:
                    found = json.loads(line)
                except Exception:
                    continue
    except Exception:
        return None
    return found


# --------------------------------------------------------------------------- HTTP handler
def make_handler(token: str, session: CaptureSession):
    class Handler(BaseHTTPRequestHandler):
        server_version = APP_VERSION
        protocol_version = "HTTP/1.1"

        def _send(self, code: int, payload: dict) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _authed(self) -> bool:
            return secrets.compare_digest(self.headers.get("X-Sama-Token", ""), token)

        def _read_json(self) -> dict:
            n = int(self.headers.get("Content-Length", 0) or 0)
            if n <= 0:
                return {}
            return json.loads(self.rfile.read(n).decode("utf-8") or "{}")

        def do_GET(self):  # noqa: N802
            if self.path == "/health":
                return self._send(200, {"ok": True, "app_ver": APP_VERSION})
            if not self._authed():
                return self._send(401, {"ok": False, "error": "bad or missing X-Sama-Token"})
            if self.path == "/status":
                return self._send(200, session.status())
            return self._send(404, {"ok": False, "error": "not found"})

        def do_POST(self):  # noqa: N802
            if not self._authed():
                return self._send(401, {"ok": False, "error": "bad or missing X-Sama-Token"})
            try:
                body = self._read_json()
            except Exception as exc:
                return self._send(400, {"ok": False, "error": f"bad json: {exc}"})
            try:
                if self.path == "/start":
                    return self._send(200, session.start(body))
                if self.path == "/stop":
                    return self._send(200, session.stop(float(body.get("timeout_s", 20.0))))
            except RuntimeError as exc:
                return self._send(409, {"ok": False, "error": str(exc)})
            except ValueError as exc:
                return self._send(400, {"ok": False, "error": str(exc)})
            except Exception as exc:  # noqa: BLE001
                return self._send(500, {"ok": False, "error": str(exc)})
            return self._send(404, {"ok": False, "error": "not found"})

        def log_message(self, fmt, *args):  # keep the console quiet; capture logs are per-clip
            pass

    return Handler


def serve(host: str, port: int, token: str, python_exe: str, study_root: str) -> None:
    session = CaptureSession(python_exe, study_root)
    httpd = ThreadingHTTPServer((host, port), make_handler(token, session))
    print(f"{APP_VERSION} listening on {host}:{port}  study_root={study_root}  token={'set' if token else 'NONE'}",
          flush=True)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()


def cli(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="SamaPalm Pi start/stop trigger service")
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8787)
    ap.add_argument("--token", default=os.environ.get("SAMA_TRIGGER_TOKEN", ""))
    ap.add_argument("--study-root", default=os.environ.get("SAMA_STUDY_ROOT", DEFAULT_STUDY_ROOT))
    ap.add_argument("--python", default=sys.executable, help="interpreter used to run capture_pi")
    args = ap.parse_args(argv)
    token = args.token
    if not token:
        token = secrets.token_urlsafe(16)
        print(f"no token given; generated one: {token}", flush=True)
    serve(args.host, args.port, token, args.python, args.study_root)
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(cli())
