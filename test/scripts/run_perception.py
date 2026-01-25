#!/usr/bin/env python3
"""Launch perception stack as child processes.

Starts:
- uav_detect.py
- ugv_detect.py
- multiview_triangulation.py
Optionally:
- ugv_viewpoint_orbit.py
- uav_follow_ugv.py

Use env vars to toggle or pass CLI flags.
"""
import os
import sys
import time
import signal
import subprocess
from pathlib import Path

from common import env_default


def as_bool(v, default=False):
    if v is None:
        return default
    return str(v).lower() in ("1", "true", "yes", "y", "on")


def main():
    base = Path(__file__).resolve().parent

    run_uav = as_bool(env_default("PERCEPT_RUN_UAV", "true"))
    run_ugv = as_bool(env_default("PERCEPT_RUN_UGV", "true"))
    run_tri = as_bool(env_default("PERCEPT_RUN_TRI", "true"))
    run_orbit = as_bool(env_default("PERCEPT_RUN_ORBIT", "false"))
    run_follow = as_bool(env_default("PERCEPT_RUN_FOLLOW", "false"))

    procs = []

    def spawn(script):
        p = subprocess.Popen([sys.executable, str(base / script)])
        procs.append(p)

    if run_uav:
        spawn("uav_detect.py")
    if run_ugv:
        spawn("ugv_detect.py")
    if run_tri:
        spawn("multiview_triangulation.py")
    if run_orbit:
        spawn("ugv_viewpoint_orbit.py")
    if run_follow:
        spawn("uav_follow_ugv.py")

    def shutdown(signum, frame):
        for p in procs:
            try:
                p.terminate()
            except Exception:
                pass
        for p in procs:
            try:
                p.wait(timeout=2)
            except Exception:
                pass
        sys.exit(0)

    signal.signal(signal.SIGINT, shutdown)
    signal.signal(signal.SIGTERM, shutdown)

    try:
        while True:
            time.sleep(0.5)
            # exit if any child exits
            for p in procs:
                if p.poll() is not None:
                    shutdown(None, None)
    except KeyboardInterrupt:
        shutdown(None, None)


if __name__ == "__main__":
    main()
