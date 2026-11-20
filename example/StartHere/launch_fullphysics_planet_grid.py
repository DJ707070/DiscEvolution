#!/usr/bin/env python3
"""Safely run the five prepared full-physics discs with limited concurrency.

No overwriting completed/incomplete HDF5 results. Writes per-star logs/status.
Does not read a live HDF5 file; checks it only after its process exits.
"""
from __future__ import annotations

from pathlib import Path
import argparse
import json
import os
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
GRID = HERE / "experiments/stellar_mass_grid_mdotm2_fullphysics_planets20"
RUNNER = HERE / "run_model_student_fullphysics_grid.py"


def expected_output(cfg):
    p = cfg["simulation"]
    d = cfg["disc"]
    w = cfg["winds"]
    return (
        f"{p['run_name']}_psi{w['psi_DW']}_Mdot{d['Mdot']:.1e}"
        f"_M{d['M']:.1e}_Rd{d['Rd']:.1e}.h5"
    )


def final_check(file: Path, expected_planets=20, expected_myr=3.0):
    import h5py
    import numpy as np

    if not file.is_file():
        return False, "HDF5 output missing"
    try:
        with h5py.File(file, "r") as f:
            complete = bool(f.attrs.get("complete", False))
            ts = f["time_snap"][:]
            last = float(ts[-1]) if len(ts) else float("nan")
            nplanets = len(f["Mcs"].keys()) if "Mcs" in f else 0
            ngrid = len(f["R"]) if "R" in f else -1
            fulltime = bool(np.isclose(last, expected_myr, atol=1e-5))
            if complete and fulltime and ngrid == 1000:
                warning = "" if nplanets == expected_planets else f" WARNING: {nplanets}/{expected_planets} SI embryos inserted"
                return True, f"DONE: 3 Myr, 1000 cells, {nplanets} planets" + warning
            return False, f"INCOMPLETE: complete={complete}, final_time={last}, planets={nplanets}, cells={ngrid}"
    except Exception as e:
        return False, f"Output unreadable: {type(e).__name__}: {e}"


def status(run, message):
    (run / "status.txt").write_text(message + "\n")
    print(f"[{run.name}] {message}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=2, help="Maximum simultaneous runs (default: 2)")
    args = ap.parse_args()
    if args.workers < 1 or args.workers > 5:
        ap.error("workers must be in 1..5")
    if not RUNNER.is_file():
        raise SystemExit(f"Missing runner: {RUNNER}")
    confs = sorted(GRID.glob("mstar*/config.json"))
    if len(confs) != 5:
        raise SystemExit(f"Expected 5 new configs under {GRID}; found {len(confs)}")

    # Prevent launching the same grid twice.
    import fcntl
    lock_path = GRID / "launcher.lock"
    lockfile = lock_path.open("w")
    try:
        fcntl.flock(lockfile, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit("This planet-grid launcher is already running. Check grid_launcher.log")
    lockfile.write(f"PID {os.getpid()}\n")
    lockfile.flush()

    pending = []
    failed = []
    for path in confs:
        cfg = json.loads(path.read_text())
        run = path.parent
        outfile = run / "output" / expected_output(cfg)
        if outfile.exists():
            ok, msg = final_check(outfile)
            if ok:
                status(run, "ALREADY " + msg)
            else:
                status(run, "BLOCKED: " + msg + ". Will not overwrite; archive incomplete file manually to rerun.")
                failed.append(run.name)
        else:
            pending.append((path, run, outfile))

    active = {}
    abort_new = False
    print(f"Queued {len(pending)} new runs. Concurrency={args.workers}", flush=True)
    while pending or active:
        while pending and len(active) < args.workers and not abort_new:
            config, run, outfile = pending.pop(0)
            (run / "output").mkdir(parents=True, exist_ok=True)
            logf = (run / "console.log").open("w")
            cmd = [sys.executable, "-u", str(RUNNER), "--config", str(config),
                   "--output_dir", str(run / "output")]
            proc = subprocess.Popen(cmd, cwd=HERE, stdout=logf,
                                    stderr=subprocess.STDOUT,
                                    env={**os.environ, "MPLBACKEND": "Agg", "PYTHONUNBUFFERED": "1"})
            logf.close()
            active[proc.pid] = (proc, run, outfile)
            status(run, f"RUNNING pid={proc.pid}")

        for pid, (proc, run, outfile) in list(active.items()):
            rc = proc.poll()
            if rc is None:
                continue
            del active[pid]
            ok, msg = final_check(outfile)
            if rc == 0 and ok:
                status(run, msg)
            else:
                status(run, f"FAILED exit={rc}. {msg}. See console.log")
                failed.append(run.name)
                abort_new = True  # Don't launch remaining stars after a failure.

        if not active and abort_new:
            break
        if active:
            time.sleep(5)

    if failed:
        print("\nGrid requires attention:", ", ".join(failed), flush=True)
        if pending:
            print(f"{len(pending)} runs not launched after failure.", flush=True)
        return 1
    print("\nAll five grid runs completed and checked.", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
