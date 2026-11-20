#!/usr/bin/env python3
"""Five full stellar-mass simulations with scaled disc mass and size."""

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
OLD = HERE / "experiments/stellar_mass_grid_mdisc_scaled_v1"
ROOT = HERE / "experiments/stellar_mass_grid_m2_rd1_mdotm2_v4"
RUNNER = HERE / "run_model_student_v2.py"

STARS = (0.3, 0.4, 0.5, 0.6, 0.7)
BASE_RSTAR = 2.5


def decimal_tag(value, decimals=5):
    return (
        f"{value:.{decimals}f}"
        .rstrip("0").rstrip(".")
        .replace(".", "p")
    )


def is_finished(output_dir):
    files = sorted(output_dir.glob("*.h5"))
    if not files:
        return False

    if len(files) != 1:
        raise RuntimeError(
            f"Unexpected HDF5 files in {output_dir}: {files}"
        )

    import h5py
    import numpy as np

    with h5py.File(files[0], "r") as f:
        good = (
            "time_snap" in f
            and len(f["time_snap"]) >= 9
            and np.isclose(
                float(f["time_snap"][-1]),
                3.0, atol=1e-6
            )
            and "R" in f
            and len(f["R"]) == 1000
        )

    if not good:
        raise RuntimeError(
            f"Partial output exists. Refusing to overwrite {files[0]}"
        )

    return True


def prepare():
    ROOT.mkdir(parents=True, exist_ok=True)
    rows = []
    jobs = []

    for m in STARS:
        star_tag = f"{m:.2f}".replace(".", "p")

        matches = list(
            OLD.glob(f"mstar{star_tag}_*/config.json")
        )

        if len(matches) != 1:
            raise RuntimeError(
                f"Expected one old config for {m} Msun: {matches}"
            )

        c = json.loads(matches[0].read_text())

        assert abs(float(c["star"]["M"]) - m) < 1e-10
        assert c["chemistry"]["on"] is False
        assert c["planets"]["include_planets"] is False
        assert c["planetesimal"]["active"] is True

        rstar = float(c["star"]["R"])

        # Michael's provisional scaling prescription
        mdisc = 0.1 * m**2
        rd = 50.0 * m
        rmin = (
            0.1
            * (rstar / BASE_RSTAR)**(7.0 / 12.0)
            * m**(1.0 / 7.0)
        )
        rmax = 20.0 * rd

        tag = (
            f"mstar{star_tag}"
            f"_mdisc{decimal_tag(mdisc)}"
            f"_rd{decimal_tag(rd)}"
            f"_rin{decimal_tag(rmin)}"
        )

        d = ROOT / tag

        for sub in ("output", "figures", "logs"):
            (d / sub).mkdir(parents=True, exist_ok=True)

        c["grid"].update(
            rmin=rmin,
            rmax=rmax,
            nr=1000
        )

        c["disc"].update(
            M=mdisc,
            Rd=rd,
            Mdot=1e-8*m**2
        )

        c["simulation"].update(
            run_name=f"agepro_v4_mdotm2_{tag}",
            t_initial=0,
            t_final=3000000.0,
            t_interval=[
                0, 0.001, 0.01, 0.1, 0.2,
                0.5, 1.0, 2.0, 3.0
            ],
            output_dir=str((d / "output").resolve()),
            figure_dir=str((d / "figures").resolve())
        )

        assert 0 < rmin < rd < rmax
        assert abs(rmax / rd - 20) < 1e-10
        assert abs(mdisc / (0.1 * m**2) - 1) < 1e-10

        config_path = d / "config.json"
        serialized = json.dumps(c, indent=2) + "\n"

        if (
            config_path.exists()
            and config_path.read_text() != serialized
        ):
            raise RuntimeError(
                f"Existing config differs: {config_path}"
            )

        config_path.write_text(serialized)

        rows.append(dict(
            tag=tag,
            Mstar=m,
            Rstar=rstar,
            Teff=c["star"]["T_eff"],
            Mdisc=mdisc,
            Rd_AU=rd,
            rmin_AU=rmin,
            rmax_AU=rmax,
            Mdot=1e-8*m**2,
            config=str(config_path.resolve())
        ))

        jobs.append((tag, d, config_path))

    with (ROOT / "manifest.csv").open("w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=list(rows[0])
        )
        writer.writeheader()
        writer.writerows(rows)

    print("\nNEW STELLAR-MASS GRID", flush=True)

    for row in rows:
        print(
            f"Mstar={row['Mstar']:.1f} "
            f"Mdisc={row['Mdisc']:.3f} "
            f"Rd={row['Rd_AU']:g} "
            f"rmin={row['rmin_AU']:.5f} "
            f"rmax={row['rmax_AU']:g}",
            flush=True
        )

    return jobs


def run(jobs):
    if not RUNNER.exists():
        raise FileNotFoundError(RUNNER)

    active = []
    failed = []

    # Start all five simulations before waiting.
    for tag, d, config in jobs:
        if is_finished(d / "output"):
            print("SKIP complete:", tag, flush=True)
            continue

        logs = d / "logs"
        so = (logs / "stdout.log").open("w")
        se = (logs / "stderr.log").open("w")

        command = [
            sys.executable,
            "-u",
            str(RUNNER),
            "--config",
            str(config.resolve()),
            "--output_dir",
            str((d / "output").resolve())
        ]

        try:
            p = subprocess.Popen(
                command,
                cwd=HERE,
                stdout=so,
                stderr=se,
                stdin=subprocess.DEVNULL,
                start_new_session=True
            )
        except Exception:
            so.close()
            se.close()
            raise

        (logs / "status.txt").write_text(
            f"RUNNING pid={p.pid}\n"
        )

        active.append((tag, d, p, so, se))

        print(f"START {tag} PID={p.pid}", flush=True)

    # Validate each completed HDF5 output.
    for tag, d, p, so, se in active:
        rc = p.wait()

        so.close()
        se.close()

        try:
            ok = (
                rc == 0
                and is_finished(d / "output")
            )
        except Exception as exc:
            print(
                f"Validation error for {tag}: {exc}",
                flush=True
            )
            ok = False

        status = "DONE" if ok else f"FAILED exit={rc}"

        (d / "logs/status.txt").write_text(
            status + "\n"
        )

        print(status, tag, flush=True)

        if not ok:
            failed.append(tag)

    if failed:
        raise SystemExit(
            "Failed runs: " + ", ".join(failed)
        )

    print(
        "\nAll launched jobs completed and validated.",
        flush=True
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--prepare-only", action="store_true"
    )
    args = parser.parse_args()

    jobs = prepare()

    if not args.prepare_only:
        run(jobs)
