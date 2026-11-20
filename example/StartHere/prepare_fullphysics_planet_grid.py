#!/usr/bin/env python3
"""Prepare five 3-Myr stellar-disc models with 20 SI embryo locations.

Run from example/StartHere after unzipping this bundle there.
Source configs from the finished mass-scaled-accretion experiment are required.
This script NEVER changes those source configurations or outputs.
"""
from __future__ import annotations

from pathlib import Path
import copy
import csv
import json
import math

HERE = Path(__file__).resolve().parent
SOURCE = HERE / "experiments/stellar_mass_grid_m2_rd1_mdotm2_v4"
ROOT = HERE / "experiments/stellar_mass_grid_mdotm2_fullphysics_planets20"

# 20 initial locations, in AU. All within the domains of the five models.
RADII = [
    0.2, 0.3, 0.4, 0.5, 0.6,
    0.7, 1.0, 1.5, 2.0, 3.0,
    4.0, 5.0, 6.0, 7.0, 10.0,
    12.0, 15.0, 20.0, 25.0, 30.0,
]
STARS = (0.3, 0.4, 0.5, 0.6, 0.7)


def near(x, y, rel=5e-6):
    return math.isclose(float(x), float(y), rel_tol=rel, abs_tol=1e-12)


def save_unchanged(path: Path, payload: dict) -> None:
    """Write a config only if absent; refuse conflicting existing configs."""
    if path.exists():
        if json.loads(path.read_text()) != payload:
            raise RuntimeError(
                f"Conflicting existing configuration: {path}\n"
                "Not overwriting. Compare or archive it manually."
            )
        print(f"Verified existing: {path.relative_to(HERE)}")
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, indent=2) + "\n")
        print(f"Created: {path.relative_to(HERE)}")


def main() -> None:
    if not SOURCE.is_dir():
        raise SystemExit(f"Missing completed mass-scaled-accretion grid: {SOURCE}")

    cfg_paths = sorted(SOURCE.glob("mstar*/config.json"))
    if len(cfg_paths) != 5:
        raise SystemExit(
            f"Expected exactly five source configs in {SOURCE}; found {len(cfg_paths)}."
        )

    records = []
    for m in STARS:
        label = f"mstar{m:.2f}".replace(".", "p")
        matches = [p for p in cfg_paths if p.parent.name.startswith(label + "_")]
        if len(matches) != 1:
            raise RuntimeError(f"Expected one source config for {m} Msun: {matches}")

        original = json.loads(matches[0].read_text())
        assert near(original["star"]["M"], m), (m, original["star"])
        assert near(original["disc"]["M"], 0.1*m*m), m
        assert near(original["disc"]["Rd"], 50*m), m
        assert near(original["disc"]["Mdot"], 1e-8*m*m), m
        assert int(original["grid"]["nr"]) == 1000
        assert near(original["simulation"]["t_final"], 3e6)
        snaps = list(original["simulation"]["t_interval"])
        assert any(near(v, 0) for v in snaps)
        assert any(near(v, 3) for v in snaps), snaps
        assert all(original["grid"]["rmin"] < r < original["grid"]["rmax"] for r in RADII)

        # Keep all stellar, disc, grid, wind and dust parameters from v4.
        cfg = copy.deepcopy(original)
        cfg["simulation"]["run_name"] = f"fullphysics_20SI_mstar{label[5:]}_3Myr"

        # Enable all major physical modules and channels in the provided runner.
        cfg["transport"].update({
            "gas_transport": True, "radial_drift": True,
            "diffusion": True, "van_leer": True,
        })
        cfg["dust_growth"].update({"feedback": True, "settling": True})
        cfg["winds"]["on"] = True
        cfg["chemistry"].update({"on": True, "chem_model": "Equilibrium"})
        cfg["planetesimal"].update({
            "active": True,
            "drag": True,
            "VS_embryo": True,
            "VS_pltsml": True,
            "DF": True,
        })
        cfg["planets"].update({
            "include_planets": True,
            "planet_model": "Bitsch2015Model",
            "rho_core": 5.5,
            "Rp": RADII.copy(),
            "Mp": ["SI"] * len(RADII),
            "implant_time": [0] * len(RADII),
            "f_plt": 400,
            "pb_gas_f": 0.05,
            "migrate": True,
            "pebble_accretion": True,
            "gas_accretion": True,
            "planetesimal_accretion_migrate": True,
            "planetesimal_accretion_insitu": True,
        })

        run = ROOT / matches[0].parent.name
        cfg["simulation"]["output_dir"] = str((run / "output").resolve())
        cfg["simulation"]["figure_dir"] = str((run / "figures").resolve())
        save_unchanged(run / "config.json", cfg)

        records.append({
            "Mstar_Msun": m,
            "Mdisc_Msun": cfg["disc"]["M"],
            "Rd_AU": cfg["disc"]["Rd"],
            "Mdot0_Msun_per_yr": cfg["disc"]["Mdot"],
            "Rstar_Rsun": cfg["star"]["R"],
            "Teff_K": cfg["star"]["T_eff"],
            "nr": cfg["grid"]["nr"],
            "t_final_yr": cfg["simulation"]["t_final"],
            "n_seed_locations": len(RADII),
            "run_directory": str(run.relative_to(HERE)),
        })

    ROOT.mkdir(parents=True, exist_ok=True)
    manifest = ROOT / "manifest.csv"
    if not manifest.exists():
        with manifest.open("w", newline="") as f:
            writer = csv.DictWriter(f, records[0].keys())
            writer.writeheader()
            writer.writerows(records)

    print("\nPrepared 5 x 20 SI-seed locations, 1000 radial cells, 3 Myr.")
    print("Pebble/planetesimal/gas accretion, migration, winds, chemistry,")
    print("dust drift/growth, planetesimal dynamics, embryo stirring: ON")
    print(f"New grid: {ROOT}")
    print("Note: SI embryos are inserted only where planetesimals appear.")
    print("Number of inserted embryos is checked after each simulation.")


if __name__ == "__main__":
    main()
