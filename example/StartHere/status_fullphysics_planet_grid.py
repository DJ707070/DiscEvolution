#!/usr/bin/env python3
"""Print progress without reading HDF5 files open by a writer."""
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE / 'experiments/stellar_mass_grid_mdotm2_fullphysics_planets20'

runs = sorted(ROOT.glob('mstar*/config.json'))
if not runs:
    print('Grid not prepared yet. Run prepare_fullphysics_planet_grid.py')
for p in runs:
    d = p.parent
    print('\n' + '='*62)
    print(d.name)
    status = d / 'status.txt'
    print(status.read_text().strip() if status.exists() else 'NOT STARTED')
    log = d / 'console.log'
    if log.exists():
        lines = log.read_text(errors='replace').splitlines()
        useful = [x for x in lines if 'Nstep ' in x or 'Running model.' in x or 'Wrote ' in x]
        for ln in useful[-2:]:
            print(ln[-180:])
        if status.exists() and 'FAILED' in status.read_text():
            print('Last log lines:')
            for ln in lines[-6:]:
                print(ln[-180:])
