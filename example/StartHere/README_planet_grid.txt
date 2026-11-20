DiscEvolution: 5 STAR x 20 SI EMBRYO FULL-PHYSICS GRID

Put these four *.py files in:
  ~/research/DiscEvolution/example/StartHere/

From WSL:
  cd ~/research/DiscEvolution/example/StartHere
  source ../../.venv/bin/activate
  python prepare_fullphysics_planet_grid.py
  nohup python -u launch_fullphysics_planet_grid.py --workers 2 > experiments/stellar_mass_grid_mdotm2_fullphysics_planets20/grid_launcher.log 2>&1 < /dev/null &
  disown

To check status (does not read live HDF5):
  python status_fullphysics_planet_grid.py
  tail -n 30 experiments/stellar_mass_grid_mdotm2_fullphysics_planets20/grid_launcher.log

CAUTION:
- Generates 5 fresh independent runs, full 3 Myr, 1000 radial cells.
- Does not overwrite your old v4 disc simulations.
- All major physics channels enabled including chemistry and embryo stirring.
- New chemistry-enabled runs are NOT strictly identical controls for old chemistry-off discs.
- Exactly 20 SI embryo SEED LOCATIONS requested per disc. The source runner implants
  an SI embryo only after local planetesimals are present. Check inserted counts.
- Embryo stirring can couple planets indirectly through the planetesimal disc.
- Planet accretion rates do not directly remove their material from shared disc.
- This is NOT a checkpointing/restartable integrator. Incomplete outputs are preserved.
- If an initial config causes a numerical error, launcher stops launching new models.
