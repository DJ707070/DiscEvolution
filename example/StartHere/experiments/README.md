# Stellar-mass experiments

## Grid A: Fixed initial disc mass
Directory: stellar_mass_grid_full_v1/

Stellar masses: 0.3, 0.4, 0.5, 0.6, 0.7 Msun
Initial disc mass: 0.1 Msun for every star

## Grid B: Scaled initial disc mass
Directory: stellar_mass_grid_mdisc_scaled_v1/

Stellar masses: 0.3, 0.4, 0.5, 0.6, 0.7 Msun
Initial disc masses: 0.03, 0.04, 0.05, 0.06, 0.07 Msun

Disc-to-star mass ratio: 0.1

## Shared settings
Evolution: 3 Myr
Radial grid: 1000 cells
Initial characteristic radius: 50 AU
Target initial Mdot: 1e-8 Msun/yr
Winds: psi_DW = 0.01

Chemistry: OFF
Planets: OFF
Planetesimal formation: ON

The initial turbulent alpha is solved by the disc initialization.
It is not necessarily equal to the disc.alpha JSON value.

## Observational postprocessing
Physical emission: DSHARP/Birnstiel opacity
Opacity table upper-size treatment: cap amax at 100 cm
Fixed observer opacity normalization: 0.973209 cm2/g at 1.3 mm
Fixed observer beta: 1.969134
Fixed observer temperature: 20 K

The observer opacity calibration comes from the solar-mass
baseline and is held fixed across all five stellar masses.

## Version control
Git tracks model code, scripts, configurations, and manifests.
Generated HDF5 files, logs, and bulk figures are local outputs.
