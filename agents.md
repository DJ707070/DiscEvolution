# DiscEvolution research instructions

## Project purpose

This is astrophysics research code for studying the evolution of solids in
protoplanetary disks.

The current project focuses on:

- gas-disk evolution
- dust and pebble growth and radial drift
- planetesimal formation
- solid-mass accounting
- synthetic millimetre observations
- observable dust masses
- comparison with observed protoplanetary disks

The user is currently working primarily with:
- `example/StartHere/run_model_student_v2.py`
- project-specific JSON configurations in `example/StartHere/config/`
- HDF5 simulation outputs
- analysis and plotting scripts in `example/StartHere/`

## Environment

- Development environment: WSL2 Ubuntu
- Repository root: `~/research/DiscEvolution`
- Python virtual environment: `.venv`
- Expected Python interpreter:
  `~/research/DiscEvolution/.venv/bin/python`
- Student simulations are normally launched from:
  `example/StartHere/`

Do not introduce Windows Python paths into the project.

## Scientific-code principles

This is research software.

- Never silently change a physical assumption.
- Never silently change an equation, unit convention, parameter value,
  boundary condition, or numerical prescription.
- When changing physics code, first explain:
  1. what physical quantity is being changed,
  2. which equation or model it corresponds to,
  3. which files/functions are involved,
  4. what numerical consequences are expected.
- If the physical intent is ambiguous, say so instead of guessing.
- Prefer minimal changes over broad refactors.
- Do not rewrite unrelated code while fixing one problem.
- When asked only to explain, inspect, trace, or diagnose code, do not edit
  files unless explicitly asked.

## Important units and conventions

Be especially careful with units.

- Radius and grid coordinates are generally in AU.
- Surface densities are generally in g cm^-2.
- Temperatures are in K.
- Disk masses in configuration files are usually in Msun.
- Planet core and envelope masses may be in Mearth.
- Time inside the code uses the DiscEvolution code-time convention and
  must not automatically be interpreted as seconds or years.
- Do not mix SI and cgs constants silently.
- When integrating radial surface densities, remember that R is in AU and
  surface density is in cgs.

## Disk transport parameters

Distinguish carefully between:
- total transport parameter `alpha`
- turbulent / viscous `alpha_SS`
- wind-strength parameter `psi_DW`

In the current wind setup:

`alpha_SS = alpha / (1 + psi_DW)`

Do not treat `alpha` and `alpha_SS` as interchangeable.

## Dust and solids

The code uses a two-population dust model:
- small dust
- larger pebble population

Important output quantities include:
- `Sigma_G`
- `Sigma_dust`
- `Sigma_pebbles`
- `Sigma_planetesimals`
- `St_pebbles`
- `T`
- `R`
- `time_snap`

In v2 output, representative pebble size may need to be reconstructed from
`St_pebbles` using the Epstein-regime relation rather than read directly.

Do not assume planetesimals, dust, and pebbles are interchangeable solid
reservoirs.

## Current baseline configuration

The current project baseline generally uses:
- planetesimals ON
- planets OFF
- chemistry OFF
- 1000 radial cells for production runs
- 3 Myr production duration

Reference configurations should never be overwritten.

Create a new configuration file for each new experiment.

## Simulation workflow

Before a production run:

1. Create a copied configuration with a descriptive name.
2. Run a reduced smoke test.
3. Confirm the output file completes successfully.
4. Inspect important HDF5 datasets for:
   - expected shapes
   - finite values
   - sensible ranges
   - absence of unexpected negative surface densities
5. Only then launch the full production run.

Do not conclude that a simulation is physically correct merely because it
finishes without an exception.

## HDF5 output

Preserve established HDF5 dataset names unless explicitly changing the
output format.

Before modifying output-writing code, inspect existing plotting and analysis
scripts that depend on those names.

Do not rename datasets casually.

## Opacity and synthetic observations

Distinguish between:

1. thermal opacity used by the EOS, and
2. monochromatic dust opacity used to generate synthetic observations.

`Zhu2012` is used for disk thermal structure.

The existing `Tazzari2016` class is useful as an example of tabulated
opacity interpolation, but should not automatically be assumed to provide
the monochromatic opacity required for synthetic 1.3 mm and 9 mm
observations.

The observable-dust calculation will eventually require quantities such as:

- maximum grain size / representative pebble size
- dust surface density
- temperature
- monochromatic opacity kappa_nu(a_max)
- optical depth
- Planck function
- integrated flux
- inferred observational dust mass

Do not implement observational opacity assumptions without checking the
relevant project equations and source papers.

## Python and numerical conventions

- Prefer `numpy.trapezoid` rather than deprecated `numpy.trapz`.
- Use NumPy operations where the existing code already does so.
- Avoid unnecessary abstractions in short research-analysis scripts.
- Keep plotting scripts readable and explicit.
- Do not add defensive machinery unless it serves a real failure mode.
- Preserve the existing code style unless there is a good reason to change
  it.

## Git workflow

Before substantial work:
- inspect `git status`
- use a task-specific branch when appropriate

After AI-assisted edits:
1. inspect the Git diff,
2. understand every changed line,
3. run the smallest relevant test,
4. stage only intended files,
5. make a small focused commit.

Do not:
- commit HDF5 output files
- commit generated PNG figures
- commit run logs
- commit temporary output directories
- force-push shared history without explicit instruction

## AI behavior

Act as a research programming assistant, not as an autonomous scientist.

When investigating:
- trace actual code paths
- cite filenames and functions
- distinguish observed code behavior from inference

When debugging:
- explain the cause before proposing a fix
- prefer the smallest fix
- do not mask symptoms with arbitrary numerical thresholds

When implementing:
- inspect relevant existing code first
- propose the approach before large changes
- explain physics-facing changes
- show the diff afterward
- state any remaining uncertainty

When analyzing scientific results:
- distinguish directly calculated quantities from stored output quantities
- do not infer physical causation from correlation alone
- do not call residual mass "lost" unless the loss channel has been verified