#!/usr/bin/env bash
# DiscEvolution v2: full 3-Myr stellar-mass sweep, five jobs in parallel.
# Put beside run_model_student_v2.py in example/StartHere/.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BASE="$SCRIPT_DIR/config/DiscConfig_Sachdeva_v2_psi0p01.json"
RUNNER="$SCRIPT_DIR/run_model_student_v2.py"
ROOT="$SCRIPT_DIR/experiments/stellar_mass_grid_mdisc_scaled_v1"
NPROC=5

# Stellar inputs: M_star [Msun], R_star [Rsun], Teff [K].
# Approximate BHAC15 2-Myr values; frozen through each run (SimpleStar).
STAR_GRID=(
  "0.30 1.24 3428 0.03"
  "0.40 1.37 3606 0.04"
  "0.50 1.48 3763 0.05"
  "0.60 1.57 3907 0.06"
  "0.70 1.66 4034 0.07"
)

# Other sweep dimensions currently each contain ONE value: exactly 5 runs.
# --M in the original script meant DISC mass, not stellar mass.
PSI_VALUES=(0.01)
MDOT_VALUES=(1e-8)
# Disc mass is assigned per star in STAR_GRID.
RD_VALUES=(50)

[[ -f "$BASE" && -f "$RUNNER" ]] || { echo "Missing v2 runner or baseline config" >&2; exit 1; }
mkdir -p "$ROOT"

# Verify HDF5 content; the v2 'complete' flag alone is not reliable.
validate_h5() {
  python3 - "$1" <<'PY'
import glob, sys, h5py, numpy as np
files = glob.glob(sys.argv[1] + '/*.h5')
if len(files) != 1:
    sys.exit('Expected exactly one HDF5 file, found ' + str(len(files)))
with h5py.File(files[0], 'r') as f:
    if not bool(f.attrs.get('complete', False)):
        sys.exit('Missing complete flag')
    t, r = f['time_snap'][:], f['R'][:]
    if len(r) != 1000 or len(t) < 2 or abs(float(t[-1]) - 3.) > 1e-5:
        sys.exit('Incomplete run: expected 1000 cells and final time 3 Myr')
    for name in ('Sigma_G', 'Sigma_dust', 'Sigma_pebbles',
                 'Sigma_planetesimals', 'T', 'St_pebbles'):
        a = f[name][:]
        if a.shape != (len(t), len(r)) or not np.all(np.isfinite(a)):
            sys.exit('Invalid dataset: ' + name)
    if np.any(f['T'][:] <= 0):
        sys.exit('Nonpositive temperatures')
print('Verified:', files[0])
PY
}

run_one() {
  local tag="$1" cfg="$2" out="$3" logs="$4"
  echo "[$(date +%T)] START $tag"
  if python3 "$RUNNER" --config "$cfg" --output_dir "$out" \
      > "$logs/stdout.log" 2> "$logs/stderr.log"; then
    if validate_h5 "$out" > "$logs/validation.log" 2>&1; then
      echo "PASS" > "$logs/status.txt"
      echo "[$(date +%T)] PASS $tag"
    else
      echo "FAIL validation" > "$logs/status.txt"
      echo "[$(date +%T)] FAIL validation $tag (see logs/validation.log)" >&2
      return 1
    fi
  else
    echo "FAIL runner" > "$logs/status.txt"
    echo "[$(date +%T)] FAIL runner $tag (see logs/stderr.log)" >&2
    return 1
  fi
}

pids=()
tags=()
failed=0
manifest="$ROOT/manifest.csv"
printf 'tag,Mstar_Msun,Rstar_Rsun,Teff_K,Mdisc_Msun,Mdot_Msun_per_yr,Rd_AU,psi_DW,config\n' > "$manifest"

for star in "${STAR_GRID[@]}"; do
  read -r mstar rstar teff mdisc_scaled <<< "$star"
  for psi in "${PSI_VALUES[@]}"; do
    for mdot in "${MDOT_VALUES[@]}"; do
      for mdisc in "$mdisc_scaled"; do
        for rd in "${RD_VALUES[@]}"; do
          tag="mstar${mstar//./p}_mdisc${mdisc//./p}_mdot${mdot}_rd${rd}_psi${psi//./p}"
          dir="$ROOT/$tag"
          out="$dir/output"
          logs="$dir/logs"
          cfg="$dir/config.json"
          mkdir -p "$out" "$logs" "$dir/figures"

          # Generate an immutable, per-run full config from the exact v2 baseline.
          python3 - "$BASE" "$cfg" "$mstar" "$rstar" "$teff" "$mdisc" "$mdot" "$rd" "$psi" "$tag" "$out" "$dir/figures" <<'PY'
import json, sys
from pathlib import Path
(base, dest, mstar, rstar, teff, mdisc, mdot, rd, psi, tag, out, figures) = sys.argv[1:]
c = json.loads(Path(base).read_text())
assert c['simulation']['t_final'] == 3_000_000.0
assert c['grid']['nr'] == 1000
assert not c['chemistry']['on'] and not c['planets']['include_planets']
assert c['planetesimal']['active']
assert abs(float(mdisc)/float(mstar) - 0.1) < 1e-9
c['star'].update(M=float(mstar), R=float(rstar), T_eff=float(teff))
c['disc'].update(M=float(mdisc), Mdot=float(mdot), Rd=float(rd))
c['winds']['psi_DW'] = float(psi)
c['simulation'].update(run_name='agepro_' + tag, output_dir=out, figure_dir=figures)
p = Path(dest)
s = json.dumps(c, indent=2) + '\n'
if p.exists() and p.read_text() != s:
    sys.exit(f'Refusing to overwrite changed config: {p}')
if not p.exists():
    p.write_text(s)
PY

          printf '%s,%s,%s,%s,%s,%s,%s,%s,%s\n' \
            "$tag" "$mstar" "$rstar" "$teff" "$mdisc" "$mdot" "$rd" "$psi" "$cfg" >> "$manifest"

          # Don't silently skip or overwrite partial runs.
          if compgen -G "$out/*.h5" > /dev/null; then
            if validate_h5 "$out" > "$logs/validation.log" 2>&1; then
              echo "[$(date +%T)] SKIP already verified: $tag"
              continue
            fi
            echo "Existing incomplete/invalid output in $out; inspect or archive it first." >&2
            exit 1
          fi

          run_one "$tag" "$cfg" "$out" "$logs" &
          pids+=("$!")
          tags+=("$tag")
          if (( ${#pids[@]} == NPROC )); then
            for i in "${!pids[@]}"; do
              if ! wait "${pids[$i]}"; then echo "FAILED: ${tags[$i]}" >&2; failed=1; fi
            done
            pids=(); tags=()
          fi
        done
      done
    done
  done
done

for i in "${!pids[@]}"; do
  if ! wait "${pids[$i]}"; then echo "FAILED: ${tags[$i]}" >&2; failed=1; fi
done

echo "Manifest: $manifest"
if (( failed )); then
  echo 'Some runs failed. Check per-run logs and preserve partial HDF5 files.' >&2
  exit 1
fi
echo 'All five full runs verified at 3 Myr.'
