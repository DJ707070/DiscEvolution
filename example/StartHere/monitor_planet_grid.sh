#!/usr/bin/env bash

ROOT="experiments/stellar_mass_grid_mdotm2_fullphysics_planets20"

printf "%-12s %-12s %-14s %-12s %-10s\n" \
  "STAR" "STATUS" "TIME (Myr)" "NSTEP" "PROGRESS"
printf '%s\n' "-----------------------------------------------------------------"

for d in "$ROOT"/*/; do
    [[ -f "$d/config.json" ]] || continue

    name=$(basename "$d")
    star=$(echo "$name" | grep -oE 'mstar0p[0-9]+')

    log=$(find "$d" -type f -name '*.log' \
        -printf '%T@ %p\n' | sort -nr | head -1 | cut -d' ' -f2-)

    latest=""
    if [[ -n "$log" ]]; then
        latest=$(tail -n 5000 "$log" | grep 'Nstep ' | tail -1)
    fi

    step=$(echo "$latest" | sed -n 's/.*Nstep \([0-9]*\).*/\1/p')
    myr=$(echo "$latest" | sed -n 's/.*t = \([^ ]*\) Myr.*/\1/p')

    step=${step:--}
    myr=${myr:--}

    progress="-"
    if [[ "$myr" != "-" ]]; then
        progress=$(awk -v t="$myr" \
            'BEGIN {printf "%.1f%%", 100*t/3.0}')
    fi

    running=$(ps -eo comm=,args= | awk -v n="$name" \
        '$1 ~ /^python/ && index($0,n) {print 1; exit}')

    if [[ "$running" == "1" ]]; then
        status="RUNNING"
    elif [[ -n "$log" ]] && grep -q 'Wrote .*\.h5' "$log"; then
        status="FINISHED?"
    elif [[ -n "$log" ]] && grep -q 'Traceback (most recent call last)' "$log"; then
        status="ERROR"
    elif [[ -n "$log" ]]; then
        status="NOT ACTIVE"
    else
        status="QUEUED"
    fi

    printf "%-12s %-12s %-14s %-12s %-10s\n" \
        "$star" "$status" "$myr" "$step" "$progress"
done

echo
echo "Progress = simulated time / 3 Myr, not wall-clock time."
echo "FINISHED? means the log reports an HDF5 write; verify completion separately."
echo "Refreshing every 10 seconds. Ctrl+C stops monitoring only."
