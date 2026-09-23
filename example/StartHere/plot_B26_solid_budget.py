import glob
import os
import h5py
import numpy as np
import matplotlib.pyplot as plt

from DiscEvolution.constants import AU, Msun


fname = max(
    glob.glob("output_B26_full/*.h5"),
    key=os.path.getmtime
)

MEARTH_TO_MSUN = 3.0035e-6


def disc_mass(R, Sigma):
    return (
        np.trapezoid(2 * np.pi * R * Sigma, R)
        * AU**2 / Msun
    )


with h5py.File(fname, "r") as f:

    R = f["R"][:]
    time_snap = f["time_snap"][:]       # Myr

    dust = f["Sigma_dust"][:]
    pebbles = f["Sigma_pebbles"][:]
    planetesimals = f["Sigma_planetesimals"][:]

    # Disk reservoirs at snapshot times
    M_dust_peb = np.array([
        disc_mass(R, dust[i] + pebbles[i])
        for i in range(len(time_snap))
    ])

    M_plan = np.array([
        disc_mass(R, planetesimals[i])
        for i in range(len(time_snap))
    ])

    # Planet cores are recorded at the higher-frequency scalar times
    t_planet = f["t"][:] / 1e6          # yr -> Myr

    planet_keys = sorted(f["Mcs"].keys(), key=int)

    core_series = []

    for key in planet_keys:
        x = f["Mcs"][key][:]
        core_series.append(np.nan_to_num(x, nan=0.0))

    M_core = np.sum(core_series, axis=0) * MEARTH_TO_MSUN


# --------------------------------------------------
# Interpolate planetary core mass onto disk snapshots
# --------------------------------------------------

M_core_snap = np.interp(time_snap, t_planet, M_core)

# Only count planetary mass gained from the disk
M_core_accreted = M_core_snap - M_core_snap[0]


# Initial solid inventory
M_initial = M_dust_peb[0]

# What's not in these three reservoirs
M_other = (
    M_initial
    - M_dust_peb
    - M_plan
    - M_core_accreted
)

print(
    "time [Myr]   dust+peb      planetesimals   "
    "planet cores    remainder"
)
print("-" * 78)

for i in range(len(time_snap)):
    print(
        f"{time_snap[i]:8.3f}   "
        f"{M_dust_peb[i]:.6e}   "
        f"{M_plan[i]:.6e}   "
        f"{M_core_snap[i]:.6e}   "
        f"{M_other[i]:.6e}"
    )


# --------------------------------------------------
# Plot
# --------------------------------------------------

plt.figure(figsize=(8, 6))

plt.semilogy(
    time_snap,
    M_dust_peb,
    marker="o",
    label="Dust + pebbles"
)

plt.semilogy(
    time_snap,
    M_plan,
    marker="o",
    label="Planetesimals"
)

plt.semilogy(
    time_snap,
    M_core_snap,
    marker="o",
    label="Planet cores"
)

positive = M_other > 0

plt.semilogy(
    time_snap[positive],
    M_other[positive],
    marker="o",
    label="Other / unaccounted"
)

plt.xlabel("Time [Myr]")
plt.ylabel(r"Solid mass [$M_\odot$]")
plt.legend()
plt.tight_layout()

plt.savefig(
    "B26_solid_budget.png",
    dpi=200,
    bbox_inches="tight"
)

plt.close()

print("\nSaved B26_solid_budget.png")