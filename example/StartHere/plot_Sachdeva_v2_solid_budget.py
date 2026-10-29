import glob
import os

import h5py
import numpy as np
import matplotlib.pyplot as plt

from DiscEvolution.constants import AU, Msun


# --------------------------------------------------
# Input / output
# --------------------------------------------------

OUTPUT_DIR = "output_Sachdeva_v2_psi0p01"
FIGURE_DIR = "figures_Sachdeva_v2_psi0p01"

os.makedirs(FIGURE_DIR, exist_ok=True)

files = glob.glob(f"{OUTPUT_DIR}/*.h5")

if not files:
    raise FileNotFoundError(
        f"No HDF5 files found in {OUTPUT_DIR}"
    )

fname = max(files, key=os.path.getmtime)

print("Reading:", fname)


# --------------------------------------------------
# Surface density -> total mass
# --------------------------------------------------

def disc_mass(R, Sigma):
    return (
        np.trapezoid(
            2.0 * np.pi * R * Sigma,
            R
        )
        * AU**2
        / Msun
    )


# --------------------------------------------------
# Read output
# --------------------------------------------------

with h5py.File(fname, "r") as f:

    R = f["R"][:]
    time = f["time_snap"][:]

    dust = f["Sigma_dust"][:]
    pebbles = f["Sigma_pebbles"][:]
    planetesimals = f["Sigma_planetesimals"][:]


# --------------------------------------------------
# Integrated reservoirs
# --------------------------------------------------

M_dust_peb = np.array([
    disc_mass(
        R,
        dust[i] + pebbles[i]
    )
    for i in range(len(time))
])

M_plan = np.array([
    disc_mass(
        R,
        planetesimals[i]
    )
    for i in range(len(time))
])


# --------------------------------------------------
# Residual solid budget
# --------------------------------------------------

M_initial = M_dust_peb[0]

M_residual = (
    M_initial
    - M_dust_peb
    - M_plan
)

# Remove numerical roundoff only
M_residual[
    np.abs(M_residual) < 1e-15
] = 0.0


# --------------------------------------------------
# Print table
# --------------------------------------------------

print(
    "\ntime [Myr]   dust+peb      "
    "planetesimals    residual"
)

print("-" * 68)

for i in range(len(time)):
    print(
        f"{time[i]:8.3f}   "
        f"{M_dust_peb[i]:.6e}   "
        f"{M_plan[i]:.6e}   "
        f"{M_residual[i]:.6e}"
    )


# --------------------------------------------------
# Final percentages
# --------------------------------------------------

print("\nFinal solid budget:")

print(
    f"Dust + pebbles:  "
    f"{100 * M_dust_peb[-1] / M_initial:.2f}%"
)

print(
    f"Planetesimals:   "
    f"{100 * M_plan[-1] / M_initial:.2f}%"
)

print(
    f"Residual:        "
    f"{100 * M_residual[-1] / M_initial:.2f}%"
)


# --------------------------------------------------
# Plot
# --------------------------------------------------

plt.figure(figsize=(8, 6))

plt.semilogy(
    time,
    M_dust_peb,
    marker="o",
    label="Dust + pebbles"
)

plt.semilogy(
    time,
    M_plan,
    marker="o",
    label="Planetesimals"
)

positive = M_residual > 0

plt.semilogy(
    time[positive],
    M_residual[positive],
    marker="o",
    label="Residual"
)

plt.xlabel("Time [Myr]")
plt.ylabel(r"Solid mass [$M_\odot$]")

plt.legend()
plt.tight_layout()

outfile = os.path.join(
    FIGURE_DIR,
    "solid_budget.png"
)

plt.savefig(
    outfile,
    dpi=200,
    bbox_inches="tight"
)

plt.close()

print("\nSaved:", outfile)