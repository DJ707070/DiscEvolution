import glob
import os

import h5py
import numpy as np
import matplotlib.pyplot as plt

from DiscEvolution.opacity import Birnstiel2018


# --------------------------------------------------
# Input
# --------------------------------------------------

OUTPUT_DIR = "output_Sachdeva_v2_psi0p01"

files = glob.glob(f"{OUTPUT_DIR}/*.h5")

if not files:
    raise FileNotFoundError(
        f"No HDF5 files found in {OUTPUT_DIR}"
    )

fname = max(files, key=os.path.getmtime)

print("Reading:")
print(fname)


# --------------------------------------------------
# Read simulation output
# --------------------------------------------------

with h5py.File(fname, "r") as f:

    R = f["R"][:]                       # AU
    time = f["time_snap"][:]            # Myr

    Sigma_g = f["Sigma_G"][:]           # g cm^-2
    Sigma_dust = f["Sigma_dust"][:]     # g cm^-2
    Sigma_peb = f["Sigma_pebbles"][:]   # g cm^-2

    St_peb = f["St_pebbles"][:]         # dimensionless


# --------------------------------------------------
# Select final snapshot
# --------------------------------------------------

i = -1

print(f"\nSnapshot time = {time[i]:g} Myr")


# --------------------------------------------------
# Total mobile dust surface density
#
# Birnstiel opacity represents a continuous grain
# distribution extending up to a_max.
# --------------------------------------------------

Sigma_solids = (
    Sigma_dust[i]
    + Sigma_peb[i]
)


# --------------------------------------------------
# Recover a_max from Stokes number
#
# St = pi/2 * a * rho_s / Sigma_g
# --------------------------------------------------

rho_s_sim = 1.0  # g cm^-3

amax = (
    2.0
    * St_peb[i]
    * Sigma_g[i]
    / (np.pi * rho_s_sim)
)


# --------------------------------------------------
# Evaluate Birnstiel absorption opacity
# --------------------------------------------------

opacity = Birnstiel2018()

kappa_13 = opacity(
    0.13,
    amax
)

kappa_9 = opacity(
    0.90,
    amax
)


# --------------------------------------------------
# Optical depth
#
# tau_nu = kappa_nu * Sigma_dust / cos(i)
#
# Face-on disk:
# i = 0 -> cos(i) = 1
# --------------------------------------------------

cos_i = 1.0

tau_13 = (
    kappa_13
    * Sigma_solids
    / cos_i
)

tau_9 = (
    kappa_9
    * Sigma_solids
    / cos_i
)


# --------------------------------------------------
# Diagnostics
# --------------------------------------------------

print("\nSurface-density range:")

print(
    f"{Sigma_solids.min():.6e} "
    f"to {Sigma_solids.max():.6e} g cm^-2"
)


print("\nOptical-depth ranges:")

print(
    "1.3 mm:"
)

print(
    f"  min = {tau_13.min():.6e}"
)

print(
    f"  max = {tau_13.max():.6e}"
)


print(
    "\n9 mm:"
)

print(
    f"  min = {tau_9.min():.6e}"
)

print(
    f"  max = {tau_9.max():.6e}"
)


# --------------------------------------------------
# How much of the disk is optically thick?
# --------------------------------------------------

thick_13 = tau_13 >= 1.0
thick_9 = tau_9 >= 1.0

print("\nCells with tau >= 1:")

print(
    f"1.3 mm: "
    f"{np.sum(thick_13)} / {len(R)}"
)

print(
    f"9 mm:   "
    f"{np.sum(thick_9)} / {len(R)}"
)


if np.any(thick_13):

    print(
        "\nOutermost tau >= 1 radius at 1.3 mm:"
    )

    print(
        f"{R[thick_13].max():.6f} AU"
    )


if np.any(thick_9):

    print(
        "\nOutermost tau >= 1 radius at 9 mm:"
    )

    print(
        f"{R[thick_9].max():.6f} AU"
    )


# --------------------------------------------------
# Plot
# --------------------------------------------------

fig, axes = plt.subplots(
    2,
    1,
    figsize=(8, 8),
    sharex=True
)


# Surface density
axes[0].loglog(
    R,
    Sigma_solids
)

axes[0].set_ylabel(
    r"$\Sigma_{\rm dust+peb}$ "
    r"[g cm$^{-2}$]"
)

axes[0].set_title(
    f"v2 snapshot at {time[i]:g} Myr"
)


# Optical depth
axes[1].loglog(
    R,
    tau_13,
    label="1.3 mm"
)

axes[1].loglog(
    R,
    tau_9,
    label="9 mm"
)

axes[1].axhline(
    1.0,
    linestyle="--",
    label=r"$\tau_\nu=1$"
)

axes[1].set_xlabel(
    "Radius [AU]"
)

axes[1].set_ylabel(
    r"$\tau_\nu$"
)
axes[1].set_ylim(1e-8, 1e0)
axes[1].legend()


plt.tight_layout()

plt.savefig(
    "birnstiel_optical_depth.png",
    dpi=200,
    bbox_inches="tight"
)

plt.close()

print(
    "\nSaved birnstiel_optical_depth.png"
)
