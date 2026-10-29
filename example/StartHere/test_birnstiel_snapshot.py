import glob
import os

import h5py
import numpy as np
import matplotlib.pyplot as plt

from DiscEvolution.opacity import Birnstiel2018


# --------------------------------------------------
# Select latest v2 psi_DW = 0.01 output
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
# Read one snapshot
# --------------------------------------------------

with h5py.File(fname, "r") as f:

    R = f["R"][:]                  # AU
    time = f["time_snap"][:]       # Myr

    Sigma_g = f["Sigma_G"][:]      # g cm^-2
    St_peb = f["St_pebbles"][:]    # dimensionless


# Use the final 3 Myr snapshot
i = -1

print(f"\nSnapshot time = {time[i]:g} Myr")


# --------------------------------------------------
# Convert Stokes number -> physical pebble size
#
# Epstein regime:
#
# St = pi/2 * a * rho_s / Sigma_g
#
# therefore:
#
# a = 2 St Sigma_g / (pi rho_s)
# --------------------------------------------------

rho_s_sim = 1.0  # g cm^-3, from current v2 config

amax = (
    2.0
    * St_peb[i]
    * Sigma_g[i]
    / (np.pi * rho_s_sim)
)


# --------------------------------------------------
# Inspect grain-size range
# --------------------------------------------------

print("\na_max range in simulation:")

print(
    f"min = {np.nanmin(amax):.6e} cm"
)

print(
    f"max = {np.nanmax(amax):.6e} cm"
)


# Birnstiel table range:
amin_table = 1e-5
amax_table = 1e2

below = amax < amin_table
above = amax > amax_table

print("\nOutside opacity table:")

print(
    f"below 1e-5 cm: "
    f"{np.sum(below)} / {len(amax)}"
)

print(
    f"above 100 cm: "
    f"{np.sum(above)} / {len(amax)}"
)


# --------------------------------------------------
# Only evaluate locations within the validated table
# --------------------------------------------------

valid = (
    np.isfinite(amax)
    & (amax >= amin_table)
    & (amax <= amax_table)
)


# --------------------------------------------------
# Birnstiel opacity
# --------------------------------------------------

opacity = Birnstiel2018()

kappa_13 = np.full_like(
    amax,
    np.nan,
    dtype=float
)

kappa_9 = np.full_like(
    amax,
    np.nan,
    dtype=float
)


kappa_13[valid] = opacity(
    0.13,
    amax[valid]
)

kappa_9[valid] = opacity(
    0.90,
    amax[valid]
)


# --------------------------------------------------
# Print opacity ranges
# --------------------------------------------------

print("\nOpacity ranges:")

print(
    "1.3 mm:"
)

print(
    f"  {np.nanmin(kappa_13):.6e} "
    f"to {np.nanmax(kappa_13):.6e} "
    "cm^2 g^-1"
)

print(
    "9 mm:"
)

print(
    f"  {np.nanmin(kappa_9):.6e} "
    f"to {np.nanmax(kappa_9):.6e} "
    "cm^2 g^-1"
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


# a_max
axes[0].loglog(
    R,
    amax
)

axes[0].axhline(
    1e-5,
    linestyle="--",
    label="Birnstiel table limits"
)

axes[0].axhline(
    1e2,
    linestyle="--"
)

axes[0].set_ylabel(
    r"$a_{\max}$ [cm]"
)

axes[0].set_title(
    f"v2 snapshot at {time[i]:g} Myr"
)

axes[0].legend()


# opacity
axes[1].loglog(
    R,
    kappa_13,
    label="1.3 mm"
)

axes[1].loglog(
    R,
    kappa_9,
    label="9 mm"
)

axes[1].set_xlabel(
    "Radius [AU]"
)

axes[1].set_ylabel(
    r"$\kappa_{\rm abs}$ "
    r"[cm$^2$ g$^{-1}$]"
)

axes[1].legend()


plt.tight_layout()

plt.savefig(
    "birnstiel_snapshot_opacity.png",
    dpi=200,
    bbox_inches="tight"
)

plt.close()


print(
    "\nSaved birnstiel_snapshot_opacity.png"
)
