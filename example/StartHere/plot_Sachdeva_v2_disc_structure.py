import glob
import os

import h5py
import numpy as np
import matplotlib.pyplot as plt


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
# Read simulation output
# --------------------------------------------------

with h5py.File(fname, "r") as f:

    R = f["R"][:]                    # AU
    time = f["time_snap"][:]         # Myr

    gas = f["Sigma_G"][:]            # g cm^-2
    dust = f["Sigma_dust"][:]        # g cm^-2
    pebbles = f["Sigma_pebbles"][:]  # g cm^-2

    T = f["T"][:]                    # K

    # Prefer pebble size directly if present.
    if "Sigma_pebble_size" in f:

        pebble_size = f[
            "Sigma_pebble_size"
        ][:]

        print(
            "Using stored Sigma_pebble_size."
        )

    elif "St_pebbles" in f:

        St_pebbles = f[
            "St_pebbles"
        ][:]

        # Must match rho_s in the config
        rho_s = 1.0  # g cm^-3

        # Epstein regime:
        #
        # St = pi/2 * a*rho_s/Sigma_g
        #
        # therefore
        #
        # a = 2 St Sigma_g / (pi rho_s)
        pebble_size = (
            2.0
            * St_pebbles
            * gas
            / (np.pi * rho_s)
        )

        print(
            "Reconstructed pebble size "
            "from St_pebbles."
        )

    else:

        raise KeyError(
            "Neither Sigma_pebble_size "
            "nor St_pebbles found."
        )


# --------------------------------------------------
# Snapshot times
# --------------------------------------------------

wanted_times = [
    0.0,
    0.1,
    0.5,
    1.0,
    3.0
]

indices = [
    np.argmin(
        np.abs(time - t)
    )
    for t in wanted_times
]

indices = list(
    dict.fromkeys(indices)
)


print("\nSnapshots being plotted:")

for i in indices:
    print(
        f"{time[i]:g} Myr"
    )


# --------------------------------------------------
# Plot
# --------------------------------------------------

fig, axes = plt.subplots(
    2,
    2,
    figsize=(12, 9)
)


# --------------------------------------------------
# Gas surface density
# --------------------------------------------------

ax = axes[0, 0]

for i in indices:

    y = np.where(
        gas[i] > 1e-12,
        gas[i],
        np.nan
    )

    ax.loglog(
        R,
        y,
        label=f"{time[i]:g} Myr"
    )

ax.set_xlabel("Radius [AU]")
ax.set_ylabel(
    r"$\Sigma_{\rm gas}$ "
    r"[g cm$^{-2}$]"
)
ax.set_title(
    "Gas surface density"
)
ax.legend()


# --------------------------------------------------
# Dust + pebble surface density
# --------------------------------------------------

ax = axes[0, 1]

for i in indices:

    Sigma_solids = (
        dust[i] + pebbles[i]
    )

    y = np.where(
        Sigma_solids > 1e-12,
        Sigma_solids,
        np.nan
    )

    ax.loglog(
        R,
        y,
        label=f"{time[i]:g} Myr"
    )

ax.set_xlabel("Radius [AU]")
ax.set_ylabel(
    r"$\Sigma_{\rm dust+peb}$ "
    r"[g cm$^{-2}$]"
)
ax.set_title(
    "Dust + pebble surface density"
)
ax.legend()


# --------------------------------------------------
# Representative pebble size
# --------------------------------------------------

ax = axes[1, 0]

for i in indices:

    y = np.where(
        pebble_size[i] > 1e-10,
        pebble_size[i],
        np.nan
    )

    ax.loglog(
        R,
        y,
        label=f"{time[i]:g} Myr"
    )

ax.set_xlabel("Radius [AU]")
ax.set_ylabel("Pebble size [cm]")
ax.set_title(
    "Representative pebble size"
)
ax.legend()


# --------------------------------------------------
# Temperature
# --------------------------------------------------

ax = axes[1, 1]

for i in indices:

    y = np.where(
        T[i] > 0,
        T[i],
        np.nan
    )

    ax.loglog(
        R,
        y,
        label=f"{time[i]:g} Myr"
    )

ax.set_xlabel("Radius [AU]")
ax.set_ylabel("Temperature [K]")
ax.set_title(
    "Disc temperature"
)
ax.legend()


# --------------------------------------------------
# Save
# --------------------------------------------------

plt.tight_layout()

outfile = os.path.join(
    FIGURE_DIR,
    "disc_structure.png"
)

plt.savefig(
    outfile,
    dpi=200,
    bbox_inches="tight"
)

plt.close()

print("\nSaved:", outfile)