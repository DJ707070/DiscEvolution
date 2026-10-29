import glob
import os
import h5py
import numpy as np
import matplotlib.pyplot as plt


fname = max(
    glob.glob("output_Sachdeva_v2_baseline/*.h5"),
    key=os.path.getmtime
)

with h5py.File(fname, "r") as f:
    R = f["R"][:]
    time = f["time_snap"][:]

    gas = f["Sigma_G"][:]
    dust = f["Sigma_dust"][:]
    pebbles = f["Sigma_pebbles"][:]
    planetesimals = f["Sigma_planetesimals"][:]

    pebble_size = f["Sigma_pebble_size"][:]
    T = f["T"][:]


# Snapshot times we want to display
wanted_times = [0.0, 0.1, 0.5, 1.0, 3.0]

indices = [
    np.argmin(np.abs(time - t))
    for t in wanted_times
]


fig, axes = plt.subplots(2, 2, figsize=(12, 9))


# --------------------------------------------------
# 1. Gas surface density
# --------------------------------------------------

ax = axes[0, 0]

for i in indices:
    y = np.where(gas[i] > 1e-12, gas[i], np.nan)

    ax.loglog(
        R,
        y,
        label=f"{time[i]:g} Myr"
    )

ax.set_xlabel("Radius [AU]")
ax.set_ylabel(r"$\Sigma_{\rm gas}$ [g cm$^{-2}$]")
ax.set_title("Gas surface density")
ax.legend()


# --------------------------------------------------
# 2. Dust + pebble surface density
# --------------------------------------------------

ax = axes[0, 1]

for i in indices:
    solids = dust[i] + pebbles[i]

    y = np.where(solids > 1e-12, solids, np.nan)

    ax.loglog(
        R,
        y,
        label=f"{time[i]:g} Myr"
    )

ax.set_xlabel("Radius [AU]")
ax.set_ylabel(r"$\Sigma_{\rm dust+peb}$ [g cm$^{-2}$]")
ax.set_title("Dust + pebble surface density")
ax.legend()


# --------------------------------------------------
# 3. Representative pebble size
# --------------------------------------------------

ax = axes[1, 0]

for i in indices:
    y = np.where(pebble_size[i] > 1e-10,
                 pebble_size[i],
                 np.nan)

    ax.loglog(
        R,
        y,
        label=f"{time[i]:g} Myr"
    )

ax.set_xlabel("Radius [AU]")
ax.set_ylabel("Pebble size [cm]")
ax.set_title("Representative pebble size")
ax.legend()


# --------------------------------------------------
# 4. Temperature
# --------------------------------------------------

ax = axes[1, 1]

for i in indices:
    ax.loglog(
        R,
        T[i],
        label=f"{time[i]:g} Myr"
    )

ax.set_xlabel("Radius [AU]")
ax.set_ylabel("Temperature [K]")
ax.set_title("Disc temperature")
ax.legend()


plt.tight_layout()

plt.savefig(
    "figures_Sachdeva_v2_baseline/disc_structure.png",
    dpi=200,
    bbox_inches="tight"
)

plt.close()

print("Saved figures_Sachdeva_v2_baseline/disc_structure.png")