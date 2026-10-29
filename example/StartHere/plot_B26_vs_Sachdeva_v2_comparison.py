import glob
import os

import h5py
import numpy as np
import matplotlib.pyplot as plt

from DiscEvolution.constants import AU, Msun


# --------------------------------------------------
# Input directories
# --------------------------------------------------

B26_DIR = "output_B26_noChem"
V2_DIR = "output_Sachdeva_v2_psi0p01"

FIGURE_DIR = "figures_Sachdeva_v2_psi0p01"

os.makedirs(
    FIGURE_DIR,
    exist_ok=True
)


# --------------------------------------------------
# Find latest files
# --------------------------------------------------

b26_files = glob.glob(
    f"{B26_DIR}/*.h5"
)

v2_files = glob.glob(
    f"{V2_DIR}/*.h5"
)

if not b26_files:
    raise FileNotFoundError(
        f"No HDF5 files found in {B26_DIR}"
    )

if not v2_files:
    raise FileNotFoundError(
        f"No HDF5 files found in {V2_DIR}"
    )

b26_file = max(
    b26_files,
    key=os.path.getmtime
)

v2_file = max(
    v2_files,
    key=os.path.getmtime
)


print("B26 chemistry off:")
print(" ", b26_file)

print("\nv2 psi=0.01:")
print(" ", v2_file)


# --------------------------------------------------
# Integrate Sigma -> mass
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
# Read and calculate reservoirs
# --------------------------------------------------

def load_run(fname):

    with h5py.File(
        fname,
        "r"
    ) as f:

        R = f["R"][:]

        time = f[
            "time_snap"
        ][:]

        Sigma_g = f[
            "Sigma_G"
        ][:]

        Sigma_dust = f[
            "Sigma_dust"
        ][:]

        Sigma_peb = f[
            "Sigma_pebbles"
        ][:]

        Sigma_plan = f[
            "Sigma_planetesimals"
        ][:]

    M_gas = np.array([
        disc_mass(
            R,
            row
        )
        for row in Sigma_g
    ])

    M_dust = np.array([
        disc_mass(
            R,
            row
        )
        for row in Sigma_dust
    ])

    M_peb = np.array([
        disc_mass(
            R,
            row
        )
        for row in Sigma_peb
    ])

    M_plan = np.array([
        disc_mass(
            R,
            row
        )
        for row in Sigma_plan
    ])

    return {
        "time": time,
        "gas": M_gas,
        "dust": M_dust,
        "peb": M_peb,
        "plan": M_plan,
    }


b26 = load_run(
    b26_file
)

v2 = load_run(
    v2_file
)


# --------------------------------------------------
# Print final comparison
# --------------------------------------------------

print("\nFinal values at 3 Myr:")

print("\nB26 chemistry off:")

print(
    f"Gas           "
    f"{b26['gas'][-1]:.6e}"
)

print(
    f"Dust          "
    f"{b26['dust'][-1]:.6e}"
)

print(
    f"Pebbles       "
    f"{b26['peb'][-1]:.6e}"
)

print(
    f"Planetesimals "
    f"{b26['plan'][-1]:.6e}"
)


print("\nv2 psi=0.01:")

print(
    f"Gas           "
    f"{v2['gas'][-1]:.6e}"
)

print(
    f"Dust          "
    f"{v2['dust'][-1]:.6e}"
)

print(
    f"Pebbles       "
    f"{v2['peb'][-1]:.6e}"
)

print(
    f"Planetesimals "
    f"{v2['plan'][-1]:.6e}"
)


# --------------------------------------------------
# Plot
# --------------------------------------------------

fig, axes = plt.subplots(
    1,
    4,
    figsize=(20, 5)
)


# --------------------------------------------------
# Gas
# --------------------------------------------------

ax = axes[0]

ax.semilogy(
    b26["time"],
    b26["gas"],
    marker="o",
    label="B26, chemistry off"
)

ax.semilogy(
    v2["time"],
    v2["gas"],
    marker="o",
    label=r"v2, $\psi_{\rm DW}=0.01$"
)

ax.set_xlabel("Time [Myr]")

ax.set_ylabel(
    r"Gas mass [$M_\odot$]"
)

ax.set_title(
    "Gas mass evolution"
)

ax.legend()


# --------------------------------------------------
# Dust
# --------------------------------------------------

ax = axes[1]

positive_b26 = (
    b26["dust"] > 0
)

positive_v2 = (
    v2["dust"] > 0
)

ax.semilogy(
    b26["time"][positive_b26],
    b26["dust"][positive_b26],
    marker="o",
    label="B26, chemistry off"
)

ax.semilogy(
    v2["time"][positive_v2],
    v2["dust"][positive_v2],
    marker="o",
    label=r"v2, $\psi_{\rm DW}=0.01$"
)

ax.set_xlabel("Time [Myr]")

ax.set_ylabel(
    r"Dust mass [$M_\odot$]"
)

ax.set_title(
    "Small-dust evolution"
)

ax.legend()


# --------------------------------------------------
# Pebbles
# --------------------------------------------------

ax = axes[2]

positive_b26 = (
    b26["peb"] > 0
)

positive_v2 = (
    v2["peb"] > 0
)

ax.semilogy(
    b26["time"][positive_b26],
    b26["peb"][positive_b26],
    marker="o",
    label="B26, chemistry off"
)

ax.semilogy(
    v2["time"][positive_v2],
    v2["peb"][positive_v2],
    marker="o",
    label=r"v2, $\psi_{\rm DW}=0.01$"
)

ax.set_xlabel("Time [Myr]")

ax.set_ylabel(
    r"Pebble mass [$M_\odot$]"
)

ax.set_title(
    "Pebble evolution"
)

ax.legend()


# --------------------------------------------------
# Planetesimals
# --------------------------------------------------

ax = axes[3]

positive_b26 = (
    b26["plan"] > 0
)

positive_v2 = (
    v2["plan"] > 0
)

ax.semilogy(
    b26["time"][positive_b26],
    b26["plan"][positive_b26],
    marker="o",
    label="B26, chemistry off"
)

ax.semilogy(
    v2["time"][positive_v2],
    v2["plan"][positive_v2],
    marker="o",
    label=r"v2, $\psi_{\rm DW}=0.01$"
)

ax.set_xlabel("Time [Myr]")

ax.set_ylabel(
    r"Planetesimal mass [$M_\odot$]"
)

ax.set_title(
    "Planetesimal evolution"
)

ax.legend()


# --------------------------------------------------
# Save
# --------------------------------------------------

plt.tight_layout()

outfile = os.path.join(
    FIGURE_DIR,
    "B26_noChem_vs_v2_psi0p01.png"
)

plt.savefig(
    outfile,
    dpi=200,
    bbox_inches="tight"
)

plt.close()

print("\nSaved:", outfile)