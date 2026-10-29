import glob
import os
import h5py
import matplotlib.pyplot as plt
from DiscEvolution.constants import Msun



fname = max(
    glob.glob("output_B26_full/*.h5"),
    key=os.path.getmtime
)

with h5py.File(fname, "r") as f:
    time = f["t"][:] / 1e6
    mdot = f["disk_Mdot_star"][:]
    mass = f["disk_Mass"][:] / Msun


fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))


axes[0].semilogy(time, mdot)

axes[0].set_xlabel("Time [Myr]")
axes[0].set_ylabel(r"$\dot{M}_\star$ [$M_\odot$ yr$^{-1}$]")
axes[0].set_title("Accretion rate onto star")


axes[1].plot(time, mass)

axes[1].set_xlabel("Time [Myr]")
axes[1].set_ylabel(r"Disc mass [$M_\odot$]")
axes[1].set_title("Total disc mass")


plt.tight_layout()

plt.savefig(
    "B26_gas_evolution.png",
    dpi=200,
    bbox_inches="tight"
)

plt.close()

print("Saved B26_gas_evolution.png")