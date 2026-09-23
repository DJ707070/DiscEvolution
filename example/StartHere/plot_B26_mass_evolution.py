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

with h5py.File(fname, "r") as f:
    R = f["R"][:]
    time = f["time_snap"][:]  # Myr

    gas = f["Sigma_G"][:]
    dust = f["Sigma_dust"][:]
    pebbles = f["Sigma_pebbles"][:]
    planetesimals = f["Sigma_planetesimals"][:]

    print("complete =", f.attrs.get("complete"))
    print("alpha_SS =", f.attrs.get("alpha_SS"))
    print("time_snap =", time)


def mass(Sigma):
    return (
        np.trapezoid(
            2 * np.pi * R * Sigma,
            R
        )
        * AU**2
        / Msun
    )


Mgas = np.array([mass(x) for x in gas])
Mdust = np.array([mass(x) for x in dust])
Mpeb = np.array([mass(x) for x in pebbles])
Mplan = np.array([mass(x) for x in planetesimals])

Msmallsolids = Mdust + Mpeb


print()
print(
    "time [Myr]      gas [Msun]      dust+peb [Msun]      "
    "planetesimals [Msun]"
)
print("-" * 80)

for i in range(len(time)):
    print(
        f"{time[i]:10.3f}    "
        f"{Mgas[i]:.6e}    "
        f"{Msmallsolids[i]:.6e}    "
        f"{Mplan[i]:.6e}"
    )


plt.figure(figsize=(8, 6))

plt.semilogy(time, Mgas, marker="o", label="Gas")
plt.semilogy(time, Msmallsolids, marker="o", label="Dust + pebbles")
plt.semilogy(time, Mplan, marker="o", label="Planetesimals")

plt.xlabel("Time [Myr]")
plt.ylabel(r"Mass [$M_\odot$]")
plt.legend()
plt.tight_layout()

plt.savefig("B26_mass_evolution.png", dpi=200)
plt.close()

print("\nSaved B26_mass_evolution.png")