import h5py
import numpy as np
import matplotlib.pyplot as plt


fname = "output_smoketest/winds_mig_psi0.01_Mdot1.0e-08_M1.0e-01_Rd5.0e+01.h5"


with h5py.File(fname, "r") as f:
    R = f["R"][:]
    time = f["time_snap"][:]          # Myr

    gas = f["Sigma_G"][:]
    dust = f["Sigma_dust"][:]
    pebbles = f["Sigma_pebbles"][:]
    planetesimals = f["Sigma_planetesimals"][:]

    pebble_size = f["Sigma_pebble_size"][:]
    T = f["T"][:]


fig, axes = plt.subplots(2, 2, figsize=(12, 9))


# --------------------------------------------------
# 1. Surface densities
# --------------------------------------------------

ax = axes[0, 0]

ax.loglog(R, gas[0], label="Gas, t = 0")
ax.loglog(R, gas[-1], "--", label=f"Gas, t = {time[-1]:g} Myr")

ax.loglog(R, dust[0], label="Dust, t = 0")
ax.loglog(R, dust[-1], "--", label=f"Dust, t = {time[-1]:g} Myr")

ax.loglog(R, pebbles[0], label="Pebbles, t = 0")
ax.loglog(R, pebbles[-1], "--", label=f"Pebbles, t = {time[-1]:g} Myr")

# Initial planetesimal density is zero, so only plot the final one
pl = np.where(planetesimals[-1] > 0, planetesimals[-1], np.nan)
ax.loglog(R, pl, label=f"Planetesimals, t = {time[-1]:g} Myr")

ax.set_xlabel("Radius [AU]")
ax.set_ylabel(r"$\Sigma$ [g cm$^{-2}$]")
ax.set_title("Surface density")
ax.legend(fontsize=8)


# --------------------------------------------------
# 2. Dust-to-gas ratio
# --------------------------------------------------

ax = axes[0, 1]

solid0 = dust[0] + pebbles[0]
solid1 = dust[-1] + pebbles[-1]

ax.semilogx(R, solid0 / gas[0], label="t = 0")
ax.semilogx(R, solid1 / gas[-1], "--",
            label=f"t = {time[-1]:g} Myr")

ax.set_xlabel("Radius [AU]")
ax.set_ylabel("Dust + pebble / gas")
ax.set_title("Dust-to-gas ratio")
ax.legend()


# --------------------------------------------------
# 3. Pebble size
# --------------------------------------------------

ax = axes[1, 0]

ax.loglog(R, pebble_size[0], label="t = 0")
ax.loglog(R, pebble_size[-1], "--",
          label=f"t = {time[-1]:g} Myr")

ax.set_xlabel("Radius [AU]")
ax.set_ylabel("Pebble size [cm]")
ax.set_title("Representative pebble size")
ax.legend()


# --------------------------------------------------
# 4. Temperature
# --------------------------------------------------

ax = axes[1, 1]

ax.loglog(R, T[0], label="t = 0")
ax.loglog(R, T[-1], "--",
          label=f"t = {time[-1]:g} Myr")

ax.set_xlabel("Radius [AU]")
ax.set_ylabel("Temperature [K]")
ax.set_title("Disc temperature")
ax.legend()


plt.tight_layout()
plt.savefig("output_smoketest/smoketest_evolution.png", dpi=200, bbox_inches="tight")
plt.close()

print("Saved plot to output_smoketest/smoketest_evolution.png")