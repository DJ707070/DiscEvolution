#!/usr/bin/env python3
"""
Temperature sensitivity for previously calculated observer-inferred dust masses.

Requires the CSV produced by compare_observer_mass_fits.py. This script
does NOT rerun DiscEvolution, recompute DSHARP, or change synthetic fluxes.

Output:
  mass_recovery_20K_vs_30K.png
  mass_recovery_stage_temperature_illustration.png
  observer_temperature_sensitivity.csv

Run from DiscEvolution/example/StartHere:
    python test_observer_temperatures.py
"""

from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
FIG_DIR = HERE / "figures_Sachdeva_v2_psi0p01_mass"
INPUT = FIG_DIR / "mass_standard_vs_dsharp_calibrated.csv"

if not INPUT.exists():
    raise FileNotFoundError(
        f"Missing {INPUT}\n"
        "Run: python compare_observer_mass_fits.py first."
    )

data = np.genfromtxt(INPUT, delimiter=",", names=True, dtype=float, encoding=None)
data = np.atleast_1d(data)

t = np.asarray(data["time_Myr"], dtype=float)
mobile = np.asarray(data["mobile_Msun"], dtype=float)

# All four arrays are already inferred with 20 K.
masses_20 = {
    "1.3 mm": {
        "Standard beta=1": np.asarray(data["standard_mass_1p3_Msun"], dtype=float),
        "DSHARP-calibrated": np.asarray(data["fitted_mass_1p3_Msun"], dtype=float),
    },
    "9 mm": {
        "Standard beta=1": np.asarray(data["standard_mass_9_Msun"], dtype=float),
        "DSHARP-calibrated": np.asarray(data["fitted_mass_9_Msun"], dtype=float),
    },
}
wavelength_cm = {"1.3 mm": 0.13, "9 mm": 0.90}

H = 6.62607015e-27          # erg s
C = 2.99792458e10           # cm/s
K_B = 1.380649e-16          # erg/K


def B_nu(lam_cm, temperature):
    """Planck function in cgs; accepts scalar or array temperature [K]."""
    nu = C / lam_cm
    x = H * nu / (K_B * np.asarray(temperature, dtype=float))
    return (2.0 * H * nu**3 / C**2) / np.expm1(x)


def change_temperature(mass_inferred_20K, lam_cm, new_temperature):
    """Same flux + same opacity; change ONLY T_obs in M=Fd^2/(k B(T))."""
    return mass_inferred_20K * (
        B_nu(lam_cm, 20.0) / B_nu(lam_cm, new_temperature)
    )


# Appelgren's methods text uses 30 K during disc formation (class 0/I)
# and 20 K after formation (class II). Its particular model's formation
# ends at ~0.18 Myr. Our v2 initial condition is NOT a collapse/formation
# simulation, so this time switch is a sensitivity illustration, not a
# direct implementation of Appelgren's physical evolutionary stages.
FORMATION_END_MYR = 0.18
temp_stage_illustration = np.where(t < FORMATION_END_MYR, 30.0, 20.0)

colors = {"Standard beta=1": "tab:red", "DSHARP-calibrated": "tab:blue"}
short_label = {"Standard beta=1": "Standard opacity", "DSHARP-calibrated": "DSHARP-fit opacity"}

fig, axes = plt.subplots(1, 2, figsize=(14, 5.5), sharey=True, constrained_layout=True)
for ax, wavelength in zip(axes, ["1.3 mm", "9 mm"]):
    lam = wavelength_cm[wavelength]
    for model in masses_20[wavelength]:
        original = masses_20[wavelength][model] / mobile
        at_30 = change_temperature(masses_20[wavelength][model], lam, 30.0) / mobile
        ax.plot(t, original, "o-", color=colors[model], label=f"{short_label[model]}, 20 K")
        ax.plot(t, at_30, "s--", color=colors[model], label=f"{short_label[model]}, 30 K")
    ax.axhline(1.0, ls=":", color="0.3", label="Perfect recovery")
    ax.set_title(wavelength)
    ax.set_xlabel("Simulation time [Myr]")
    ax.grid(alpha=0.2)
    ax.legend(fontsize=8)
axes[0].set_ylabel(r"$M_{\rm inferred}/M_{\rm mobile}$")
fig.suptitle("Same synthetic flux and opacity: observer temperature 20 K vs 30 K")
out1 = FIG_DIR / "mass_recovery_20K_vs_30K.png"
fig.savefig(out1, dpi=200, bbox_inches="tight")
plt.close(fig)

fig, axes = plt.subplots(1, 2, figsize=(14, 5.5), sharey=True, constrained_layout=True)
for ax, wavelength in zip(axes, ["1.3 mm", "9 mm"]):
    lam = wavelength_cm[wavelength]
    for model in masses_20[wavelength]:
        original = masses_20[wavelength][model] / mobile
        staged = change_temperature(
            masses_20[wavelength][model], lam, temp_stage_illustration
        ) / mobile
        ax.plot(t, original, "o-", color=colors[model], alpha=0.6,
                label=f"{short_label[model]}, always 20 K")
        ax.plot(t, staged, "s--", color=colors[model],
                label=f"{short_label[model]}, 30 K early/20 K late")
    ax.axvline(FORMATION_END_MYR, color="0.5", ls=":", label="Illustrative switch, 0.18 Myr")
    ax.axhline(1.0, ls=":", color="0.3")
    ax.set_title(wavelength)
    ax.set_xlabel("Simulation time [Myr]")
    ax.grid(alpha=0.2)
    ax.legend(fontsize=8)
axes[0].set_ylabel(r"$M_{\rm inferred}/M_{\rm mobile}$")
fig.suptitle("Illustrative Appelgren-style evolutionary-stage temperature test")
out2 = FIG_DIR / "mass_recovery_stage_temperature_illustration.png"
fig.savefig(out2, dpi=200, bbox_inches="tight")
plt.close(fig)

save_cols = [t, mobile, temp_stage_illustration]
names = ["time_Myr", "mobile_Msun", "illustrative_stage_temperature_K"]

for wavelength in ["1.3 mm", "9 mm"]:
    lam = wavelength_cm[wavelength]
    tag = "1p3" if wavelength == "1.3 mm" else "9"
    for model in ["Standard beta=1", "DSHARP-calibrated"]:
        tag_model = "standard" if model == "Standard beta=1" else "fit"
        mass_20 = masses_20[wavelength][model]
        for name, temp in [
            ("20K", 20.0),
            ("30K", 30.0),
            ("stage", temp_stage_illustration),
        ]:
            recovery = change_temperature(mass_20, lam, temp) / mobile
            save_cols.append(recovery)
            names.append(f"{tag_model}_{tag}_{name}_recovery")

out_csv = FIG_DIR / "observer_temperature_sensitivity.csv"
np.savetxt(out_csv, np.column_stack(save_cols), delimiter=",",
           header=",".join(names), comments="")

print("Exact Planck-function correction B_nu(20 K) / B_nu(30 K):")
for wavelength in ["1.3 mm", "9 mm"]:
    factor = float(B_nu(wavelength_cm[wavelength], 20.0)
                   / B_nu(wavelength_cm[wavelength], 30.0))
    print(f"  {wavelength}: {factor:.6f}")
print("\nMass recovery at final snapshot:")
i = -1
for wavelength in ["1.3 mm", "9 mm"]:
    for model in ["Standard beta=1", "DSHARP-calibrated"]:
        m20 = float(masses_20[wavelength][model][i] / mobile[i])
        m30 = float(change_temperature(masses_20[wavelength][model][i],
                                       wavelength_cm[wavelength], 30.0) / mobile[i])
        stage = float(change_temperature(
            masses_20[wavelength][model][i],
            wavelength_cm[wavelength], temp_stage_illustration[i]) / mobile[i])
        print(f"  {wavelength}, {model:19s}: 20 K={m20:.3f}, 30 K={m30:.3f}, stage={stage:.3f}")
print("\nSaved:", out1)
print("Saved:", out2)
print("Saved:", out_csv)
