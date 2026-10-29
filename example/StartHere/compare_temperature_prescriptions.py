#!/usr/bin/env python3
"""
Test alternative observer-temperature assumptions without recomputing flux.

Reads output from compare_observer_mass_fits.py (all masses originally
computed with T_obs=20 K). Same DSHARP emission, same opacity, new T only.

Run in DiscEvolution/example/StartHere:
    python compare_temperature_prescriptions.py
"""
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
FIG_DIR = HERE / "figures_Sachdeva_v2_psi0p01_mass"
INPUT = FIG_DIR / "mass_standard_vs_dsharp_calibrated.csv"
if not INPUT.exists():
    raise FileNotFoundError(
        f"Missing {INPUT}. Run compare_observer_mass_fits.py first."
    )
data = np.atleast_1d(np.genfromtxt(
    INPUT, delimiter=",", names=True, dtype=float, encoding=None
))
t = data["time_Myr"]
m_mobile = data["mobile_Msun"]

# These rounded wavelength-specific values come from the 1–3 Myr
# averages of the PREVIOUSLY calculated optically thin,
# opacity-weighted equivalent temperatures. They are model-informed.
T_MODEL = {"1.3 mm": 21.0, "9 mm": 26.0}

# Other candidate observer temperature assumptions.
T_COMMON = [20.0, 25.0, 30.0]

H = 6.62607015e-27       # erg s
C = 2.99792458e10        # cm s^-1
KB = 1.380649e-16        # erg K^-1

def planck_nu(wavelength_cm, temperature_K):
    """B_nu in cgs. Always use the FULL Planck expression."""
    nu = C / wavelength_cm
    x = H * nu / (KB * temperature_K)
    return 2 * H * nu**3 / C**2 / np.expm1(x)

def rescale_from_20K(original_mass, wavelength_cm, T_obs):
    """
    Same synthetic F_nu*d^2, same kappa_obs:
      M(T) / M(20) = B_nu(20) / B_nu(T).
    """
    return original_mass * (
        planck_nu(wavelength_cm, 20.0)
        / planck_nu(wavelength_cm, T_obs)
    )

specs = {
    "1.3 mm": (0.13, "standard_mass_1p3_Msun", "fitted_mass_1p3_Msun"),
    "9 mm":   (0.90, "standard_mass_9_Msun", "fitted_mass_9_Msun"),
}

fig, axes = plt.subplots(1, 2, figsize=(14, 5.5), sharey=True,
                         constrained_layout=True)
output = [t]
headers = ["time_Myr"]

for ax, (label, (lam, std_col, fit_col)) in zip(axes, specs.items()):
    standard = data[std_col] / m_mobile
    fitted_20 = data[fit_col]

    ax.plot(t, standard, ":", linewidth=2,
            label="Standard opacity, 20 K")
    for T_obs in T_COMMON:
        recovery = rescale_from_20K(fitted_20, lam, T_obs) / m_mobile
        ax.plot(t, recovery, "o-", label=f"DSHARP-fit opacity, {T_obs:g} K")
        output.append(recovery)
        headers.append(f"{label.replace(' ', '')}_fit_T{T_obs:g}_recovery")

    chosen_T = T_MODEL[label]
    model_recovery = (
        rescale_from_20K(fitted_20, lam, chosen_T) / m_mobile
    )
    ax.plot(t, model_recovery, "s--", linewidth=2.4,
            label=f"DSHARP-fit opacity, model-informed {chosen_T:g} K")
    output.append(model_recovery)
    headers.append(f"{label.replace(' ', '')}_fit_modelT_recovery")

    ax.axhline(1.0, color="0.4", ls="--", label="Perfect recovery")
    ax.set_xlabel("Simulation time [Myr]")
    ax.set_title(label)
    ax.grid(alpha=0.2)
    ax.legend(fontsize=8)

axes[0].set_ylabel(r"$M_{\rm inferred}/M_{\rm mobile}$")
fig.suptitle("Observer-temperature sensitivity, SAME physical DSHARP flux")
out_png = FIG_DIR / "mass_recovery_temperature_prescriptions.png"
fig.savefig(out_png, dpi=200, bbox_inches="tight")
plt.close(fig)

out_csv = FIG_DIR / "mass_recovery_temperature_prescriptions.csv"
np.savetxt(out_csv, np.column_stack(output), delimiter=",",
           header=",".join(headers), comments="")

print("\nLate-time (3 Myr) mass recovery, DSHARP-calibrated opacity:")
for label, (lam, _, fit_col) in specs.items():
    idx = int(np.argmin(np.abs(t - 3.0)))
    print(f"\n{label}")
    for temp in T_COMMON + [T_MODEL[label]]:
        ratio = (rescale_from_20K(data[fit_col][idx], lam, temp)
                 / m_mobile[idx])
        suffix = " (model-informed)" if temp == T_MODEL[label] else ""
        print(f"  T_obs={temp:4.1f} K  ->  recovery={ratio:.3f}{suffix}")

print("\nSaved:", out_png)
print("Saved:", out_csv)
