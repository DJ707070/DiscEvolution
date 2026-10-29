#!/usr/bin/env python3
"""Appelgren et al. (2025) Fig. 3-STYLE comparison for your DiscEvolution v2 run.

Run after compare_observer_mass_fits.py from example/StartHere:
    python recreate_appelgren_fig3_style.py

Uses exactly the SAME precomputed synthetic fluxes at 1.3 and 9 mm:
- true mobile dust + pebble mass (not planetesimals)
- survey-inferred 1.3-mm mass
- survey-inferred 9-mm mass
- 9-mm mass inferred with DSHARP opacity at a_max = 9 mm

Produces two temperature-switch conventions because the paper's Methods
and Fig. 3 caption disagree, plus a constant-20-K reference.

This reproduces the observational diagnostic, NOT the underlying
Appelgren disc-formation simulation or its numerical time evolution.
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from DiscEvolution.opacity import Birnstiel2018

HERE = Path(__file__).resolve().parent
FIG_DIR = HERE / "figures_Sachdeva_v2_psi0p01_mass"
CSV_IN = FIG_DIR / "mass_standard_vs_dsharp_calibrated.csv"
if not CSV_IN.is_file():
    raise FileNotFoundError(
        f"Missing {CSV_IN}\nRun: python compare_observer_mass_fits.py first."
    )

# Reference values, cgs
H = 6.62607015e-27      # erg s
C = 2.99792458e10       # cm/s
KB = 1.380649e-16       # erg/K
MSUN = 1.98847e33       # g
MEARTH = 5.9722e27      # g
EARTHS_PER_SUN = MSUN / MEARTH

# The 0.18-Myr transition describes APPELGREN's disc-formation model.
# It does NOT describe a physically identified stage transition in v2.
TRANSITION_MYR = 0.18

# 9 mm observing wavelength = 0.90 cm, and paper's reference a_max = 9 mm.
LAM_13_CM = 0.13
LAM_9_CM = 0.90
AMAX_REFERENCE_CM = 0.90


def bnu(lam_cm, temp_K):
    """Planck function B_nu, cgs; temperature may be scalar or array."""
    freq = C / lam_cm
    x = H * freq / (KB * np.asarray(temp_K, dtype=float))
    return (2.0 * H * freq**3 / C**2) / np.expm1(x)


def survey_opacity(lam_cm):
    """Appelgren/Ansdell survey convention, cm^2 per gram of dust."""
    return 10.0 * (C / lam_cm / 1.0e12)


def rescale_temperature(mass_at_20K, lam_cm, t_obs):
    """Change ONLY the assumed inversion temperature, retaining flux."""
    return mass_at_20K * bnu(lam_cm, 20.0) / bnu(lam_cm, t_obs)


# CSV was generated from your existing two-component DSHARP flux model.
data = np.atleast_1d(np.genfromtxt(CSV_IN, delimiter=",", names=True))
t = data["time_Myr"]
true_mobile_sun = data["mobile_Msun"]
standard_13_sun_20K = data["standard_mass_1p3_Msun"]
standard_9_sun_20K = data["standard_mass_9_Msun"]

# Appelgren's corrected 9-mm curve uses ONE fixed Birnstiel opacity
# evaluated at wavelength 9 mm and a_max = 9 mm (NOT local a_max(R,t)).
kappa_9_birnstiel = float(Birnstiel2018()(LAM_9_CM, AMAX_REFERENCE_CM))
kappa_9_survey = survey_opacity(LAM_9_CM)

print(f"Survey opacity, 1.3 mm:  {survey_opacity(LAM_13_CM):.6g} cm^2/g")
print(f"Survey opacity, 9 mm:    {kappa_9_survey:.6g} cm^2/g")
print(f"Birnstiel opacity, 9 mm, a_max=9 mm: {kappa_9_birnstiel:.6g} cm^2/g")
print(f"9-mm correction factor (same T): {kappa_9_survey/kappa_9_birnstiel:.3f}")

# All snapshots are retained for the CSV; t=0 is omitted ONLY from
# the log-time figure because zero cannot appear on logarithmic axes.
mask_plot = (t > 0) & (true_mobile_sun > 0)
if not np.any(mask_plot):
    raise ValueError("No positive-time, positive-mass points to plot.")

variants = {
    # Matches the methods (Sec. 2.2) and physical stage rationale.
    "methods_30early_20late": np.where(t < TRANSITION_MYR, 30.0, 20.0),
    # Matches the printed wording of the paper's Fig. 3 caption.
    "caption_20early_30late": np.where(t < TRANSITION_MYR, 20.0, 30.0),
    # Existing v2 benchmark without imposing an Appelgren phase change.
    "constant_20K": np.full_like(t, 20.0),
}

out_csv_columns = [t, true_mobile_sun * EARTHS_PER_SUN]
out_csv_names = ["time_Myr", "true_mobile_Mearth"]

for variant, temperature in variants.items():
    m13 = rescale_temperature(standard_13_sun_20K, LAM_13_CM, temperature)
    m9 = rescale_temperature(standard_9_sun_20K, LAM_9_CM, temperature)
    # Same 9-mm flux and same observer temperature; change only kappa.
    m9_corrected = m9 * (kappa_9_survey / kappa_9_birnstiel)

    fig, ax = plt.subplots(figsize=(8.5, 6.1))
    xp = t[mask_plot]
    to_earth = EARTHS_PER_SUN
    ax.plot(xp, true_mobile_sun[mask_plot] * to_earth,
            color="tab:blue", lw=2.5, label=r"$M_{\rm dust,true}$ (dust + pebbles)")
    ax.plot(xp, m13[mask_plot] * to_earth,
            color="#d99600", lw=2.5, ls=":", label=r"$\lambda=1.3\,\mathrm{mm}$ (survey $\kappa$)")
    ax.plot(xp, m9[mask_plot] * to_earth,
            color="#15977f", lw=2.5, ls="--", label=r"$\lambda=9\,\mathrm{mm}$ (survey $\kappa$)")
    ax.plot(xp, m9_corrected[mask_plot] * to_earth,
            color="#cb6c9c", lw=2.5, ls="-.",
            label=r"$\lambda=9\,\mathrm{mm}$ ($\kappa_{\rm Birnstiel}$, $a_{\max}=9\,$mm)")
    if variant != "constant_20K":
        ax.axvline(TRANSITION_MYR, color="gray", lw=1.2, alpha=0.75)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(left=xp.min() * 0.85, right=xp.max() * 1.15)
    ax.set_xlabel("Simulation time [Myr]")
    ax.set_ylabel(r"Dust mass [$M_\oplus$]")
    ax.set_title("Appelgren Fig. 3-style comparison: DiscEvolution v2\n"
                 + variant.replace("_", " "))
    ax.legend(loc="best", fontsize=9)
    ax.grid(True, which="major", alpha=0.22)
    fig.tight_layout()
    fig_path = FIG_DIR / f"appelgren_fig3_style_{variant}.png"
    fig.savefig(fig_path, dpi=220, bbox_inches="tight")
    plt.close(fig)

    out_csv_columns += [temperature, m13 * to_earth, m9 * to_earth,
                        m9_corrected * to_earth]
    out_csv_names += [f"{variant}_T_K", f"{variant}_M13_Mearth",
                      f"{variant}_M9_Mearth", f"{variant}_M9_Birnstiel_Mearth"]
    print("Saved:", fig_path)

results_csv = FIG_DIR / "appelgren_fig3_style_results.csv"
np.savetxt(results_csv, np.column_stack(out_csv_columns), delimiter=",",
           header=",".join(out_csv_names), comments="")
print("Saved:", results_csv)
print("\nImportant: t=0 is in the CSV but excluded from log-time figures.")
print("The 0.18-Myr switch applies to Appelgren's cloud-collapse model,")
print("not to a known evolutionary transition in your initialized v2 disc.")
