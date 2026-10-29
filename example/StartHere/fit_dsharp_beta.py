#!/usr/bin/env python3
"""
Fit the 1.3-to-9-mm effective DSHARP opacity slope at each saved snapshot.

Run this from the DiscEvolution example/StartHere directory:
    python fit_dsharp_beta.py

This does not modify the simulation or the synthetic-flux pipeline.
"""
from pathlib import Path

import h5py
import matplotlib.pyplot as plt
import numpy as np

from DiscEvolution.opacity import Birnstiel2018


# --- Same locations and assumptions as observable_dust_mass_v2.py ---
HERE = Path(__file__).resolve().parent
OUTPUT_DIR = HERE / "output_Sachdeva_v2_psi0p01"
FIGURE_DIR = HERE / "figures_Sachdeva_v2_psi0p01_mass"
FIGURE_DIR.mkdir(parents=True, exist_ok=True)

RHO_S_SIM = 1.0                 # g cm^-3, for Epstein size reconstruction
WAVELENGTHS_CM = (0.13, 0.90)   # 1.3 and 9 mm
LAMBDA_RATIO = 9.0 / 1.3

# Conventional opacity per gram of dust, from 10*(nu/1000 GHz).
C_LIGHT = 2.99792458e10
def kappa_survey(lam_cm):
    return 10.0 * (C_LIGHT / lam_cm / 1.0e12)


# --- Locate and load the v2 run ---
h5_files = list(OUTPUT_DIR.glob("*.h5"))
if not h5_files:
    raise FileNotFoundError(f"No .h5 files in {OUTPUT_DIR}")

h5_path = max(h5_files, key=lambda p: p.stat().st_mtime)
print("Using simulation:", h5_path)

with h5py.File(h5_path, "r") as f:
    R = f["R"][:].astype(float)                      # AU
    time = f["time_snap"][:].astype(float)          # Myr
    sigma_g = f["Sigma_G"][:].astype(float)         # g/cm^2
    sigma_d = f["Sigma_dust"][:].astype(float)
    sigma_p = f["Sigma_pebbles"][:].astype(float)

    if "Sigma_pebble_size" in f:
        size_saved = f["Sigma_pebble_size"][:].astype(float)
        st_saved = None
    elif "St_pebbles" in f:
        size_saved = None
        st_saved = f["St_pebbles"][:].astype(float)
    else:
        raise KeyError("Need Sigma_pebble_size or St_pebbles in HDF5.")

if R.ndim != 1 or np.any(np.diff(R) <= 0):
    raise ValueError("R must be a strictly increasing 1D radial grid.")
if sigma_d.shape != (len(time), len(R)):
    raise ValueError("Unexpected Sigma_dust shape.")
if sigma_p.shape != sigma_d.shape or sigma_g.shape != sigma_d.shape:
    raise ValueError("Unexpected surface-density array shape.")


# --- Use exactly the physical opacity model from the current pipeline ---
opacity = Birnstiel2018()   # q=3.5 in the current implementation
amin = opacity._amax_min
amax_limit = opacity._amax_max


def pebble_amax(i):
    """Maximum pebble size [cm] at snapshot i."""
    if size_saved is not None:
        a = size_saved[i].copy()
    else:
        # Epstein: St = pi * a * rho_s / (2 * Sigma_g)
        a = 2.0 * st_saved[i] * sigma_g[i] / (np.pi * RHO_S_SIM)

    # Correct only floating-point roundoff at physical table bounds.
    near_min = np.isclose(a, amin, rtol=1e-10, atol=0)
    near_max = np.isclose(a, amax_limit, rtol=1e-10, atol=0)
    a[near_min] = amin
    a[near_max] = amax_limit

    if not np.all(np.isfinite(a)) or np.any((a < amin) | (a > amax_limit)):
        raise ValueError(f"Out-of-table a_max at t={time[i]:g} Myr.")
    return a


def effective_kappa(i, wavelength_cm, amax):
    """
    Mobile-solid-MASS-weighted DSHARP absorption opacity [cm^2/g].

    k_eff = ∫ R * (k_dust Sigma_dust + k_peb Sigma_peb) dR
            / ∫ R * (Sigma_dust + Sigma_peb) dR.

    Constant 2*pi*AU^2 cancels in numerator and denominator.
    """
    k_dust = float(opacity(wavelength_cm, amin))
    k_peb = np.asarray(opacity(wavelength_cm, amax), dtype=float)

    numerator = np.trapezoid(
        R * (k_dust * sigma_d[i] + k_peb * sigma_p[i]), R
    )
    denominator = np.trapezoid(R * (sigma_d[i] + sigma_p[i]), R)

    if not np.isfinite(numerator) or denominator <= 0:
        raise ValueError(f"Invalid effective opacity at t={time[i]:g} Myr.")
    return numerator / denominator


k13 = np.empty(len(time))
k9 = np.empty(len(time))

for i in range(len(time)):
    amax = pebble_amax(i)
    k13[i] = effective_kappa(i, WAVELENGTHS_CM[0], amax)
    k9[i] = effective_kappa(i, WAVELENGTHS_CM[1], amax)

if np.any(k13 <= 0) or np.any(k9 <= 0):
    raise ValueError("Effective opacity must be positive for logarithmic fit.")

# Two-point power law:
# k_fit(lambda,t) = k13(t) * (1.3 mm / lambda)^beta_eff(t)
beta_eff = np.log(k13 / k9) / np.log(LAMBDA_RATIO)

# Check: our inferred slope MUST recover the second anchor exactly.
k9_reconstructed = k13 * (1.3 / 9.0) ** beta_eff
np.testing.assert_allclose(k9_reconstructed, k9, rtol=1e-12)

# Save numeric values for later analysis.
csv_path = FIGURE_DIR / "dsharp_effective_beta_vs_time.csv"
table = np.column_stack((time, k13, k9, beta_eff))
np.savetxt(
    csv_path, table, delimiter=",",
    header="time_Myr,kappa_effective_1p3_mm_cm2_g,kappa_effective_9_mm_cm2_g,beta_eff",
    comments=""
)

# --- Diagnostic figure: both NORMALIZATION and SLOPE ---
fig, (ax1, ax2) = plt.subplots(
    2, 1, figsize=(9, 8), sharex=True, constrained_layout=True
)

ax1.plot(time, k13, "o-", label="DSHARP effective, 1.3 mm")
ax1.plot(time, k9, "s-", label="DSHARP effective, 9 mm")
ax1.axhline(
    kappa_survey(0.13), color="C0", ls="--", alpha=0.6,
    label="Survey opacity, 1.3 mm"
)
ax1.axhline(
    kappa_survey(0.90), color="C1", ls="--", alpha=0.6,
    label="Survey opacity, 9 mm"
)
ax1.set_yscale("log")
ax1.set_ylabel(r"$\kappa_{\rm eff}$ [cm$^2$ g$^{-1}$]")
ax1.set_title("DSHARP effective opacity: normalization and slope")
ax1.legend(ncol=2, fontsize=9)
ax1.grid(alpha=0.2)

ax2.plot(time, beta_eff, "ko-", label=r"DSHARP $\beta_{\rm eff}(t)$")
ax2.axhline(1.0, color="C3", ls="--", label=r"Standard observer $\beta=1$")
ax2.set_xlabel("Simulation time [Myr]")
ax2.set_ylabel(r"$\beta_{\rm eff}$ (1.3 to 9 mm)")
ax2.legend()
ax2.grid(alpha=0.2)
ax2.set_xlim(left=0, right=max(3.0, float(time[-1])))

png_path = FIGURE_DIR / "dsharp_effective_beta_vs_time.png"
fig.savefig(png_path, dpi=200, bbox_inches="tight")
plt.close(fig)

# --- Report useful snapshots ---
print("\nPhysical DSHARP effective opacities and two-point slopes")
print(f"{'Time [Myr]':>10}  {'k1.3':>12}  {'k9':>12}  {'beta_eff':>10}")
print("-" * 52)
for t, a, b, beta in table:
    print(f"{t:10.3f}  {a:12.5g}  {b:12.5g}  {beta:10.4f}")

i_early = int(np.argmin(abs(time - 0.01)))
i_late = len(time) - 1
for name, i in [("Early evolved", i_early), ("Final", i_late)]:
    print(
        f"\n{name} ({time[i]:g} Myr): "
        f"k_fit(lambda) = {k13[i]:.5g} * (1.3 mm / lambda)^{beta_eff[i]:.4f} "
        f"cm^2/g, with lambda in mm."
    )

print("\nSaved:", png_path)
print("Saved:", csv_path)


# --- Visual check: draw straight power-law lines through both endpoints ---
# The dashed power law must match DSHARP at 1.3 and 9 mm by construction.
wavelength_mm = np.geomspace(1.3, 9.0, 90)
fig2, ax = plt.subplots(figsize=(9, 6), constrained_layout=True)
ax.plot(
    wavelength_mm,
    kappa_survey(wavelength_mm / 10.0),
    "k:", lw=2, label=r"Standard survey $\beta=1$"
)
for label, i, color in [
    ("0.01 Myr", i_early, "C0"),
    (f"{time[i_late]:g} Myr", i_late, "C1"),
]:
    amax = pebble_amax(i)
    dsharp_spectrum = np.array(
        [effective_kappa(i, lam_mm / 10.0, amax)
         for lam_mm in wavelength_mm]
    )
    powerlaw_fit = k13[i] * (1.3 / wavelength_mm) ** beta_eff[i]
    ax.plot(
        wavelength_mm, dsharp_spectrum, color=color, lw=2.5,
        label=f"Physical DSHARP, {label}"
    )
    ax.plot(
        wavelength_mm, powerlaw_fit, color=color, ls="--",
        label=rf"2-point fit, {label}: $\beta={beta_eff[i]:.2f}$"
    )
    ax.scatter([1.3, 9.0], [k13[i], k9[i]],
               color=color, zorder=5)

ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlim(1.3, 9.0)
ax.set_xlabel("Wavelength [mm]")
ax.set_ylabel(r"Opacity [cm$^2$ g$^{-1}$]")
ax.set_title("Two-point DSHARP-calibrated power laws")
ax.legend(fontsize=9)
ax.grid(alpha=0.2)
fit_png_path = FIGURE_DIR / "dsharp_two_point_fits.png"
fig2.savefig(fit_png_path, dpi=200, bbox_inches="tight")
plt.close(fig2)
print("Saved:", fit_png_path)
# ============================================================
# Fixed opacity prescription calibrated over 1-3 Myr
# ============================================================

mask = (time >= 1.0) & (time <= 3.0)

# Geometric means of the effective opacities
k13_fixed = np.exp(np.mean(np.log(k13[mask])))
k9_fixed = np.exp(np.mean(np.log(k9[mask])))

# Fit the slope through those two mean opacities
beta_fixed = (
    np.log(k13_fixed / k9_fixed)
    / np.log(9.0 / 1.3)
)

print("\nFixed DSHARP-calibrated observer prescription")
print(f"kappa_1.3 = {k13_fixed:.6f} cm^2/g")
print(f"kappa_9   = {k9_fixed:.6f} cm^2/g")
print(f"beta      = {beta_fixed:.6f}")
