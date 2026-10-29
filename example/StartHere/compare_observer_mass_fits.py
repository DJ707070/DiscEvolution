#!/usr/bin/env python3
"""
Compare inferred masses using:
  1. Standard Beckwith/Appelgren observer opacity (beta=1)
  2. One FIXED DSHARP-calibrated power law, fit to 1–3 Myr snapshots

Both cases use the EXACT SAME simulated DSHARP emission.
Only the observer-side flux-to-mass conversion changes.

Put this script in: DiscEvolution/example/StartHere/
Run: python compare_observer_mass_fits.py
"""

from pathlib import Path
import h5py
import matplotlib.pyplot as plt
import numpy as np

from DiscEvolution.constants import AU, Msun
from DiscEvolution.opacity import Birnstiel2018
from DiscEvolution.observables import (
    frequency_from_wavelength,
    intensity_nu,
    flux_distance_squared,
    observable_dust_mass,
    kappa_nu_obs,
)

# ------------------------------------------------------------
# Paths and existing model assumptions
# ------------------------------------------------------------
HERE = Path(__file__).resolve().parent
OUTPUT_DIR = HERE / "output_Sachdeva_v2_psi0p01"
FIG_DIR = HERE / "figures_Sachdeva_v2_psi0p01_mass"
FIG_DIR.mkdir(parents=True, exist_ok=True)

RHO_S_SIM = 1.0       # g/cm^3 for Epstein size reconstruction
COS_I = 1.0          # face-on
T_OBS = 20.0         # K, same as existing observable-mass script
LAM13_CM = 0.13      # 1.3 mm
LAM9_CM = 0.90       # 9 mm
NU13 = frequency_from_wavelength(LAM13_CM)
NU9 = frequency_from_wavelength(LAM9_CM)

# Which snapshots to use to choose ONE fixed (kappa_1.3, beta):
FIT_TIME_MIN_MYR = 1.0
FIT_TIME_MAX_MYR = 3.0

# ------------------------------------------------------------
# Read the unchanged v2 simulation
# ------------------------------------------------------------
files = list(OUTPUT_DIR.glob("*.h5"))
if not files:
    raise FileNotFoundError(f"No .h5 files in {OUTPUT_DIR}")
h5_path = max(files, key=lambda p: p.stat().st_mtime)
print("\nReading:", h5_path)

with h5py.File(h5_path, "r") as f:
    R = np.asarray(f["R"][:], dtype=float)          # AU
    time = np.asarray(f["time_snap"][:], dtype=float)  # Myr
    sigma_g = np.asarray(f["Sigma_G"][:], dtype=float)
    sigma_d = np.asarray(f["Sigma_dust"][:], dtype=float)
    sigma_p = np.asarray(f["Sigma_pebbles"][:], dtype=float)
    sigma_plan = np.asarray(f["Sigma_planetesimals"][:], dtype=float)
    T = np.asarray(f["T"][:], dtype=float)

    if "Sigma_pebble_size" in f:
        size_saved = np.asarray(f["Sigma_pebble_size"][:], dtype=float)
        st_saved = None
    elif "St_pebbles" in f:
        size_saved = None
        st_saved = np.asarray(f["St_pebbles"][:], dtype=float)
    else:
        raise KeyError("Need Sigma_pebble_size or St_pebbles in HDF5.")

if R.ndim != 1 or np.any(np.diff(R) <= 0):
    raise ValueError("R must be a strictly increasing 1D array.")
for name, x in [
    ("sigma_g", sigma_g), ("sigma_d", sigma_d),
    ("sigma_p", sigma_p), ("sigma_plan", sigma_plan), ("T", T),
]:
    if x.shape != (len(time), len(R)):
        raise ValueError(f"Unexpected shape for {name}: {x.shape}")


# ------------------------------------------------------------
# The SAME two-component physical DSHARP opacity as before
# ------------------------------------------------------------
opacity = Birnstiel2018()
amin = opacity._amax_min
amax_limit = opacity._amax_max

def pebble_amax(i):
    if size_saved is not None:
        a = size_saved[i].copy()
    else:
        a = (
            2.0 * st_saved[i] * sigma_g[i]
            / (np.pi * RHO_S_SIM)
        )
    # Correct only near-boundary floating-point roundoff.
    a[np.isclose(a, amin, rtol=1e-10, atol=0)] = amin
    a[np.isclose(a, amax_limit, rtol=1e-10, atol=0)] = amax_limit
    if not np.all(np.isfinite(a)) or np.any(a < amin) or np.any(a > amax_limit):
        raise ValueError(f"Invalid a_max at t={time[i]:g} Myr.")
    return a

def integrated_mass_msun(sigma):
    return (
        2.0 * np.pi * AU**2 * np.trapezoid(R * sigma, R)
        / Msun
    )

def mass_weighted_opacity(i, k_dust, k_peb):
    numerator = np.trapezoid(
        R * (k_dust * sigma_d[i] + k_peb * sigma_p[i]), R
    )
    denominator = np.trapezoid(R * (sigma_d[i] + sigma_p[i]), R)
    if denominator <= 0:
        raise ValueError(f"No mobile solids at t={time[i]:g} Myr.")
    return numerator / denominator

k_dust_13 = float(opacity(LAM13_CM, amin))
k_dust_9 = float(opacity(LAM9_CM, amin))

n = len(time)
mobile = np.empty(n)
tracked = np.empty(n)
k_eff_13 = np.empty(n)
k_eff_9 = np.empty(n)
mass_std_13 = np.empty(n)
mass_std_9 = np.empty(n)

# ------------------------------------------------------------
# Generate physical synthetic flux, unchanged from previous work
# ------------------------------------------------------------
for i in range(n):
    amax = pebble_amax(i)
    k_peb_13 = np.asarray(opacity(LAM13_CM, amax), dtype=float)
    k_peb_9 = np.asarray(opacity(LAM9_CM, amax), dtype=float)

    k_eff_13[i] = mass_weighted_opacity(i, k_dust_13, k_peb_13)
    k_eff_9[i] = mass_weighted_opacity(i, k_dust_9, k_peb_9)

    # Physical optical depth. DSHARP is NOT replaced by fitted opacity.
    tau_13 = (
        k_dust_13 * sigma_d[i] + k_peb_13 * sigma_p[i]
    ) / COS_I
    tau_9 = (
        k_dust_9 * sigma_d[i] + k_peb_9 * sigma_p[i]
    ) / COS_I

    I_13 = intensity_nu(NU13, T[i], tau_13)
    I_9 = intensity_nu(NU9, T[i], tau_9)

    Fd2_13 = flux_distance_squared(R, I_13, COS_I)
    Fd2_9 = flux_distance_squared(R, I_9, COS_I)

    # Standard observer masses, using the SAME library routine as before.
    mass_std_13[i] = observable_dust_mass(Fd2_13, NU13, T_OBS) / Msun
    mass_std_9[i] = observable_dust_mass(Fd2_9, NU9, T_OBS) / Msun

    mobile[i] = integrated_mass_msun(sigma_d[i] + sigma_p[i])
    tracked[i] = mobile[i] + integrated_mass_msun(sigma_plan[i])

# ------------------------------------------------------------
# Derive a SINGLE fixed observer power law from 1–3 Myr DSHARP.
# Important: fitting is in LOG opacity, not arithmetic opacity.
# ------------------------------------------------------------
mask = (
    (time >= FIT_TIME_MIN_MYR - 1e-9)
    & (time <= FIT_TIME_MAX_MYR + 1e-9)
)
if not np.any(mask):
    raise ValueError("No snapshots in chosen calibration period.")

k13_fixed = float(np.exp(np.mean(np.log(k_eff_13[mask]))))
k9_fixed = float(np.exp(np.mean(np.log(k_eff_9[mask]))))
beta_fixed = float(np.log(k13_fixed / k9_fixed) / np.log(9.0 / 1.3))

def kappa_fit(lam_mm):
    """New, time-INDEPENDENT observer-side opacity, cm^2/g."""
    return k13_fixed * (1.3 / np.asarray(lam_mm))**beta_fixed

# Validate that the fixed law crosses both calibration anchors.
np.testing.assert_allclose(kappa_fit(1.3), k13_fixed, rtol=1e-12)
np.testing.assert_allclose(kappa_fit(9.0), k9_fixed, rtol=1e-12)

kstd13 = float(kappa_nu_obs(NU13))
kstd9 = float(kappa_nu_obs(NU9))

# SAME synthetic flux and same T_obs.
# M_obs = Fnu*d^2/[kappa_assumed*Bnu(T_obs)].
# So the mass simply rescales inversely with the observer opacity.
mass_fit_13 = mass_std_13 * (kstd13 / k13_fixed)
mass_fit_9 = mass_std_9 * (kstd9 / k9_fixed)

recovery_std_13 = mass_std_13 / mobile
recovery_std_9 = mass_std_9 / mobile
recovery_fit_13 = mass_fit_13 / mobile
recovery_fit_9 = mass_fit_9 / mobile

print("\nCalibrating fixed opacity from snapshots:", time[mask], "Myr")
print(f"  fixed kappa(1.3 mm) = {k13_fixed:.6f} cm^2/g")
print(f"  fixed kappa(9 mm)   = {k9_fixed:.6f} cm^2/g")
print(f"  fixed beta          = {beta_fixed:.6f}")
print(f"  standard kappa(1.3) = {kstd13:.6f} cm^2/g")
print(f"  standard kappa(9)   = {kstd9:.6f} cm^2/g")

print("\nMass recovery (M_observed / M_mobile):")
print(f"{'t [Myr]':>8} {'std 1.3':>10} {'fit 1.3':>10} {'std 9':>10} {'fit 9':>10}")
for i in range(n):
    print(
        f"{time[i]:8.3f} {recovery_std_13[i]:10.3f} "
        f"{recovery_fit_13[i]:10.3f} {recovery_std_9[i]:10.3f} "
        f"{recovery_fit_9[i]:10.3f}"
    )

# ------------------------------------------------------------
# Plot 1: inferred masses vs actual mobile/tracked masses
# ------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(14, 5.5), sharey=True, constrained_layout=True)
for ax, wav, standard, fitted in [
    (axes[0], "1.3 mm", mass_std_13, mass_fit_13),
    (axes[1], "9 mm", mass_std_9, mass_fit_9),
]:
    ax.plot(time, tracked, ":", color="0.5", linewidth=2, label="All tracked solids")
    ax.plot(time, mobile, "k-", linewidth=2, label="True mobile solids")
    ax.plot(time, standard, "o-", color="C3", label=r"Standard survey ($\beta=1$)")
    ax.plot(time, fitted, "s-", color="C0", label="Fixed DSHARP-calibrated law")
    ax.set_yscale("log")
    ax.set_xlabel("Time [Myr]")
    ax.set_title(wav)
    ax.grid(alpha=0.2)
    ax.legend(fontsize=9)
axes[0].set_ylabel(r"Mass [$M_\odot$]")
fig.suptitle("Mass inferred from the SAME physical DSHARP synthetic flux")
out_mass = FIG_DIR / "mass_standard_vs_dsharp_calibrated.png"
fig.savefig(out_mass, dpi=200, bbox_inches="tight")
plt.close(fig)

# ------------------------------------------------------------
# Plot 2: mass recovery fractions
# ------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(14, 5.5), sharey=True, constrained_layout=True)
for ax, wav, standard, fitted in [
    (axes[0], "1.3 mm", recovery_std_13, recovery_fit_13),
    (axes[1], "9 mm", recovery_std_9, recovery_fit_9),
]:
    ax.axhline(1, color="0.4", ls="--", label="Perfect recovery")
    ax.plot(time, standard, "o-", color="C3", label=r"Standard survey ($\beta=1$)")
    ax.plot(time, fitted, "s-", color="C0", label="Fixed DSHARP-calibrated law")
    ax.set_xlabel("Time [Myr]")
    ax.set_title(wav)
    ax.grid(alpha=0.2)
    ax.legend(fontsize=9)
axes[0].set_ylabel(r"$M_{\rm inferred}/M_{\rm mobile}$")
fig.suptitle("Does a fixed DSHARP-calibrated observer opacity improve mass recovery?")
out_recovery = FIG_DIR / "mass_recovery_standard_vs_dsharp_calibrated.png"
fig.savefig(out_recovery, dpi=200, bbox_inches="tight")
plt.close(fig)

# ------------------------------------------------------------
# Numeric output for reproducibility
# ------------------------------------------------------------
csv = FIG_DIR / "mass_standard_vs_dsharp_calibrated.csv"
columns = np.column_stack([
    time, mobile, tracked,
    mass_std_13, mass_fit_13, mass_std_9, mass_fit_9,
    recovery_std_13, recovery_fit_13,
    recovery_std_9, recovery_fit_9,
    k_eff_13, k_eff_9,
])
np.savetxt(
    csv, columns, delimiter=",", comments="",
    header=(
        "time_Myr,mobile_Msun,tracked_Msun,"
        "standard_mass_1p3_Msun,fitted_mass_1p3_Msun,"
        "standard_mass_9_Msun,fitted_mass_9_Msun,"
        "standard_recovery_1p3,fitted_recovery_1p3,"
        "standard_recovery_9,fitted_recovery_9,"
        "effective_dsharp_kappa_1p3,effective_dsharp_kappa_9"
    ),
)

print("\nSaved:", out_mass)
print("Saved:", out_recovery)
print("Saved:", csv)
