#!/usr/bin/env python3
"""
Validate the v2 synthetic mm-observation pipeline without retuning parameters.

Four mass-recovery estimates from the *same* simulated grain populations:
  1. Thin emission, everywhere at 20 K, inferred with snapshot-specific
     mass-weighted DSHARP opacity. This MUST recover M_mobile exactly.
  2. Thin emission, real T(R), inferred with the same physical opacity:
     isolates the emission-temperature weighting.
  3. Full I=B(T)*(1-exp(-tau)), inferred with the same physical opacity:
     adds optical-depth saturation.
  4. Full emission, inferred with the standard beta=1 survey opacity:
     additionally adds observer-side opacity mismatch.

Also checks the full standard-inference result against the earlier
compare_observer_mass_fits.py CSV when that file is present.

Run from the directory containing this file:
    python validate_dsharp_emission.py
"""

from pathlib import Path
import h5py
import matplotlib.pyplot as plt
import numpy as np

from DiscEvolution.constants import AU, Msun
from DiscEvolution.opacity import Birnstiel2018

HERE = Path(__file__).resolve().parent
OUTPUT_DIR = HERE / "output_Sachdeva_v2_psi0p01"
FIG_DIR = HERE / "figures_Sachdeva_v2_psi0p01_mass"
FIG_DIR.mkdir(exist_ok=True, parents=True)

# Match existing analysis choices; audit RHO_S_SIM in DiscEvolution/dust.py.
RHO_S_SIM = 1.0         # g cm^-3; used only if reconstructing a_max from St
T_OBS = 20.0            # K; convention for observer mass inversion
COS_I = 1.0            # face-on, same as the existing analysis
WAVELENGTHS = {"1.3 mm": 0.13, "9 mm": 0.90}  # cm

# Physical constants (cgs)
H = 6.62607015e-27       # erg s
C = 2.99792458e10        # cm s^-1
KB = 1.380649e-16        # erg K^-1


def planck_nu(lam_cm, temp_K):
    """Return B_nu in erg s^-1 cm^-2 Hz^-1 sr^-1 (CGS)."""
    temp_K = np.asarray(temp_K, dtype=float)
    if np.any(~np.isfinite(temp_K)) or np.any(temp_K <= 0):
        raise ValueError("Temperatures must be finite and positive")
    nu = C / lam_cm
    x = H * nu / (KB * temp_K)
    return (2.0 * H * nu**3 / C**2) / np.expm1(x)


def invert_planck_nu(lam_cm, intensity_Bnu):
    """Return T such that B_nu(T) == intensity_Bnu (exact Planck inverse)."""
    nu = C / lam_cm
    prefactor = 2.0 * H * nu**3 / C**2
    return (H * nu / KB) / np.log1p(prefactor / intensity_Bnu)


def area_integral(R_AU, radial_integrand):
    """Integral dA * quantity; dA = 2 pi R dR, radius in AU."""
    return 2.0 * np.pi * AU**2 * np.trapezoid(
        R_AU * radial_integrand, R_AU
    )


def survey_kappa(lam_cm):
    """Beckwith-style kappa=10*(nu/1000 GHz), per gram of dust."""
    return 10.0 * (C / lam_cm / 1.0e12)


files = list(OUTPUT_DIR.glob("*.h5"))
if not files:
    raise FileNotFoundError(f"No HDF5 simulation found in {OUTPUT_DIR}")
h5_path = max(files, key=lambda p: p.stat().st_mtime)
print("Simulation:", h5_path)

with h5py.File(h5_path, "r") as f:
    R = np.asarray(f["R"][:], dtype=float)
    time = np.asarray(f["time_snap"][:], dtype=float)
    sigma_g = np.asarray(f["Sigma_G"][:], dtype=float)
    sigma_d = np.asarray(f["Sigma_dust"][:], dtype=float)
    sigma_p = np.asarray(f["Sigma_pebbles"][:], dtype=float)
    T = np.asarray(f["T"][:], dtype=float)
    if "Sigma_pebble_size" in f:
        size_saved = np.asarray(f["Sigma_pebble_size"][:], dtype=float)
        st_saved = None
        size_source = "Sigma_pebble_size"
    elif "St_pebbles" in f:
        size_saved = None
        st_saved = np.asarray(f["St_pebbles"][:], dtype=float)
        size_source = "St_pebbles, with RHO_S_SIM=1 g/cm^3"
    else:
        raise KeyError("Need Sigma_pebble_size or St_pebbles in HDF5")

if R.ndim != 1 or np.any(np.diff(R) <= 0):
    raise ValueError("Expected strictly increasing 1D R grid")
shape = (len(time), len(R))
for name, val in [("Sigma_G", sigma_g), ("Sigma_dust", sigma_d),
                  ("Sigma_pebbles", sigma_p), ("T", T)]:
    if val.shape != shape:
        raise ValueError(f"{name} must have shape {shape}, found {val.shape}")
if np.any(sigma_d < 0) or np.any(sigma_p < 0):
    raise ValueError("Negative solid surface densities; check simulation output")

opacity = Birnstiel2018()
amin, amax_limit = opacity._amax_min, opacity._amax_max
print("Pebble size source:", size_source)
print(f"DSHARP size table: {amin:g} to {amax_limit:g} cm")


def amax_at(i):
    if size_saved is not None:
        a = size_saved[i].copy()
    else:
        a = 2.0 * st_saved[i] * sigma_g[i] / (np.pi * RHO_S_SIM)
    a[np.isclose(a, amin, rtol=1e-10, atol=0)] = amin
    a[np.isclose(a, amax_limit, rtol=1e-10, atol=0)] = amax_limit
    if (not np.all(np.isfinite(a)) or
            np.any(a < amin) or np.any(a > amax_limit)):
        raise ValueError(f"a_max outside DSHARP table at t={time[i]:g} Myr")
    return a


N = len(time)
results = {}
for name, lam in WAVELENGTHS.items():
    results[name] = {
        key: np.zeros(N) for key in [
            "kappa_eff", "M_mobile", "recovery_ideal", "recovery_thin_real",
            "recovery_full_physical", "recovery_survey", "T_equiv_thin",
            "optical_depth_suppression", "max_tau",
        ]
    }

for i in range(N):
    a = amax_at(i)
    sigma_mobile = sigma_d[i] + sigma_p[i]
    M_mobile_g = area_integral(R, sigma_mobile)
    if M_mobile_g <= 0:
        raise ValueError(f"No mobile mass at t={time[i]:g} Myr")

    for name, lam in WAVELENGTHS.items():
        d = results[name]
        kd = float(opacity(lam, amin))
        kp = np.asarray(opacity(lam, a), dtype=float)
        tau = kd * sigma_d[i] + kp * sigma_p[i]  # face-on; cos(i)=1
        if COS_I != 1.0:
            raise NotImplementedError("This validation intentionally assumes face-on viewing")

        B20 = float(planck_nu(lam, T_OBS))
        B_real = planck_nu(lam, T[i])
        kappa_eff = area_integral(R, tau) / M_mobile_g

        # These are F_nu * d^2, not actual flux at a chosen distance.
        # NB: intensity is per steradian, and the face-on projected area
        # integral is dA; no extra factor of pi belongs in the flux.
        Fd2_ideal = area_integral(R, tau * B20)
        Fd2_thin_real = area_integral(R, tau * B_real)
        Fd2_full_real = area_integral(R, -np.expm1(-tau) * B_real)

        # Inferred mass = (F_nu d^2)/(kappa_assumed * Bnu(Tobs)).
        ratio_ideal = Fd2_ideal / (kappa_eff * B20 * M_mobile_g)
        ratio_thin = Fd2_thin_real / (kappa_eff * B20 * M_mobile_g)
        ratio_full = Fd2_full_real / (kappa_eff * B20 * M_mobile_g)
        ratio_survey = Fd2_full_real / (survey_kappa(lam) * B20 * M_mobile_g)

        # For optically thin radiation, Bnu(T_equiv) =
        # (integral Bnu(T) kappa Sigma dA)/(integral kappa Sigma dA).
        B_equiv = Fd2_thin_real / (kappa_eff * M_mobile_g)
        T_equiv = invert_planck_nu(lam, B_equiv)

        d["M_mobile"][i] = M_mobile_g / Msun
        d["kappa_eff"][i] = kappa_eff
        d["recovery_ideal"][i] = ratio_ideal
        d["recovery_thin_real"][i] = ratio_thin
        d["recovery_full_physical"][i] = ratio_full
        d["recovery_survey"][i] = ratio_survey
        d["T_equiv_thin"][i] = T_equiv
        d["optical_depth_suppression"][i] = Fd2_full_real / Fd2_thin_real
        d["max_tau"][i] = np.max(tau)

# Numerical checks: idealized recovery is algebraically required to be 1.
max_error = max(
    np.max(abs(d["recovery_ideal"] - 1.0)) for d in results.values()
)
print(f"\nMaximum ideal 20-K thin closure error: {max_error:.3e}")
if max_error > 1e-10:
    raise AssertionError("FAILED idealized physical-opacity mass closure")
print("PASS: ideal 20-K optically thin flux recovers mobile mass to floating-point precision")

# Additional independent comparison with our previous script, when available.
old_csv = FIG_DIR / "mass_standard_vs_dsharp_calibrated.csv"
if old_csv.exists():
    old = np.atleast_1d(np.genfromtxt(old_csv, delimiter=",", names=True))
    if len(old) != N or not np.allclose(old["time_Myr"], time):
        raise ValueError("Previous CSV uses a different snapshot time grid")
    for name, col in [("1.3 mm", "standard_recovery_1p3"),
                      ("9 mm", "standard_recovery_9")]:
        prev = old[col]
        now = results[name]["recovery_survey"]
        rel_diff = np.max(np.abs(now - prev) / np.maximum(np.abs(prev), 1e-30))
        print(f"Independent standard-survey reconstruction, {name}: "
              f"maximum relative difference = {rel_diff:.3e}")
        if rel_diff > 1e-3:
            raise AssertionError(
                f"Standard survey reconstruction differs by >0.1% at {name}; "
                "check Planck function, integration units and observables helpers"
            )
    print("PASS: independently reconstructed standard survey masses match previous CSV")
else:
    print("Independent CSV check skipped: prior comparison CSV not present")

print("\n  t(Myr) lambda   k_eff    thin-20  thin-real  full-real  survey    T_equiv  full/thin")
for i in range(N):
    for name in WAVELENGTHS:
        d = results[name]
        print(f"{time[i]:8.3f} {name:6s} {d['kappa_eff'][i]:8.4f} "
              f"{d['recovery_ideal'][i]:8.4f} "
              f"{d['recovery_thin_real'][i]:10.4f} "
              f"{d['recovery_full_physical'][i]:10.4f} "
              f"{d['recovery_survey'][i]:8.4f} "
              f"{d['T_equiv_thin'][i]:8.2f} "
              f"{d['optical_depth_suppression'][i]:9.4f}")

# Plot A: add one source of observational bias at a time.
fig, axs = plt.subplots(1, 2, figsize=(14, 5.5), sharey=True, constrained_layout=True)
for ax, name in zip(axs, WAVELENGTHS):
    d = results[name]
    ax.plot(time, d["recovery_ideal"], "ko:", label="Ideal: thin + 20 K + DSHARP κeff")
    ax.plot(time, d["recovery_thin_real"], "o-", label="Thin + real T(R) + DSHARP κeff")
    ax.plot(time, d["recovery_full_physical"], "s-", label="Full τ + real T(R) + DSHARP κeff")
    ax.plot(time, d["recovery_survey"], "^-", label="Full τ + real T(R) + survey κ")
    ax.axhline(1, color="0.6", ls="--")
    ax.set_title(name)
    ax.set_xlabel("Simulation time [Myr]")
    ax.grid(alpha=0.2)
    ax.legend(fontsize=8)
axs[0].set_ylabel(r"$M_{\rm inferred}/M_{\rm mobile}$")
fig.suptitle("Controlled validation: opacity, temperature and optical depth")
plot1 = FIG_DIR / "dsharp_stepwise_physics_validation.png"
fig.savefig(plot1, dpi=200, bbox_inches="tight")
plt.close(fig)

# Plot B: effective brightness temperature, before optical-depth saturation.
fig, ax = plt.subplots(figsize=(9, 5.5), constrained_layout=True)
for name in WAVELENGTHS:
    ax.plot(time, results[name]["T_equiv_thin"], "o-", label=name)
ax.axhline(20, color="0.5", ls="--", label="20 K observer assumption")
ax.axhline(30, color="0.5", ls=":", label="30 K alternative")
ax.set_xlabel("Simulation time [Myr]")
ax.set_ylabel("Opacity-weighted equivalent temperature [K]")
ax.set_title("Different wavelengths can sample different effective temperatures")
ax.legend()
ax.grid(alpha=0.2)
plot2 = FIG_DIR / "dsharp_equivalent_emission_temperature.png"
fig.savefig(plot2, dpi=200, bbox_inches="tight")
plt.close(fig)

out_csv = FIG_DIR / "dsharp_stepwise_physics_validation.csv"
cols = [time]
headers = ["time_Myr"]
for name, short in [("1.3 mm", "1p3"), ("9 mm", "9")]:
    for key in ["kappa_eff", "M_mobile", "recovery_ideal", "recovery_thin_real",
                "recovery_full_physical", "recovery_survey", "T_equiv_thin",
                "optical_depth_suppression", "max_tau"]:
        cols.append(results[name][key]); headers.append(f"{key}_{short}")
np.savetxt(out_csv, np.column_stack(cols), delimiter=",", header=",".join(headers), comments="")

print("\nSaved:", plot1)
print("Saved:", plot2)
print("Saved:", out_csv)
