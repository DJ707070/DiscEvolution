#!/usr/bin/env python3
"""Determine which radii produce the 1.3-mm and 9-mm continuum flux.

Uses the *unchanged* v2 simulation, two-component DSHARP opacities,
physical T(R), and full intensity I=B_nu(T)*(1-exp(-tau)).
No new observer opacity/temperature prescription is fitted here.

Put this file in DiscEvolution/example/StartHere and run:
    python diagnose_radial_emission_origin.py

Outputs (inside figures_Sachdeva_v2_psi0p01_mass):
    radial_emission_origin_quantified.png
    radial_emission_origin_quantified.csv
"""

from pathlib import Path
import h5py
import matplotlib.pyplot as plt
import numpy as np

from DiscEvolution.constants import AU
from DiscEvolution.opacity import Birnstiel2018

HERE = Path(__file__).resolve().parent
OUTPUT_DIR = HERE / 'output_Sachdeva_v2_psi0p01'
FIG_DIR = HERE / 'figures_Sachdeva_v2_psi0p01_mass'
FIG_DIR.mkdir(parents=True, exist_ok=True)

RHO_S_SIM = 1.0                # g/cm^3, from DustGrowthTwoPop default; verify run override
TIMES_TO_PLOT = [0.01, 1.0, 3.0]  # Myr: early evolved, intermediate, final
WAVELENGTHS = {'1.3 mm': 0.13, '9 mm': 0.90}  # wavelengths in cm
H = 6.62607015e-27            # erg*s
C = 2.99792458e10             # cm/s
KB = 1.380649e-16             # erg/K


def B_nu(wavelength_cm, temperature):
    """Planck function B_nu in cgs (specific intensity per steradian)."""
    nu = C / wavelength_cm
    x = H * nu / (KB * np.asarray(temperature, dtype=float))
    return (2.0 * H * nu**3 / C**2) / np.expm1(x)


def cumulative_area_integral(R_AU, profile):
    """Cumulative integral of 2*pi*R*profile*dR, with R in AU."""
    integrand = 2.0 * np.pi * AU**2 * R_AU * profile
    pieces = (R_AU[1:] - R_AU[:-1]) * (
        integrand[1:] + integrand[:-1]
    ) / 2.0
    return np.concatenate(([0.0], np.cumsum(pieces)))


def enclosed_radius(R_AU, cumulative, fraction):
    """Radius enclosing a fraction of total flux or mass."""
    if cumulative[-1] <= 0 or not np.isfinite(cumulative[-1]):
        raise ValueError('Nonpositive total integral')
    normalized = cumulative / cumulative[-1]
    return float(np.interp(fraction, normalized, R_AU))


def fraction_inside(R_AU, cumulative, radius_AU):
    return float(np.interp(radius_AU, R_AU, cumulative) / cumulative[-1])


h5_files = list(OUTPUT_DIR.glob('*.h5'))
if not h5_files:
    raise FileNotFoundError(f'No .h5 files found in {OUTPUT_DIR}')
h5_path = max(h5_files, key=lambda p: p.stat().st_mtime)
print('Reading simulation:', h5_path)

with h5py.File(h5_path, 'r') as f:
    R = np.asarray(f['R'][:], float)                  # AU
    time = np.asarray(f['time_snap'][:], float)       # Myr
    sigma_g = np.asarray(f['Sigma_G'][:], float)      # g/cm^2
    sigma_d = np.asarray(f['Sigma_dust'][:], float)
    sigma_p = np.asarray(f['Sigma_pebbles'][:], float)
    T = np.asarray(f['T'][:], float)                  # K
    if 'Sigma_pebble_size' in f:
        saved_size = np.asarray(f['Sigma_pebble_size'][:], float)
        St = None
        print('Grain size: using Sigma_pebble_size')
    elif 'St_pebbles' in f:
        St = np.asarray(f['St_pebbles'][:], float)
        saved_size = None
        print('Grain size: reconstructed from St_pebbles, rho_s = 1 g/cm^3')
    else:
        raise KeyError('HDF5 needs Sigma_pebble_size or St_pebbles')

if R.ndim != 1 or np.any(R <= 0) or np.any(np.diff(R) <= 0):
    raise ValueError('R must be positive and strictly increasing.')
shape = (len(time), len(R))
for name, arr in [('gas', sigma_g), ('dust', sigma_d), ('pebbles', sigma_p), ('T', T)]:
    if arr.shape != shape:
        raise ValueError(f'{name} shape {arr.shape}; expected {shape}')
if np.any(T <= 0) or np.any(sigma_d < 0) or np.any(sigma_p < 0):
    raise ValueError('Invalid nonpositive T or negative solid surface density.')

opacity = Birnstiel2018()
amin = float(opacity._amax_min)
amax_limit = float(opacity._amax_max)


def pebble_amax_at(i):
    if saved_size is not None:
        amax = saved_size[i].copy()
    else:
        # Epstein St=pi*a*rho_s/(2*Sigma_g), inverted.
        amax = 2.0 * St[i] * sigma_g[i] / (np.pi * RHO_S_SIM)
    amax[np.isclose(amax, amin, rtol=1e-10, atol=0)] = amin
    amax[np.isclose(amax, amax_limit, rtol=1e-10, atol=0)] = amax_limit
    if not np.all(np.isfinite(amax)) or np.any(amax < amin) or np.any(amax > amax_limit):
        raise ValueError(f'a_max outside DSHARP bounds at t={time[i]:g} Myr')
    return amax


selected_indices = []
for requested in TIMES_TO_PLOT:
    i = int(np.argmin(np.abs(time - requested)))
    if i not in selected_indices:
        selected_indices.append(i)
print('Selected snapshots [Myr]:', [float(time[i]) for i in selected_indices])

colors = {'1.3 mm': 'tab:blue', '9 mm': 'tab:orange'}
fig, axs = plt.subplots(len(selected_indices), 3, figsize=(17, 12),
                        squeeze=False, constrained_layout=True)
rows = []

print('\nFlux origins (from full I_nu = B_nu(T)*(1-exp(-tau))):')
print(f"{'t[Myr]':>7} {'lambda':>7} {'R10[AU]':>10} {'R50[AU]':>10} "
      f"{'R90[AU]':>10} {'T(R50)[K]':>11} {'F<10AU':>9} {'F<30AU':>9} {'max(tau)':>10}")

for row_i, i in enumerate(selected_indices):
    current_t = time[i]
    amax = pebble_amax_at(i)
    sigma_mobile = sigma_d[i] + sigma_p[i]
    mass_cum = cumulative_area_integral(R, sigma_mobile)
    if mass_cum[-1] <= 0:
        raise ValueError(f'No mobile solids at t={current_t:g} Myr')
    mass_r50 = enclosed_radius(R, mass_cum, 0.5)

    axT, axKernel, axCum = axs[row_i]
    axT.plot(R, T[i], color='black', lw=2, label='Physical T(R)')
    axT.axhline(20, color='gray', ls='--', alpha=0.75, label='Observer 20 K')
    axT.axhline(30, color='gray', ls=':', alpha=0.75, label='Observer 30 K')

    # These profiles integrate to 1 when integrated over d ln R.
    mass_per_logR_fraction = (
        2.0 * np.pi * AU**2 * R**2 * sigma_mobile / mass_cum[-1]
    )
    axKernel.plot(R, mass_per_logR_fraction, color='0.3', ls='--', lw=1.8,
                  label='Mobile mass')
    axCum.plot(R, mass_cum / mass_cum[-1], color='0.35', ls='--', lw=1.8,
               label='Mobile mass')
    axCum.axhline(0.5, color='0.65', ls=':', lw=1.2)
    axCum.axvline(mass_r50, color='0.5', ls=':', lw=1.2)

    for wav_name, lam_cm in WAVELENGTHS.items():
        kd = float(opacity(lam_cm, amin))
        kp = np.asarray(opacity(lam_cm, amax), dtype=float)
        tau = kd * sigma_d[i] + kp * sigma_p[i]  # face-on
        intensity = B_nu(lam_cm, T[i]) * (-np.expm1(-tau))
        flux_cum = cumulative_area_integral(R, intensity)
        total = flux_cum[-1]
        if not np.isfinite(total) or total <= 0:
            raise ValueError(f'Invalid flux at t={current_t:g} Myr, lambda={wav_name}')

        # Fraction of F_nu d^2 contributed PER unit logarithmic R.
        flux_kernel = 2.0 * np.pi * AU**2 * R**2 * intensity / total
        r10 = enclosed_radius(R, flux_cum, 0.1)
        r50 = enclosed_radius(R, flux_cum, 0.5)
        r90 = enclosed_radius(R, flux_cum, 0.9)
        t_r50 = float(np.interp(r50, R, T[i]))
        f10 = fraction_inside(R, flux_cum, 10.0)
        f30 = fraction_inside(R, flux_cum, 30.0)

        axT.axvline(r50, color=colors[wav_name], alpha=0.8,
                    label=f'{wav_name} half-light radius')
        axKernel.plot(R, flux_kernel, lw=2, color=colors[wav_name],
                      label=f'{wav_name} flux')
        axCum.plot(R, flux_cum / total, lw=2, color=colors[wav_name],
                   label=f'{wav_name} flux')
        axCum.axvline(r50, color=colors[wav_name], alpha=0.55, ls=':')

        print(f'{current_t:7.3f} {wav_name:>7} {r10:10.2f} {r50:10.2f} '
              f'{r90:10.2f} {t_r50:11.2f} {f10:9.3f} {f30:9.3f} {np.max(tau):10.3f}')
        rows.append([current_t, 1.3 if wav_name == '1.3 mm' else 9.0,
                     r10, r50, r90, mass_r50, t_r50, f10, f30,
                     float(np.max(tau)), total])

    axT.set_title(f'{current_t:g} Myr: physical temperature')
    axKernel.set_title(f'{current_t:g} Myr: contribution per ln R')
    axCum.set_title(f'{current_t:g} Myr: cumulative fractions')

    for ax in [axT, axKernel, axCum]:
        ax.set_xscale('log')
        ax.set_xlim(R[0], R[-1])
        ax.grid(alpha=0.15)
        ax.set_xlabel('Radius [AU]')
    axT.set_yscale('log')
    axT.set_ylabel('Temperature [K]')
    axKernel.set_ylabel(r'$d(fraction)/d\ln R$')
    axCum.set_ylabel('Fraction enclosed')
    axCum.set_ylim(0, 1.02)
    axT.legend(fontsize=8)
    axKernel.legend(fontsize=8)
    axCum.legend(fontsize=8)

fig.suptitle('Where do mobile mass and 1.3/9 mm continuum emission originate?',
             fontsize=16)
out_png = FIG_DIR / 'radial_emission_origin_quantified.png'
fig.savefig(out_png, dpi=190, bbox_inches='tight')
plt.close(fig)

out_csv = FIG_DIR / 'radial_emission_origin_quantified.csv'
np.savetxt(
    out_csv, np.asarray(rows), delimiter=',', comments='',
    header=('time_Myr,wavelength_mm,R10_AU,R50_AU,R90_AU,'
            'R50_mobile_mass_AU,T_at_R50_K,flux_fraction_inside_10AU,'
            'flux_fraction_inside_30AU,max_optical_depth,Fnu_times_d2_cgs')
)
print('\nSaved:', out_png)
print('Saved:', out_csv)
print('\nInterpretation: Compare R50_9mm vs R50_1.3mm and the T(R50) values.')
print('A smaller 9-mm half-light radius would support more centrally concentrated emission.')
print('It is NOT sufficient by itself to explain equivalent temperature: inspect the full flux kernels.')
