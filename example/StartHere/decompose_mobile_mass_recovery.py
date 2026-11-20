from pathlib import Path
import csv
import h5py
import numpy as np
import matplotlib.pyplot as plt

from DiscEvolution.constants import AU
from DiscEvolution.opacity import Birnstiel2018
from DiscEvolution.observables import (
    frequency_from_wavelength,
    intensity_nu,
    flux_distance_squared,
    observable_dust_mass,
    kappa_nu_obs,
)

BASE = Path("experiments")
OUT = Path("figures_stellar_mass_comparison")
OUT.mkdir(exist_ok=True)

GRID_NAMES = [
    ("stellar_mass_grid_full_v1", "Fixed disc mass"),
    ("stellar_mass_grid_mdisc_scaled_v1", "Scaled disc mass"),
]

STARS = [0.3, 0.4, 0.5, 0.6, 0.7]
AGES = [1.0, 2.0, 3.0]
WAVELENGTHS = [(0.13, "1.3 mm"), (0.90, "9 mm")]

T_OBS = 20.0
KAPPA_13 = 0.973209
BETA = 1.969134
RHO_S = 1.0

# Physical constants in CGS
H = 6.62607015e-27
C = 2.99792458e10
KB = 1.380649e-16

opacity = Birnstiel2018()
AMIN = opacity._amax_min
AMAX = opacity._amax_max


def planck(nu, temp):
    return (
        2 * H * nu**3 / C**2
        / np.expm1(H * nu / (KB * temp))
    )


def integrate(r, arr):
    return np.trapezoid(
        2 * np.pi * r * arr, r
    ) * AU**2


rows = []

for grid, grid_label in GRID_NAMES:

    for star in STARS:

        prefix = f"mstar{star:.2f}".replace(".", "p") + "_*"
        files = list(
            (BASE / grid).glob(prefix + "/output/*.h5")
        )

        if len(files) != 1:
            raise RuntimeError(
                f"Expected one HDF5 for {grid} / {star}: {files}"
            )

        with h5py.File(files[0], "r") as f:

            r = f["R"][:]
            times = f["time_snap"][:]

            for age in AGES:

                idx = np.flatnonzero(
                    np.isclose(times, age, atol=1e-9)
                )

                if len(idx) != 1:
                    raise ValueError(
                        f"Missing {age} Myr in {files[0]}"
                    )

                i = int(idx[0])

                dust = f["Sigma_dust"][i]
                peb = f["Sigma_pebbles"][i]
                gas = f["Sigma_G"][i]
                temp = f["T"][i]

                if "Sigma_pebble_size" in f:
                    amax = f["Sigma_pebble_size"][i]
                else:
                    st = f["St_pebbles"][i]
                    amax = 2 * st * gas / (np.pi * RHO_S)

                if (
                    not np.all(np.isfinite(amax))
                    or np.any(amax < AMIN * (1 - 1e-10))
                ):
                    raise ValueError(
                        f"Invalid amax at {age} Myr: {files[0]}"
                    )

                # Cap opacity lookup only, not physical grain sizes.
                a_for_opacity = np.clip(amax, AMIN, AMAX)

                mobile_mass = integrate(r, dust + peb)

                if mobile_mass <= 0:
                    raise ValueError("Nonpositive mobile mass")

                for wavelength, label in WAVELENGTHS:

                    nu = frequency_from_wavelength(wavelength)

                    # Physical two-component DSHARP opacity
                    k_small = float(
                        np.asarray(opacity(wavelength, AMIN))
                    )
                    k_peb = np.asarray(
                        opacity(wavelength, a_for_opacity)
                    )

                    tau = k_small * dust + k_peb * peb

                    if (
                        np.any(tau < 0)
                        or not np.all(np.isfinite(tau))
                    ):
                        raise ValueError("Invalid optical depth")

                    # 1. Effective physical opacity
                    kappa_eff = (
                        integrate(r, tau) / mobile_mass
                    )

                    # 2. Actual and optically thin fluxes
                    bnu = planck(nu, temp)

                    thin_flux = flux_distance_squared(
                        r, bnu * tau, 1.0
                    )

                    full_flux = flux_distance_squared(
                        r,
                        intensity_nu(nu, temp, tau),
                        1.0
                    )

                    # 3. Fixed observer opacity
                    kappa_obs = KAPPA_13 * (
                        nu / frequency_from_wavelength(0.13)
                    )**BETA

                    # 4. Exact bias decomposition

                    # Observer Planck normalization implied by the
                    # same DiscEvolution mass estimator used in our plots.
                    b_obs = 1.0 / (
                        observable_dust_mass(1.0, nu, T_OBS)
                        * kappa_nu_obs(nu)
                    )

                    if (
                        grid_label == "Fixed disc mass"
                        and star == 0.3
                        and age == 1.0
                    ):
                        print(
                            f"Observer Bnu / independent CGS Bnu "
                            f"at {label}: "
                            f"{b_obs / planck(nu, T_OBS):.9g}"
                        )

                    f_opacity = kappa_eff / kappa_obs

                    f_temperature = thin_flux / (
                        integrate(r, tau)
                        * b_obs
                    )

                    f_depth = full_flux / thin_flux

                    recovered = (
                        f_opacity
                        * f_temperature
                        * f_depth
                    )

                    # Independent observer-mass reconstruction
                    m_obs = (
                        observable_dust_mass(
                            full_flux, nu, T_OBS
                        )
                        * kappa_nu_obs(nu)
                        / kappa_obs
                    )

                    recovery_direct = m_obs / mobile_mass

                    rel_error = abs(
                        recovered / recovery_direct - 1
                    )

                    if not np.isclose(
                        recovered,
                        recovery_direct,
                        rtol=1e-5,
                        atol=1e-9
                    ):
                        raise AssertionError(
                            f"Decomposition closure failed: "
                            f"{files[0]}, age={age}, "
                            f"wavelength={label}"
                        )

                    # Opacity-weighted equivalent emitting T
                    b_equiv = (
                        thin_flux / integrate(r, tau)
                    )

                    t_equiv = H * nu / (
                        KB * np.log1p(
                            2 * H * nu**3
                            / (C**2 * b_equiv)
                        )
                    )

                    rows.append(dict(
                        grid=grid_label,
                        Mstar=star,
                        age_Myr=age,
                        wavelength=label,
                        kappa_eff=kappa_eff,
                        T_equiv_K=t_equiv,
                        opacity_factor=f_opacity,
                        temperature_factor=f_temperature,
                        optical_depth_factor=f_depth,
                        recovery=recovered,
                        numerical_closure_error=rel_error,
                    ))

# Save numerical results
csv_path = OUT / "recovery_decomposition_10runs.csv"

with csv_path.open("w", newline="") as fp:
    writer = csv.DictWriter(
        fp, fieldnames=list(rows[0])
    )
    writer.writeheader()
    writer.writerows(rows)

# Make comparison figure: 2 wavelengths x 4 diagnostics
fig, axes = plt.subplots(
    2, 4,
    figsize=(17.5, 8.3),
    sharex=True
)

columns = [
    ("opacity_factor", "Physical / assumed opacity"),
    ("temperature_factor", "Temperature correction"),
    ("optical_depth_factor", "Optical-depth correction"),
    ("recovery", "Combined mass recovery"),
]

colors = {
    1.0: "#2563a6",
    2.0: "#de7924",
    3.0: "#29946b",
}

for ri, (_, wavelength_label) in enumerate(WAVELENGTHS):

    for ci, (field, title) in enumerate(columns):

        ax = axes[ri, ci]

        for grid_label in [
            "Fixed disc mass", "Scaled disc mass"
        ]:

            for age in AGES:

                sample = [
                    a for a in rows
                    if a["grid"] == grid_label
                    and a["age_Myr"] == age
                    and a["wavelength"] == wavelength_label
                ]

                sample.sort(key=lambda a: a["Mstar"])

                ax.plot(
                    [a["Mstar"] for a in sample],
                    [a[field] for a in sample],
                    color=colors[age],
                    ls="-" if grid_label == "Fixed disc mass" else "--",
                    marker="o" if grid_label == "Fixed disc mass" else "s",
                    ms=4,
                    lw=1.65,
                    label=f"{age:g} Myr, {grid_label}"
                )

        ax.axhline(1, color="0.35", lw=0.8, ls=":")
        ax.grid(alpha=0.17)
        ax.set_xticks(STARS)
        ax.tick_params(
            direction="in",
            top=True,
            right=True
        )

        if ri == 0:
            ax.set_title(title, fontsize=12)

        if ri == 1:
            ax.set_xlabel(r"$M_\star$ [$M_\odot$]")

        if ci == 0:
            ax.set_ylabel(
                f"{wavelength_label}\nMultiplicative factor"
            )

handles, labels = axes[0, 0].get_legend_handles_labels()

fig.legend(
    handles, labels,
    loc="upper center",
    bbox_to_anchor=(0.5, 0.925),
    ncol=3,
    frameon=False,
    fontsize=9
)

fig.suptitle(
    "Why observed and true mobile dust masses differ",
    fontsize=16,
    y=0.995
)

fig.text(
    0.5, 0.028,
    r"Observer: $T=20$ K; "
    r"$\kappa_{1.3\,\mathrm{mm}}=0.973209\,"
    r"\mathrm{cm^2\,g^{-1}}$; $\beta=1.969134$",
    ha="center",
    fontsize=10
)

fig.subplots_adjust(
    left=0.07,
    right=0.99,
    bottom=0.12,
    top=0.82,
    wspace=0.26,
    hspace=0.26
)

fig.savefig(
    OUT / "recovery_decomposition_10runs.png",
    dpi=230
)

fig.savefig(
    OUT / "recovery_decomposition_10runs.pdf"
)

plt.close(fig)

# Print final-age summary
print("\n3 Myr summary:")
print(
    f"{'Grid':17} {'M*':>4} {'mm':>6} "
    f"{'Keff':>8} {'Teq':>7} "
    f"{'opacity':>9} {'temp':>8} "
    f"{'depth':>8} {'recovery':>9}"
)

for row in rows:
    if row["age_Myr"] == 3.0:
        print(
            f"{row['grid']:17} "
            f"{row['Mstar']:4.1f} "
            f"{row['wavelength']:>6} "
            f"{row['kappa_eff']:8.3g} "
            f"{row['T_equiv_K']:7.1f} "
            f"{row['opacity_factor']:9.3f} "
            f"{row['temperature_factor']:8.3f} "
            f"{row['optical_depth_factor']:8.3f} "
            f"{row['recovery']:9.3f}"
        )

print(
    "\nMaximum closure error:",
    max(a["numerical_closure_error"] for a in rows)
)

print("Saved:", csv_path)
print("Saved:", OUT / "recovery_decomposition_10runs.png")
print("Saved:", OUT / "recovery_decomposition_10runs.pdf")
