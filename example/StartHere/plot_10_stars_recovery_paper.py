from pathlib import Path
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

HERE = Path(__file__).resolve().parent
BASE = HERE / "experiments"
OUT = HERE / "figures_stellar_mass_comparison"
OUT.mkdir(exist_ok=True)

# Same observer assumptions for all 10 simulations
T_OBS = 20.0
KAPPA_13 = 0.973209
BETA = 1.969134
RHO_S = 1.0

WAVELENGTHS = [(0.13, "1.3 mm"), (0.90, "9 mm")]

opacity = Birnstiel2018()
A_MIN = opacity._amax_min
A_MAX = opacity._amax_max


def ratios_from_hdf5(h5_path):

    with h5py.File(h5_path, "r") as f:
        r = f["R"][:]
        t = f["time_snap"][:]

        gas = f["Sigma_G"][:]
        dust = f["Sigma_dust"][:]
        peb = f["Sigma_pebbles"][:]
        temp = f["T"][:]

        if "Sigma_pebble_size" in f:
            sizes = f["Sigma_pebble_size"][:]
        else:
            st = f["St_pebbles"][:]
            sizes = 2.0 * st * gas / (np.pi * RHO_S)

    if not np.isclose(t[-1], 3.0):
        raise ValueError(f"Incomplete run: {h5_path}")

    if not np.isfinite(sizes).all():
        raise ValueError(f"Invalid grain sizes: {h5_path}")

    sizes = np.where(
        np.isclose(sizes, A_MIN, rtol=1e-10, atol=0),
        A_MIN,
        sizes
    )

    if np.any(sizes < A_MIN):
        raise ValueError(f"Sizes below DSHARP limit: {h5_path}")

    # Cap opacity lookup at 100 cm.
    # Do not modify simulated grain sizes.
    sizes_for_opacity = np.minimum(sizes, A_MAX)

    # True mobile mass, in grams
    mobile = np.trapezoid(
        2 * np.pi * r[None, :] * (dust + peb),
        r,
        axis=1
    ) * AU**2

    if np.any(mobile <= 0):
        raise ValueError(f"Nonpositive mobile mass: {h5_path}")

    recovery = []

    for wavelength_cm, label in WAVELENGTHS:

        nu = frequency_from_wavelength(wavelength_cm)

        kappa_small = float(
            np.asarray(opacity(wavelength_cm, A_MIN))
        )

        kappa_peb = np.asarray(
            opacity(wavelength_cm, sizes_for_opacity)
        )

        # Two-component physical optical depth
        tau = kappa_small * dust + kappa_peb * peb

        # Physical synthetic emission using actual T(R,t)
        intensity = intensity_nu(nu, temp, tau)

        flux_d2 = np.array([
            flux_distance_squared(r, intensity_row, 1.0)
            for intensity_row in intensity
        ])

        # Start from the existing standard survey conversion
        standard_mass = np.array([
            observable_dust_mass(flux, nu, T_OBS)
            for flux in flux_d2
        ])

        # Replace standard kappa with fixed calibrated kappa
        kappa_calibrated = KAPPA_13 * (
            nu / frequency_from_wavelength(0.13)
        )**BETA

        observed_mass = (
            standard_mass
            * kappa_nu_obs(nu)
            / kappa_calibrated
        )

        recovery.append(observed_mass / mobile)

    return t, recovery


grids = [
    (
        "stellar_mass_grid_full_v1",
        r"$M_{\mathrm{disc},0}=0.1\,M_\odot$"
    ),
    (
        "stellar_mass_grid_mdisc_scaled_v1",
        r"$M_{\mathrm{disc},0}=0.1\,M_\star$"
    ),
]

stellar_masses = [0.3, 0.4, 0.5, 0.6, 0.7]

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.labelsize": 11,
    "axes.titlesize": 12,
    "savefig.facecolor": "white",
})

fig, axes = plt.subplots(
    2, 5,
    figsize=(19, 7.5),
    sharex=True,
    sharey=True
)

for row, (grid, _) in enumerate(grids):

    for col, mstar in enumerate(stellar_masses):

        pattern = (
            f"mstar{mstar:.2f}".replace(".", "p")
            + "_*/output/*.h5"
        )

        files = sorted((BASE / grid).glob(pattern))

        if len(files) != 1:
            raise RuntimeError(
                f"Expected one HDF5 for {grid}, {mstar}: {files}"
            )

        t, (rec13, rec9) = ratios_from_hdf5(files[0])

        ax = axes[row, col]

        ax.axhline(
            1.0,
            ls="--",
            lw=1.2,
            color="0.35"
        )

        ax.plot(
            t, rec13,
            "o-",
            ms=4,
            lw=1.8,
            color="#2563a6"
        )

        ax.plot(
            t, rec9,
            "s-",
            ms=4,
            lw=1.8,
            color="#de7924"
        )

        ax.set_xlim(-0.04, 3.04)
        ax.set_ylim(0.20, 1.65)
        ax.set_xticks([0, 1, 2, 3])

        ax.grid(alpha=0.18)
        ax.tick_params(
            direction="in",
            top=True,
            right=True
        )

        if row == 0:
            ax.set_title(
                rf"$M_\star={mstar:.1f}\,M_\odot$"
            )

        if row == 1:
            ax.set_xlabel("Age [Myr]")

        if col == 0:
            ax.set_ylabel(
                r"$M_{\mathrm{obs}}/M_{\mathrm{mobile}}$"
            )

        print(
            f"{grid}  Mstar={mstar:.1f}: "
            f"3 Myr recovery "
            f"1.3mm={rec13[-1]:.3f}, "
            f"9mm={rec9[-1]:.3f}"
        )

fig.suptitle(
    "Recovery of mobile solids across stellar masses",
    y=0.982,
    fontsize=16
)

legend = [
    plt.Line2D(
        [], [],
        color="#2563a6",
        marker="o",
        lw=1.8,
        label="1.3 mm"
    ),
    plt.Line2D(
        [], [],
        color="#de7924",
        marker="s",
        lw=1.8,
        label="9 mm"
    ),
    plt.Line2D(
        [], [],
        color="0.35",
        ls="--",
        lw=1.2,
        label="Perfect recovery"
    ),
]

fig.legend(
    handles=legend,
    loc="upper center",
    bbox_to_anchor=(0.54, 0.938),
    ncol=3,
    frameon=False
)

fig.subplots_adjust(
    left=0.115,
    right=0.99,
    bottom=0.13,
    top=0.865,
    wspace=0.09,
    hspace=0.24
)

fig.text(
    0.027, 0.683,
    "Fixed disc mass\n" + grids[0][1],
    rotation=90,
    ha="center",
    va="center",
    fontsize=11
)

fig.text(
    0.027, 0.310,
    "Scaled disc mass\n" + grids[1][1],
    rotation=90,
    ha="center",
    va="center",
    fontsize=11
)

fig.text(
    0.55, 0.035,
    r"Observer: $T=20$ K; "
    r"$\kappa_{1.3\,\rm mm}=0.973209$ cm$^2$ g$^{-1}$; "
    r"$\beta=1.969134$",
    ha="center",
    fontsize=10
)

png = OUT / "stellar_mass_10panel_mobile_recovery_paper.png"

fig.savefig(
    png,
    dpi=260,
    bbox_inches="tight"
)

fig.savefig(
    png.with_suffix(".pdf"),
    bbox_inches="tight"
)

plt.close(fig)

print("\nSaved:", png)
print("Saved:", png.with_suffix(".pdf"))
