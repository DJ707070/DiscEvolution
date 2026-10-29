import glob
import os

import h5py
import numpy as np
import matplotlib.pyplot as plt

from DiscEvolution.opacity import Birnstiel2018


# ============================================================
# Input / output directories
# ============================================================

SCRIPT_DIR = os.path.dirname(
    os.path.abspath(__file__)
)

OUTPUT_DIR = os.path.join(
    SCRIPT_DIR,
    "output_Sachdeva_v2_psi0p01",
)

FIGURE_DIR = os.path.join(
    SCRIPT_DIR,
    "figures_Sachdeva_v2_psi0p01_mass",
)

os.makedirs(
    FIGURE_DIR,
    exist_ok=True,
)


# ============================================================
# Find latest HDF5 output
# ============================================================

files = glob.glob(
    os.path.join(
        OUTPUT_DIR,
        "*.h5",
    )
)

if not files:
    raise FileNotFoundError(
        f"No HDF5 files found in {OUTPUT_DIR}"
    )

fname = max(
    files,
    key=os.path.getmtime,
)

print("\nReading:")
print(fname)


# ============================================================
# Setup
# ============================================================

rho_s_sim = 1.0  # g cm^-3

# Observer opacity is anchored here.
lambda_anchor_mm = 1.3
kappa_anchor = 2.3  # cm^2 g^-1

# Wavelength range to display.
lambda_mm = np.logspace(
    np.log10(1.3),
    np.log10(9.0),
    250,
)

lambda_cm = (
    lambda_mm / 10.0
)

# Early evolved snapshot.
EARLY_TIME = 0.01  # Myr


# ============================================================
# Beta values
# ============================================================

beta_values = [
    0.5,
    0.7,
    1.0,
    1.3,
    1.5,
    1.7,
    2.0,
]


# ============================================================
# Read simulation
# ============================================================

with h5py.File(
    fname,
    "r",
) as f:

    R = f["R"][:]                     # AU
    time = f["time_snap"][:]          # Myr

    Sigma_g = f["Sigma_G"][:]
    Sigma_dust = f["Sigma_dust"][:]
    Sigma_peb = f["Sigma_pebbles"][:]

    if "Sigma_pebble_size" in f:

        pebble_size = f[
            "Sigma_pebble_size"
        ][:]

        St_peb = None

        grain_size_source = (
            "saved Sigma_pebble_size"
        )

    elif "St_pebbles" in f:

        St_peb = f[
            "St_pebbles"
        ][:]

        pebble_size = None

        grain_size_source = (
            "reconstructed from St_pebbles"
        )

    else:

        raise KeyError(
            "Need either Sigma_pebble_size "
            "or St_pebbles."
        )


print(
    "\nGrain-size source:",
    grain_size_source,
)


# ============================================================
# Birnstiel opacity
# ============================================================

opacity = Birnstiel2018()

amin_table = opacity._amax_min
amax_table = opacity._amax_max

small_dust_size = amin_table


# ============================================================
# Grain-size reconstruction
# ============================================================

def get_amax(i):

    if pebble_size is not None:

        amax = np.array(
            pebble_size[i],
            dtype=float,
            copy=True,
        )

    else:

        # Epstein drag:
        #
        # St = (pi/2) a rho_s / Sigma_g
        #
        # therefore
        #
        # a = 2 St Sigma_g / (pi rho_s)

        amax = (
            2.0
            * St_peb[i]
            * Sigma_g[i]
            / (
                np.pi
                * rho_s_sim
            )
        )

        amax = np.array(
            amax,
            dtype=float,
            copy=True,
        )

    # Numerical boundary cleanup.
    close_min = np.isclose(
        amax,
        amin_table,
        rtol=1e-10,
        atol=0.0,
    )

    close_max = np.isclose(
        amax,
        amax_table,
        rtol=1e-10,
        atol=0.0,
    )

    amax[
        (amax < amin_table)
        & close_min
    ] = amin_table

    amax[
        (amax > amax_table)
        & close_max
    ] = amax_table

    if (
        np.any(amax < amin_table)
        or np.any(amax > amax_table)
        or np.any(~np.isfinite(amax))
    ):

        raise ValueError(
            f"a_max outside opacity table "
            f"at t={time[i]:.4f} Myr"
        )

    return amax


# ============================================================
# Observer opacity
# ============================================================

def observer_opacity(
    lam_mm,
    beta,
):

    return (
        kappa_anchor
        * (
            lambda_anchor_mm
            / lam_mm
        )**beta
    )


# ============================================================
# Effective physical DSHARP opacity
# ============================================================

def effective_dsharp_opacity(
    snapshot_index,
    wavelengths_cm,
):
    """
    Calculate the mobile-solid-mass-weighted physical opacity:

        kappa_eff =
            integral [
                kappa_dust Sigma_dust
                +
                kappa_peb Sigma_peb
            ] dA
            /
            integral [
                Sigma_dust + Sigma_peb
            ] dA

    where dA = 2 pi R dR.

    The constant 2*pi cancels.
    """

    amax = get_amax(
        snapshot_index
    )

    Sigma_d = Sigma_dust[
        snapshot_index
    ]

    Sigma_p = Sigma_peb[
        snapshot_index
    ]

    Sigma_mobile = (
        Sigma_d
        + Sigma_p
    )

    # Denominator:
    # integral R Sigma_mobile dR
    denominator = np.trapezoid(
        R
        * Sigma_mobile,
        R,
    )

    if denominator <= 0:
        raise ValueError(
            "Non-positive mobile solid mass."
        )

    kappa_eff = []

    for lam_cm in wavelengths_cm:

        # Small dust:
        # finite grains at the minimum DSHARP size.
        kappa_dust = float(
            opacity(
                lam_cm,
                small_dust_size,
            )
        )

        # Pebbles:
        # q = 3.5 size-averaged DSHARP opacity
        # up to local a_max(R).
        kappa_peb = opacity(
            lam_cm,
            amax,
        )

        numerator = np.trapezoid(
            R
            * (
                kappa_dust
                * Sigma_d
                +
                kappa_peb
                * Sigma_p
            ),
            R,
        )

        kappa_eff.append(
            numerator
            / denominator
        )

    return np.asarray(
        kappa_eff
    )


# ============================================================
# Choose snapshots
# ============================================================

early_index = np.argmin(
    np.abs(
        time - EARLY_TIME
    )
)

final_index = len(time) - 1

print("\nSelected snapshots:")

print(
    f"Early: "
    f"{time[early_index]:.4f} Myr"
)

print(
    f"Final: "
    f"{time[final_index]:.4f} Myr"
)


# ============================================================
# Compute physical DSHARP curves
# ============================================================

kappa_dsharp_early = (
    effective_dsharp_opacity(
        early_index,
        lambda_cm,
    )
)

kappa_dsharp_final = (
    effective_dsharp_opacity(
        final_index,
        lambda_cm,
    )
)


# ============================================================
# Print comparison at 9 mm
# ============================================================

print("\n")
print("=" * 78)

print(
    "Opacity comparison at 9 mm"
)

print("=" * 78)

print(
    f"DSHARP early "
    f"({time[early_index]:.3f} Myr): "
    f"{kappa_dsharp_early[-1]:.6e} "
    "cm^2 g^-1"
)

print(
    f"DSHARP final "
    f"({time[final_index]:.3f} Myr): "
    f"{kappa_dsharp_final[-1]:.6e} "
    "cm^2 g^-1"
)

print()

for beta in beta_values:

    kap9 = observer_opacity(
        9.0,
        beta,
    )

    print(
        f"beta = {beta:3.1f}: "
        f"kappa_obs(9 mm) = "
        f"{kap9:.6e} "
        "cm^2 g^-1"
    )


# ============================================================
# Plot
# ============================================================

plt.figure(
    figsize=(9, 7)
)


# ------------------------------------------------------------
# Observer opacity power laws
# ------------------------------------------------------------

for beta in beta_values:

    kappa_obs = observer_opacity(
        lambda_mm,
        beta,
    )

    plt.loglog(
        lambda_mm,
        kappa_obs,
        linewidth=1.6,
        alpha=0.75,
        label=rf"Observer $\beta={beta:.1f}$",
    )


# ------------------------------------------------------------
# DSHARP physical opacity curves
# ------------------------------------------------------------

plt.loglog(
    lambda_mm,
    kappa_dsharp_early,
    linewidth=3.2,
    label=(
        "DSHARP effective "
        f"{time[early_index]:g} Myr"
    ),
)

plt.loglog(
    lambda_mm,
    kappa_dsharp_final,
    linewidth=3.2,
    linestyle="--",
    label=(
        "DSHARP effective "
        f"{time[final_index]:g} Myr"
    ),
)


# ------------------------------------------------------------
# Important wavelengths
# ------------------------------------------------------------

plt.axvline(
    1.3,
    linestyle=":",
    linewidth=1.5,
)

plt.axvline(
    9.0,
    linestyle=":",
    linewidth=1.5,
)

plt.scatter(
    [1.3],
    [2.3],
    zorder=10,
)

plt.text(
    1.34,
    2.48,
    r"Observer anchor: "
    r"$\kappa_{1.3}=2.3$",
    fontsize=9,
)


# ============================================================
# Labels
# ============================================================

plt.xlabel(
    "Wavelength [mm]"
)

plt.ylabel(
    r"Opacity $\kappa_\nu$ "
    r"[cm$^2$ g$^{-1}$]"
)

plt.title(
    "Observer power-law opacities vs "
    "physical DSHARP opacity"
)

plt.legend(
    fontsize=8,
    ncol=2,
)

plt.grid(
    alpha=0.2,
)

plt.tight_layout()


# ============================================================
# Save
# ============================================================

outfile = os.path.join(
    FIGURE_DIR,
    "observer_beta_vs_dsharp_evolution.png",
)

plt.savefig(
    outfile,
    dpi=200,
    bbox_inches="tight",
)

plt.close()


print("\nSaved:")
print(outfile)