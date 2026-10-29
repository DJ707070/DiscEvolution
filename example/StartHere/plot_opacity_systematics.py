import glob
import os

import h5py
import numpy as np
import matplotlib.pyplot as plt

from DiscEvolution.constants import AU, Msun
from DiscEvolution.opacity import Birnstiel2018


# ============================================================
# Input / output
# ============================================================

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

OUTPUT_DIR = os.path.join(
    SCRIPT_DIR,
    "output_Sachdeva_v2_psi0p01",
)

FIGURE_DIR = os.path.join(
    SCRIPT_DIR,
    "figures_Sachdeva_v2_psi0p01_mass",
)

os.makedirs(FIGURE_DIR, exist_ok=True)


# ============================================================
# Find latest HDF5 output
# ============================================================

files = glob.glob(
    os.path.join(OUTPUT_DIR, "*.h5")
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
# Physical constants, cgs
# ============================================================

h_planck = 6.62607015e-27     # erg s
c_light = 2.99792458e10       # cm s^-1
k_B = 1.380649e-16            # erg K^-1

rho_s_sim = 1.0               # g cm^-3
cos_i = 1.0                   # face-on disc

T_obs = 20.0                  # K


# ============================================================
# Observing wavelengths
# ============================================================

lambda_13 = 0.13              # cm = 1.3 mm
lambda_9 = 0.90               # cm = 9 mm

nu_13 = c_light / lambda_13
nu_9 = c_light / lambda_9


# ============================================================
# Basic functions
# ============================================================

def planck_nu(nu, T):
    """
    Planck function B_nu in cgs:
    erg s^-1 cm^-2 Hz^-1 sr^-1
    """

    x = h_planck * nu / (k_B * T)

    return (
        2.0
        * h_planck
        * nu**3
        / c_light**2
        / np.expm1(x)
    )


def disc_mass(R_AU, Sigma):
    """
    Integrate a surface density profile into mass [Msun].
    """

    return (
        np.trapezoid(
            2.0
            * np.pi
            * R_AU
            * Sigma,
            R_AU,
        )
        * AU**2
        / Msun
    )


def flux_distance_squared(
    R_AU,
    T,
    tau,
    nu,
):
    """
    Returns F_nu * d^2.

    This means we do not need to choose an arbitrary source distance.
    """

    R_cm = R_AU * AU

    B = planck_nu(
        nu,
        T,
    )

    intensity = (
        B
        * (
            1.0
            - np.exp(-tau)
        )
    )

    return (
        2.0
        * np.pi
        * cos_i
        * np.trapezoid(
            intensity * R_cm,
            R_cm,
        )
    )


def inferred_mass(
    Fnu_d2,
    nu,
    kappa_assumed,
):
    """
    Observer-inferred dust mass [Msun].

    M_obs = F_nu d^2 /
            [kappa_assumed B_nu(T_obs)]
    """

    M_g = (
        Fnu_d2
        / (
            kappa_assumed
            * planck_nu(
                nu,
                T_obs,
            )
        )
    )

    return M_g / Msun


# ============================================================
# Observer-side opacity prescriptions
# ============================================================

def kappa_powerlaw(
    nu,
    beta,
    kappa_230=2.3,
):
    """
    Conventional survey-type opacity law.

    Normalized to:
        kappa_230GHz = 2.3 cm^2/g

    and scaled as:
        kappa_nu proportional to nu^beta.
    """

    return (
        kappa_230
        * (
            nu / 230.0e9
        )**beta
    )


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

    T = f["T"][:]

    if "Sigma_pebble_size" in f:

        pebble_size = f[
            "Sigma_pebble_size"
        ][:]

        St_peb = None

        grain_size_source = (
            "Sigma_pebble_size"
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
            "or St_pebbles in HDF5."
        )


print(
    "\nGrain-size source:",
    grain_size_source,
)


# ============================================================
# Birnstiel physical opacity
# ============================================================

opacity = Birnstiel2018()

amin_table = opacity._amax_min
amax_table = opacity._amax_max

small_dust_size = amin_table


# Small-dust physical opacity:
# treat small dust as finite grains at table minimum.

kappa_dust_13_scalar = float(
    opacity(
        lambda_13,
        small_dust_size,
    )
)

kappa_dust_9_scalar = float(
    opacity(
        lambda_9,
        small_dust_size,
    )
)


def get_amax(i):
    """
    Pebble maximum grain size [cm].
    """

    if pebble_size is not None:

        amax = np.asarray(
            pebble_size[i],
            dtype=float,
        ).copy()

    else:

        # Epstein relation:
        #
        # St = pi/2 * a rho_s / Sigma_g
        #
        # therefore
        #
        # a = 2 St Sigma_g /
        #     (pi rho_s)

        amax = (
            2.0
            * St_peb[i]
            * Sigma_g[i]
            / (
                np.pi
                * rho_s_sim
            )
        )

    # Floating-point boundary cleanup only.
    amax[
        np.isclose(
            amax,
            amin_table,
            rtol=1e-10,
        )
    ] = amin_table

    amax[
        np.isclose(
            amax,
            amax_table,
            rtol=1e-10,
        )
    ] = amax_table

    if (
        np.any(
            amax < amin_table
        )
        or np.any(
            amax > amax_table
        )
        or np.any(
            ~np.isfinite(amax)
        )
    ):

        raise ValueError(
            f"a_max outside opacity table "
            f"at t={time[i]} Myr"
        )

    return amax


# ============================================================
# First calculate the physical synthetic flux
#
# IMPORTANT:
#
# This part does NOT change between opacity prescriptions.
#
# Every observer sees the same synthetic F_nu.
#
# Only the opacity used to convert that F_nu back into
# an inferred mass changes.
# ============================================================

M_mobile = []

Fnu_d2_13 = []
Fnu_d2_9 = []


for i in range(
    len(time)
):

    # ------------------------------------------------
    # True mobile mass
    # ------------------------------------------------

    Sigma_mobile = (
        Sigma_dust[i]
        + Sigma_peb[i]
    )

    M_mobile.append(
        disc_mass(
            R,
            Sigma_mobile,
        )
    )


    # ------------------------------------------------
    # Pebble grain size
    # ------------------------------------------------

    amax = get_amax(i)


    # ------------------------------------------------
    # Physical opacity
    # ------------------------------------------------

    kappa_peb_13 = opacity(
        lambda_13,
        amax,
    )

    kappa_peb_9 = opacity(
        lambda_9,
        amax,
    )


    # ------------------------------------------------
    # Two-component optical depth
    # ------------------------------------------------

    tau_13 = (
        kappa_dust_13_scalar
        * Sigma_dust[i]
        +
        kappa_peb_13
        * Sigma_peb[i]
    ) / cos_i


    tau_9 = (
        kappa_dust_9_scalar
        * Sigma_dust[i]
        +
        kappa_peb_9
        * Sigma_peb[i]
    ) / cos_i


    # ------------------------------------------------
    # Synthetic flux
    # ------------------------------------------------

    Fnu_d2_13.append(
        flux_distance_squared(
            R,
            T[i],
            tau_13,
            nu_13,
        )
    )

    Fnu_d2_9.append(
        flux_distance_squared(
            R,
            T[i],
            tau_9,
            nu_9,
        )
    )


M_mobile = np.asarray(
    M_mobile
)

Fnu_d2_13 = np.asarray(
    Fnu_d2_13
)

Fnu_d2_9 = np.asarray(
    Fnu_d2_9
)


# ============================================================
# Opacity assumptions to test
# ============================================================

# Standard survey prescription:
#
# kappa_230GHz = 2.3 cm^2/g
# beta = 1

kappa_standard_13 = kappa_powerlaw(
    nu_13,
    beta=1.0,
)

kappa_standard_9 = kappa_powerlaw(
    nu_9,
    beta=1.0,
)


# Shallower spectral slopes.
#
# These retain the same 230-GHz normalization.
# Therefore they mainly test the extrapolation to 9 mm.

kappa_beta07_13 = kappa_powerlaw(
    nu_13,
    beta=0.7,
)

kappa_beta07_9 = kappa_powerlaw(
    nu_9,
    beta=0.7,
)


kappa_beta05_13 = kappa_powerlaw(
    nu_13,
    beta=0.5,
)

kappa_beta05_9 = kappa_powerlaw(
    nu_9,
    beta=0.5,
)


# ------------------------------------------------------------
# Long-wavelength low-opacity sensitivity test
#
# Keep conventional 1.3-mm value.
# At 9 mm use 0.13 cm^2/g.
# ------------------------------------------------------------

kappa_low9_13 = 2.3
kappa_low9_9 = 0.13


# ------------------------------------------------------------
# DSHARP diagnostic:
#
# Imagine the observer adopted a fixed Birnstiel opacity
# with a_max equal to the observing wavelength.
#
# This is NOT claimed to be the correct opacity.
# It is a useful physical comparison case.
# ------------------------------------------------------------

kappa_dsharp_13 = float(
    opacity(
        lambda_13,
        lambda_13,
    )
)

kappa_dsharp_9 = float(
    opacity(
        lambda_9,
        lambda_9,
    )
)


# ============================================================
# Print opacity values
# ============================================================

print("\n")
print("=" * 90)
print("ASSUMED OPACITIES")
print("=" * 90)

print(
    f"{'Prescription':<28}"
    f"{'1.3 mm':>16}"
    f"{'9 mm':>16}"
)

print("-" * 60)

print(
    f"{'beta = 1.0':<28}"
    f"{kappa_standard_13:16.5e}"
    f"{kappa_standard_9:16.5e}"
)

print(
    f"{'beta = 0.7':<28}"
    f"{kappa_beta07_13:16.5e}"
    f"{kappa_beta07_9:16.5e}"
)

print(
    f"{'beta = 0.5':<28}"
    f"{kappa_beta05_13:16.5e}"
    f"{kappa_beta05_9:16.5e}"
)

print(
    f"{'low-kappa 9 mm test':<28}"
    f"{kappa_low9_13:16.5e}"
    f"{kappa_low9_9:16.5e}"
)

print(
    f"{'DSHARP amax=lambda':<28}"
    f"{kappa_dsharp_13:16.5e}"
    f"{kappa_dsharp_9:16.5e}"
)


# ============================================================
# Compute observer-inferred masses
# ============================================================

prescriptions = {

    r"Survey $\beta=1$": (
        kappa_standard_13,
        kappa_standard_9,
    ),

    r"$\beta=0.7$": (
        kappa_beta07_13,
        kappa_beta07_9,
    ),

    r"$\beta=0.5$": (
        kappa_beta05_13,
        kappa_beta05_9,
    ),

    r"Low-$\kappa_{9\,\rm mm}$ test": (
        kappa_low9_13,
        kappa_low9_9,
    ),

    r"DSHARP $a_{\max}=\lambda$": (
        kappa_dsharp_13,
        kappa_dsharp_9,
    ),
}


results_13 = {}
results_9 = {}


for label, (
    kap13,
    kap9,
) in prescriptions.items():

    Mobs13 = np.array([
        inferred_mass(
            F,
            nu_13,
            kap13,
        )
        for F in Fnu_d2_13
    ])

    Mobs9 = np.array([
        inferred_mass(
            F,
            nu_9,
            kap9,
        )
        for F in Fnu_d2_9
    ])

    results_13[label] = (
        Mobs13 / M_mobile
    )

    results_9[label] = (
        Mobs9 / M_mobile
    )


# ============================================================
# Plot
# ============================================================

fig, axes = plt.subplots(
    1,
    2,
    figsize=(15, 6),
    sharey=True,
)


# ------------------------------------------------------------
# 1.3 mm
# ------------------------------------------------------------

ax = axes[0]

for label in prescriptions:

    ax.plot(
        time,
        results_13[label],
        marker="o",
        label=label,
    )


ax.axhline(
    1.0,
    linestyle="--",
    label="Perfect recovery",
)

ax.set_xlabel(
    "Time [Myr]"
)

ax.set_ylabel(
    r"$M_{\rm obs}/M_{\rm mobile}$"
)

ax.set_title(
    "Opacity-systematics test, 1.3 mm"
)

ax.set_ylim(
    bottom=0.0
)

ax.legend(
    fontsize=9
)


# ------------------------------------------------------------
# 9 mm
# ------------------------------------------------------------

ax = axes[1]

for label in prescriptions:

    ax.plot(
        time,
        results_9[label],
        marker="o",
        label=label,
    )


ax.axhline(
    1.0,
    linestyle="--",
    label="Perfect recovery",
)

ax.set_xlabel(
    "Time [Myr]"
)

ax.set_title(
    "Opacity-systematics test, 9 mm"
)

ax.set_ylim(
    bottom=0.0
)

ax.legend(
    fontsize=9
)


fig.suptitle(
    "Effect of assumed observer opacity on inferred mobile solid mass",
    fontsize=15,
)


plt.tight_layout()


# ============================================================
# Save
# ============================================================

outfile = os.path.join(
    FIGURE_DIR,
    "opacity_systematics_recovery.png",
)

plt.savefig(
    outfile,
    dpi=200,
    bbox_inches="tight",
)

plt.close()


print("\nSaved:")
print(outfile)


# ============================================================
# Final-time summary
# ============================================================

print("\n")
print("=" * 90)
print("RECOVERY AT FINAL SNAPSHOT")
print(
    f"t = {time[-1]:.3f} Myr"
)
print("=" * 90)

print(
    f"{'Prescription':<28}"
    f"{'1.3 mm':>16}"
    f"{'9 mm':>16}"
)

print("-" * 60)

for label in prescriptions:

    print(
        f"{label:<28}"
        f"{results_13[label][-1]:16.4f}"
        f"{results_9[label][-1]:16.4f}"
    )