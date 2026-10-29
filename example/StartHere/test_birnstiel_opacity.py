import sys

import numpy as np
import matplotlib.pyplot as plt


# --------------------------------------------------
# Make extracted DSHARP source importable
# --------------------------------------------------

sys.path.insert(
    0,
    "/home/divjot/research/dsharp_opac-master"
)

from dsharp_opac import size_average_opacity


# --------------------------------------------------
# Load the DSHARP opacity table
# --------------------------------------------------

fname = (
    "/home/divjot/research/dsharp_opac-master/"
    "dsharp_opac/data/default_opacities_smooth.npz"
)

data = np.load(fname)

a = data["a"]             # grain radius [cm]
lam = data["lam"]         # wavelength [cm]
k_abs = data["k_abs"]     # absorption opacity [cm^2/g dust]
k_sca = data["k_sca"]     # scattering opacity [cm^2/g dust]


# --------------------------------------------------
# Target wavelengths
#
# 1.0 mm is included for validation against
# Birnstiel et al. 2018 Figure 4.
#
# 1.3 mm and 9 mm are the project wavelengths.
# --------------------------------------------------

lam_target = np.array([
    0.10,   # 1.0 mm
    0.13,   # 1.3 mm
    0.90    # 9.0 mm
])


# --------------------------------------------------
# Calculate size-averaged opacity
#
# Assumed grain-size distribution:
#
#     n(a) proportional to a^-3.5
#
# Each value in the original 'a' grid is treated as
# a possible maximum grain size a_max.
# --------------------------------------------------

result = size_average_opacity(
    lam_target,
    a,
    lam,
    k_abs,
    k_sca,
    q=3.5,
    plot=False
)

kappa_abs = result["ka"]
kappa_sca = result["ks"]


# --------------------------------------------------
# Basic checks
# --------------------------------------------------

print("Grain-size range:")
print(f"  {a.min():.6e} to {a.max():.6e} cm")

print("\nWavelength range:")
print(f"  {lam.min():.6e} to {lam.max():.6e} cm")

print("\nResult shapes:")
print("  absorption:", kappa_abs.shape)
print("  scattering:", kappa_sca.shape)

print("\nFinite:")
print("  absorption:", np.all(np.isfinite(kappa_abs)))
print("  scattering:", np.all(np.isfinite(kappa_sca)))

print("\nPositive:")
print("  absorption:", np.all(kappa_abs > 0))
print("  scattering:", np.all(kappa_sca >= 0))


# --------------------------------------------------
# Print some representative opacity values
# --------------------------------------------------

sample_amax = [
    1e-3,   # 10 micron
    1e-2,   # 0.1 mm
    1e-1,   # 1 mm
    1.0,    # 1 cm
    10.0    # 10 cm
]

print("\nRepresentative absorption opacities:")
print(
    "amax [cm]      "
    "1.0 mm        "
    "1.3 mm        "
    "9.0 mm"
)

print("-" * 58)

for a_test in sample_amax:

    i = np.argmin(np.abs(a - a_test))

    print(
        f"{a[i]:10.3e}   "
        f"{kappa_abs[0, i]:10.4e}   "
        f"{kappa_abs[1, i]:10.4e}   "
        f"{kappa_abs[2, i]:10.4e}"
    )


# --------------------------------------------------
# Plot absorption opacity
# --------------------------------------------------

plt.figure(figsize=(8, 6))

plt.loglog(
    a,
    kappa_abs[0],
    label="1.0 mm"
)

plt.loglog(
    a,
    kappa_abs[1],
    label="1.3 mm"
)

plt.loglog(
    a,
    kappa_abs[2],
    label="9.0 mm"
)

plt.xlabel(
    r"$a_{\max}$ [cm]"
)

plt.ylabel(
    r"$\kappa_{\rm abs}$ "
    r"[cm$^2$ g$^{-1}$]"
)

plt.title(
    r"DSHARP size-averaged absorption opacity, $q=3.5$"
)

plt.legend()

plt.tight_layout()

plt.savefig(
    "birnstiel_absorption_opacity.png",
    dpi=200,
    bbox_inches="tight"
)

plt.close()


# --------------------------------------------------
# Plot absorption + scattering separately
# for the 1 mm validation case
# --------------------------------------------------

plt.figure(figsize=(8, 6))

plt.loglog(
    a,
    kappa_abs[0],
    label="Absorption"
)

plt.loglog(
    a,
    kappa_sca[0],
    linestyle="--",
    label="Scattering"
)

plt.xlabel(
    r"$a_{\max}$ [cm]"
)

plt.ylabel(
    r"$\kappa$ [cm$^2$ g$^{-1}$]"
)

plt.title(
    r"DSHARP opacity at 1 mm, $q=3.5$"
)

plt.legend()

plt.tight_layout()

plt.savefig(
    "birnstiel_1mm_validation.png",
    dpi=200,
    bbox_inches="tight"
)

plt.close()


print("\nSaved:")
print("  birnstiel_absorption_opacity.png")
print("  birnstiel_1mm_validation.png")