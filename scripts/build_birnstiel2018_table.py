import os
import sys

import numpy as np


# --------------------------------------------------
# Location of extracted DSHARP repository
# --------------------------------------------------

DSHARP_ROOT = os.path.expanduser(
    "~/research/dsharp_opac-master"
)

sys.path.insert(
    0,
    DSHARP_ROOT
)

from dsharp_opac import size_average_opacity


# --------------------------------------------------
# Load original DSHARP opacity data
# --------------------------------------------------

input_file = os.path.join(
    DSHARP_ROOT,
    "dsharp_opac",
    "data",
    "default_opacities_smooth.npz"
)

data = np.load(input_file)

a = data["a"]             # individual grain radius [cm]
lam = data["lam"]         # wavelength [cm]
k_abs = data["k_abs"]     # absorption opacity [cm^2/g dust]
k_sca = data["k_sca"]     # scattering opacity [cm^2/g dust]

rho_s = float(data["rho_s"])


# --------------------------------------------------
# Grain-size distribution
#
# n(a) proportional to a^-q
#
# The project adopts q = 3.5.
#
# Each value of 'a' is treated as a possible a_max.
# --------------------------------------------------

q = 3.5

result = size_average_opacity(
    lam,
    a,
    lam,
    k_abs,
    k_sca,
    q=q,
    plot=False
)

kappa_abs = result["ka"]
kappa_sca = result["ks"]


# --------------------------------------------------
# Basic validation
# --------------------------------------------------

assert kappa_abs.shape == (len(lam), len(a))
assert kappa_sca.shape == (len(lam), len(a))

assert np.all(np.isfinite(kappa_abs))
assert np.all(np.isfinite(kappa_sca))

assert np.all(kappa_abs > 0)
assert np.all(kappa_sca >= 0)


# --------------------------------------------------
# Output file inside DiscEvolution
# --------------------------------------------------

repo_root = os.path.abspath(
    os.path.join(
        os.path.dirname(__file__),
        ".."
    )
)

output_file = os.path.join(
    repo_root,
    "DiscEvolution",
    "data",
    "opacity",
    "birnstiel2018_q3p5.npz"
)


np.savez(
    output_file,

    # Independent axes
    wavelength=lam,
    amax=a,

    # Size-distribution averaged opacities
    kappa_abs=kappa_abs,
    kappa_sca=kappa_sca,

    # Metadata
    q=q,
    amin=a[0],
    rho_s_dsharp=rho_s
)


print("Saved:")
print(output_file)

print("\nTable information:")
print(f"q                  = {q}")
print(f"amin               = {a[0]:.6e} cm")
print(f"amax range         = {a[0]:.6e} to {a[-1]:.6e} cm")
print(f"wavelength range   = {lam[0]:.6e} to {lam[-1]:.6e} cm")
print(f"rho_s DSHARP       = {rho_s:.6f} g cm^-3")
print(f"kappa_abs shape    = {kappa_abs.shape}")
print(f"kappa_sca shape    = {kappa_sca.shape}")
