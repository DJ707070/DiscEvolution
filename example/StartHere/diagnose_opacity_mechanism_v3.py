from pathlib import Path
import csv
import json
import numpy as np
import h5py
import matplotlib.pyplot as plt
from DiscEvolution.opacity import Birnstiel2018

ROOT = Path("experiments/stellar_mass_grid_m2_rd1_v3")
OUT = Path("figures_stellar_mass_comparison")
OUT.mkdir(exist_ok=True)

STARS = (0.3, 0.4, 0.5, 0.6, 0.7)
AGES = (1.0, 2.0, 3.0)
LAM = ((0.13, "1.3 mm"), (0.90, "9 mm"))

K13 = 0.973209
BETA = 1.969134
RHO_S = 1.0

op = Birnstiel2018()
AMIN = float(op._amax_min)
AMAX = float(op._amax_max)


def integ(r, y):
    return np.trapezoid(y, r)


def load_run(m):
    tag = f"mstar{m:.2f}".replace(".", "p")
    dirs = list(ROOT.glob(tag + "_*"))
    assert len(dirs) == 1, (m, dirs)

    with (dirs[0] / "config.json").open() as f:
        c = json.load(f)

    files = list((dirs[0] / "output").glob("*.h5"))
    assert len(files) == 1, files

    rd = float(c["disc"]["Rd"])

    with h5py.File(files[0], "r") as f:
        r = f["R"][:]
        times = f["time_snap"][:]
        data = {}

        for age in AGES:
            idx = np.flatnonzero(
                np.isclose(times, age, atol=1e-8)
            )
            assert len(idx) == 1, (m, age)
            i = int(idx[0])

            dust = np.clip(
                f["Sigma_dust"][i], 0, None
            )
            peb = np.clip(
                f["Sigma_pebbles"][i], 0, None
            )

            gas = f["Sigma_G"][i]
            st = f["St_pebbles"][i]

            a = 2 * st * gas / (np.pi * RHO_S)
            assert np.all(np.isfinite(a)), (m, age)
            a = np.maximum(a, AMIN)

            wd = 2 * np.pi * r * dust
            wp = 2 * np.pi * r * peb

            md = integ(r, wd)
            mp = integ(r, wp)

            assert md + mp > 0 and mp > 0

            data[age] = dict(
                r=r,
                x=r / rd,
                a=a,
                w=wp,
                fd=md / (md + mp),
                mp=mp
            )

    return data


runs = {m: load_run(m) for m in STARS}


def size_on_grid(size_model, x):
    # Interpolate grain sizes at fixed R/Rd.
    # Endpoint values are used outside the
    # reference model's radial domain.
    return np.exp(
        np.interp(
            np.log(x),
            np.log(size_model["x"]),
            np.log(size_model["a"]),
            left=np.log(size_model["a"][0]),
            right=np.log(size_model["a"][-1])
        )
    )


def pebble_kappa(size_model, weight_model, lam):
    a = size_on_grid(size_model, weight_model["x"])

    # Cap the opacity lookup, not the physical size.
    k = np.asarray(
        op(lam, np.clip(a, AMIN, AMAX)),
        dtype=float
    )

    return (
        integ(
            weight_model["r"],
            weight_model["w"] * k
        )
        / weight_model["mp"]
    )


def total_kappa(size_model, weight_model, fd, lam):
    kd = float(np.asarray(op(lam, AMIN)))

    kp = pebble_kappa(
        size_model, weight_model, lam
    )

    return fd * kd + (1 - fd) * kp


rows = []

for age in AGES:
    ref = runs[0.5][age]

    for lam, label in LAM:
        kobs = K13 * (0.13 / lam)**BETA

        k_ref = total_kappa(
            ref, ref, ref["fd"], lam
        )

        for m in STARS:
            p = runs[m][age]

            # Actual evolved opacity
            k_native = total_kappa(
                p, p, p["fd"], lam
            )

            # Both profiles vary, fixed dust fraction
            k_both = total_kappa(
                p, p, ref["fd"], lam
            )

            # Grain-size profile varies only
            k_size = total_kappa(
                p, ref, ref["fd"], lam
            )

            # Radial pebble weights vary only
            k_location = total_kappa(
                ref, p, ref["fd"], lam
            )

            # Symmetric allocation of the size-location
            # interaction. Contributions sum exactly.
            c_size = 0.5 * (
                (k_size - k_ref)
                + (k_both - k_location)
            )

            c_location = 0.5 * (
                (k_location - k_ref)
                + (k_both - k_size)
            )

            c_dust = k_native - k_both

            assert np.isclose(
                k_ref + c_size + c_location + c_dust,
                k_native,
                rtol=2e-12,
                atol=1e-12
            )

            a_geom = np.exp(
                integ(
                    p["r"],
                    p["w"] * np.log(p["a"])
                ) / p["mp"]
            )

            rows.append(dict(
                age_Myr=age,
                Mstar=m,
                wavelength=label,
                geom_amax_mm=10 * a_geom,
                dust_fraction=p["fd"],
                opacity_native=k_native / kobs,
                opacity_reference=k_ref / kobs,
                size_only=k_size / kobs,
                location_only=k_location / kobs,
                size_contribution=c_size / kobs,
                location_contribution=c_location / kobs,
                dust_fraction_contribution=c_dust / kobs
            ))


# Export all ages.
csvpath = OUT / "opacity_size_location_decomposition_v3.csv"

with csvpath.open("w", newline="") as f:
    writer = csv.DictWriter(
        f, fieldnames=list(rows[0])
    )
    writer.writeheader()
    writer.writerows(rows)


# FIGURE 1: Full DSHARP opacity peak and radial profiles

fig, axes = plt.subplots(
    2, 2, figsize=(12.5, 9)
)

a_grid = np.geomspace(AMIN, AMAX, 400)

for ax, (lam, label) in zip(axes[0], LAM):
    k = np.asarray(op(lam, a_grid), dtype=float)

    ax.plot(10 * a_grid, k, lw=2)

    peak = int(np.nanargmax(k))

    ax.axvline(
        10 * a_grid[peak],
        color="0.35",
        ls="--",
        lw=1
    )

    ax.set(
        xscale="log",
        xlabel=r"$a_{\max}$ [mm]",
        ylabel=r"$\kappa_{\rm DSHARP}$ [cm$^2$ g$^{-1}$]",
        title=f"{label}: opacity versus maximum grain size"
    )

    ax.grid(alpha=0.18)

    print(
        f"Table maximum at {label}: "
        f"a_max={10*a_grid[peak]:.4g} mm, "
        f"kappa={k[peak]:.4g}"
    )


for m in STARS:
    p = runs[m][3.0]

    axes[1, 0].plot(
        p["x"],
        10 * p["a"],
        label=rf"${m:.1f}\,M_\odot$"
    )

    # Pebble mass contribution per logarithmic radius.
    axes[1, 1].plot(
        p["x"],
        p["w"] * p["r"] / p["mp"]
    )

axes[1, 0].set(
    xscale="log",
    yscale="log",
    xlim=(0.004, 20),
    xlabel=r"$R/R_d$",
    ylabel=r"Local $a_{\max}$ [mm]",
    title="Grain-size profiles at 3 Myr"
)

axes[1, 1].set(
    xscale="log",
    xlim=(0.004, 20),
    xlabel=r"$R/R_d$",
    ylabel=r"$(1/M_p)dM_p/d\ln R$",
    title="Radial pebble-mass distribution at 3 Myr"
)

axes[1, 0].legend(ncol=2, fontsize=9)

for ax in axes[1]:
    ax.grid(alpha=0.18)

fig.suptitle(
    "Non-monotonic DSHARP opacity and evolved pebble populations",
    y=0.99
)

fig.tight_layout(rect=(0, 0, 1, 0.96))

fig.savefig(
    OUT / "v3_grain_size_vs_opacity_peak.png",
    dpi=220
)

fig.savefig(
    OUT / "v3_grain_size_vs_opacity_peak.pdf"
)

plt.close(fig)


# FIGURE 2: Counterfactual opacity decomposition

fig, axes = plt.subplots(
    2, 2, figsize=(13, 9),
    sharex="col"
)

for j, (_, label) in enumerate(LAM):

    sample = sorted(
        (
            z for z in rows
            if z["age_Myr"] == 3.0
            and z["wavelength"] == label
        ),
        key=lambda z: z["Mstar"]
    )

    masses = np.array(
        [z["Mstar"] for z in sample]
    )

    top = axes[0, j]

    for key, description, style in [
        ("opacity_native", "Actual evolution", "o-"),
        ("size_only", "Only grain sizes vary", "s--"),
        ("location_only", "Only radial weights vary", "^--"),
        ("opacity_reference", "0.5 Msun reference", "k:")
    ]:
        top.plot(
            masses,
            [z[key] for z in sample],
            style,
            label=description
        )

    top.axhline(1, color="0.6", ls=":", lw=1)
    top.set_title(label + " effective opacity, 3 Myr")
    top.set_ylabel(
        r"$\kappa_{\rm eff}/\kappa_{\rm obs}$"
    )
    top.grid(alpha=0.18)

    bottom = axes[1, j]
    width = 0.025

    for key, offset, description in [
        ("size_contribution", -width, "Grain-size profile"),
        ("location_contribution", 0, "Radial mass weights"),
        ("dust_fraction_contribution", width, "Dust fraction")
    ]:
        bottom.bar(
            masses + offset,
            [z[key] for z in sample],
            width=width,
            label=description
        )

    bottom.axhline(0, color="0.4", lw=1)

    bottom.set_ylabel(
        "Contribution relative to 0.5 Msun"
    )
    bottom.set_xlabel(
        r"$M_\star$ [$M_\odot$]"
    )
    bottom.set_xticks(STARS)
    bottom.grid(axis="y", alpha=0.18)

axes[0, 0].legend(fontsize=9)
axes[1, 0].legend(fontsize=8)

fig.suptitle(
    "What drives the stellar-mass opacity trend?",
    y=0.99
)

fig.tight_layout(rect=(0, 0, 1, 0.96))

fig.savefig(
    OUT / "v3_opacity_counterfactual_decomposition.png",
    dpi=220
)

fig.savefig(
    OUT / "v3_opacity_counterfactual_decomposition.pdf"
)

plt.close(fig)


print("\n3 Myr opacity contributions")

for z in rows:
    if z["age_Myr"] == 3.0:
        print(
            f"Mstar={z['Mstar']:.1f} "
            f"{z['wavelength']:6} "
            f"actual={z['opacity_native']:.3f} "
            f"size={z['size_contribution']:+.3f} "
            f"location={z['location_contribution']:+.3f} "
            f"dust={z['dust_fraction_contribution']:+.4f}"
        )

print("\nSaved:", csvpath)
print("Saved both PNGs and PDFs in:", OUT)
