#!/usr/bin/env python3
"""Direct-annulus, one-planet-at-a-time pebble removal."""

from pathlib import Path
import csv
import json
import numpy as np
import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from scipy.optimize import linear_sum_assignment
from DiscEvolution.constants import AU
from DiscEvolution.opacity import Birnstiel2018

ROOT = Path(
    "experiments/stellar_mass_grid_mdotm2_fullphysics_planets20"
).resolve()

OUT = ROOT / "analysis" / "direct_annulus_single_planet"

ME = 5.9722e27
H = 6.62607015e-27
C = 2.99792458e10
KB = 1.380649e-16

WAVES = {"1.3 mm": 0.13, "9 mm": 0.90}

K13 = 0.973209
BETA = 1.969134
TOBS = 20.0
RHO = 1.0

plt.rcParams.update({"font.size": 9})


def save_csv(name, rows):
    if not rows:
        return

    with (OUT / name).open("w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=list(rows[0])
        )
        writer.writeheader()
        writer.writerows(rows)


def savefig(name):
    plt.savefig(
        OUT / name, dpi=170, bbox_inches="tight"
    )
    plt.close()


def planck(nu, T):
    T = np.maximum(np.asarray(T, float), 1e-6)
    x = np.clip(H*nu/(KB*T), 1e-12, 600)
    return (2*H*nu**3/C**2)/np.expm1(x)


def cells(R):
    """
    Each radial grid point represents one annulus.

    Annulus boundaries are the linear-radius
    midpoints between neighbouring grid points.

    The area weights are consistent with the
    trapezoidal radial integration.
    """
    edges = np.r_[
        R[0],
        (R[:-1]+R[1:])/2,
        R[-1]
    ]

    widths = np.diff(edges)
    area = 2*np.pi*AU**2*R*widths

    return edges, area


def flux(T, sd, sp, kd, kp, area, wavelength):
    nu = C/wavelength

    tau = kd*sd + kp*sp

    intensity = planck(nu, T)*(
        -np.expm1(-np.clip(tau, 0, 700))
    )

    fd2 = float(np.sum(area*intensity))

    kobs = K13*(0.13/wavelength)**BETA

    mobs = fd2/(kobs*planck(nu, TOBS))

    return fd2, float(mobs), intensity


def read_planets(f):
    years = np.asarray(f["t"][:], float)
    planets = []

    for key in sorted(f["Mcs"], key=int):

        n = min(
            len(years),
            len(f["Mcs"][key]),
            len(f["Rp"][key]),
            len(f["Mes"][key])
        )

        core = np.asarray(
            f["Mcs"][key][:n], float
        )
        env = np.asarray(
            f["Mes"][key][:n], float
        )
        r = np.asarray(
            f["Rp"][key][:n], float
        )
        t = years[:n]

        valid = (
            np.isfinite(core)
            & np.isfinite(env)
            & np.isfinite(r)
            & (r > 0)
        )

        if not np.any(valid):
            continue

        first, last = np.flatnonzero(valid)[[0, -1]]

        rates = {}

        names = [
            "Mdot_pebble_core",
            "Mdot_pebble_env",
            "Mdot_planetesimal",
            "Mdot_migration",
            "Mdot_gas"
        ]

        for name in names:

            if name in f and key in f[name]:
                a = np.asarray(
                    f[name][key][:n], float
                )
                if len(a) != n:
                    raise ValueError(
                        f"{name}/{key}: length mismatch"
                    )
            else:
                a = np.zeros(n)

            rates[name] = a

        planets.append({
            "id": int(key),
            "t": t,
            "r": r,
            "core": core,
            "env": env,
            "rates": rates,
            "r0": float(r[first]),
            "rf": float(r[last]),
            "t0": float(t[first]),
            "c0": float(core[first]),
            "e0": float(env[first]),
            "cf": float(core[last]),
            "ef": float(env[last])
        })

    return planets


def increments(p, rate):
    """
    Construct sampled accretion intervals.

    Each interval is associated with its
    orbital midpoint. No radial smoothing.
    """
    t = p["t"]
    r = p["r"]
    rate = np.asarray(rate, float)

    good = (
        np.isfinite(t)
        & np.isfinite(r)
        & (r > 0)
        & np.isfinite(rate)
        & np.isfinite(p["core"])
        & np.isfinite(p["env"])
    )

    keep = (
        good[:-1]
        & good[1:]
        & (np.diff(t) > 0)
    )

    indices = np.flatnonzero(keep)

    if len(indices) == 0:
        empty = np.array([])
        return empty, empty, empty, empty, empty

    t0 = t[indices]
    t1 = t[indices+1]

    q0 = np.maximum(rate[indices], 0)
    q1 = np.maximum(rate[indices+1], 0)

    rmid = np.sqrt(
        r[indices]*r[indices+1]
    )

    return t0, t1, q0, q1, rmid


def integral_at(segments, age_years):
    """
    Integrate saved accretion rates up to a
    chosen snapshot age using trapezoids.

    The final partially covered interval is
    integrated assuming a linear rate.
    """
    t0, t1, q0, q1, _ = segments

    if len(t0) == 0:
        return np.array([])

    fraction = np.clip(
        (age_years-t0)/(t1-t0),
        0, 1
    )

    dm = (t1-t0)*(
        q0*fraction
        + 0.5*(q1-q0)*fraction**2
    )

    return dm


def sink_for_snapshot(
    segments, age_years, edges, available
):
    """
    DIRECT ANNULUS SUBTRACTION.

    No kernel.
    No smoothing.
    No redistribution.

    The mass accreted during each interval
    is assigned only to the annulus containing
    the planet at the interval midpoint.
    """
    dm = integral_at(segments, age_years)

    rmid = segments[-1]
    n = len(available)

    idx = (
        np.searchsorted(
            edges, rmid, side="right"
        ) - 1
    )

    on_grid = (
        (idx >= 0)
        & (idx < n)
        & (rmid >= edges[0])
        & (rmid <= edges[-1])
    )

    # Accumulate mass into its exact annulus.
    requested = np.bincount(
        idx[on_grid],
        weights=dm[on_grid],
        minlength=n
    )

    # Material accreted outside the saved grid
    # cannot be removed from an annulus.
    off_grid = float(np.sum(dm[~on_grid]))

    # Available is in grams.
    # Requested is in Earth masses.
    actual = np.minimum(
        requested*ME,
        available
    )

    return (
        requested,
        actual,
        off_grid,
        float(dm.sum())
    )


def run():

    configs = sorted(
        ROOT.glob("mstar*/config.json")
    )

    if len(configs) != 5:
        raise RuntimeError(
            f"Expected 5 configurations, found {len(configs)}"
        )

    OUT.mkdir(parents=True, exist_ok=True)

    opacity = Birnstiel2018()

    physical = []
    planets_out = []
    recovered = []
    example = []
    annuli_out = []

    for cfgfile in configs:

        cfg = json.loads(cfgfile.read_text())
        mstar = float(cfg["star"]["M"])

        files = sorted(
            (cfgfile.parent/"output").glob("*.h5")
        )

        if len(files) != 1:
            raise RuntimeError(
                f"Expected one HDF5 for {mstar} Msun: {files}"
            )

        print(
            f"\nAnalyzing {mstar:.1f} Msun",
            flush=True
        )

        with h5py.File(files[0], "r") as f:

            if not bool(
                f.attrs.get("complete", False)
            ):
                raise RuntimeError(
                    f"Incomplete HDF5: {files[0]}"
                )

            R = np.asarray(f["R"][:], float)
            ages = np.asarray(
                f["time_snap"][:], float
            )

            if not (
                np.all(np.diff(R) > 0)
                and np.isclose(
                    ages[-1], 3.0, atol=1e-4
                )
            ):
                raise RuntimeError(
                    "Invalid grid or missing 3 Myr snapshot"
                )

            edges, area = cells(R)
            planets = read_planets(f)

            # Planet IDs follow implantation order,
            # not necessarily the config radius order.
            #
            # Match each planet to its unique initial
            # radius in the original configuration.

            seeds = np.asarray(
                cfg["planets"]["Rp"], float
            )

            if planets:
                first_radii = np.array([
                    p["r0"] for p in planets
                ])

                cost = np.abs(
                    np.log(
                        first_radii[:, None]
                        / seeds[None, :]
                    )
                )

                pi, si = linear_sum_assignment(cost)

                if len(pi) != len(planets):
                    raise RuntimeError(
                        "Failed to match planet initial radii"
                    )

                for ip, js in zip(pi, si):

                    if cost[ip, js] > 0.15:
                        raise RuntimeError(
                            "Ambiguous initial-radius matching "
                            f"for planet {planets[ip]['id']}"
                        )

                    planets[ip]["r0_recorded"] = (
                        planets[ip]["r0"]
                    )

                    planets[ip]["r0"] = float(
                        seeds[js]
                    )

            print(
                "  Inserted planets:",
                len(planets),
                flush=True
            )

            # =====================================
            # Planet growth and accretion histories
            # =====================================

            for p in planets:

                pebble_rate = (
                    p["rates"]["Mdot_pebble_core"]
                    + p["rates"]["Mdot_pebble_env"]
                )

                p["segments"] = increments(
                    p, pebble_rate
                )

                # These two planetesimal channels
                # are competing prescriptions.
                # The growth model chooses the max.

                planetesimal_rate = np.maximum(
                    p["rates"]["Mdot_planetesimal"],
                    p["rates"]["Mdot_migration"]
                )

                components = [
                    ("pebbles", pebble_rate),
                    ("planetesimals", planetesimal_rate),
                    ("gas", p["rates"]["Mdot_gas"])
                ]

                consumed = {}

                for name, rate in components:

                    segments = increments(p, rate)

                    consumed[name] = float(
                        integral_at(
                            segments,
                            ages[-1]*1e6
                        ).sum()
                    )

                growth = (
                    p["cf"] + p["ef"]
                    - p["c0"] - p["e0"]
                )

                planets_out.append({
                    "Mstar": mstar,
                    "planet_id": p["id"],
                    "initial_R_AU": p["r0"],
                    "first_saved_R_AU":
                        p["r0_recorded"],
                    "final_R_AU": p["rf"],
                    "formation_time_Myr":
                        p["t0"]/1e6,
                    "initial_core_Mearth": p["c0"],
                    "final_core_Mearth": p["cf"],
                    "final_envelope_Mearth": p["ef"],
                    "pebble_accreted_Mearth":
                        consumed["pebbles"],
                    "planetesimal_accreted_Mearth":
                        consumed["planetesimals"],
                    "gas_accreted_Mearth":
                        consumed["gas"],
                    "total_growth_Mearth": growth,
                    "rate_budget_minus_growth_Mearth":
                        sum(consumed.values())-growth
                })

            # =====================================
            # Saved disc snapshots
            # =====================================

            for i, age in enumerate(ages):

                sg = np.maximum(
                    np.asarray(f["Sigma_G"][i], float), 0
                )
                sd = np.maximum(
                    np.asarray(f["Sigma_dust"][i], float), 0
                )
                sp = np.maximum(
                    np.asarray(f["Sigma_pebbles"][i], float), 0
                )
                spl = np.maximum(
                    np.asarray(
                        f["Sigma_planetesimals"][i], float
                    ), 0
                )
                st = np.maximum(
                    np.asarray(f["St_pebbles"][i], float), 0
                )
                T = np.maximum(
                    np.asarray(f["T"][i], float), 1e-6
                )

                # Physical opacity stays fixed
                # during postprocessing removal.

                amin = opacity._amax_min
                alim = opacity._amax_max

                amax = np.clip(
                    2*st*sg/(np.pi*RHO),
                    amin,
                    alim*(1-1e-10)
                )

                kd = {}
                kp = {}

                for label, wave in WAVES.items():

                    kd[label] = float(
                        np.asarray(
                            opacity(wave, amin)
                        ).reshape(-1)[0]
                    )

                    kp[label] = np.asarray(
                        opacity(wave, amax),
                        float
                    )

                    if kp[label].shape != R.shape:
                        raise RuntimeError(
                            "Opacity shape mismatch"
                        )

                # Physical mobile inventory.
                available = area*sp

                mobile = float(
                    np.sum(area*(sd+sp))
                )

                original = {}

                for label, wave in WAVES.items():

                    original[label] = flux(
                        T, sd, sp,
                        kd[label], kp[label],
                        area, wave
                    )

                physical.append({
                    "Mstar": mstar,
                    "time_Myr": float(age),
                    "dust_Mearth":
                        float(area@sd/ME),
                    "pebble_Mearth":
                        float(available.sum()/ME),
                    "planetesimal_Mearth":
                        float(area@spl/ME),
                    "mobile_Mearth": mobile/ME,
                    "Mobs_1p3mm_Mearth":
                        original["1.3 mm"][1]/ME,
                    "Mobs_9mm_Mearth":
                        original["9 mm"][1]/ME
                })

                if mobile <= 0:
                    raise RuntimeError(
                        "Nonpositive original mobile mass"
                    )

                # =================================
                # ONE PLANET AT A TIME
                # =================================

                for p in planets:

                    demand, removed, offgrid, total = (
                        sink_for_snapshot(
                            p["segments"],
                            age*1e6,
                            edges,
                            available
                        )
                    )

                    removed_mass = float(
                        removed.sum()
                    )

                    corrected_sp = np.maximum(
                        sp-removed/area,
                        0
                    )

                    corrected_mobile = (
                        mobile-removed_mass
                    )

                    if corrected_mobile <= 0:
                        raise RuntimeError(
                            "Nonpositive corrected mobile mass"
                        )

                    # Numerical mass-accounting check.
                    if not np.isclose(
                        total,
                        float(demand.sum())+offgrid,
                        rtol=1e-7,
                        atol=1e-8
                    ):
                        raise RuntimeError(
                            "Annular mass conservation failed"
                        )

                    # Export every affected annulus
                    # at 3 Myr for inspection.

                    if np.isclose(age, 3.0):

                        for k in np.flatnonzero(
                            demand > 0
                        ):

                            annuli_out.append({
                                "Mstar": mstar,
                                "planet_id": p["id"],
                                "initial_R_AU": p["r0"],
                                "annulus_center_AU":
                                    float(R[k]),
                                "requested_Mearth":
                                    float(demand[k]),
                                "available_Mearth":
                                    float(available[k]/ME),
                                "removed_Mearth":
                                    float(removed[k]/ME)
                            })

                    # Recompute both wavelengths
                    # using this planet's depletion
                    # and the unchanged disc physics.

                    for label, wave in WAVES.items():

                        f0, m0, I0 = original[label]

                        f1, m1, I1 = flux(
                            T,
                            sd,
                            corrected_sp,
                            kd[label],
                            kp[label],
                            area,
                            wave
                        )

                        rec = {
                            "Mstar": mstar,
                            "planet_id": p["id"],
                            "time_Myr": float(age),
                            "wave": label,
                            "initial_R_AU": p["r0"],
                            "final_R_AU": p["rf"],
                            "pebble_requested_Mearth":
                                total,
                            "pebble_offgrid_Mearth":
                                offgrid,
                            "pebble_removed_Mearth":
                                removed_mass/ME,
                            "unmet_pebble_Mearth":
                                max(
                                    0,
                                    total-removed_mass/ME
                                ),
                            "requested_fraction_met":
                                (removed_mass/ME)/total
                                if total > 0
                                else np.nan,
                            "original_mobile_Mearth":
                                mobile/ME,
                            "corrected_mobile_Mearth":
                                corrected_mobile/ME,
                            "original_observed_Mearth":
                                m0/ME,
                            "corrected_observed_Mearth":
                                m1/ME,
                            "original_recovery":
                                m0/mobile,
                            "corrected_recovery":
                                m1/corrected_mobile,
                            "flux_loss_pct":
                                100*(f0-f1)/f0
                                if f0 > 0
                                else np.nan
                        }

                        recovered.append(rec)

                        if (
                            np.isclose(mstar, 0.5)
                            and np.isclose(age, 3)
                            and label == "1.3 mm"
                        ):

                            example.append((
                                rec,
                                R.copy(),
                                area.copy(),
                                sp.copy(),
                                corrected_sp.copy(),
                                I0.copy(),
                                I1.copy()
                            ))

    # =========================================
    # SAVE TABLES
    # =========================================

    save_csv(
        "01_original_disc_mass.csv",
        physical
    )
    save_csv(
        "02_planet_growth_sources.csv",
        planets_out
    )
    save_csv(
        "03_single_planet_corrected_recoveries.csv",
        recovered
    )
    save_csv(
        "04_annulus_by_annulus_subtraction_at_3Myr.csv",
        annuli_out
    )

    stars = sorted(
        {r["Mstar"] for r in physical}
    )

    colors = plt.cm.viridis(
        np.linspace(.12, .88, len(stars))
    )

    def rows_for(m, label, age):

        return sorted(
            [
                r for r in recovered
                if r["Mstar"] == m
                and r["wave"] == label
                and np.isclose(
                    r["time_Myr"], age
                )
            ],
            key=lambda r: r["initial_R_AU"]
        )

    def star_grid():
        fig, axes = plt.subplots(
            2, 3,
            figsize=(13, 7),
            constrained_layout=True
        )
        axes.flat[-1].axis("off")
        return fig, axes

    # =========================================
    # FIGURE 1: ORIGINAL DISC MASS
    # =========================================

    fig, axes = star_grid()

    for ax, m in zip(axes.flat, stars):

        rows = sorted(
            [
                r for r in physical
                if r["Mstar"] == m
            ],
            key=lambda r: r["time_Myr"]
        )

        for col, label, style in [
            ("mobile_Mearth", "Mobile", "-"),
            ("planetesimal_Mearth", "Planetesimals", "--"),
            ("dust_Mearth", "Small dust", ":")
        ]:

            ax.plot(
                [r["time_Myr"] for r in rows],
                [
                    max(r[col], 1e-12)
                    for r in rows
                ],
                style,
                label=label
            )

        ax.set(
            yscale="log",
            title=f"{m:.1f} $M_\\odot$",
            xlabel="Time (Myr)",
            ylabel="Mass ($M_\\oplus$)"
        )
        ax.grid(alpha=.2)

    axes.flat[0].legend(fontsize=8)
    fig.suptitle("Original disc reservoirs")
    savefig("01_original_disc_mass.png")

    # =========================================
    # FIGURE 2: PLANET GROWTH
    # =========================================

    fig, axes = star_grid()

    for ax, m in zip(axes.flat, stars):

        rows = sorted(
            [
                r for r in planets_out
                if r["Mstar"] == m
            ],
            key=lambda r: r["initial_R_AU"]
        )

        for key, label, style in [
            ("final_core_Mearth", "Core", "-o"),
            ("final_envelope_Mearth", "Envelope", "--s"),
            ("pebble_accreted_Mearth", "Pebble input", ":^")
        ]:

            ax.plot(
                [r["initial_R_AU"] for r in rows],
                [r[key] for r in rows],
                style,
                ms=3,
                label=label
            )

        ax.set(
            xscale="log",
            yscale="symlog",
            title=f"{m:.1f} $M_\\odot$",
            xlabel="Initial radius (AU)",
            ylabel="Mass ($M_\\oplus$)"
        )
        ax.grid(alpha=.2)

    axes.flat[0].legend(fontsize=8)
    fig.suptitle(
        "Planet growth and pebble accretion at 3 Myr"
    )
    savefig("02_planet_growth.png")

    # =========================================
    # FIGURE 3: MIGRATION
    # =========================================

    fig, axes = star_grid()

    for ax, m in zip(axes.flat, stars):

        rows = [
            r for r in planets_out
            if r["Mstar"] == m
        ]

        if rows:

            x = np.array([
                r["initial_R_AU"] for r in rows
            ])
            y = np.array([
                r["final_R_AU"] for r in rows
            ])

            core = np.maximum(
                [
                    r["final_core_Mearth"]
                    for r in rows
                ],
                0
            )

            ax.scatter(
                x, y,
                c=np.log10(1+core),
                cmap="viridis",
                s=28
            )

            limits = [
                max(
                    1e-3,
                    min(x.min(), y.min())
                ),
                max(x.max(), y.max())
            ]

            ax.plot(
                limits, limits,
                ":", color="gray"
            )

        ax.set(
            xscale="log",
            yscale="log",
            title=f"{m:.1f} $M_\\odot$",
            xlabel="Initial radius (AU)",
            ylabel="Final radius (AU)"
        )
        ax.grid(alpha=.2)

    fig.suptitle(
        "Migration: final versus initial orbital radius"
    )
    savefig("03_migration.png")

    # =========================================
    # FIGURE 4: CORRECTED RECOVERY
    # =========================================

    fig, axes = plt.subplots(
        5, 2,
        figsize=(12, 13),
        constrained_layout=True
    )

    for i, m in enumerate(stars):

        for j, label in enumerate(WAVES):

            ax = axes[i, j]
            rows = rows_for(m, label, 3)

            if rows:

                ax.plot(
                    [
                        r["initial_R_AU"]
                        for r in rows
                    ],
                    [
                        r["corrected_recovery"]
                        for r in rows
                    ],
                    "-o",
                    ms=3,
                    color=colors[i],
                    label="One-planet corrected"
                )

                ax.axhline(
                    rows[0]["original_recovery"],
                    ls="--",
                    color="black",
                    label="Original"
                )

            ax.axhline(
                1, color="gray",
                ls=":", lw=.7
            )

            ax.set(
                xscale="log",
                title=f"{m:.1f} $M_\\odot$ | {label}",
                xlabel="Initial planet radius (AU)",
                ylabel="$M_{obs}/M_{mobile}$"
            )
            ax.grid(alpha=.2)

    axes[0, 0].legend(fontsize=8)
    fig.suptitle(
        "Direct-annulus corrected recovery at 3 Myr"
    )
    savefig("04_recovery_vs_initial_radius.png")

    # =========================================
    # FIGURE 5: FLUX REDUCTION
    # =========================================

    fig, axes = plt.subplots(
        2, 3,
        figsize=(14, 7),
        constrained_layout=True
    )

    for i, label in enumerate(WAVES):

        for j, age in enumerate((1., 2., 3.)):

            ax = axes[i, j]

            for m, color in zip(stars, colors):

                rows = rows_for(
                    m, label, age
                )

                if rows:

                    ax.plot(
                        [
                            r["initial_R_AU"]
                            for r in rows
                        ],
                        [
                            r["flux_loss_pct"]
                            for r in rows
                        ],
                        "-o",
                        ms=2.5,
                        lw=1,
                        color=color,
                        label=f"{m:.1f} $M_\\odot$"
                    )

            ax.set(
                xscale="log",
                title=f"{label} | {age:g} Myr",
                xlabel="Initial planet radius (AU)",
                ylabel="Flux reduction (%)"
            )
            ax.grid(alpha=.2)

    axes[0, 0].legend(fontsize=7)
    fig.suptitle(
        "One-planet flux loss versus birth location"
    )
    savefig("05_flux_loss_vs_initial_radius.png")

    # =========================================
    # FIGURE 6: MASS-BUDGET FEASIBILITY
    # =========================================

    fig, axes = plt.subplots(
        1, 2,
        figsize=(12, 4.5),
        constrained_layout=True
    )

    for m, color in zip(stars, colors):

        rows = rows_for(
            m, "1.3 mm", 3
        )

        x = [
            r["initial_R_AU"]
            for r in rows
        ]

        axes[0].plot(
            x,
            [
                r["requested_fraction_met"]
                for r in rows
            ],
            "-o", ms=3,
            color=color,
            label=f"{m:.1f} $M_\\odot$"
        )

        axes[1].plot(
            x,
            [
                r["pebble_requested_Mearth"]
                for r in rows
            ],
            "-o", ms=3,
            color=color
        )

        axes[1].plot(
            x,
            [
                r["pebble_removed_Mearth"]
                for r in rows
            ],
            "--",
            color=color,
            lw=1
        )

    axes[0].set(
        xscale="log",
        ylim=(-.05, 1.05),
        xlabel="Initial planet radius (AU)",
        ylabel="Removed / requested",
        title="Fraction of requested mass available"
    )

    axes[1].set(
        xscale="log",
        yscale="symlog",
        xlabel="Initial planet radius (AU)",
        ylabel="Mass ($M_\\oplus$)",
        title="Requested (solid) vs removed (dashed)"
    )

    for ax in axes:
        ax.grid(alpha=.2)

    axes[0].legend(fontsize=7)

    fig.suptitle(
        "Mass-budget limits: capped annular subtraction"
    )
    savefig("06_mass_budget_feasibility.png")

    # =========================================
    # FIGURE 7: RADIAL EXAMPLE
    # =========================================

    if example:

        rec, R, area, sp, sp2, I0, I1 = max(
            example,
            key=lambda x: x[0]["flux_loss_pct"]
        )

        dl = np.gradient(np.log(R))

        fig, axes = plt.subplots(
            2, 1,
            figsize=(10, 7),
            sharex=True,
            constrained_layout=True
        )

        axes[0].plot(
            R,
            area*sp/ME/dl,
            label="Original pebbles"
        )

        axes[0].plot(
            R,
            area*sp2/ME/dl,
            label="After single-planet sink"
        )

        axes[0].set(
            yscale="symlog",
            ylabel="$dM_{peb}/d\\ln R$ ($M_\\oplus$)"
        )

        e0 = I0*area/dl
        e1 = I1*area/dl

        scale = max(
            e0.max(), 1e-300
        )

        axes[1].plot(
            R,
            e0/scale,
            label="Original 1.3-mm emission"
        )

        axes[1].plot(
            R,
            e1/scale,
            label="After sink"
        )

        axes[1].set(
            ylabel="Relative $dF_\\nu/d\\ln R$",
            xlabel="Disc radius (AU)"
        )

        for ax in axes:

            ax.set_xscale("log")
            ax.axvline(
                rec["initial_R_AU"],
                ls=":",
                color="black",
                label="Birth radius"
            )

            ax.grid(alpha=.2)
            ax.legend(fontsize=8)

        fig.suptitle(
            f"0.5 $M_\\odot$ radial example, 3 Myr: "
            f"planet {rec['planet_id']}, "
            f"birth R={rec['initial_R_AU']:.2f} AU"
        )

        savefig("07_radial_subtraction_example.png")

    # =========================================
    # FIGURE 8: MASS HISTORIES
    # =========================================

    fig, axes = star_grid()

    for ax, m in zip(axes.flat, stars):

        final = rows_for(
            m, "1.3 mm", 3
        )

        if not final:
            continue

        chosen = max(
            final,
            key=lambda r: r["flux_loss_pct"]
        )

        rows = sorted(
            [
                r for r in recovered
                if r["Mstar"] == m
                and r["planet_id"] == chosen["planet_id"]
                and r["wave"] == "1.3 mm"
            ],
            key=lambda r: r["time_Myr"]
        )

        t = [
            r["time_Myr"]
            for r in rows
        ]

        for field, label, style in [
            ("original_mobile_Mearth",
             "Original mobile", "k--"),
            ("corrected_mobile_Mearth",
             "Corrected mobile", "k-"),
            ("original_observed_Mearth",
             "Original observed", "C0--"),
            ("corrected_observed_Mearth",
             "Corrected observed", "C0-")
        ]:

            ax.plot(
                t,
                [
                    max(r[field], 1e-12)
                    for r in rows
                ],
                style,
                label=label
            )

        ax.set(
            yscale="log",
            title=(
                f"{m:.1f} $M_\\odot$ | "
                f"$R_0$={chosen['initial_R_AU']:.2g} AU"
            ),
            xlabel="Time (Myr)",
            ylabel="Mass ($M_\\oplus$)"
        )

        ax.grid(alpha=.2)

    axes.flat[0].legend(fontsize=7)

    fig.suptitle(
        "Representative mass histories at 1.3 mm"
    )
    savefig("08_representative_mass_evolution.png")

    # =========================================
    # METHODS AND LIMITATIONS
    # =========================================

    notes = """
DIRECT-ANNULUS ONE-PLANET COUNTERFACTUAL

Each sampled pebble-accretion mass increment
is assigned directly to the numerical annulus
containing the planet's orbital midpoint.

NO GAUSSIAN KERNEL.
NO SMOOTHING.
NO REDISTRIBUTION TO NEIGHBOURING ANNULI.

Planet IDs are matched to initial orbital
radii from the simulation configuration.

Every radius-sweep plot uses the INITIAL radius.

Only pebble-core plus pebble-envelope accretion
is subtracted from the pebble reservoir.

Initial embryo mass, planetesimal accretion
and gas accretion are not subtracted from pebbles.

Each planet is treated independently.
Every corrected profile starts from the
same original disc snapshot.

Cumulative demand is capped by the pebble
mass available in each annulus at that snapshot.

Material accreted outside the saved radial grid
is counted as unmet demand.

Accretion histories use sampled rates, rather
than exact per-step cumulative mass counters.

The planetesimal growth diagnostic uses the
maximum of in-situ and migration-assisted rates,
not their sum.

This is snapshot postprocessing, NOT a
self-consistent evolutionary calculation.

The background simulation contains all 20
planets and may include embryo-stirring effects.

Temperature, gas, small dust and grain sizes
are held unchanged when pebbles are removed.

Fixed observer parameters:
Tobs = 20 K
kappa_1.3mm = 0.973209 cm2/g
beta = 1.969134

Physical emission uses DSHARP absorption opacity
and finite optical depth.

Direct single-annulus assignment is sensitive
to radial-grid resolution and the sampling of
rapidly migrating planets.

Check the mass feasibility figure and the
annulus-by-annulus CSV before interpreting
the corrected recovery physically.
"""

    (OUT/"METHOD_AND_LIMITATIONS.txt").write_text(
        notes
    )

    print("\n====================================")
    print("DIRECT ANNULUS ANALYSIS COMPLETE")
    print("====================================")

    print("Output:", OUT)
    print("Figures: 8")
    print("CSV tables: 4")
    print("Planets:", len(planets_out))
    print("Recovery rows:", len(recovered))

    for m in stars:

        rows = rows_for(
            m, "1.3 mm", 3
        )

        capped = sum(
            r["requested_fraction_met"] < .999
            for r in rows
            if np.isfinite(
                r["requested_fraction_met"]
            )
        )

        print(
            f"{m:.1f} Msun: {len(rows)} planets, "
            f"{capped} capped depletion requests"
        )

    print(
        "\nPlease inspect METHOD_AND_LIMITATIONS.txt"
    )


if __name__ == "__main__":
    run()
