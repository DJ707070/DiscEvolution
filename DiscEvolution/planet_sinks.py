
"""
Numerical bookkeeping for conservative planetary
accretion sinks.

Radial coordinates: AU
Surface densities: g/cm^2
Physical areas: cm^2
Transferred masses: Earth masses
"""

import numpy as np

from DiscEvolution.constants import AU, Mearth, Msun


def annulus_overlap_areas(R_edges, R_lo, R_hi):
    """
    Calculate the overlap between each radial annulus
    and a specified source region.

    Parameters
    ----------
    R_edges : ndarray
        Radial cell boundaries in AU.

    R_lo : float
        Inner boundary of the source region in AU.

    R_hi : float
        Outer boundary of the source region in AU.

    Returns
    -------
    ndarray
        Overlap area in cm^2 for every radial cell.
    """

    R_edges = np.asarray(R_edges, dtype=float)

    if (
        R_edges.ndim != 1
        or R_edges.size < 2
        or not np.all(np.isfinite(R_edges))
        or np.any(R_edges < 0)
        or np.any(np.diff(R_edges) <= 0)
    ):
        raise ValueError("Invalid radial grid")

    if not np.isfinite(R_lo) or not np.isfinite(R_hi):
        raise ValueError("Invalid source boundaries")

    if R_hi < R_lo:
        raise ValueError("Reversed source boundaries")

    R_inner = R_edges[:-1]
    R_outer = R_edges[1:]

    L = np.maximum(R_inner, R_lo)
    U = np.minimum(R_outer, R_hi)

    # Radial overlap length
    dR = np.maximum(U - L, 0.0)

    # Equivalent to pi * (U**2 - L**2)
    # for overlapping cells.
    A_overlap = np.where(
        dR > 0,
        np.pi * dR * (U + L) * AU**2,
        0.0
    )

    return A_overlap

def interpolation_effective_areas(
    R_edges, R_centres, R_lo, R_hi
):
    """
    Calculate interpolation-consistent effective source areas.

    The effective area associated with cell k is

        A_eff[k] = 2*pi * integral(R * phi_k(R) dR)

    where phi_k is the piecewise-linear interpolation
    basis function associated with radial cell centre k.

    The integration interval is split at cell centres.
    Each segment is integrated using two-point
    Gauss-Legendre quadrature.

    Parameters
    ----------
    R_edges : ndarray
        Radial cell boundaries in AU.

    R_centres : ndarray
        Actual radial cell centres in AU.

    R_lo, R_hi : float
        Inner and outer source-region boundaries in AU.

    Returns
    -------
    areas : ndarray
        Effective area associated with each stored
        radial cell, in cm^2.
    """

    edges = np.asarray(R_edges, dtype=float)
    centres = np.asarray(R_centres, dtype=float)

    # ==========================================
    # 1. Validate radial grid
    # ==========================================

    if (
        edges.ndim != 1
        or edges.size < 2
        or not np.all(np.isfinite(edges))
        or np.any(edges < 0)
        or np.any(np.diff(edges) <= 0)
    ):
        raise ValueError("Invalid radial grid")

    if (
        centres.shape != (edges.size - 1,)
        or not np.all(np.isfinite(centres))
        or np.any(centres <= edges[:-1])
        or np.any(centres >= edges[1:])
    ):
        raise ValueError("Invalid radial cell centres")

    if (
        not np.isfinite(R_lo)
        or not np.isfinite(R_hi)
        or R_hi < R_lo
    ):
        raise ValueError("Invalid source boundaries")

    areas = np.zeros_like(centres)

    # ==========================================
    # 2. Restrict source to physical disc domain
    # ==========================================

    lo = max(R_lo, edges[0])
    hi = min(R_hi, edges[-1])

    if hi <= lo:
        return areas

    # ==========================================
    # 3. Split at internal cell centres
    # ==========================================

    first = np.searchsorted(
        centres, lo, side="right"
    )

    last = np.searchsorted(
        centres, hi, side="left"
    )

    breaks = np.r_[
        lo,
        centres[first:last],
        hi
    ]

    # ==========================================
    # 4. Two-point Gaussian quadrature
    # ==========================================

    # Quadrature positions expressed as fractions
    # of the local integration interval.

    f = np.array([
        (1.0 - 1.0 / np.sqrt(3.0)) / 2.0,
        (1.0 + 1.0 / np.sqrt(3.0)) / 2.0
    ])

    # ==========================================
    # 5. Integrate each interpolation segment
    # ==========================================

    for L, U in zip(breaks[:-1], breaks[1:]):

        width = U - L

        i = np.searchsorted(
            centres, L, side="right"
        ) - 1

        # --------------------------------------
        # Constant interpolation near boundaries
        # --------------------------------------

        if i < 0 or i == centres.size - 1:

            k = 0 if i < 0 else i

            areas[k] += (
                np.pi * width * (U + L)
            )

            continue

        # --------------------------------------
        # Interior linear interpolation
        # --------------------------------------

        D = centres[i + 1] - centres[i]

        # Physical quadrature radii
        q = L + width * f

        # Interpolation coefficients evaluated
        # using local endpoint contributions.

        phi_left = (
            (1.0 - f) * (centres[i + 1] - L) / D
            + f * (centres[i + 1] - U) / D
        )

        phi_right = (
            (1.0 - f) * (L - centres[i]) / D
            + f * (U - centres[i]) / D
        )

        # 2*pi*h = pi*(U-L)
        factor = np.pi * width

        areas[i] += factor * np.dot(
            q, phi_left
        )

        areas[i + 1] += factor * np.dot(
            q, phi_right
        )

    # ==========================================
    # 6. Convert AU^2 to cm^2
    # ==========================================

    return areas * AU**2

def source_mass_weights(R_edges, Sigma, R_lo, R_hi):
    """
    Calculate normalized source-region mass weights.

    Parameters
    ----------
    R_edges : ndarray
        Radial cell boundaries in AU.

    Sigma : ndarray
        Surface density of the accreted population
        in g/cm^2.

    R_lo, R_hi : float
        Source-region boundaries in AU.

    Returns
    -------
    weights : ndarray
        Dimensionless normalized annular weights.

    M_available : ndarray
        Mass within each overlapping region,
        in Earth masses.
    """

    Sigma = np.asarray(Sigma, dtype=float)

    A_overlap = annulus_overlap_areas(
        R_edges, R_lo, R_hi
    )

    if Sigma.shape != A_overlap.shape:
        raise ValueError("Surface density shape mismatch")

    if not np.all(np.isfinite(Sigma)):
        raise ValueError("Non-finite surface density")

    if np.any(Sigma < 0):
        raise ValueError("Negative surface density")

    M_available = Sigma * A_overlap / Mearth

    M_total = M_available.sum()

    if not np.isfinite(M_total):
        raise RuntimeError("Invalid available mass")

    if M_total <= 0:
        raise RuntimeError(
            "No solid mass in source region"
        )

    weights = M_available / M_total

    return weights, M_available

def interpolation_source_mass_weights(
    R_edges, R_centres, Sigma, R_lo, R_hi
):
    """
    Calculate interpolation-consistent source mass weights.

    The reconstructed mass contribution of cell k is

        M_interp[k] = Sigma[k] * A_eff[k] / Mearth

    The normalized allocation weight is

        w[k] = M_interp[k] / sum(M_interp)

    Parameters
    ----------
    R_edges : ndarray
        Radial cell boundaries in AU.

    R_centres : ndarray
        Radial cell centres in AU.

    Sigma : ndarray
        Surface density of the accreted solid population
        in g/cm^2.

    R_lo, R_hi : float
        Source-region boundaries in AU.

    Returns
    -------
    weights : ndarray
        Dimensionless normalized mass allocation weights.

    M_interp : ndarray
        Reconstructed source mass contributions
        in Earth masses.

        These are not the full physical cell inventories.
    """

    Sigma = np.asarray(Sigma, dtype=float)

    # ==========================================
    # 1. Calculate effective source areas
    # ==========================================

    A_eff = interpolation_effective_areas(
        R_edges,
        R_centres,
        R_lo,
        R_hi
    )

    # ==========================================
    # 2. Validate surface densities
    # ==========================================

    if Sigma.shape != A_eff.shape:
        raise ValueError("Surface density shape mismatch")

    if not np.all(np.isfinite(Sigma)):
        raise ValueError("Non-finite surface density")

    if np.any(Sigma < 0):
        raise ValueError("Negative surface density")

    # ==========================================
    # 3. Reconstruct source mass contributions
    # ==========================================

    M_interp = Sigma * A_eff / Mearth

    M_total = M_interp.sum()

    if not np.isfinite(M_total):
        raise RuntimeError(
            "Invalid interpolated source mass"
        )

    if M_total <= 0:
        raise RuntimeError(
            "No solid mass in interpolated source region"
        )

    # ==========================================
    # 4. Normalize the mass contributions
    # ==========================================

    weights = M_interp / M_total

    return weights, M_interp
class SolidSinkAccumulator:
    """
    Accumulate radial solid mass-transfer arrays
    Currently suports one planet per simulation
    Q_p and Q_pl are measured in earth masses
    Disc is not modified
    """
    def __init__(self,model,planets, track_transfer_details=False,
                 negative_policy="raise", interpolation_channels=()):
        if negative_policy not in ("raise", "clip"):
            raise ValueError("Unknown negative-counter policy")
        self.negative_policy = negative_policy
        self.counter_names = (
            "pebbles", "planetesimals_insitu", "planetesimals_migration",
            "planetesimals_insitu_env", "planetesimals_migration_env"
        )
        self.applied_totals = np.zeros(5)
        self.counter_correction = np.zeros(5)
        self.absolute_correction = np.zeros(5)
        self.clipping_events = []
        if planets.N != 1:
            raise ValueError("SolidSinkAccumulator currently supports only one planet per simulation.")
        self.model = model
        disc = model._disc
        self.Nspec= planets.X_core.shape[0] if planets.chem else 0
        self.R_edges = disc.R_edge.copy()
        # ==========================================
        # Spatial source allocation prescription
        # ==========================================

        valid_channels = {
            "pebbles",
            "planetesimals_insitu",
            "planetesimals_migration"
        }

        self.interpolation_channels = frozenset(
            interpolation_channels
        )

        if not self.interpolation_channels.issubset(
            valid_channels
        ):
            raise ValueError(
                "Unknown interpolation accretion channel"
            )
                # Cell centres are needed for interpolation
        # diagnostics, even in geometric mode.

        self.R_centres = None

        grid = getattr(disc, "grid", None)
        centres = getattr(grid, "Rc", None)

        if centres is not None:

            self.R_centres = np.asarray(
                centres,
                dtype=float
            ).copy()

        elif self.interpolation_channels:

            raise ValueError(
                "Interpolation requires radial cell centres"
            )
        self.Sigma_p = disc.Sigma_D[1].copy()  # Pebbles
        self.state_size = 3 + 2*self.Nspec
        self.track_transfer_details = track_transfer_details

        if track_transfer_details and not planets.chem:
            raise ValueError(
                "Detailed transfers require planetary chemistry"
            )

        self.detail_start = self.state_size + 3

        self.expected_state_size = self.detail_start

        if track_transfer_details:
            self.expected_state_size += 3 + self.Nspec
        if disc.Sigma_D.shape[0] > 2:
            self.Sigma_pl = disc.Sigma_D[2].copy()  # Planetesimals
        else:
            self.Sigma_pl = np.zeros_like(self.Sigma_p)  # Planetesimals

        #accumulated mass transfer arrays
        self.Q_p = np.zeros(disc.Ncells)  # Pebbles
        self.Q_pl = np.zeros(disc.Ncells)  # Planetesimals
        self.Q_pl_env = np.zeros(disc.Ncells) #planetesimals accreted by envelope

        self.prev_t = None
        self.prev_y = None
        self.n_steps = 0
        self.diagnostics = []

    def _allocate(self, delta_C, Sigma, R_lo, R_hi, channel, a_old, a_new, R_src = None):
        if channel in self.interpolation_channels:

            weights, available = (
                interpolation_source_mass_weights(
                    self.R_edges,
                    self.R_centres,
                    Sigma,
                    R_lo,
                    R_hi
                )
            )

            allocation_mode = "interpolated"

        else:

            weights, available = source_mass_weights(
                self.R_edges,
                Sigma,
                R_lo,
                R_hi
            )

            allocation_mode = "geometric"
        delta_Q = delta_C * weights
        M_available = available.sum()
        a_mid = 0.5 * (a_old + a_new)
        delta_a = abs(a_new - a_old)
        k = np.searchsorted(self.R_edges, a_mid,side='right') - 1
        k = np.clip(k, 0, len(Sigma)-1)
        cell_width = self.R_edges[k+1] - self.R_edges[k]
            # ==========================================
        # Compare both source mass reconstructions
        # ==========================================

        A_geom = annulus_overlap_areas(
            self.R_edges,
            R_lo,
            R_hi
        )

        source_area = A_geom.sum()

        if allocation_mode == "geometric":

            # Reuse the already calculated mass.
            M_available_geom = M_available

            if self.R_centres is not None:

                A_eff = interpolation_effective_areas(
                    self.R_edges,
                    self.R_centres,
                    R_lo,
                    R_hi
                )

                M_available_interp = (
                    Sigma * A_eff / Mearth
                ).sum()

            else:

                # Compatibility with older synthetic
                # discs without radial cell centres.
                M_available_interp = np.nan

        else:

            # Reuse the already calculated mass.
            M_available_interp = M_available

            M_available_geom = (
                Sigma * A_geom / Mearth
            ).sum()

        # ==========================================
        # Source mass ratios
        # ==========================================

        eta_M_geom = (
            delta_C / M_available_geom
            if M_available_geom > 0
            else np.inf
        )

        if np.isnan(M_available_interp):

            eta_M_interp = np.nan

        elif M_available_interp > 0:

            eta_M_interp = (
                delta_C / M_available_interp
            )

        else:

            eta_M_interp = np.inf
        if delta_a>0:
            swept_area = annulus_overlap_areas(self.R_edges, min(a_old,a_new), max(a_old,a_new)).sum()
        else:
            swept_area = 0.0

        diagnostics = {
            "channel": channel,
            "delta_C": delta_C,
            "M_available": M_available,
            "eta_M": delta_C / M_available,
            "delta_a": delta_a,
            "eta_cell": delta_a / cell_width,
            "source_area": source_area,
            "swept_area": swept_area,
            "n_cells": np.count_nonzero(weights),
            "allocation_mode": allocation_mode,
            "M_available_geom": M_available_geom,
            "M_available_interp": M_available_interp,
            "eta_M_geom": eta_M_geom,
            "eta_M_interp": eta_M_interp
                    }

        if R_src is not None:
            diagnostics["R_src"] = R_src
            diagnostics["eta_R"]=delta_a/R_src
            diagnostics["eta_A"] = swept_area/source_area
            diagnostics["width_over_cell"] = 2*R_src/cell_width

        return delta_Q, diagnostics


    def __call__(self, t, y):

        # Validate the accepted state.
        if y.shape != (self.expected_state_size,):
            raise ValueError("Unexpected ODE state shape")

        if not np.all(np.isfinite(y)):
            raise RuntimeError("Non-finite accepted state")

        # Initial solution point: nothing accreted yet.
        if self.prev_y is None:

            self.prev_t = t
            self.prev_y = y.copy()

            return

        if t <= self.prev_t:
            raise RuntimeError("Accepted times must increase")

        # Newly accreted mass through each channel.
        delta_C = (y[self.state_size:self.detail_start]- self.prev_y[self.state_size:self.detail_start])

        raw_solid = delta_C.copy()
        if np.any(delta_C < 0):
            if self.negative_policy == "raise":
                raise NonMonotoneAccretionError("Negative solid accretion increment")
            delta_C = np.maximum(delta_C, 0.0)

        delta_C_p, delta_C_in, delta_C_mig = delta_C
        raw_env = np.zeros(2)
        delta_env = np.zeros(2)
        delta_C_in_env = 0.0
        delta_C_mig_env = 0.0

        if self.track_transfer_details:

            j = self.detail_start

            delta_env = (
                y[j:j+2]
                - self.prev_y[j:j+2]
            )

            raw_env = delta_env.copy()

            delta_total = np.array([
                delta_C_in,
                delta_C_mig
            ])

            # Allow only floating-point-scale violations
            # of the destination counter bounds.

            scale = np.maximum(
                np.abs(y[self.state_size+1:self.detail_start]),
                np.abs(
                    self.prev_y[
                        self.state_size+1:self.detail_start
                    ]
                )
            )

            scale = np.maximum(
                scale,
                np.maximum(
                    np.abs(y[j:j+2]),
                    np.abs(self.prev_y[j:j+2])
                )
            )

            tol = 64 * np.finfo(float).eps * scale

            if self.negative_policy == "raise":
                if np.any(delta_env < -tol):
                    raise RuntimeError(
                        "Negative planetesimal envelope increment"
                    )

                if np.any(delta_env > delta_total + tol):
                    raise RuntimeError(
                        "Envelope increment exceeds total "
                        "planetesimal accretion"
                    )

            # Bound the destination transfer by the applied channel total.
            # In strict mode only validated roundoff reaches this point.
            delta_env = np.clip(
                delta_env, 0.0, delta_total
            )

            delta_C_in_env, delta_C_mig_env = delta_env

        a_old = self.prev_y[0]
        a_new = y[0]

        # Representative midpoint planetary state.
        y_mid = 0.5 * (self.prev_y + y)

        a_mid = y_mid[0]

        Rp = np.array([a_mid])

        Mp = np.array([y_mid[1] + y_mid[2]])

        # Temporary mass-transfer arrays.
        delta_Q_p = np.zeros_like(self.Q_p)
        delta_Q_pl = np.zeros_like(self.Q_pl)
        delta_Q_pl_env = np.zeros_like(self.Q_pl_env)

        step_diagnostics = []

        # ==========================================
        # 1. Pebble accretion
        # ==========================================

        if delta_C_p > 0:

            _, radius = self.model._peb_acc.computeMdot(Rp, Mp, return_radius=True)

            R_src = float(radius[0])

            if not np.isfinite(R_src) or R_src <= 0:
                raise RuntimeError("Invalid pebble source radius")

            delta_Q, diagnostics = self._allocate(delta_C_p, self.Sigma_p, a_mid - R_src, a_mid + R_src, "pebbles", a_old, a_new, R_src=R_src)

            delta_Q_p += delta_Q
            step_diagnostics.append(diagnostics)

        # ==========================================
        # 2. In-situ planetesimal accretion
        # ==========================================

        if delta_C_in > 0:

            # In-situ planetesimal feeding-zone half-width.
            star = self.model._disc.star

            r_H = star.r_Hill(Rp, Mp * Mearth / Msun)

            R_src = 5.0 * float(r_H[0])

            if not np.isfinite(R_src) or R_src <= 0:
                raise RuntimeError("Invalid in-situ source radius")

            delta_Q, diagnostics = self._allocate(delta_C_in, self.Sigma_pl, a_mid - R_src, a_mid + R_src, "planetesimals_insitu", a_old, a_new, R_src=R_src)

            delta_Q_pl += delta_Q
            if self.track_transfer_details:

                delta_Q_pl_env += (
                    delta_Q
                    * (delta_C_in_env / delta_C_in)
                )
            step_diagnostics.append(diagnostics)

        # ==========================================
        # 3. Migration-driven planetesimal accretion
        # ==========================================

        if delta_C_mig > 0:

            R_lo = min(a_old, a_new)
            R_hi = max(a_old, a_new)
            if R_hi <= R_lo:
                raise RuntimeError(
                    "Migration accretion without "
                    "resolved orbital displacement"
                )
            delta_Q, diagnostics = self._allocate(delta_C_mig, self.Sigma_pl, R_lo, R_hi, "planetesimals_migration", a_old, a_new)

            delta_Q_pl += delta_Q
            if self.track_transfer_details:

                delta_Q_pl_env += (
                    delta_Q
                    * (delta_C_mig_env / delta_C_mig)
                )
            step_diagnostics.append(diagnostics)

        # ==========================================
        # 4. Accumulate radial mass transfers
        # ==========================================

        self.Q_p += delta_Q_p
        self.Q_pl += delta_Q_pl
        self.Q_pl_env += delta_Q_pl_env

        self.n_steps += 1

        for diagnostics in step_diagnostics:

            diagnostics["step"] = self.n_steps
            diagnostics["dt"] = t - self.prev_t

            self.diagnostics.append(diagnostics)

        # Record raw-to-applied corrections only after successful allocation.
        # Do not edit y or prev_y: future differences must use raw ODE values.
        raw = np.r_[raw_solid, raw_env]
        applied = np.r_[delta_C, delta_env]
        change = applied - raw
        self.applied_totals += applied
        self.counter_correction += change
        self.absolute_correction += np.abs(change)

        if self.negative_policy == "clip":
            for k in np.flatnonzero(change != 0.0):
                idx = self.state_size + k
                event = {
                    "channel": self.counter_names[k],
                    "step": self.n_steps,
                    "t_start_yr": self.prev_t / (2.0*np.pi),
                    "t_end_yr": t / (2.0*np.pi),
                    "dt_yr": (t-self.prev_t) / (2.0*np.pi),
                    "counter_old": float(self.prev_y[idx]),
                    "counter_new": float(y[idx]),
                    "raw_increment": float(raw[k]),
                    "applied_increment": float(applied[k]),
                    "correction": float(change[k]),
                    "a_old_AU": float(a_old),
                    "a_new_AU": float(a_new),
                    "Mp_old_Mearth": float(self.prev_y[1]+self.prev_y[2]),
                    "Mp_new_Mearth": float(y[1]+y[2])
                }
                self.clipping_events.append(event)
                print("WARNING: accretion counter clipped | " +
                      " | ".join(f"{key}={value}" for key, value in event.items()),
                      flush=True)

        # Store current state for the next callback.
        self.prev_t = t
        self.prev_y = y.copy()


def subtract_solid_mass(R_edges, Sigma, Q):
    """
    Calculate the physical surface density remaining
    after planetary solid accretion.

    Parameters
    ----------
    R_edges : ndarray
        Radial cell boundaries in AU.

    Sigma : ndarray
        Original surface density in g/cm^2.

    Q : ndarray
        Mass to remove from each cell in Earth masses.

    Returns
    -------
    Sigma_new : ndarray
        Updated surface density in g/cm^2.

    depletion : ndarray
        Fraction of the original cell mass removed.

    The original input arrays are not modified.
    """

    R_edges = np.asarray(R_edges, dtype=float)
    Sigma = np.asarray(Sigma, dtype=float)
    Q = np.asarray(Q, dtype=float)

    if R_edges.ndim != 1 or R_edges.size < 2:
        raise ValueError("Invalid radial grid")

    # Entire physical area of each radial cell.
    A_cell = annulus_overlap_areas(R_edges, R_edges[0], R_edges[-1])

    # Validate input arrays.
    if Sigma.shape != A_cell.shape:
        raise ValueError("Surface density shape mismatch")

    if Q.shape != A_cell.shape:
        raise ValueError("Mass transfer shape mismatch")

    if not np.all(np.isfinite(Sigma)):
        raise ValueError("Non-finite surface density")

    if not np.all(np.isfinite(Q)):
        raise ValueError("Non-finite mass transfer")

    if np.any(Sigma < 0):
        raise ValueError("Negative surface density")

    if np.any(Q < 0):
        raise ValueError("Negative mass transfer")

    # Original physical cell masses in Earth masses.
    M_cell = Sigma * A_cell / Mearth

    if not np.all(np.isfinite(M_cell)):
        raise RuntimeError("Non-finite cell mass")

    # Check cumulative reservoir availability.
    overdrawn = Q > M_cell

    if np.any(overdrawn):

        k = np.flatnonzero(overdrawn)[0]

        raise RuntimeError(
            f"Insufficient solid mass in cell {k}: "
            f"requested={Q[k]:.12e} Mearth, "
            f"available={M_cell[k]:.12e} Mearth")

    # Calculate cumulative depletion.
    depletion = np.divide(Q, M_cell, out=np.zeros_like(Q), where=M_cell > 0)

    # Remaining physical masses.
    M_remaining = M_cell - Q

    # Preserve untouched cells exactly.
    Sigma_new = Sigma.copy()

    active = Q > 0

    Sigma_new[active] = (M_remaining[active]* Mearth/ A_cell[active])

    if not np.all(np.isfinite(Sigma_new)):
        raise RuntimeError("Non-finite updated density")

    if np.any(Sigma_new < 0):
        raise RuntimeError("Negative updated density")

    return Sigma_new, depletion


def reconstruct_solid_state(
    R_edges, Sigma, eps, fm, Q_p, Q_pl
):
    """
    Reconstruct the bulk disc state after planetary
    pebble and planetesimal accretion.

    Sigma : total mixture surface density
    eps   : solid mass fraction array
    fm    : pebble fraction of mobile solids
    Q_p   : pebble mass removal in Earth masses
    Q_pl  : planetesimal mass removal in Earth masses

    Returns updated arrays without modifying inputs.
    Chemical inventories are not updated here.
    """

    Sigma = np.asarray(Sigma, dtype=float)
    eps = np.asarray(eps, dtype=float)
    fm = np.asarray(fm, dtype=float)

    Q_p = np.asarray(Q_p, dtype=float)
    Q_pl = np.asarray(Q_pl, dtype=float)

    # ==========================================
    # 1. Validate original disc representation
    # ==========================================

    if Sigma.ndim != 1:
        raise ValueError("Invalid total density shape")

    Ncells = Sigma.size

    if (
        eps.ndim != 2
        or eps.shape[0] not in (2, 3)
        or eps.shape[1] != Ncells
    ):
        raise ValueError("Invalid solid fraction shape")

    if fm.shape != Sigma.shape:
        raise ValueError("Invalid fm shape")

    for arr in (Sigma, eps, fm):

        if not np.all(np.isfinite(arr)):
            raise ValueError("Non-finite disc state")

        if np.any(arr < 0):
            raise ValueError("Negative disc state")

    if np.any(eps.sum(axis=0) > 1):
        raise ValueError("Solid fractions exceed unity")

    if np.any(fm > 1):
        raise ValueError("Invalid pebble mass fraction")

    # ==========================================
    # 2. Recover physical surface densities
    # ==========================================

    Sigma_D = Sigma * eps

    Sigma_G = Sigma * (1.0 - eps.sum(axis=0))

    Sigma_D_new = Sigma_D.copy()

    # ==========================================
    # 3. Subtract accreted pebbles
    # ==========================================

    Sigma_D_new[1], depletion_p = (
        subtract_solid_mass(
            R_edges,
            Sigma_D[1],
            Q_p
        )
    )

    # ==========================================
    # 4. Subtract accreted planetesimals
    # ==========================================

    if eps.shape[0] == 3:

        Sigma_D_new[2], depletion_pl = (
            subtract_solid_mass(
                R_edges,
                Sigma_D[2],
                Q_pl
            )
        )

    else:

        # No physical planetesimal reservoir.
        _, depletion_pl = subtract_solid_mass(
            R_edges,
            np.zeros_like(Sigma),
            Q_pl
        )

    # ==========================================
    # 5. Identify affected cells
    # ==========================================

    active = (Q_p > 0) | (Q_pl > 0)

    # Preserve untouched cells exactly.
    Sigma_new = Sigma.copy()
    eps_new = eps.copy()
    fm_new = fm.copy()

    # ==========================================
    # 6. Reconstruct total surface density
    # ==========================================

    Sigma_new[active] = (
        Sigma_G[active]
        + Sigma_D_new[:, active].sum(axis=0)
    )

    # ==========================================
    # 7. Recalculate solid mass fractions
    # ==========================================

    eps_new[:, active] = np.divide(
        Sigma_D_new[:, active],
        Sigma_new[active],
        out=np.zeros_like(Sigma_D_new[:, active]),
        where=Sigma_new[active] > 0
    )

    # ==========================================
    # 8. Recalculate mobile-solid partition
    # ==========================================

    mobile_new = (
        Sigma_D_new[0] + Sigma_D_new[1]
    )

    fm_new[active] = np.divide(
        Sigma_D_new[1, active],
        mobile_new[active],
        out=np.zeros_like(mobile_new[active]),
        where=mobile_new[active] > 0
    )

    # ==========================================
    # 9. Validate reconstructed state
    # ==========================================

    for arr in (Sigma_new, eps_new, fm_new):

        if not np.all(np.isfinite(arr)):
            raise RuntimeError(
                "Non-finite reconstructed state"
            )

        if np.any(arr < 0):
            raise RuntimeError(
                "Negative reconstructed state"
            )

    return {
        "Sigma": Sigma_new,
        "eps": eps_new,
        "fm": fm_new,
        "depletion_p": depletion_p,
        "depletion_pl": depletion_pl
    }


def reconstruct_chemical_state(
    R_edges, Sigma, eps, fm,
    Q_p, Q_pl,
    ice, gas, pla_ice=None
):
    """
    Reconstruct bulk and chemical disc inventories
    after planetary solid accretion.

    Chemical abundances are normalized to the
    total mixture surface density.

    Assumes small dust and pebbles share the
    same local chemical composition.

    Returns updated arrays and species-resolved
    mass transfers without modifying inputs.
    """

    Sigma = np.asarray(Sigma, dtype=float)
    eps = np.asarray(eps, dtype=float)

    Q_p = np.asarray(Q_p, dtype=float)
    Q_pl = np.asarray(Q_pl, dtype=float)

    ice = np.asarray(ice, dtype=float)
    gas = np.asarray(gas, dtype=float)

    # ==========================================
    # 1. Reconstruct the bulk disc state
    # ==========================================

    result = reconstruct_solid_state(
        R_edges, Sigma, eps, fm, Q_p, Q_pl
    )

    Sigma_new = result["Sigma"]
    eps_new = result["eps"]

    Ncells = Sigma.size

    # ==========================================
    # 2. Validate chemical arrays
    # ==========================================

    if (
        ice.ndim != 2
        or ice.shape[1] != Ncells
        or ice.shape[0] == 0
    ):
        raise ValueError("Invalid ice abundance shape")

    if gas.shape != ice.shape:
        raise ValueError("Gas and ice shape mismatch")

    has_planetesimals = eps.shape[0] == 3

    if has_planetesimals:

        if pla_ice is None:
            raise ValueError(
                "Missing planetesimal chemistry"
            )

        pla_ice = np.asarray(pla_ice, dtype=float)

        if pla_ice.shape != ice.shape:
            raise ValueError(
                "Planetesimal chemistry shape mismatch"
            )

        chemical_arrays = (ice, gas, pla_ice)

    else:

        if pla_ice is not None:
            raise ValueError(
                "Chemistry supplied for absent planetesimals"
            )

        chemical_arrays = (ice, gas)

    for arr in chemical_arrays:

        if not np.all(np.isfinite(arr)):
            raise ValueError(
                "Non-finite chemical abundance"
            )

        if np.any(arr < 0):
            raise ValueError(
                "Negative chemical abundance"
            )

    # ==========================================
    # 3. Check consistency with bulk reservoirs
    # ==========================================

    mobile = eps[0] + eps[1]

    ice_total = ice.sum(axis=0)

    if not np.allclose(
        ice_total, mobile,
        rtol=1e-10, atol=0
    ):
        raise RuntimeError(
            "Mobile-solid chemistry does not "
            "match bulk mobile-solid fraction"
        )

    if has_planetesimals:

        pla_total = pla_ice.sum(axis=0)

        if not np.allclose(
            pla_total, eps[2],
            rtol=1e-10, atol=0
        ):
            raise RuntimeError(
                "Planetesimal chemistry does not "
                "match bulk planetesimal fraction"
            )

    # ==========================================
    # 4. Calculate species mass fractions
    # ==========================================

    X_p = np.divide(
        ice,
        ice_total,
        out=np.zeros_like(ice),
        where=ice_total > 0
    )

    if has_planetesimals:

        X_pl = np.divide(
            pla_ice,
            pla_total,
            out=np.zeros_like(pla_ice),
            where=pla_total > 0
        )

    else:

        X_pl = np.zeros_like(ice)

    # ==========================================
    # 5. Species-resolved mass transfers
    #    Units: Earth masses
    # ==========================================

    Q_p_species = X_p * Q_p

    Q_pl_species = X_pl * Q_pl

    if not np.allclose(
        Q_p_species.sum(axis=0),
        Q_p,
        rtol=1e-12, atol=0
    ):
        raise RuntimeError(
            "Pebble species mass accounting failed"
        )

    if not np.allclose(
        Q_pl_species.sum(axis=0),
        Q_pl,
        rtol=1e-12, atol=0
    ):
        raise RuntimeError(
            "Planetesimal species mass accounting failed"
        )

    # ==========================================
    # 6. Identify affected cells
    # ==========================================

    active = (Q_p > 0) | (Q_pl > 0)

    ice_new = ice.copy()
    gas_new = gas.copy()

    pla_ice_new = (
        pla_ice.copy()
        if has_planetesimals
        else None
    )

    # ==========================================
    # 7. Reconstruct mobile-solid chemistry
    # ==========================================

    mobile_new = eps_new[0] + eps_new[1]

    ice_new[:, active] = (
        X_p[:, active] * mobile_new[active]
    )

    # ==========================================
    # 8. Reconstruct planetesimal chemistry
    # ==========================================

    if has_planetesimals:

        pla_ice_new[:, active] = (
            X_pl[:, active] * eps_new[2, active]
        )

    # ==========================================
    # 9. Renormalize gas-phase chemistry
    # ==========================================

    gas_new[:, active] = np.divide(
        gas[:, active] * Sigma[active],
        Sigma_new[active],
        out=np.zeros_like(gas[:, active]),
        where=Sigma_new[active] > 0
    )

    # ==========================================
    # 10. Validate reconstructed chemistry
    # ==========================================

    updated_arrays = (
        (ice_new, gas_new, pla_ice_new)
        if has_planetesimals
        else (ice_new, gas_new)
    )

    for arr in updated_arrays:

        if not np.all(np.isfinite(arr)):
            raise RuntimeError(
                "Non-finite reconstructed chemistry"
            )

        if np.any(arr < 0):
            raise RuntimeError(
                "Negative reconstructed chemistry"
            )

    # ==========================================
    # 11. Return bulk and chemical quantities
    # ==========================================

    result.update({
        "ice": ice_new,
        "gas": gas_new,
        "pla_ice": pla_ice_new,
        "Q_p_species": Q_p_species,
        "Q_pl_species": Q_pl_species
    })

    return result


def reconstruct_planetary_chemistry(
    core_before,
    env_before,
    M_core,
    M_env,
    sink,
    Q_pl_env,
    pebble_env_fraction,
    gas_species
):
    """
    Reconstruct planetary chemical inventories
    using conservative solid mass transfers.

    Currently supports one planet.

    core_before, env_before:
        Initial physical chemical masses (Mearth).

    M_core, M_env:
        Final bulk masses from the planetary ODE.

    sink:
        Result of reconstruct_chemical_state().

    Q_pl_env:
        Radial planetesimal mass transfers
        deposited into the envelope (Mearth).

    pebble_env_fraction:
        Existing constant pebble deposition fraction.

    gas_species:
        Integrated gas chemical masses (Mearth).

    Returns updated chemical masses and fractions
    without modifying the original inputs.
    """

    core_before = np.asarray(core_before, dtype=float)
    env_before = np.asarray(env_before, dtype=float)

    gas_species = np.asarray(gas_species, dtype=float)

    Q_p_species = np.asarray(
        sink["Q_p_species"], dtype=float
    )

    Q_pl_species = np.asarray(
        sink["Q_pl_species"], dtype=float
    )

    Q_pl_env = np.asarray(Q_pl_env, dtype=float)

    M_core = float(M_core)
    M_env = float(M_env)
    f = float(pebble_env_fraction)

    # ==========================================
    # 1. Validate inputs
    # ==========================================

    if Q_p_species.ndim != 2:
        raise ValueError(
            "Invalid pebble species array"
        )

    if Q_pl_species.shape != Q_p_species.shape:
        raise ValueError(
            "Species transfer shape mismatch"
        )

    Nspec, Ncells = Q_p_species.shape

    if Nspec == 0 or Ncells == 0:
        raise ValueError("Empty species array")

    for arr in (core_before, env_before, gas_species):

        if arr.shape != (Nspec,):
            raise ValueError(
                "Planetary chemistry shape mismatch"
            )

    if Q_pl_env.shape != (Ncells,):
        raise ValueError(
            "Planetesimal envelope ledger shape mismatch"
        )

    for arr in (
        core_before,
        env_before,
        gas_species,
        Q_p_species,
        Q_pl_species,
        Q_pl_env
    ):

        if not np.all(np.isfinite(arr)):
            raise ValueError(
                "Non-finite chemical transfer"
            )

        if np.any(arr < 0):
            raise ValueError(
                "Negative chemical transfer"
            )

    if not np.all(np.isfinite([M_core, M_env, f])):
        raise ValueError("Non-finite planetary state")

    if M_core < 0 or M_env < 0:
        raise ValueError("Negative planetary mass")

    if not 0 <= f <= 1:
        raise ValueError(
            "Invalid pebble envelope fraction"
        )

    # ==========================================
    # 2. Split pebble species between
    #    core and envelope
    # ==========================================

    peb_species = Q_p_species.sum(axis=1)

    peb_core = (1.0-f) * peb_species

    peb_env = f * peb_species

    # ==========================================
    # 3. Determine planetesimal destination
    #    fraction in each radial cell
    # ==========================================

    Q_pl = Q_pl_species.sum(axis=0)

    tol = (
        64 * np.finfo(float).eps
        * np.maximum(Q_pl, Q_pl_env)
    )

    if np.any(Q_pl_env > Q_pl + tol):
        raise RuntimeError(
            "Envelope transfer exceeds total "
            "planetesimal transfer"
        )

    # Correct only validated roundoff differences.

    Q_pl_env_safe = np.minimum(Q_pl_env, Q_pl)

    F_env = np.divide(
        Q_pl_env_safe,
        Q_pl,
        out=np.zeros_like(Q_pl),
        where=Q_pl > 0
    )

    # ==========================================
    # 4. Split planetesimal chemical transfers
    # ==========================================

    pl_env_cells = Q_pl_species * F_env

    pl_core_cells = (
        Q_pl_species - pl_env_cells
    )

    pl_core = pl_core_cells.sum(axis=1)

    pl_env = pl_env_cells.sum(axis=1)

    # ==========================================
    # 5. Calculate total chemical gains
    # ==========================================

    solid_core_gain = peb_core + pl_core

    solid_env_gain = peb_env + pl_env

    core_gain = solid_core_gain

    env_gain = solid_env_gain + gas_species

    # ==========================================
    # 6. Reconstruct physical chemical masses
    # ==========================================

    core_new = core_before + core_gain

    env_new = env_before + env_gain

    # ==========================================
    # 7. Validate species conservation
    # ==========================================

    expected_solid_gain = (
        Q_p_species + Q_pl_species
    ).sum(axis=1)

    actual_solid_gain = (
        solid_core_gain + solid_env_gain
    )

    np.testing.assert_allclose(
        actual_solid_gain,
        expected_solid_gain,
        rtol=1e-12,
        atol=0
    )

    # Chemical mass cannot exceed the
    # physical mass of its planetary component.

    for name, Z, M in (
        ("core", core_new, M_core),
        ("envelope", env_new, M_env)
    ):

        if not np.all(np.isfinite(Z)):
            raise RuntimeError(
                f"Non-finite {name} chemistry"
            )

        Z_total = Z.sum()

        if not np.isfinite(Z_total):
            raise RuntimeError(
                f"Non-finite total {name} chemistry"
            )

        mass_tol = (
            128 * np.finfo(float).eps
            * max(M, Z_total)
        )

        if Z_total > M + mass_tol:
            raise RuntimeError(
                f"{name} chemical mass exceeds "
                f"physical mass: {Z_total} > {M}"
            )

    # ==========================================
    # 8. Convert chemical masses to fractions
    # ==========================================

    X_core = (
        core_new / M_core
        if M_core > 0
        else np.zeros_like(core_new)
    )

    X_env = (
        env_new / M_env
        if M_env > 0
        else np.zeros_like(env_new)
    )

    # ==========================================
    # 9. Return reconstructed quantities
    # ==========================================

    return {
        "X_core": X_core,
        "X_env": X_env,
        "core_species": core_new,
        "env_species": env_new,
        "solid_core_gain": solid_core_gain,
        "solid_env_gain": solid_env_gain,
        "gas_species_gain": gas_species.copy()
    }

def apply_reconstructed_state(
    disc, planets, sink, corrected, mass_correction=None
):
    """
    Apply validated bulk and chemical reconstruction
    results to a DustGrowthTwoPop disc and one planet.

    Must be called immediately after reconstruction,
    before any further disc or planetary evolution.

    Does not advance time or alter grain sizes.
    An optional explicit bulk mass correction reconciles
    clipped solid transfers with the original ODE state.

    Currently supports chemistry-enabled discs.
    """

    if planets.N != 1:
        raise ValueError("Expected exactly one planet")

    if not planets.chem or not disc.chem:
        raise ValueError("Chemistry must be enabled")

    # ==========================================
    # 1. Verify chemical species ordering
    # ==========================================

    names = tuple(disc.chem.ice)

    if tuple(disc.chem.gas) != names:
        raise RuntimeError(
            "Gas and ice species ordering mismatch"
        )

    # ==========================================
    # 2. Prepare disc and planetary assignments
    # ==========================================

    # Ensure Sigma exposes writable storage,
    # rather than returning an independent copy.

    Sigma_target = disc.Sigma

    if not np.shares_memory(
        Sigma_target, disc.Sigma
    ):
        raise RuntimeError(
            "Sigma does not expose live disc storage"
        )

    assignments = [
        ("Sigma", Sigma_target, sink["Sigma"]),
        ("eps", disc._eps, sink["eps"]),
        ("fm", disc._fm, sink["fm"]),
        ("ice", disc.chem.ice.data, sink["ice"]),
        ("gas", disc.chem.gas.data, sink["gas"]),
        (
            "X_core",
            planets.X_core,
            corrected["X_core"][:, None]
        ),
        (
            "X_env",
            planets.X_env,
            corrected["X_env"][:, None]
        )
    ]

    # ==========================================
    # 3. Include planetesimal chemistry
    # ==========================================

    if disc.dust_frac.shape[0] == 3:

        pla = disc._planetesimal.ice_abund

        if tuple(pla) != names:
            raise RuntimeError(
                "Planetesimal species ordering mismatch"
            )

        assignments.append((
            "pla_ice",
            pla.data,
            sink["pla_ice"]
        ))

    elif sink["pla_ice"] is not None:

        raise RuntimeError(
            "Unexpected planetesimal chemistry"
        )

    # ==========================================
    # 4. Reconcile aggregate planetary chemistry
    # ==========================================

    Zc_old = (
        planets.X_core * planets.M_core
    ).sum()

    Ze_old = (
        planets.X_env * planets.M_env
    ).sum()

    Zc_new = corrected["core_species"].sum()

    Ze_new = corrected["env_species"].sum()

    if mass_correction is None:
        mass_correction = np.zeros(2)
    mass_correction = np.asarray(mass_correction, dtype=float)
    if mass_correction.shape != (2,) or not np.all(np.isfinite(mass_correction)):
        raise ValueError("Invalid bulk mass correction")

    # All clipped transfers are solid heavy-element transfers.
    # H/He inventory is unchanged by the correction.
    np.testing.assert_allclose(
        [Zc_new, Ze_new],
        np.array([Zc_old, Ze_old]) + mass_correction,
        rtol=1e-12,
        atol=1e-14
    )

    if np.any(mass_correction != 0):
        assignments.extend([
            ("M_core", planets.M_core,
             planets.M_core + mass_correction[0]),
            ("M_env", planets.M_env,
             planets.M_env + mass_correction[1])
        ])

    # ==========================================
    # 5. Prepare fragmentation velocity update
    # ==========================================

    active = sink["depletion_p"] > 0

    uf_new = np.broadcast_to(
        disc._uf,
        disc.Sigma.shape
    ).copy()

    if np.any(active):

        volatile = np.array([
            "grain" not in spec
            for spec in names
        ])

        ice_new = sink["ice"]

        ice_total = ice_new.sum(axis=0)

        volatile_total = (
            ice_new[volatile].sum(axis=0)
        )

        f_ice = (
            volatile_total
            / (ice_total + 1e-300)
        )

        uf_new[active] = (
            disc._frag_velocity(f_ice)[active]
        )

    if not np.all(np.isfinite(uf_new)):
        raise RuntimeError(
            "Non-finite fragmentation velocity"
        )

    # ==========================================
    # 6. Validate all assignments before mutation
    # ==========================================

    for name, target, value in assignments:

        if target.shape != value.shape:
            raise ValueError(
                f"{name}: shape mismatch"
            )

        if not target.flags.writeable:
            raise RuntimeError(
                f"{name}: target is not writable"
            )

        if not np.can_cast(
            value.dtype,
            target.dtype,
            casting="safe"
        ):
            raise RuntimeError(
                f"{name}: unsafe dtype conversion"
            )

        if not np.all(np.isfinite(value)):
            raise RuntimeError(
                f"{name}: non-finite reconstructed state"
            )

        if np.any(value < 0):
            raise RuntimeError(
                f"{name}: negative reconstructed state"
            )

    # ==========================================
    # 7. Apply all reconstructed arrays
    # ==========================================

    for name, target, value in assignments:

        np.copyto(
            target, value,
            casting="safe"
        )

    if np.any(active):
        disc._uf = uf_new


class NonMonotoneAccretionError(RuntimeError):
    """An accepted ODE step decreased a solid accretion counter."""


def integrate_with_solid_sink(
    model,
    planets,
    dt,
    max_step=2.0*np.pi,
    nsteps=10000,
    negative_policy="clip",
    interpolation_channels=()
):
    """
    Integrate one planetary outer timestep with
    conservative solid mass and chemical transfers.

    dt and max_step are in DiscEvolution code units.
    Default maximum internal timestep = 1 year.

    Currently supports one planet and chemistry-
    enabled discs.

    The disc remains frozen during the planetary ODE.
    Solid transfers are applied after integration.

    Gas accretion is tracked but not removed
    from the disc.

    By default, negative solid increments are clipped, logged,
    and reconciled with bulk and chemical planetary masses.
    The legacy strict/retry policy is available via negative_policy="raise".

    Returns applied counters, raw ODE counters and diagnostics.
    """

    # ==========================================
    # 1. Validate configuration
    # ==========================================

    if planets.N == 0:
        return None

    if planets.N != 1:
        raise ValueError(
            "Conservative sink requires one planet"
        )

    disc = model._disc

    if not planets.chem or not disc.chem:
        raise ValueError(
            "Conservative sink currently "
            "requires chemistry"
        )

    if not np.isfinite(dt) or dt <= 0:
        raise ValueError("Invalid outer timestep")

    # ==========================================
    # 2. Save initial planetary inventories
    # ==========================================

    Mc_before = float(planets.M_core[0])
    Me_before = float(planets.M_env[0])

    core_before = (
        planets.X_core[:, 0] * Mc_before
    ).copy()

    env_before = (
        planets.X_env[:, 0] * Me_before
    ).copy()

    # ==========================================
    # 3. Initialize spatial accumulator
    # ==========================================

    if not np.isfinite(max_step) or max_step <= 0:
        raise ValueError("Invalid maximum planetary timestep")
    if negative_policy not in ("raise", "clip"):
        raise ValueError("Unknown negative-counter policy")

    initial_state = {
        field: getattr(planets, field).copy()
        for field in (
            "R", "M_core", "M_env",
            "X_core", "X_env"
        )
    }

    # Start with the requested timestep cap.
    # Only reduce it following a counter failure.

    first_retry_cap = min(
        max_step / 2.0,
        0.1 * 2.0 * np.pi
    )

    caps = [max_step] + [
        first_retry_cap / (2.0**i)
        for i in range(5)
    ]

    if negative_policy == "clip":
        caps = [max_step]

    retry_history = []

    # ==========================================
    # 4. Integrate planetary evolution
    # ==========================================

    for attempt, cap in enumerate(caps):

        # Every attempt starts with a new,
        # completely empty spatial ledger.

        acc = SolidSinkAccumulator(
            model,
            planets,
            track_transfer_details=True,
            negative_policy=negative_policy,
            interpolation_channels=interpolation_channels
        )

        try:

            counters = model.integrate(
                dt,
                planets,
                track_solid_accretion=True,
                track_transfer_details=True,
                accepted_step_callback=acc,
                max_step=cap,
                nsteps=nsteps
            )

        except NonMonotoneAccretionError as error:

            # The failed callback must not have
            # changed the actual planetary state.

            for field, before in initial_state.items():

                np.testing.assert_array_equal(
                    getattr(planets, field),
                    before,
                    err_msg=(
                        "Planet changed during failed "
                        "integration; retry is unsafe"
                    )
                )

            retry_history.append({
                "failed_max_step_yr":
                    cap / (2.0*np.pi),
                "reason": str(error)
            })

            if attempt == len(caps)-1:
                raise

            print(
                "Planetary integration retry: "
                f"{cap/(2.0*np.pi):.6g} yr -> "
                f"{caps[attempt+1]/(2.0*np.pi):.6g} yr",
                flush=True
            )

            continue

        else:

            max_step_used = cap

            break

    # ==========================================
    # 5. Validate spatial mass accounting
    # ==========================================

    raw_counters = {key: value.copy() for key, value in counters.items()}
    raw_totals = np.array([raw_counters[key][0] for key in acc.counter_names])

    # Verify raw ODE increments and applied increments reconcile.
    np.testing.assert_allclose(
        acc.applied_totals, raw_totals + acc.counter_correction,
        rtol=1e-12, atol=1e-18
    )

    # Keep the raw bulk ODE invariant independent of clipping.
    f = model._f_gas
    def bulk_gains(values, gas):
        p, insitu, mig, insitu_env, mig_env = values
        env_pl = insitu_env + mig_env
        return np.array([(1-f)*p + insitu + mig - env_pl,
                         f*p + env_pl + gas])

    raw_bulk_gain = np.array([planets.M_core[0]-Mc_before,
                              planets.M_env[0]-Me_before])
    np.testing.assert_allclose(
        raw_bulk_gain,
        bulk_gains(raw_totals, raw_counters["gas"][0]),
        rtol=1e-8, atol=1e-12
    )

    # The signed correction can redistribute mass between core/envelope.
    # Total bulk correction equals the sum of solid-channel corrections.
    mass_correction = bulk_gains(acc.counter_correction, 0.0)
    corrected_bulk = np.array([planets.M_core[0], planets.M_env[0]]) + mass_correction
    counters = {key: value.copy() for key, value in raw_counters.items()}
    for key, applied in zip(acc.counter_names, acc.applied_totals):
        counters[key][0] = applied

    C_p = counters["pebbles"][0]

    C_pl = (
        counters["planetesimals_insitu"][0]
        + counters["planetesimals_migration"][0]
    )

    C_pl_env = (
        counters["planetesimals_insitu_env"][0]
        + counters["planetesimals_migration_env"][0]
    )

    C_g = counters["gas"][0]

    np.testing.assert_allclose(
        [acc.Q_p.sum(),
         acc.Q_pl.sum(),
         acc.Q_pl_env.sum()],
        [C_p, C_pl, C_pl_env],
        rtol=1e-12,
        atol=1e-18
    )

    np.testing.assert_allclose(
        acc.prev_t, dt,
        rtol=1e-12,
        atol=0
    )

    # ==========================================
    # 6. Validate planetary bulk accounting
    # ==========================================

    f = model._f_gas

    expected_core_gain = (
        (1-f)*C_p + C_pl-C_pl_env
    )

    expected_env_gain = (
        f*C_p + C_pl_env + C_g
    )

    actual_core_gain = (
        corrected_bulk[0] - Mc_before
    )

    actual_env_gain = (
        corrected_bulk[1] - Me_before
    )

    np.testing.assert_allclose(
        [actual_core_gain, actual_env_gain],
        [expected_core_gain, expected_env_gain],
        rtol=1e-8,
        atol=1e-12
    )

    # ==========================================
    # 7. Access planetesimal chemistry
    # ==========================================

    pla_ice = None

    if disc.dust_frac.shape[0] == 3:
        pla_ice = (
            disc._planetesimal.ice_abund.data
        )

    # ==========================================
    # 8. Reconstruct disc
    # ==========================================

    sink = reconstruct_chemical_state(
        disc.R_edge,
        disc.Sigma,
        disc.dust_frac,
        disc._fm,
        acc.Q_p,
        acc.Q_pl,
        disc.chem.ice.data,
        disc.chem.gas.data,
        pla_ice
    )

    # ==========================================
    # 9. Reconstruct planetary chemistry
    # ==========================================

    corrected = reconstruct_planetary_chemistry(
        core_before,
        env_before,
        corrected_bulk[0],
        corrected_bulk[1],
        sink,
        acc.Q_pl_env,
        f,
        counters["gas_species"][:, 0]
    )

    # ==========================================
    # 10. Apply conservative transfers
    # ==========================================

    apply_reconstructed_state(
        disc,
        planets,
        sink,
        corrected,
        mass_correction=mass_correction
    )

    # ==========================================
    # 11. Return numerical diagnostics
    # ==========================================

    return {
        "counters": counters,
        "raw_counters": raw_counters,
        "counter_correction": dict(zip(acc.counter_names, acc.counter_correction)),
        "absolute_counter_correction": dict(zip(acc.counter_names, acc.absolute_correction)),
        "clipping_events": acc.clipping_events,
        "core_mass_correction": float(mass_correction[0]),
        "env_mass_correction": float(mass_correction[1]),
        "Q_p": acc.Q_p,
        "Q_pl": acc.Q_pl,
        "Q_pl_env": acc.Q_pl_env,
        "n_steps": acc.n_steps,
        "retry_attempts": len(retry_history),
        "retry_history": retry_history,
        "max_step_used": max_step_used,
        "diagnostics": acc.diagnostics,
        "max_depletion_p":
            sink["depletion_p"].max(),
        "max_depletion_pl":
            sink["depletion_pl"].max(),
        "solid_mass_removed":
            acc.Q_p.sum() + acc.Q_pl.sum(),
        "core_mass_residual":
            actual_core_gain-expected_core_gain,
        "env_mass_residual":
            actual_env_gain-expected_env_gain
    }
