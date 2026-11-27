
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

class SolidSinkAccumulator:
    """
    Accumulate radial solid mass-transfer arrays
    Currently suports one planet per simulation
    Q_p and Q_pl are measured in earth masses
    Disc is not modified
    """
    def __init__(self,model,planets):
        if planets.N != 1:
            raise ValueError("SolidSinkAccumulator currently supports only one planet per simulation.")
        self.model = model
        disc = model._disc
        self.Nspec= planets.X_core.shape[0] if planets.chem else 0
        self.R_edges = disc.R_edge.copy()
        self.Sigma_p = disc.Sigma_D[1].copy()  # Pebbles
        self.state_size = 3 + 2*self.Nspec
        if disc.Sigma_D.shape[0] > 2:
            self.Sigma_pl = disc.Sigma_D[2].copy()  # Planetesimals
        else:
            self.Sigma_pl = np.zeros_like(self.Sigma_p)  # Planetesimals

        #accumulated mass transfer arrays
        self.Q_p = np.zeros(disc.Ncells)  # Pebbles
        self.Q_pl = np.zeros(disc.Ncells)  # Planetesimals

        self.prev_t = None
        self.prev_y = None
        self.n_steps = 0
        self.diagnostics = []

    def _allocate(self, delta_C, Sigma, R_lo, R_hi, channel, a_old, a_new, R_src = None):
        weights, available = source_mass_weights(self.R_edges, Sigma, R_lo, R_hi)
        delta_Q = delta_C * weights
        M_available = available.sum()
        a_mid = 0.5 * (a_old + a_new)
        delta_a = abs(a_new - a_old)
        k = np.searchsorted(self.R_edges, a_mid,side='right') - 1
        k = np.clip(k, 0, len(Sigma)-1)
        cell_width = self.R_edges[k+1] - self.R_edges[k]
        source_area = annulus_overlap_areas(self.R_edges, R_lo, R_hi).sum()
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
            "n_cells": np.count_nonzero(weights)
        }

        if R_src is not None:
            diagnostics["R_src"] = R_src
            diagnostics["eta_R"]=delta_a/R_src
            diagnostics["eta_A"] = swept_area/source_area
            diagnostics["width_over_cell"] = 2*R_src/cell_width

        return delta_Q, diagnostics


    def __call__(self, t, y):

        # Validate the accepted state.
        if y.shape != (self.state_size + 3,):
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
        delta_C = (y[self.state_size:]- self.prev_y[self.state_size:])

        if np.any(delta_C < 0):
            raise RuntimeError("Negative solid accretion increment")

        delta_C_p, delta_C_in, delta_C_mig = delta_C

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
            step_diagnostics.append(diagnostics)

        # ==========================================
        # 4. Accumulate radial mass transfers
        # ==========================================

        self.Q_p += delta_Q_p
        self.Q_pl += delta_Q_pl

        self.n_steps += 1

        for diagnostics in step_diagnostics:

            diagnostics["step"] = self.n_steps
            diagnostics["dt"] = t - self.prev_t

            self.diagnostics.append(diagnostics)

        # Store current state for the next callback.
        self.prev_t = t
        self.prev_y = y.copy()
