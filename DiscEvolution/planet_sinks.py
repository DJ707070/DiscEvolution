
"""
Numerical bookkeeping for conservative planetary
accretion sinks.

Radial coordinates: AU
Surface densities: g/cm^2
Physical areas: cm^2
Transferred masses: Earth masses
"""

import numpy as np

from DiscEvolution.constants import AU, Mearth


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
