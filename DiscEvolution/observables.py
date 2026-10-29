import numpy as np

from .constants import AU, k_B


# --------------------------------------------------
# Physical constants in cgs
# --------------------------------------------------

h_planck = 6.62607015e-27   # erg s
c_light = 2.99792458e10     # cm s^-1


# --------------------------------------------------
# Frequency / wavelength conversion
# --------------------------------------------------

def frequency_from_wavelength(wavelength):
    """Convert wavelength [cm] to frequency [Hz]."""

    wavelength = np.asarray(
        wavelength,
        dtype=float
    )

    return c_light / wavelength


# --------------------------------------------------
# Planck function
# --------------------------------------------------

def B_nu(nu, T):
    """Planck function B_nu(T).

    Parameters
    ----------
    nu : float or array
        Frequency [Hz].

    T : float or array
        Temperature [K].

    Returns
    -------
    B_nu : float or array
        Specific intensity
        [erg s^-1 cm^-2 Hz^-1 sr^-1].
    """

    nu = np.asarray(
        nu,
        dtype=float
    )

    T = np.asarray(
        T,
        dtype=float
    )

    x = (
        h_planck
        * nu
        / (k_B * T)
    )

    return (
        2.0
        * h_planck
        * nu**3
        / c_light**2
        / np.expm1(x)
    )


# --------------------------------------------------
# Observer-assumed opacity
# --------------------------------------------------

def kappa_nu_obs(nu):
    """Observer opacity prescription.

    kappa_nu,obs =
        10 * (nu / 1000 GHz)
        cm^2 g^-1
    """

    return (
        10.0
        * nu
        / 1.0e12
    )


# --------------------------------------------------
# Optical depth
# --------------------------------------------------

def tau_nu(
    kappa_nu,
    Sigma_dust,
    cos_i=1.0
):
    """Optical depth along the line of sight."""

    return (
        kappa_nu
        * Sigma_dust
        / cos_i
    )


# --------------------------------------------------
# Specific intensity
# --------------------------------------------------

def intensity_nu(
    nu,
    T,
    tau
):
    """Specific intensity from a vertically isothermal disc."""

    return (
        B_nu(nu, T)
        * (-np.expm1(-tau))
    )


# --------------------------------------------------
# F_nu d^2
# --------------------------------------------------

def flux_distance_squared(
    R_AU,
    I_nu,
    cos_i=1.0
):
    """Calculate F_nu * d^2.

    This is useful because the distance cancels when
    converting the synthetic flux back into an
    observer-inferred dust mass.

    Returns
    -------
    Fnu_d2 : float
        F_nu * d^2 in cgs-consistent units.
    """

    R_cm = (
        np.asarray(R_AU)
        * AU
    )

    return (
        2.0
        * np.pi
        * cos_i
        * np.trapezoid(
            R_cm * I_nu,
            R_cm
        )
    )


# --------------------------------------------------
# Observable dust mass
# --------------------------------------------------

def observable_dust_mass(
    Fnu_d2,
    nu,
    T_obs
):
    """Observer-inferred dust mass [g]."""

    return (
        Fnu_d2
        /
        (
            kappa_nu_obs(nu)
            * B_nu(nu, T_obs)
        )
    )