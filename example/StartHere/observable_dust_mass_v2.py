import glob



import os







import h5py



import numpy as np



import matplotlib.pyplot as plt







from DiscEvolution.constants import AU, Msun



from DiscEvolution.opacity import Birnstiel2018



from DiscEvolution.observables import (



    frequency_from_wavelength,



    intensity_nu,



    flux_distance_squared,



    observable_dust_mass,



    kappa_nu_obs,



)











# ==================================================



# Input / output directories



# ==================================================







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











# ==================================================



# Find latest HDF5 output



# ==================================================







files = glob.glob(os.path.join(OUTPUT_DIR, "*.h5"))







if not files:



    raise FileNotFoundError(



        f"No HDF5 files found in {OUTPUT_DIR}"



    )







fname = max(files, key=os.path.getmtime)







print("\nReading:")



print(fname)











# ==================================================



# Physical / observational setup



# ==================================================







# Grain material density used by the v2 simulation.



# Needed only when a_max must be reconstructed from St_pebbles.



rho_s_sim = 1.0  # g cm^-3







# Face-on disc.



cos_i = 1.0







# Observing wavelengths [cm].



lambda_13 = 0.13



lambda_9 = 0.90







# Corresponding frequencies [Hz].



nu_13 = frequency_from_wavelength(lambda_13)



nu_9 = frequency_from_wavelength(lambda_9)







# Observer-assumed single temperature used in the flux-to-mass conversion.



T_obs = 20.0  # K











# ==================================================



# Read simulation output



# ==================================================







with h5py.File(fname, "r") as f:



    R = f["R"][:]                      # AU



    time = f["time_snap"][:]           # Myr







    Sigma_g = f["Sigma_G"][:]          # g cm^-2



    Sigma_dust = f["Sigma_dust"][:]    # g cm^-2



    Sigma_peb = f["Sigma_pebbles"][:]  # g cm^-2



    Sigma_plan = f["Sigma_planetesimals"][:]  # g cm^-2



    T = f["T"][:]                       # K







    # Some outputs may save the physical pebble size directly.



    # Current v2 output instead contains St_pebbles.



    if "Sigma_pebble_size" in f:



        pebble_size = f["Sigma_pebble_size"][:]



        St_peb = None



        grain_size_source = "saved Sigma_pebble_size"







    elif "St_pebbles" in f:



        St_peb = f["St_pebbles"][:]



        pebble_size = None



        grain_size_source = "reconstructed from St_pebbles"







    else:



        raise KeyError(



            "HDF5 output contains neither 'Sigma_pebble_size' "



            "nor 'St_pebbles'."



        )











print("\nGrain-size source:", grain_size_source)







print("\nDataset shapes:")



print(f"R                     = {R.shape}")



print(f"time_snap             = {time.shape}")



print(f"Sigma_G               = {Sigma_g.shape}")



print(f"Sigma_dust            = {Sigma_dust.shape}")



print(f"Sigma_pebbles         = {Sigma_peb.shape}")



print(f"Sigma_planetesimals   = {Sigma_plan.shape}")



print(f"T                     = {T.shape}")







if pebble_size is not None:



    print(f"Sigma_pebble_size     = {pebble_size.shape}")







if St_peb is not None:



    print(f"St_pebbles            = {St_peb.shape}")











# ==================================================



# Birnstiel opacity object and table limits



# ==================================================







opacity = Birnstiel2018()

class CappedDSHARPOpacity:
    """Use the 100-cm opacity when physical amax exceeds the table."""

    def __init__(self, original):
        self.original = original

    def __getattr__(self, name):
        return getattr(self.original, name)

    def __call__(self, wavelength, amax):
        sizes = np.asarray(amax, dtype=float)

        if not np.all(np.isfinite(sizes)):
            raise ValueError("Non-finite grain size")

        if np.any(sizes < self.original._amax_min):
            raise ValueError("Grain size below DSHARP table")

        sizes_for_opacity = np.minimum(
            sizes, self.original._amax_max
        )

        return self.original(wavelength, sizes_for_opacity)


opacity = CappedDSHARPOpacity(opacity)








amin_table = opacity._amax_min



amax_table = opacity._amax_max







# --------------------------------------------------



# TWO-COMPONENT OPACITY MODEL



# --------------------------------------------------



# Small dust:



#   Treat the simulation's small-dust reservoir as a finite-size component



#   at the minimum DSHARP grain size. Since a_max = a_min here, the



#   Birnstiel size average collapses to the smallest-size end of the table.



#



# Pebbles:



#   Retain the existing Birnstiel q=3.5 size-averaged opacity up to the



#   local pebble a_max reconstructed from the simulation.



#



# Total optical depth:



#   tau_nu = [kappa_dust Sigma_dust + kappa_peb Sigma_peb] / cos(i)



#



# IMPORTANT:



#   This is a two-component treatment, but not yet a mathematically strict



#   broken power law with an independent lower cutoff for the pebble



#   distribution. Birnstiel2018 still averages the pebble component from



#   its built-in a_min up to the local a_max. A true a_break -> a_max



#   pebble distribution requires extending Birnstiel2018 itself.



# --------------------------------------------------







small_dust_size = amin_table  # cm







print("\nBirnstiel a_max table range:")



print(f"{amin_table:.6e} to {amax_table:.6e} cm")







print("\nTwo-component opacity model:")



print(f"Small-dust representative size = {small_dust_size:.6e} cm")



print("Pebbles = q=3.5 Birnstiel size distribution up to local a_max")











# ==================================================



# Helper: get pebble a_max at one snapshot



# ==================================================







def get_amax(i):



    """Return the pebble maximum grain size a_max [cm] at snapshot i."""







    if pebble_size is not None:



        amax = np.array(



            pebble_size[i],



            dtype=float,



            copy=True,



        )



    else:



        # Epstein-regime relation:



        # St = (pi/2) * a * rho_s / Sigma_g



        # => a = 2 St Sigma_g / (pi rho_s)



        amax = np.array(



            2.0 * St_peb[i] * Sigma_g[i]



            / (np.pi * rho_s_sim),



            dtype=float,



            copy=True,



        )







    # Snap values that differ from table boundaries only by floating-point



    # roundoff exactly onto the boundary.



    close_to_min = np.isclose(



        amax,



        amin_table,



        rtol=1e-10,



        atol=0.0,



    )



    close_to_max = np.isclose(



        amax,



        amax_table,



        rtol=1e-10,



        atol=0.0,



    )







    amax[(amax < amin_table) & close_to_min] = amin_table



    amax[(amax > amax_table) & close_to_max] = amax_table







    return amax











# ==================================================



# Helper: integrate surface density -> mass [g]



# ==================================================







def disc_mass(R_AU, Sigma):



    return (



        np.trapezoid(



            2.0 * np.pi * R_AU * Sigma,



            R_AU,



        )



        * AU**2



    )











# ==================================================



# Pre-compute small-dust opacity



# ==================================================







# Passing a_max = a_min gives the opacity for the smallest-size end of the



# current Birnstiel table. This is our finite-size small-dust approximation.



kappa_dust_13_scalar = float(



    np.asarray(opacity(lambda_13, small_dust_size))



)



kappa_dust_9_scalar = float(



    np.asarray(opacity(lambda_9, small_dust_size))



)







print("\nSmall-dust physical absorption opacity:")



print(



    f"1.3 mm: {kappa_dust_13_scalar:.6e} cm^2 g^-1"



)



print(



    f"9 mm:   {kappa_dust_9_scalar:.6e} cm^2 g^-1"



)











# ==================================================



# PRE-FLIGHT: inspect pebble a_max at every snapshot



# ==================================================







print("\n" + "=" * 100)



print("Pebble a_max diagnostics for every snapshot")



print("=" * 100)







outside_anywhere = False







for i in range(len(time)):



    amax = get_amax(i)







    finite = np.isfinite(amax)



    below = finite & (amax < amin_table)



    above = finite & (amax > amax_table)



    nonfinite = ~finite







    print(



        f"time = {time[i]:7.3f} Myr   "



        f"min = {np.nanmin(amax):.6e} cm   "



        f"max = {np.nanmax(amax):.6e} cm   "



        f"below = {np.sum(below):4d}   "



        f"above = {np.sum(above):4d}   "



        f"nonfinite = {np.sum(nonfinite):4d}"



    )







    if np.any(below) or np.any(above) or np.any(nonfinite):



        outside_anywhere |= bool(np.any(below) or np.any(nonfinite))







        if np.any(below):



            print(



                "    below-table radii: "



                f"{R[below].min():.6e} to {R[below].max():.6e} AU"



            )







        if np.any(above):



            print(



                "    above-table radii: "



                f"{R[above].min():.6e} to {R[above].max():.6e} AU"



            )







        if np.any(nonfinite):



            print(



                "    non-finite a_max cells: "



                f"{np.sum(nonfinite)}"



            )











if outside_anywhere:



    raise ValueError(



        "\nAt least one snapshot contains pebble a_max values outside "



        "the validated Birnstiel2018 table.\n"



        "The diagnostic block above shows exactly which snapshots and "



        "radial cells are affected."



    )











# ==================================================



# Storage arrays



# ==================================================







M_dust = []



M_peb = []



M_mobile = []



M_plan = []



M_tracked = []







M_obs_13 = []



M_obs_9 = []



# Comparison formulation: original single q=3.5 distribution

# applied to the full mobile dust + pebble reservoir.

M_obs_single_13 = []

M_obs_single_9 = []







# Total optical-depth maxima.



tau_max_13 = []



tau_max_9 = []



# Optical-depth maxima for the original single-distribution formulation.

tau_single_max_13 = []

tau_single_max_9 = []







# Component optical-depth maxima.



tau_dust_max_13 = []



tau_peb_max_13 = []



tau_dust_max_9 = []



tau_peb_max_9 = []







Fnu_d2_13 = []



Fnu_d2_9 = []







amax_min_history = []



amax_max_history = []







kappa_peb_min_13 = []



kappa_peb_max_13 = []



kappa_peb_min_9 = []



kappa_peb_max_9 = []











# ==================================================



# FULL OBSERVABLE-MASS PIPELINE



# ==================================================







print("\n" + "=" * 100)



print("Running two-component observable-mass pipeline")



print("=" * 100)







for i in range(len(time)):



    # ----------------------------------------------



    # Pebble maximum grain size



    # ----------------------------------------------



    amax = get_amax(i)







    # ----------------------------------------------



    # Physical opacity of each solid population



    # ----------------------------------------------



    # Small dust gets one finite representative size.



    kappa_dust_13 = np.full_like(



        Sigma_dust[i],



        kappa_dust_13_scalar,



        dtype=float,



    )



    kappa_dust_9 = np.full_like(



        Sigma_dust[i],



        kappa_dust_9_scalar,



        dtype=float,



    )







    # Pebbles retain the q=3.5 Birnstiel size distribution up to local a_max.



    kappa_peb_13 = opacity(lambda_13, np.minimum(amax, amax_table))



    kappa_peb_9 = opacity(lambda_9, np.minimum(amax, amax_table))







    # ----------------------------------------------



    # Component optical depths



    # ----------------------------------------------



    tau_dust_13 = (



        kappa_dust_13 * Sigma_dust[i] / cos_i



    )



    tau_peb_13 = (



        kappa_peb_13 * Sigma_peb[i] / cos_i



    )







    tau_dust_9 = (



        kappa_dust_9 * Sigma_dust[i] / cos_i



    )



    tau_peb_9 = (



        kappa_peb_9 * Sigma_peb[i] / cos_i



    )







    # Optical depths add because both populations contribute to extinction.



    tau13 = tau_dust_13 + tau_peb_13



    tau9 = tau_dust_9 + tau_peb_9



    # --------------------------------------------------

    # Comparison formulation: same q=3.5 distribution for everything

    # --------------------------------------------------

    # This reproduces the earlier treatment in which the local

    # pebble size-averaged opacity is applied to Sigma_dust + Sigma_peb.

    Sigma_mobile_i = Sigma_dust[i] + Sigma_peb[i]



    tau13_single = kappa_peb_13 * Sigma_mobile_i / cos_i

    tau9_single = kappa_peb_9 * Sigma_mobile_i / cos_i







    # ----------------------------------------------



    # Specific intensity



    # ----------------------------------------------



    # Use the actual radial simulation temperature and the total optical depth.



    I13 = intensity_nu(



        nu_13,



        T[i],



        tau13,



    )







    I9 = intensity_nu(



        nu_9,



        T[i],



        tau9,



    )



    I13_single = intensity_nu(

        nu_13,

        T[i],

        tau13_single,

    )



    I9_single = intensity_nu(

        nu_9,

        T[i],

        tau9_single,

    )







    # ----------------------------------------------



    # Synthetic flux times distance squared



    # ----------------------------------------------



    Fd2_13 = flux_distance_squared(



        R,



        I13,



        cos_i,



    )







    Fd2_9 = flux_distance_squared(



        R,



        I9,



        cos_i,



    )



    Fd2_13_single = flux_distance_squared(

        R,

        I13_single,

        cos_i,

    )



    Fd2_9_single = flux_distance_squared(

        R,

        I9_single,

        cos_i,

    )







    # ----------------------------------------------



    # Observer-inferred dust mass



    # ----------------------------------------------



    # Deliberately use the observer opacity law and fixed T_obs, rather than



    # either of the physical population opacities above.



    Mobs13 = observable_dust_mass(



        Fd2_13,



        nu_13,



        T_obs,



    )







    Mobs9 = observable_dust_mass(



        Fd2_9,



        nu_9,



        T_obs,



    )



    Mobs13_single = observable_dust_mass(

        Fd2_13_single,

        nu_13,

        T_obs,

    )



    Mobs9_single = observable_dust_mass(

        Fd2_9_single,

        nu_9,

        T_obs,

    )







    # ----------------------------------------------



    # Integrated physical solid masses



    # ----------------------------------------------



    Mdust = disc_mass(R, Sigma_dust[i])



    Mpeb = disc_mass(R, Sigma_peb[i])



    Mplt = disc_mass(R, Sigma_plan[i])







    Mmobile = Mdust + Mpeb



    Mtracked = Mmobile + Mplt







    # ----------------------------------------------



    # Store results



    # ----------------------------------------------



    M_dust.append(Mdust / Msun)



    M_peb.append(Mpeb / Msun)



    M_mobile.append(Mmobile / Msun)



    M_plan.append(Mplt / Msun)



    M_tracked.append(Mtracked / Msun)







    M_obs_13.append(Mobs13 / Msun)



    M_obs_9.append(Mobs9 / Msun)



    M_obs_single_13.append(Mobs13_single / Msun)

    M_obs_single_9.append(Mobs9_single / Msun)







    tau_max_13.append(np.nanmax(tau13))



    tau_max_9.append(np.nanmax(tau9))



    tau_single_max_13.append(np.nanmax(tau13_single))

    tau_single_max_9.append(np.nanmax(tau9_single))







    tau_dust_max_13.append(np.nanmax(tau_dust_13))



    tau_peb_max_13.append(np.nanmax(tau_peb_13))



    tau_dust_max_9.append(np.nanmax(tau_dust_9))



    tau_peb_max_9.append(np.nanmax(tau_peb_9))







    Fnu_d2_13.append(Fd2_13)



    Fnu_d2_9.append(Fd2_9)







    amax_min_history.append(np.nanmin(amax))



    amax_max_history.append(np.nanmax(amax))







    kappa_peb_min_13.append(np.nanmin(kappa_peb_13))



    kappa_peb_max_13.append(np.nanmax(kappa_peb_13))



    kappa_peb_min_9.append(np.nanmin(kappa_peb_9))



    kappa_peb_max_9.append(np.nanmax(kappa_peb_9))











# ==================================================



# Lists -> NumPy arrays



# ==================================================







M_dust = np.asarray(M_dust)



M_peb = np.asarray(M_peb)



M_mobile = np.asarray(M_mobile)



M_plan = np.asarray(M_plan)



M_tracked = np.asarray(M_tracked)







M_obs_13 = np.asarray(M_obs_13)



M_obs_9 = np.asarray(M_obs_9)



M_obs_single_13 = np.asarray(M_obs_single_13)

M_obs_single_9 = np.asarray(M_obs_single_9)







tau_max_13 = np.asarray(tau_max_13)



tau_max_9 = np.asarray(tau_max_9)



tau_single_max_13 = np.asarray(tau_single_max_13)

tau_single_max_9 = np.asarray(tau_single_max_9)







tau_dust_max_13 = np.asarray(tau_dust_max_13)



tau_peb_max_13 = np.asarray(tau_peb_max_13)



tau_dust_max_9 = np.asarray(tau_dust_max_9)



tau_peb_max_9 = np.asarray(tau_peb_max_9)







Fnu_d2_13 = np.asarray(Fnu_d2_13)



Fnu_d2_9 = np.asarray(Fnu_d2_9)







amax_min_history = np.asarray(amax_min_history)



amax_max_history = np.asarray(amax_max_history)







kappa_peb_min_13 = np.asarray(kappa_peb_min_13)



kappa_peb_max_13 = np.asarray(kappa_peb_max_13)



kappa_peb_min_9 = np.asarray(kappa_peb_min_9)



kappa_peb_max_9 = np.asarray(kappa_peb_max_9)











# ==================================================



# Observer opacity diagnostics



# ==================================================







print("\nObserver-side opacity prescription:")



print(



    f"1.3 mm: {kappa_nu_obs(nu_13):.6e} cm^2 g^-1"



)



print(



    f"9 mm:   {kappa_nu_obs(nu_9):.6e} cm^2 g^-1"



)











# ==================================================



# Main results table



# ==================================================







print("\n" + "=" * 145)



print(



    "time [Myr]   "



    "M_dust        "



    "M_peb         "



    "M_mobile      "



    "M_plan        "



    "M_tracked     "



    "Mobs_1.3mm    "



    "Mobs_9mm"



)



print("=" * 145)







for i in range(len(time)):



    print(



        f"{time[i]:8.3f}   "



        f"{M_dust[i]:.5e}   "



        f"{M_peb[i]:.5e}   "



        f"{M_mobile[i]:.5e}   "



        f"{M_plan[i]:.5e}   "



        f"{M_tracked[i]:.5e}   "



        f"{M_obs_13[i]:.5e}   "



        f"{M_obs_9[i]:.5e}"



    )











# ==================================================



# Optical-depth component table



# ==================================================







print("\n" + "=" * 125)



print(



    "time [Myr]   "



    "tau13_dust   "



    "tau13_peb    "



    "tau13_total  "



    "tau9_dust    "



    "tau9_peb     "



    "tau9_total"



)



print("=" * 125)







for i in range(len(time)):



    print(



        f"{time[i]:8.3f}   "



        f"{tau_dust_max_13[i]:.5e}   "



        f"{tau_peb_max_13[i]:.5e}   "



        f"{tau_max_13[i]:.5e}   "



        f"{tau_dust_max_9[i]:.5e}   "



        f"{tau_peb_max_9[i]:.5e}   "



        f"{tau_max_9[i]:.5e}"



    )











# ==================================================



# Pebble grain-size / opacity diagnostics



# ==================================================







print("\n" + "=" * 115)



print(



    "time [Myr]   "



    "amin [cm]     "



    "amax [cm]     "



    "kpeb13_min    "



    "kpeb13_max    "



    "kpeb9_min     "



    "kpeb9_max"



)



print("=" * 115)







for i in range(len(time)):



    print(



        f"{time[i]:8.3f}   "



        f"{amax_min_history[i]:.5e}   "



        f"{amax_max_history[i]:.5e}   "



        f"{kappa_peb_min_13[i]:.5e}   "



        f"{kappa_peb_max_13[i]:.5e}   "



        f"{kappa_peb_min_9[i]:.5e}   "



        f"{kappa_peb_max_9[i]:.5e}"



    )











# ==================================================



# Ratios



# ==================================================







ratio_mobile_13 = np.divide(



    M_obs_13,



    M_mobile,



    out=np.full_like(M_obs_13, np.nan),



    where=M_mobile > 0,



)







ratio_mobile_9 = np.divide(



    M_obs_9,



    M_mobile,



    out=np.full_like(M_obs_9, np.nan),



    where=M_mobile > 0,



)







ratio_tracked_13 = np.divide(



    M_obs_13,



    M_tracked,



    out=np.full_like(M_obs_13, np.nan),



    where=M_tracked > 0,



)







ratio_tracked_9 = np.divide(



    M_obs_9,



    M_tracked,



    out=np.full_like(M_obs_9, np.nan),



    where=M_tracked > 0,



)





# ==================================================

# Ratios for the original single-distribution formulation

# ==================================================



ratio_mobile_single_13 = np.divide(

    M_obs_single_13,

    M_mobile,

    out=np.full_like(M_obs_single_13, np.nan),

    where=M_mobile > 0,

)



ratio_mobile_single_9 = np.divide(

    M_obs_single_9,

    M_mobile,

    out=np.full_like(M_obs_single_9, np.nan),

    where=M_mobile > 0,

)



ratio_tracked_single_13 = np.divide(

    M_obs_single_13,

    M_tracked,

    out=np.full_like(M_obs_single_13, np.nan),

    where=M_tracked > 0,

)



ratio_tracked_single_9 = np.divide(

    M_obs_single_9,

    M_tracked,

    out=np.full_like(M_obs_single_9, np.nan),

    where=M_tracked > 0,

)



print("\nDirect change from single q=3.5 -> two-component opacity:")

print("time [Myr]   delta Mobs 1.3mm [%]   delta Mobs 9mm [%]")

print("-" * 62)

for i in range(len(time)):

    d13 = 100.0 * (M_obs_13[i] / M_obs_single_13[i] - 1.0)

    d9 = 100.0 * (M_obs_9[i] / M_obs_single_9[i] - 1.0)

    print(f"{time[i]:8.3f}   {d13:20.3f}   {d9:18.3f}")













# ==================================================



# Plot 1: population masses and inferred masses



# ==================================================







plt.figure(figsize=(8, 6))







plt.semilogy(



    time,



    M_dust,



    marker="o",



    label="Small dust",



)







plt.semilogy(



    time,



    M_peb,



    marker="o",



    label="Pebbles",



)







plt.semilogy(



    time,



    M_mobile,



    marker="o",



    label="Mobile dust + pebbles",



)







positive_plan = M_plan > 0



plt.semilogy(



    time[positive_plan],



    M_plan[positive_plan],



    marker="o",



    label="Planetesimals",



)







plt.semilogy(



    time,



    M_obs_13,



    marker="o",



    label="Observed mass, 1.3 mm",



)







plt.semilogy(



    time,



    M_obs_9,



    marker="o",



    label="Observed mass, 9 mm",



)







plt.xlabel("Time [Myr]")



plt.ylabel(r"Mass [$M_\odot$]")



plt.title("Mobile and observer-inferred solid masses")



plt.legend()



plt.tight_layout()







outfile = os.path.join(



    FIGURE_DIR,



    "observable_dust_mass_two_component.png",



)



plt.savefig(outfile, dpi=200, bbox_inches="tight")



plt.close()











# ==================================================



# Plot 2: total tracked vs mobile vs observed



# ==================================================







plt.figure(figsize=(8, 6))







plt.semilogy(



    time,



    M_tracked,



    marker="o",



    label="Tracked solids: dust + pebbles + planetesimals",



)







plt.semilogy(



    time,



    M_mobile,



    marker="o",



    label="Mobile dust + pebbles",



)







plt.semilogy(



    time,



    M_obs_13,



    marker="o",



    label="Observed mass, 1.3 mm",



)







plt.semilogy(



    time,



    M_obs_9,



    marker="o",



    label="Observed mass, 9 mm",



)







plt.xlabel("Time [Myr]")



plt.ylabel(r"Mass [$M_\odot$]")



plt.title("Tracked solids versus observer-inferred mass")



plt.legend()



plt.tight_layout()







outfile = os.path.join(



    FIGURE_DIR,



    "tracked_vs_observed_mass.png",



)



plt.savefig(outfile, dpi=200, bbox_inches="tight")



plt.close()











# ==================================================



# Plot 3: observer recovery of mobile solids



# ==================================================







plt.figure(figsize=(8, 6))







plt.plot(



    time,



    ratio_mobile_13,



    marker="o",



    label="1.3 mm",



)







plt.plot(



    time,



    ratio_mobile_9,



    marker="o",



    label="9 mm",



)







plt.axhline(



    1.0,



    linestyle="--",



    label="Perfect recovery",



)







plt.xlabel("Time [Myr]")



plt.ylabel(r"$M_{\rm obs}/M_{\rm mobile}$")



plt.title("Recovery of mobile dust + pebble mass")



plt.legend()



plt.tight_layout()







outfile = os.path.join(



    FIGURE_DIR,



    "observable_mobile_mass_bias.png",



)



plt.savefig(outfile, dpi=200, bbox_inches="tight")



plt.close()











# ==================================================



# Plot 4: observer recovery of total tracked solids



# ==================================================







plt.figure(figsize=(8, 6))







plt.plot(



    time,



    ratio_tracked_13,



    marker="o",



    label="1.3 mm",



)







plt.plot(



    time,



    ratio_tracked_9,



    marker="o",



    label="9 mm",



)







plt.axhline(



    1.0,



    linestyle="--",



    label="Perfect recovery",



)







plt.xlabel("Time [Myr]")



plt.ylabel(r"$M_{\rm obs}/M_{\rm tracked}$")



plt.title("Fraction of tracked solid inventory recovered observationally")



plt.legend()



plt.tight_layout()







outfile = os.path.join(



    FIGURE_DIR,



    "observable_tracked_mass_bias.png",



)



plt.savefig(outfile, dpi=200, bbox_inches="tight")



plt.close()











# ==================================================



# Plot 5: total maximum optical depth



# ==================================================







plt.figure(figsize=(8, 6))







plt.semilogy(



    time,



    tau_max_13,



    marker="o",



    label="1.3 mm",



)







plt.semilogy(



    time,



    tau_max_9,



    marker="o",



    label="9 mm",



)







plt.axhline(



    1.0,



    linestyle="--",



    label=r"$\tau_\nu = 1$",



)







plt.xlabel("Time [Myr]")



plt.ylabel(r"Maximum $\tau_\nu$")



plt.title("Maximum total optical depth")



plt.legend()



plt.tight_layout()







outfile = os.path.join(



    FIGURE_DIR,



    "optical_depth_evolution_two_component.png",



)



plt.savefig(outfile, dpi=200, bbox_inches="tight")



plt.close()











# ==================================================



# Plot 6: component optical-depth maxima



# ==================================================







plt.figure(figsize=(8, 6))







plt.semilogy(



    time,



    tau_dust_max_13,



    marker="o",



    label="Small dust, 1.3 mm",



)







plt.semilogy(



    time,



    tau_peb_max_13,



    marker="o",



    label="Pebbles, 1.3 mm",



)







plt.semilogy(



    time,



    tau_dust_max_9,



    marker="o",



    label="Small dust, 9 mm",



)







plt.semilogy(



    time,



    tau_peb_max_9,



    marker="o",



    label="Pebbles, 9 mm",



)







plt.xlabel("Time [Myr]")



plt.ylabel(r"Maximum component $\tau_\nu$")



plt.title("Dust and pebble contributions to optical depth")



plt.legend()



plt.tight_layout()







outfile = os.path.join(



    FIGURE_DIR,



    "optical_depth_components.png",



)



plt.savefig(outfile, dpi=200, bbox_inches="tight")



plt.close()











# ==================================================



# Plot 7: maximum pebble grain size through time



# ==================================================







plt.figure(figsize=(8, 6))







plt.semilogy(



    time,



    amax_max_history,



    marker="o",



    label=r"Maximum pebble $a_{\max}$",



)







plt.axhline(



    amin_table,



    linestyle="--",



    label="Opacity table minimum",



)







plt.axhline(



    amax_table,



    linestyle="--",



    label="Opacity table maximum",



)







plt.xlabel("Time [Myr]")



plt.ylabel(r"$a_{\max}$ [cm]")



plt.title("Maximum pebble grain size through time")



plt.legend()



plt.tight_layout()







outfile = os.path.join(

    FIGURE_DIR,

    "amax_evolution_two_component.png",

)



plt.savefig(

    outfile,

    dpi=200,

    bbox_inches="tight",

)



plt.close()









# ==================================================



# Plot 8: direct comparison of size-averaging formulations

# ==================================================



# Solid lines = two-component treatment:

#   fixed-size small dust + q=3.5 pebble distribution

# Dashed lines = original treatment:

#   one q=3.5 distribution applied to dust + pebbles together



fig, axes = plt.subplots(2, 2, figsize=(13, 9))



# (a) Observer-inferred mass

ax = axes[0, 0]

line13, = ax.semilogy(

    time, M_obs_13, marker="o", label="1.3 mm, two-component"

)

ax.semilogy(

    time, M_obs_single_13, marker="s", linestyle="--",

    color=line13.get_color(), label="1.3 mm, single q=3.5"

)

line9, = ax.semilogy(

    time, M_obs_9, marker="o", label="9 mm, two-component"

)

ax.semilogy(

    time, M_obs_single_9, marker="s", linestyle="--",

    color=line9.get_color(), label="9 mm, single q=3.5"

)

ax.set_xlabel("Time [Myr]")

ax.set_ylabel(r"Observer-inferred mass [$M_\odot$]")

ax.set_title("Observer-inferred mass")

ax.legend(fontsize=8)



# (b) Recovery of mobile solids

ax = axes[0, 1]

line13, = ax.plot(

    time, ratio_mobile_13, marker="o", label="1.3 mm, two-component"

)

ax.plot(

    time, ratio_mobile_single_13, marker="s", linestyle="--",

    color=line13.get_color(), label="1.3 mm, single q=3.5"

)

line9, = ax.plot(

    time, ratio_mobile_9, marker="o", label="9 mm, two-component"

)

ax.plot(

    time, ratio_mobile_single_9, marker="s", linestyle="--",

    color=line9.get_color(), label="9 mm, single q=3.5"

)

ax.axhline(1.0, linestyle=":", label="Perfect recovery")

ax.set_xlabel("Time [Myr]")

ax.set_ylabel(r"$M_{\rm obs}/M_{\rm mobile}$")

ax.set_title("Recovery of mobile solids")

ax.legend(fontsize=8)



# (c) Recovery of tracked solids

ax = axes[1, 0]

line13, = ax.plot(

    time, ratio_tracked_13, marker="o", label="1.3 mm, two-component"

)

ax.plot(

    time, ratio_tracked_single_13, marker="s", linestyle="--",

    color=line13.get_color(), label="1.3 mm, single q=3.5"

)

line9, = ax.plot(

    time, ratio_tracked_9, marker="o", label="9 mm, two-component"

)

ax.plot(

    time, ratio_tracked_single_9, marker="s", linestyle="--",

    color=line9.get_color(), label="9 mm, single q=3.5"

)

ax.axhline(1.0, linestyle=":", label="Perfect recovery")

ax.set_xlabel("Time [Myr]")

ax.set_ylabel(r"$M_{\rm obs}/M_{\rm tracked}$")

ax.set_title("Recovery of tracked solids")

ax.legend(fontsize=8)



# (d) Maximum optical depth

ax = axes[1, 1]

line13, = ax.semilogy(

    time, tau_max_13, marker="o", label="1.3 mm, two-component"

)

ax.semilogy(

    time, tau_single_max_13, marker="s", linestyle="--",

    color=line13.get_color(), label="1.3 mm, single q=3.5"

)

line9, = ax.semilogy(

    time, tau_max_9, marker="o", label="9 mm, two-component"

)

ax.semilogy(

    time, tau_single_max_9, marker="s", linestyle="--",

    color=line9.get_color(), label="9 mm, single q=3.5"

)

ax.axhline(1.0, linestyle=":", label=r"$\tau_\nu=1$")

ax.set_xlabel("Time [Myr]")

ax.set_ylabel(r"Maximum $\tau_\nu$")

ax.set_title("Maximum optical depth")

ax.legend(fontsize=8)



plt.tight_layout()

comparison_outfile = os.path.join(

    FIGURE_DIR,

    "opacity_formulation_comparison.png",

)

plt.savefig(comparison_outfile, dpi=200, bbox_inches="tight")

plt.close()





# ==================================================
# Radial / opacity analysis configuration
# ==================================================

# The nearest saved snapshot is used if an exact requested time is absent.
RADIAL_SNAPSHOT_TIMES = [
    0.0,
    0.001,
    0.01,
    0.1,
    1.0,
    3.0,
]

# Numerical tails in the outer disc can become fantastically small.  This
# floor is used for plotting only; it never changes a calculation.
RADIAL_RELATIVE_PLOT_FLOOR = 1e-14


# ==================================================
# Additional cgs helpers for radiative diagnostics
# ==================================================

# Keep the entire synthetic-observation calculation in cgs.
H_PLANCK_CGS = 6.62607015e-27   # erg s
C_LIGHT_CGS = 2.99792458e10     # cm s^-1
K_B_CGS = 1.380649e-16          # erg K^-1


def planck_nu_cgs(nu, temperature):
    """Return B_nu(T) in cgs: erg s^-1 cm^-2 Hz^-1 sr^-1."""
    temperature = np.asarray(temperature, dtype=float)

    if np.any(temperature <= 0):
        raise ValueError("Planck function requires T > 0 K")

    x = H_PLANCK_CGS * nu / (K_B_CGS * temperature)

    return (
        2.0
        * H_PLANCK_CGS
        * nu**3
        / C_LIGHT_CGS**2
        / np.expm1(x)
    )


def mask_for_log_plot(values, relative_floor=RADIAL_RELATIVE_PLOT_FLOOR):
    """Hide non-positive and meaningless numerical tails for log plots."""
    values = np.asarray(values, dtype=float)
    good = np.isfinite(values) & (values > 0)

    if not np.any(good):
        return np.full_like(values, np.nan)

    vmax = np.nanmax(values[good])
    floor = vmax * relative_floor

    return np.where(
        good & (values >= floor),
        values,
        np.nan,
    )


def mass_per_log_radius(Sigma):
    """
    Return dM/dlnR in Msun.

    dM = 2 pi R Sigma dR
    dR = R dlnR
    => dM/dlnR = 2 pi R^2 Sigma
    """
    R_cm = R * AU

    return (
        2.0
        * np.pi
        * R_cm**2
        * Sigma
        / Msun
    )


def flux_d2_per_log_radius(intensity):
    """
    Return d(F_nu d^2)/dlnR.

    F_nu d^2 = 2 pi cos(i) int R I_nu dR
    => d(F_nu d^2)/dlnR = 2 pi cos(i) R^2 I_nu.
    """
    R_cm = R * AU

    return (
        2.0
        * np.pi
        * cos_i
        * R_cm**2
        * intensity
    )


def cumulative_log_integral(y):
    """Cumulative integral of y dlnR, normalized to one at the outer edge."""
    x = np.log(R)
    y = np.asarray(y, dtype=float)

    dx = np.diff(x)
    shell = 0.5 * (y[1:] + y[:-1]) * dx
    cumulative = np.concatenate(([0.0], np.cumsum(shell)))

    if cumulative[-1] > 0:
        cumulative = cumulative / cumulative[-1]
    else:
        cumulative[:] = np.nan

    return cumulative


def nearest_snapshot_indices(requested_times):
    """Nearest unique saved snapshot indices, preserving requested order."""
    indices = []

    for requested in requested_times:
        idx = int(np.argmin(np.abs(time - requested)))

        if idx not in indices:
            indices.append(idx)

    return indices


radial_indices = nearest_snapshot_indices(RADIAL_SNAPSHOT_TIMES)

print("\nRadial diagnostic snapshots:")
for idx in radial_indices:
    print(f"  index={idx:2d}   time={time[idx]:.6g} Myr")


# Observer-side constants used repeatedly below.
kappa_obs_13 = float(np.asarray(kappa_nu_obs(nu_13)))
kappa_obs_9 = float(np.asarray(kappa_nu_obs(nu_9)))

Bobs_13 = float(np.asarray(planck_nu_cgs(nu_13, T_obs)))
Bobs_9 = float(np.asarray(planck_nu_cgs(nu_9, T_obs)))


# ==================================================
# Radial helper: reconstruct every radiative quantity
# ==================================================


def radial_state(i):
    """Return all physical / radiative fields at snapshot i."""
    amax = get_amax(i)

    kappa_peb_13 = np.asarray(opacity(lambda_13, amax), dtype=float)
    kappa_peb_9 = np.asarray(opacity(lambda_9, amax), dtype=float)

    Sigma_mobile = Sigma_dust[i] + Sigma_peb[i]

    # Effective opacity of the two-component mixture.  This is the single
    # kappa_eff that would reproduce the same total tau when multiplied by
    # Sigma_mobile.
    kappa_eff_13 = np.divide(
        kappa_dust_13_scalar * Sigma_dust[i]
        + kappa_peb_13 * Sigma_peb[i],
        Sigma_mobile,
        out=np.full_like(Sigma_mobile, np.nan, dtype=float),
        where=Sigma_mobile > 0,
    )

    kappa_eff_9 = np.divide(
        kappa_dust_9_scalar * Sigma_dust[i]
        + kappa_peb_9 * Sigma_peb[i],
        Sigma_mobile,
        out=np.full_like(Sigma_mobile, np.nan, dtype=float),
        where=Sigma_mobile > 0,
    )

    tau_dust_13 = kappa_dust_13_scalar * Sigma_dust[i] / cos_i
    tau_peb_13 = kappa_peb_13 * Sigma_peb[i] / cos_i
    tau_dust_9 = kappa_dust_9_scalar * Sigma_dust[i] / cos_i
    tau_peb_9 = kappa_peb_9 * Sigma_peb[i] / cos_i

    tau13 = tau_dust_13 + tau_peb_13
    tau9 = tau_dust_9 + tau_peb_9

    # Original comparison model: the q=3.5 pebble opacity is applied to the
    # whole mobile reservoir.
    tau13_single = kappa_peb_13 * Sigma_mobile / cos_i
    tau9_single = kappa_peb_9 * Sigma_mobile / cos_i

    I13 = intensity_nu(nu_13, T[i], tau13)
    I9 = intensity_nu(nu_9, T[i], tau9)
    I13_single = intensity_nu(nu_13, T[i], tau13_single)
    I9_single = intensity_nu(nu_9, T[i], tau9_single)

    B13 = planck_nu_cgs(nu_13, T[i])
    B9 = planck_nu_cgs(nu_9, T[i])

    dFd2_dlnR_13 = flux_d2_per_log_radius(I13)
    dFd2_dlnR_9 = flux_d2_per_log_radius(I9)

    dMobs_dlnR_13 = (
        dFd2_dlnR_13 / (kappa_obs_13 * Bobs_13) / Msun
    )
    dMobs_dlnR_9 = (
        dFd2_dlnR_9 / (kappa_obs_9 * Bobs_9) / Msun
    )

    dMmobile_dlnR = mass_per_log_radius(Sigma_mobile)

    # Local recovery factors become meaningless in numerical outer-disc tails
    # where essentially no mobile solid mass remains.  Restrict this diagnostic
    # to cells containing at least 1e-12 of the snapshot's peak dM/dlnR.
    mobile_recovery_floor = (
        np.nanmax(dMmobile_dlnR) * 1.0e-12
    )
    meaningful_mobile = (
        np.isfinite(dMmobile_dlnR)
        & (dMmobile_dlnR > mobile_recovery_floor)
    )

    local_recovery_13 = np.divide(
        dMobs_dlnR_13,
        dMmobile_dlnR,
        out=np.full_like(dMobs_dlnR_13, np.nan),
        where=meaningful_mobile,
    )

    local_recovery_9 = np.divide(
        dMobs_dlnR_9,
        dMmobile_dlnR,
        out=np.full_like(dMobs_dlnR_9, np.nan),
        where=meaningful_mobile,
    )

    pebble_tau_fraction_13 = np.divide(
        tau_peb_13,
        tau13,
        out=np.full_like(tau13, np.nan),
        where=tau13 > 0,
    )

    pebble_tau_fraction_9 = np.divide(
        tau_peb_9,
        tau9,
        out=np.full_like(tau9, np.nan),
        where=tau9 > 0,
    )

    return {
        "amax": amax,
        "Sigma_mobile": Sigma_mobile,
        "kappa_peb_13": kappa_peb_13,
        "kappa_peb_9": kappa_peb_9,
        "kappa_eff_13": kappa_eff_13,
        "kappa_eff_9": kappa_eff_9,
        "tau_dust_13": tau_dust_13,
        "tau_peb_13": tau_peb_13,
        "tau_dust_9": tau_dust_9,
        "tau_peb_9": tau_peb_9,
        "tau13": tau13,
        "tau9": tau9,
        "tau13_single": tau13_single,
        "tau9_single": tau9_single,
        "I13": I13,
        "I9": I9,
        "I13_single": I13_single,
        "I9_single": I9_single,
        "B13": B13,
        "B9": B9,
        "dFd2_dlnR_13": dFd2_dlnR_13,
        "dFd2_dlnR_9": dFd2_dlnR_9,
        "dMobs_dlnR_13": dMobs_dlnR_13,
        "dMobs_dlnR_9": dMobs_dlnR_9,
        "dMmobile_dlnR": dMmobile_dlnR,
        "local_recovery_13": local_recovery_13,
        "local_recovery_9": local_recovery_9,
        "pebble_tau_fraction_13": pebble_tau_fraction_13,
        "pebble_tau_fraction_9": pebble_tau_fraction_9,
    }


radial_cache = {i: radial_state(i) for i in radial_indices}


# ==================================================
# Plot 9: radial solid structure
# ==================================================

fig, axes = plt.subplots(2, 3, figsize=(16, 9))

surface_items = (
    (Sigma_dust, r"$\Sigma_{\rm dust}$ [g cm$^{-2}$]", "Small-dust surface density"),
    (Sigma_peb, r"$\Sigma_{\rm peb}$ [g cm$^{-2}$]", "Pebble surface density"),
    (Sigma_plan, r"$\Sigma_{\rm plt}$ [g cm$^{-2}$]", "Planetesimal surface density"),
)

for column, (Sigma_array, ylabel, title) in enumerate(surface_items):
    ax = axes[0, column]

    for i in radial_indices:
        ax.loglog(
            R,
            mask_for_log_plot(Sigma_array[i]),
            label=f"{time[i]:g} Myr",
        )

    ax.set_xlabel("Radius [AU]")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend(fontsize=8)

mass_items = (
    (Sigma_dust, r"$dM_{\rm dust}/d\ln R$ [$M_\odot$]", "Small-dust mass per log radius"),
    (Sigma_peb, r"$dM_{\rm peb}/d\ln R$ [$M_\odot$]", "Pebble mass per log radius"),
    (Sigma_plan, r"$dM_{\rm plt}/d\ln R$ [$M_\odot$]", "Planetesimal mass per log radius"),
)

for column, (Sigma_array, ylabel, title) in enumerate(mass_items):
    ax = axes[1, column]

    for i in radial_indices:
        ax.loglog(
            R,
            mask_for_log_plot(mass_per_log_radius(Sigma_array[i])),
            label=f"{time[i]:g} Myr",
        )

    ax.set_xlabel("Radius [AU]")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend(fontsize=8)

plt.tight_layout()

radial_solid_outfile = os.path.join(
    FIGURE_DIR,
    "radial_solid_structure.png",
)

plt.savefig(radial_solid_outfile, dpi=200, bbox_inches="tight")
plt.close()


# ==================================================
# Plot 10: grain size, temperature, and effective opacity
# ==================================================

fig, axes = plt.subplots(2, 3, figsize=(16, 9))

ax = axes[0, 0]
for i in radial_indices:
    ax.loglog(
        R,
        mask_for_log_plot(radial_cache[i]["amax"]),
        label=f"{time[i]:g} Myr",
    )
ax.axhline(amin_table, linestyle="--", label="Opacity-table min")
ax.axhline(amax_table, linestyle=":", label="Opacity-table max")
ax.set_xlabel("Radius [AU]")
ax.set_ylabel(r"Pebble $a_{\max}$ [cm]")
ax.set_title("Pebble maximum grain size")
ax.legend(fontsize=8)

ax = axes[0, 1]
for i in radial_indices:
    ax.loglog(R, T[i], label=f"{time[i]:g} Myr")
ax.axhline(T_obs, linestyle="--", label=r"$T_{\rm obs}=20$ K")
ax.set_xlabel("Radius [AU]")
ax.set_ylabel("Temperature [K]")
ax.set_title("Disc temperature")
ax.legend(fontsize=8)

ax = axes[0, 2]
for i in radial_indices:
    ax.semilogx(
        R,
        radial_cache[i]["B13"] / Bobs_13,
        label=f"{time[i]:g} Myr",
    )
ax.axhline(1.0, linestyle="--", label="20 K reference")
ax.set_xlabel("Radius [AU]")
ax.set_ylabel(r"$B_\nu[T(R)]/B_\nu(20\,{\rm K})$")
ax.set_title("Temperature effect on 1.3-mm emission")
ax.legend(fontsize=8)

ax = axes[1, 0]
for i in radial_indices:
    ax.loglog(
        R,
        mask_for_log_plot(radial_cache[i]["kappa_eff_13"]),
        label=f"{time[i]:g} Myr",
    )
ax.axhline(kappa_obs_13, linestyle="--", label=r"$\kappa_{\rm obs}$")
ax.set_xlabel("Radius [AU]")
ax.set_ylabel(r"$\kappa_{\rm eff}$ [cm$^2$ g$^{-1}$]")
ax.set_title("Effective physical opacity, 1.3 mm")
ax.legend(fontsize=8)

ax = axes[1, 1]
for i in radial_indices:
    ax.loglog(
        R,
        mask_for_log_plot(radial_cache[i]["kappa_eff_9"]),
        label=f"{time[i]:g} Myr",
    )
ax.axhline(kappa_obs_9, linestyle="--", label=r"$\kappa_{\rm obs}$")
ax.set_xlabel("Radius [AU]")
ax.set_ylabel(r"$\kappa_{\rm eff}$ [cm$^2$ g$^{-1}$]")
ax.set_title("Effective physical opacity, 9 mm")
ax.legend(fontsize=8)

ax = axes[1, 2]
for i in radial_indices:
    ax.semilogx(
        R,
        radial_cache[i]["B9"] / Bobs_9,
        label=f"{time[i]:g} Myr",
    )
ax.axhline(1.0, linestyle="--", label="20 K reference")
ax.set_xlabel("Radius [AU]")
ax.set_ylabel(r"$B_\nu[T(R)]/B_\nu(20\,{\rm K})$")
ax.set_title("Temperature effect on 9-mm emission")
ax.legend(fontsize=8)

plt.tight_layout()

radial_grain_opacity_outfile = os.path.join(
    FIGURE_DIR,
    "radial_grain_temperature_opacity.png",
)
plt.savefig(radial_grain_opacity_outfile, dpi=200, bbox_inches="tight")
plt.close()


# ==================================================
# Plot 11: physical / observer opacity ratios
# ==================================================

fig, axes = plt.subplots(1, 2, figsize=(13, 5))

ax = axes[0]
for i in radial_indices:
    ax.semilogx(
        R,
        radial_cache[i]["kappa_eff_13"] / kappa_obs_13,
        label=f"{time[i]:g} Myr",
    )
ax.axhline(1.0, linestyle="--", label="Physical = observer")
ax.set_xlabel("Radius [AU]")
ax.set_ylabel(r"$\kappa_{\rm eff}/\kappa_{\rm obs}$")
ax.set_title("Opacity mismatch at 1.3 mm")
ax.legend(fontsize=8)

ax = axes[1]
for i in radial_indices:
    ax.semilogx(
        R,
        radial_cache[i]["kappa_eff_9"] / kappa_obs_9,
        label=f"{time[i]:g} Myr",
    )
ax.axhline(1.0, linestyle="--", label="Physical = observer")
ax.set_xlabel("Radius [AU]")
ax.set_ylabel(r"$\kappa_{\rm eff}/\kappa_{\rm obs}$")
ax.set_title("Opacity mismatch at 9 mm")
ax.legend(fontsize=8)

plt.tight_layout()

radial_opacity_ratio_outfile = os.path.join(
    FIGURE_DIR,
    "radial_physical_vs_observer_opacity.png",
)
plt.savefig(radial_opacity_ratio_outfile, dpi=200, bbox_inches="tight")
plt.close()


# ==================================================
# Plot 12: radial optical depth and population contribution
# ==================================================

fig, axes = plt.subplots(2, 2, figsize=(13, 9))

ax = axes[0, 0]
for i in radial_indices:
    ax.loglog(
        R,
        mask_for_log_plot(radial_cache[i]["tau13"]),
        label=f"{time[i]:g} Myr",
    )
ax.axhline(1.0, linestyle="--", label=r"$\tau_\nu=1$")
ax.set_xlabel("Radius [AU]")
ax.set_ylabel(r"$\tau_{1.3\,{\rm mm}}$")
ax.set_title("Total optical depth, 1.3 mm")
ax.legend(fontsize=8)

ax = axes[0, 1]
for i in radial_indices:
    ax.loglog(
        R,
        mask_for_log_plot(radial_cache[i]["tau9"]),
        label=f"{time[i]:g} Myr",
    )
ax.axhline(1.0, linestyle="--", label=r"$\tau_\nu=1$")
ax.set_xlabel("Radius [AU]")
ax.set_ylabel(r"$\tau_{9\,{\rm mm}}$")
ax.set_title("Total optical depth, 9 mm")
ax.legend(fontsize=8)

ax = axes[1, 0]
for i in radial_indices:
    ax.semilogx(
        R,
        radial_cache[i]["pebble_tau_fraction_13"],
        label=f"{time[i]:g} Myr",
    )
ax.set_ylim(0.0, 1.05)
ax.set_xlabel("Radius [AU]")
ax.set_ylabel(r"$\tau_{\rm peb}/\tau_{\rm total}$")
ax.set_title("Pebble fraction of optical depth, 1.3 mm")
ax.legend(fontsize=8)

ax = axes[1, 1]
for i in radial_indices:
    ax.semilogx(
        R,
        radial_cache[i]["pebble_tau_fraction_9"],
        label=f"{time[i]:g} Myr",
    )
ax.set_ylim(0.0, 1.05)
ax.set_xlabel("Radius [AU]")
ax.set_ylabel(r"$\tau_{\rm peb}/\tau_{\rm total}$")
ax.set_title("Pebble fraction of optical depth, 9 mm")
ax.legend(fontsize=8)

plt.tight_layout()

radial_tau_outfile = os.path.join(
    FIGURE_DIR,
    "radial_optical_depth.png",
)
plt.savefig(radial_tau_outfile, dpi=200, bbox_inches="tight")
plt.close()


# ==================================================
# Plot 13: radial emission and local inferred-mass recovery
# ==================================================

fig, axes = plt.subplots(4, 2, figsize=(13, 15))

# Planck / temperature factors.
ax = axes[0, 0]
for i in radial_indices:
    ax.semilogx(
        R,
        radial_cache[i]["B13"] / Bobs_13,
        label=f"{time[i]:g} Myr",
    )
ax.axhline(1.0, linestyle="--", label="20 K reference")
ax.set_xlabel("Radius [AU]")
ax.set_ylabel(r"$B_\nu[T(R)]/B_\nu(20\,{\rm K})$")
ax.set_title("Planck-factor mismatch, 1.3 mm")
ax.legend(fontsize=8)

ax = axes[0, 1]
for i in radial_indices:
    ax.semilogx(
        R,
        radial_cache[i]["B9"] / Bobs_9,
        label=f"{time[i]:g} Myr",
    )
ax.axhline(1.0, linestyle="--", label="20 K reference")
ax.set_xlabel("Radius [AU]")
ax.set_ylabel(r"$B_\nu[T(R)]/B_\nu(20\,{\rm K})$")
ax.set_title("Planck-factor mismatch, 9 mm")
ax.legend(fontsize=8)

# Intensities.
ax = axes[1, 0]
for i in radial_indices:
    ax.loglog(
        R,
        mask_for_log_plot(radial_cache[i]["I13"]),
        label=f"{time[i]:g} Myr",
    )
ax.set_xlabel("Radius [AU]")
ax.set_ylabel(r"$I_\nu$ [erg s$^{-1}$ cm$^{-2}$ Hz$^{-1}$ sr$^{-1}$]")
ax.set_title("Synthetic intensity, 1.3 mm")
ax.legend(fontsize=8)

ax = axes[1, 1]
for i in radial_indices:
    ax.loglog(
        R,
        mask_for_log_plot(radial_cache[i]["I9"]),
        label=f"{time[i]:g} Myr",
    )
ax.set_xlabel("Radius [AU]")
ax.set_ylabel(r"$I_\nu$ [erg s$^{-1}$ cm$^{-2}$ Hz$^{-1}$ sr$^{-1}$]")
ax.set_title("Synthetic intensity, 9 mm")
ax.legend(fontsize=8)

# Inferred-mass contribution per logarithmic radius.
ax = axes[2, 0]
for i in radial_indices:
    ax.loglog(
        R,
        mask_for_log_plot(radial_cache[i]["dMobs_dlnR_13"]),
        label=f"{time[i]:g} Myr",
    )
ax.set_xlabel("Radius [AU]")
ax.set_ylabel(r"$dM_{\rm obs}/d\ln R$ [$M_\odot$]")
ax.set_title("Inferred-mass contribution, 1.3 mm")
ax.legend(fontsize=8)

ax = axes[2, 1]
for i in radial_indices:
    ax.loglog(
        R,
        mask_for_log_plot(radial_cache[i]["dMobs_dlnR_9"]),
        label=f"{time[i]:g} Myr",
    )
ax.set_xlabel("Radius [AU]")
ax.set_ylabel(r"$dM_{\rm obs}/d\ln R$ [$M_\odot$]")
ax.set_title("Inferred-mass contribution, 9 mm")
ax.legend(fontsize=8)

# Local recovery factor.
ax = axes[3, 0]
for i in radial_indices:
    ax.semilogy(
        R,
        mask_for_log_plot(
            radial_cache[i]["local_recovery_13"],
            relative_floor=0.0,
        ),
        label=f"{time[i]:g} Myr",
    )
ax.axhline(1.0, linestyle="--", label="Perfect local recovery")
ax.set_xlabel("Radius [AU]")
ax.set_ylabel(r"$(dM_{\rm obs}/d\ln R)/(dM_{\rm mobile}/d\ln R)$")
ax.set_title("Local recovery factor, 1.3 mm")
ax.legend(fontsize=8)

ax = axes[3, 1]
for i in radial_indices:
    ax.semilogy(
        R,
        mask_for_log_plot(
            radial_cache[i]["local_recovery_9"],
            relative_floor=0.0,
        ),
        label=f"{time[i]:g} Myr",
    )
ax.axhline(1.0, linestyle="--", label="Perfect local recovery")
ax.set_xlabel("Radius [AU]")
ax.set_ylabel(r"$(dM_{\rm obs}/d\ln R)/(dM_{\rm mobile}/d\ln R)$")
ax.set_title("Local recovery factor, 9 mm")
ax.legend(fontsize=8)

plt.tight_layout()

radial_emission_outfile = os.path.join(
    FIGURE_DIR,
    "radial_emission_and_recovery.png",
)
plt.savefig(radial_emission_outfile, dpi=200, bbox_inches="tight")
plt.close()


# ==================================================
# Plot 14: where the synthetic flux originates
# ==================================================

fig, axes = plt.subplots(2, 2, figsize=(13, 9))

ax = axes[0, 0]
for i in radial_indices:
    ax.loglog(
        R,
        mask_for_log_plot(radial_cache[i]["dFd2_dlnR_13"]),
        label=f"{time[i]:g} Myr",
    )
ax.set_xlabel("Radius [AU]")
ax.set_ylabel(r"$d(F_\nu d^2)/d\ln R$")
ax.set_title("Flux contribution per log radius, 1.3 mm")
ax.legend(fontsize=8)

ax = axes[0, 1]
for i in radial_indices:
    ax.loglog(
        R,
        mask_for_log_plot(radial_cache[i]["dFd2_dlnR_9"]),
        label=f"{time[i]:g} Myr",
    )
ax.set_xlabel("Radius [AU]")
ax.set_ylabel(r"$d(F_\nu d^2)/d\ln R$")
ax.set_title("Flux contribution per log radius, 9 mm")
ax.legend(fontsize=8)

ax = axes[1, 0]
for i in radial_indices:
    ax.semilogx(
        R,
        cumulative_log_integral(radial_cache[i]["dFd2_dlnR_13"]),
        label=f"{time[i]:g} Myr",
    )
ax.axhline(0.5, linestyle="--", label="50% of flux")
ax.set_xlabel("Radius [AU]")
ax.set_ylabel("Cumulative flux fraction")
ax.set_ylim(0.0, 1.05)
ax.set_title("Cumulative 1.3-mm flux")
ax.legend(fontsize=8)

ax = axes[1, 1]
for i in radial_indices:
    ax.semilogx(
        R,
        cumulative_log_integral(radial_cache[i]["dFd2_dlnR_9"]),
        label=f"{time[i]:g} Myr",
    )
ax.axhline(0.5, linestyle="--", label="50% of flux")
ax.set_xlabel("Radius [AU]")
ax.set_ylabel("Cumulative flux fraction")
ax.set_ylim(0.0, 1.05)
ax.set_title("Cumulative 9-mm flux")
ax.legend(fontsize=8)

plt.tight_layout()

radial_flux_outfile = os.path.join(
    FIGURE_DIR,
    "radial_flux_origin.png",
)
plt.savefig(radial_flux_outfile, dpi=200, bbox_inches="tight")
plt.close()


# ==================================================
# Plot 15: Birnstiel opacity parameter space
# ==================================================

from matplotlib.colors import LogNorm

# DSHARP's default opacity archive spans approximately 1e-5--10 cm in
# wavelength.  Use local class attributes if available; otherwise use those
# validated archive limits.
lambda_table_min = float(
    getattr(opacity, "_lambda_min", getattr(opacity, "_lam_min", 1.0e-5))
)
lambda_table_max = float(
    getattr(opacity, "_lambda_max", getattr(opacity, "_lam_max", 1.0e1))
)

lambda_grid = np.geomspace(lambda_table_min, lambda_table_max, 140)
amax_grid = np.geomspace(amin_table, amax_table, 120)

# Scalar evaluation is deliberately used here.  This diagnostic therefore
# does not rely on a particular array-broadcasting implementation inside the
# opacity class.
kappa_map = np.empty((len(amax_grid), len(lambda_grid)))

for ia, a_value in enumerate(amax_grid):
    for il, lambda_value in enumerate(lambda_grid):
        kappa_map[ia, il] = float(
            np.asarray(opacity(lambda_value, a_value))
        )

observer_kappa_lambda = np.array(
    [
        float(
            np.asarray(
                kappa_nu_obs(frequency_from_wavelength(lambda_value))
            )
        )
        for lambda_value in lambda_grid
    ]
)

fig, axes = plt.subplots(2, 2, figsize=(14, 10))

# Two-dimensional opacity map.
ax = axes[0, 0]
mesh = ax.pcolormesh(
    lambda_grid * 10.0,   # cm -> mm
    amax_grid,
    kappa_map,
    shading="auto",
    norm=LogNorm(
        vmin=np.nanmin(kappa_map),
        vmax=np.nanmax(kappa_map),
    ),
)
ax.axvline(lambda_13 * 10.0, linestyle="--", label="1.3 mm")
ax.axvline(lambda_9 * 10.0, linestyle=":", label="9 mm")
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlabel("Wavelength [mm]")
ax.set_ylabel(r"$a_{\max}$ [cm]")
ax.set_title(r"Birnstiel $\kappa_{\rm abs}(a_{\max},\lambda)$")
ax.legend(fontsize=8)
fig.colorbar(
    mesh,
    ax=ax,
    label=r"$\kappa_{\rm abs}$ [cm$^2$ g$^{-1}$]",
)

# Opacity vs wavelength at selected maximum grain sizes.
ax = axes[0, 1]
selected_amax_values = [
    1.0e-5,
    1.0e-3,
    1.0e-2,
    1.0e-1,
    1.0,
    10.0,
    100.0,
]
selected_amax_values = [
    value
    for value in selected_amax_values
    if amin_table <= value <= amax_table
]

for a_value in selected_amax_values:
    kappa_curve = np.array(
        [
            float(np.asarray(opacity(lambda_value, a_value)))
            for lambda_value in lambda_grid
        ]
    )
    ax.loglog(
        lambda_grid * 10.0,
        kappa_curve,
        label=rf"$a_{{\max}}={a_value:g}$ cm",
    )

ax.loglog(
    lambda_grid * 10.0,
    observer_kappa_lambda,
    linestyle="--",
    label=r"Observer $\kappa_{\nu,\rm obs}$",
)
ax.axvline(1.3, linestyle=":")
ax.axvline(9.0, linestyle=":")
ax.set_xlabel("Wavelength [mm]")
ax.set_ylabel(r"$\kappa_{\rm abs}$ [cm$^2$ g$^{-1}$]")
ax.set_title("Wavelength dependence of opacity")
ax.legend(fontsize=7)

# Opacity vs maximum grain size at the two project wavelengths.
ax = axes[1, 0]
kappa_amax_13 = np.array(
    [float(np.asarray(opacity(lambda_13, a_value))) for a_value in amax_grid]
)
kappa_amax_9 = np.array(
    [float(np.asarray(opacity(lambda_9, a_value))) for a_value in amax_grid]
)
ax.loglog(amax_grid, kappa_amax_13, label="Physical, 1.3 mm")
ax.loglog(amax_grid, kappa_amax_9, label="Physical, 9 mm")
ax.axhline(kappa_obs_13, linestyle="--", label=r"Observer $\kappa$, 1.3 mm")
ax.axhline(kappa_obs_9, linestyle=":", label=r"Observer $\kappa$, 9 mm")
ax.set_xlabel(r"$a_{\max}$ [cm]")
ax.set_ylabel(r"$\kappa_{\rm abs}$ [cm$^2$ g$^{-1}$]")
ax.set_title("Grain-size dependence of opacity")
ax.legend(fontsize=8)

# Birnstiel opacity itself has no T argument.  Temperature enters the
# continuum calculation through B_nu(T), displayed here explicitly.
ax = axes[1, 1]
temperature_grid = np.geomspace(5.0, 300.0, 250)
ax.semilogx(
    temperature_grid,
    planck_nu_cgs(nu_13, temperature_grid) / Bobs_13,
    label="1.3 mm",
)
ax.semilogx(
    temperature_grid,
    planck_nu_cgs(nu_9, temperature_grid) / Bobs_9,
    label="9 mm",
)
ax.axvline(T_obs, linestyle="--", label="20 K observer assumption")
ax.axhline(1.0, linestyle=":")
ax.set_xlabel("Temperature [K]")
ax.set_ylabel(r"$B_\nu(T)/B_\nu(20\,{\rm K})$")
ax.set_title(
    "Temperature enters through the Planck function,\n"
    "not the Birnstiel opacity table"
)
ax.legend(fontsize=8)

plt.tight_layout()

birnstiel_parameter_outfile = os.path.join(
    FIGURE_DIR,
    "birnstiel_opacity_parameter_space.png",
)
plt.savefig(birnstiel_parameter_outfile, dpi=200, bbox_inches="tight")
plt.close()


# ==================================================
# Plot 16: controlled observable-mass bias decomposition
# ==================================================

# Four post-processing cases on exactly the same simulation:
#
# 1. FULL CURRENT MODEL:
#       real kappa, real T(R), full 1-exp(-tau)
#
# 2. THIN + PHYSICAL KAPPA:
#       real kappa and T(R), but force I = B tau
#       -> difference from case 1 isolates optical-depth saturation
#
# 3. THIN + OBSERVER KAPPA:
#       replace physical kappa by kappa_obs, retain real T(R)
#       -> difference from case 2 isolates opacity mismatch
#
# 4. IDEAL OBSERVER MODEL:
#       thin, kappa = kappa_obs, T = T_obs everywhere
#       -> should recover M_mobile ~= exactly; this is a closure test

recovery_full_13 = []
recovery_full_9 = []
recovery_thin_physical_13 = []
recovery_thin_physical_9 = []
recovery_thin_obskappa_13 = []
recovery_thin_obskappa_9 = []
recovery_ideal_13 = []
recovery_ideal_9 = []

for i in range(len(time)):
    state = radial_state(i)
    Mmobile_g = disc_mass(R, state["Sigma_mobile"])

    # Full current model.
    M_full_13 = observable_dust_mass(
        flux_distance_squared(R, state["I13"], cos_i),
        nu_13,
        T_obs,
    )
    M_full_9 = observable_dust_mass(
        flux_distance_squared(R, state["I9"], cos_i),
        nu_9,
        T_obs,
    )

    # Force the physical emission to be optically thin.
    I_thin_physical_13 = state["B13"] * state["tau13"]
    I_thin_physical_9 = state["B9"] * state["tau9"]

    M_thin_physical_13 = observable_dust_mass(
        flux_distance_squared(R, I_thin_physical_13, cos_i),
        nu_13,
        T_obs,
    )
    M_thin_physical_9 = observable_dust_mass(
        flux_distance_squared(R, I_thin_physical_9, cos_i),
        nu_9,
        T_obs,
    )

    # Force physical kappa = observer kappa, but retain the real T(R).
    tau_obskappa_13 = kappa_obs_13 * state["Sigma_mobile"] / cos_i
    tau_obskappa_9 = kappa_obs_9 * state["Sigma_mobile"] / cos_i

    I_thin_obskappa_13 = state["B13"] * tau_obskappa_13
    I_thin_obskappa_9 = state["B9"] * tau_obskappa_9

    M_thin_obskappa_13 = observable_dust_mass(
        flux_distance_squared(R, I_thin_obskappa_13, cos_i),
        nu_13,
        T_obs,
    )
    M_thin_obskappa_9 = observable_dust_mass(
        flux_distance_squared(R, I_thin_obskappa_9, cos_i),
        nu_9,
        T_obs,
    )

    # Ideal closure case: the synthetic emission obeys the exact assumptions
    # used by the observer inversion.
    I_ideal_13 = Bobs_13 * tau_obskappa_13
    I_ideal_9 = Bobs_9 * tau_obskappa_9

    M_ideal_13 = observable_dust_mass(
        flux_distance_squared(R, I_ideal_13, cos_i),
        nu_13,
        T_obs,
    )
    M_ideal_9 = observable_dust_mass(
        flux_distance_squared(R, I_ideal_9, cos_i),
        nu_9,
        T_obs,
    )

    recovery_full_13.append(M_full_13 / Mmobile_g)
    recovery_full_9.append(M_full_9 / Mmobile_g)
    recovery_thin_physical_13.append(M_thin_physical_13 / Mmobile_g)
    recovery_thin_physical_9.append(M_thin_physical_9 / Mmobile_g)
    recovery_thin_obskappa_13.append(M_thin_obskappa_13 / Mmobile_g)
    recovery_thin_obskappa_9.append(M_thin_obskappa_9 / Mmobile_g)
    recovery_ideal_13.append(M_ideal_13 / Mmobile_g)
    recovery_ideal_9.append(M_ideal_9 / Mmobile_g)

recovery_full_13 = np.asarray(recovery_full_13)
recovery_full_9 = np.asarray(recovery_full_9)
recovery_thin_physical_13 = np.asarray(recovery_thin_physical_13)
recovery_thin_physical_9 = np.asarray(recovery_thin_physical_9)
recovery_thin_obskappa_13 = np.asarray(recovery_thin_obskappa_13)
recovery_thin_obskappa_9 = np.asarray(recovery_thin_obskappa_9)
recovery_ideal_13 = np.asarray(recovery_ideal_13)
recovery_ideal_9 = np.asarray(recovery_ideal_9)

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

for ax, wavelength_label, curves in (
    (
        axes[0],
        "1.3 mm",
        (
            recovery_full_13,
            recovery_thin_physical_13,
            recovery_thin_obskappa_13,
            recovery_ideal_13,
        ),
    ),
    (
        axes[1],
        "9 mm",
        (
            recovery_full_9,
            recovery_thin_physical_9,
            recovery_thin_obskappa_9,
            recovery_ideal_9,
        ),
    ),
):
    full_curve, thin_phys_curve, thin_obs_curve, ideal_curve = curves

    ax.plot(time, full_curve, marker="o", label="Full current model")
    ax.plot(
        time,
        thin_phys_curve,
        marker="s",
        label="Optically thin, physical opacity",
    )
    ax.plot(
        time,
        thin_obs_curve,
        marker="^",
        label="Thin, observer opacity, real T(R)",
    )
    ax.plot(
        time,
        ideal_curve,
        marker="d",
        label="Ideal: observer opacity + 20 K",
    )
    ax.axhline(1.0, linestyle="--", label="Perfect recovery")
    ax.set_xlabel("Time [Myr]")
    ax.set_ylabel(r"$M_{\rm obs}/M_{\rm mobile}$")
    ax.set_title(f"Bias decomposition, {wavelength_label}")
    ax.legend(fontsize=8)

plt.tight_layout()

bias_decomposition_outfile = os.path.join(
    FIGURE_DIR,
    "observable_mass_bias_decomposition.png",
)
plt.savefig(bias_decomposition_outfile, dpi=200, bbox_inches="tight")
plt.close()


# ==================================================
# Plot 17: radial comparison of opacity formulations
# ==================================================

fig, axes = plt.subplots(2, 2, figsize=(13, 9))

ax = axes[0, 0]
for i in radial_indices:
    state = radial_cache[i]
    ratio = np.divide(
        state["tau13"],
        state["tau13_single"],
        out=np.full_like(state["tau13"], np.nan),
        where=state["tau13_single"] > 0,
    )
    ax.semilogx(R, ratio, label=f"{time[i]:g} Myr")
ax.axhline(1.0, linestyle="--")
ax.set_xlabel("Radius [AU]")
ax.set_ylabel(r"$\tau_{\rm two}/\tau_{\rm single}$")
ax.set_title("Opacity-formulation effect on tau, 1.3 mm")
ax.legend(fontsize=8)

ax = axes[0, 1]
for i in radial_indices:
    state = radial_cache[i]
    ratio = np.divide(
        state["tau9"],
        state["tau9_single"],
        out=np.full_like(state["tau9"], np.nan),
        where=state["tau9_single"] > 0,
    )
    ax.semilogx(R, ratio, label=f"{time[i]:g} Myr")
ax.axhline(1.0, linestyle="--")
ax.set_xlabel("Radius [AU]")
ax.set_ylabel(r"$\tau_{\rm two}/\tau_{\rm single}$")
ax.set_title("Opacity-formulation effect on tau, 9 mm")
ax.legend(fontsize=8)

ax = axes[1, 0]
for i in radial_indices:
    state = radial_cache[i]
    ratio = np.divide(
        state["I13"],
        state["I13_single"],
        out=np.full_like(state["I13"], np.nan),
        where=state["I13_single"] > 0,
    )
    ax.semilogx(R, ratio, label=f"{time[i]:g} Myr")
ax.axhline(1.0, linestyle="--")
ax.set_xlabel("Radius [AU]")
ax.set_ylabel(r"$I_{\nu,\rm two}/I_{\nu,\rm single}$")
ax.set_title("Opacity-formulation effect on intensity, 1.3 mm")
ax.legend(fontsize=8)

ax = axes[1, 1]
for i in radial_indices:
    state = radial_cache[i]
    ratio = np.divide(
        state["I9"],
        state["I9_single"],
        out=np.full_like(state["I9"], np.nan),
        where=state["I9_single"] > 0,
    )
    ax.semilogx(R, ratio, label=f"{time[i]:g} Myr")
ax.axhline(1.0, linestyle="--")
ax.set_xlabel("Radius [AU]")
ax.set_ylabel(r"$I_{\nu,\rm two}/I_{\nu,\rm single}$")
ax.set_title("Opacity-formulation effect on intensity, 9 mm")
ax.legend(fontsize=8)

plt.tight_layout()

radial_formulation_outfile = os.path.join(
    FIGURE_DIR,
    "radial_opacity_formulation_comparison.png",
)
plt.savefig(radial_formulation_outfile, dpi=200, bbox_inches="tight")
plt.close()


# ==================================================
# Numerical closure / consistency checks
# ==================================================

print("\n" + "=" * 100)
print("Numerical closure checks")
print("=" * 100)

print("\nIdeal-observer recovery should be 1.0:")
print(
    "  max |1.3-mm ideal recovery - 1| = "
    f"{np.nanmax(np.abs(recovery_ideal_13 - 1.0)):.6e}"
)
print(
    "  max |9-mm ideal recovery - 1|   = "
    f"{np.nanmax(np.abs(recovery_ideal_9 - 1.0)):.6e}"
)

print("\nSelected-snapshot radial integration checks:")

for i in radial_indices:
    state = radial_cache[i]

    mass_from_dlnR = np.trapezoid(
        state["dMmobile_dlnR"],
        np.log(R),
    )
    mass_direct = disc_mass(R, state["Sigma_mobile"]) / Msun

    flux13_from_dlnR = np.trapezoid(
        state["dFd2_dlnR_13"],
        np.log(R),
    )
    flux13_direct = flux_distance_squared(R, state["I13"], cos_i)

    flux9_from_dlnR = np.trapezoid(
        state["dFd2_dlnR_9"],
        np.log(R),
    )
    flux9_direct = flux_distance_squared(R, state["I9"], cos_i)

    mass_error = mass_from_dlnR / mass_direct - 1.0
    flux13_error = flux13_from_dlnR / flux13_direct - 1.0
    flux9_error = flux9_from_dlnR / flux9_direct - 1.0

    print(
        f"  t={time[i]:7.3f} Myr   "
        f"mass error={mass_error:+.3e}   "
        f"F13 error={flux13_error:+.3e}   "
        f"F9 error={flux9_error:+.3e}"
    )


# ==================================================
# Finished
# ==================================================

saved_figure_names = [
    "observable_dust_mass_two_component.png",
    "tracked_vs_observed_mass.png",
    "observable_mobile_mass_bias.png",
    "observable_tracked_mass_bias.png",
    "optical_depth_evolution_two_component.png",
    "optical_depth_components.png",
    "amax_evolution_two_component.png",
    "opacity_formulation_comparison.png",
    "radial_solid_structure.png",
    "radial_grain_temperature_opacity.png",
    "radial_physical_vs_observer_opacity.png",
    "radial_optical_depth.png",
    "radial_emission_and_recovery.png",
    "radial_flux_origin.png",
    "birnstiel_opacity_parameter_space.png",
    "observable_mass_bias_decomposition.png",
    "radial_opacity_formulation_comparison.png",
]

print("\nSaved figures:")
for name in saved_figure_names:
    print(os.path.join(FIGURE_DIR, name))
