import glob
import os
import h5py
import numpy as np

fname = max(
    glob.glob("output_B26_full/*.h5"),
    key=os.path.getmtime
)

def last_finite(x):
    x = np.asarray(x)
    x = x[np.isfinite(x)]
    return x[-1] if len(x) else np.nan

with h5py.File(fname, "r") as f:

    print("File:", fname)

    if "t_form" in f:
        t_form = f["t_form"][:]
    else:
        t_form = None

    print()
    print(
        "planet   t_form [yr]   "
        "final R [AU]   core mass   envelope mass"
    )
    print("-" * 70)

    total_core = 0.0
    total_env = 0.0

    keys = sorted(f["Mcs"].keys(), key=int)

    for key in keys:
        i = int(key)

        Mc = last_finite(f["Mcs"][key][:])
        Me = last_finite(f["Mes"][key][:])
        R = last_finite(f["Rp"][key][:])

        tf = t_form[i] if t_form is not None else np.nan

        total_core += Mc
        total_env += Me

        print(
            f"{i:6d}   "
            f"{tf:11.3e}   "
            f"{R:12.4f}   "
            f"{Mc:10.4f}   "
            f"{Me:13.4f}"
        )

    print()
    print("Total core mass    =", total_core)
    print("Total envelope mass =", total_env)