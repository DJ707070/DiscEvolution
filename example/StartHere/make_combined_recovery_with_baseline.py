from pathlib import Path
import re
import math
import matplotlib.pyplot as plt
import matplotlib.image as mpimg

# --- new 5-run grid ---
BASE = Path("experiments/stellar_mass_grid_m2_rd1_v3")
FIGDIR_NAME = "figures_fixed_beta1p969_T20K"
TARGET_NAME = "observable_mobile_mass_bias.png"

# --- baseline plot ---
BASELINE_IMG = Path("figures_Sachdeva_v2_psi0p01_beta_calibrated_T20K/observable_mobile_mass_bias.png")

# --- output ---
OUT = BASE / "combined_mobile_mass_recovery_contact_with_baseline.png"

def stellar_mass_from_name(name):
    m = re.search(r"mstar(\d+)p(\d+)", name)
    if not m:
        return 999.0
    return float(f"{m.group(1)}.{m.group(2)}")

run_dirs = sorted(
    [p for p in BASE.iterdir() if p.is_dir() and p.name.startswith("mstar")],
    key=lambda p: stellar_mass_from_name(p.name)
)

items = []

# baseline first
if BASELINE_IMG.exists():
    items.append(("Baseline (1.0 $M_\\odot$)", BASELINE_IMG))
else:
    print(f"WARNING: baseline image not found: {BASELINE_IMG}")

# then the 5 new runs
for run in run_dirs:
    img = run / FIGDIR_NAME / TARGET_NAME
    if img.exists():
        mstar = stellar_mass_from_name(run.name)
        items.append((rf"$M_\star = {mstar:.1f}\,M_\odot$", img))

if not items:
    raise FileNotFoundError("No images found for combined recovery figure.")

n = len(items)
ncols = 3
nrows = math.ceil(n / ncols)

fig, axes = plt.subplots(nrows, ncols, figsize=(5.3*ncols, 4.4*nrows))
axes = axes.flatten() if hasattr(axes, "flatten") else [axes]

for ax, (label, imgpath) in zip(axes, items):
    img = mpimg.imread(imgpath)
    ax.imshow(img)
    ax.set_title(label, fontsize=12)
    ax.axis("off")

for ax in axes[len(items):]:
    ax.axis("off")

fig.suptitle(
    "Observed mobile-mass recovery: baseline + 5 stellar-mass simulations\n"
    r"(fixed observer opacity slope $\beta=1.969$, fixed $T_{\rm obs}=20\,\mathrm{K}$)",
    fontsize=16,
    y=0.98
)

plt.tight_layout(rect=[0, 0, 1, 0.95])
fig.savefig(OUT, dpi=250, bbox_inches="tight")
print(f"Saved: {OUT}")
