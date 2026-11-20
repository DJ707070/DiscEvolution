from pathlib import Path
import re
import math
import matplotlib.pyplot as plt
import matplotlib.image as mpimg

# --- new 5-run grid ---
BASE = Path("experiments/stellar_mass_grid_m2_rd1_v3")
FIGDIR_NAME = "figures_fixed_beta1p969_T20K"

# --- baseline figures dir ---
BASELINE_FIGDIR = Path("figures_Sachdeva_v2_psi0p01_beta_calibrated_T20K")

# --- output ---
OUT = BASE / "combined_mobile_mass_decomposition_contact_with_baseline.png"

def stellar_mass_from_name(name):
    m = re.search(r"mstar(\d+)p(\d+)", name)
    if not m:
        return 999.0
    return float(f"{m.group(1)}.{m.group(2)}")

def find_decomp_png(figdir: Path):
    candidates = []
    for pattern in [
        "*decomposition*.png",
        "*decomp*.png",
        "observable_mass_bias_decomposition.png",
        "mass_bias_decomposition.png",
    ]:
        candidates.extend(sorted(figdir.glob(pattern)))

    seen = set()
    unique = []
    for c in candidates:
        if c not in seen:
            unique.append(c)
            seen.add(c)

    return unique[0] if unique else None

run_dirs = sorted(
    [p for p in BASE.iterdir() if p.is_dir() and p.name.startswith("mstar")],
    key=lambda p: stellar_mass_from_name(p.name)
)

items = []

# baseline first
baseline_img = find_decomp_png(BASELINE_FIGDIR)
if baseline_img is not None:
    items.append(("Baseline (1.0 $M_\\odot$)", baseline_img))
else:
    print(f"WARNING: no baseline decomposition PNG found in {BASELINE_FIGDIR}")

# then the 5 new runs
for run in run_dirs:
    figdir = run / FIGDIR_NAME
    img = find_decomp_png(figdir)
    if img is not None:
        mstar = stellar_mass_from_name(run.name)
        items.append((rf"$M_\star = {mstar:.1f}\,M_\odot$", img))

if not items:
    raise FileNotFoundError("No decomposition PNGs found.")

n = len(items)
ncols = 2
nrows = math.ceil(n / ncols)

fig, axes = plt.subplots(nrows, ncols, figsize=(8.0*ncols, 5.8*nrows))
axes = axes.flatten() if hasattr(axes, "flatten") else [axes]

for ax, (label, imgpath) in zip(axes, items):
    img = mpimg.imread(imgpath)
    ax.imshow(img)
    ax.set_title(label, fontsize=12)
    ax.axis("off")

for ax in axes[len(items):]:
    ax.axis("off")

fig.suptitle(
    "Decomposition of observed vs true mobile-mass recovery: baseline + 5 stellar-mass simulations\n"
    r"(opacity, temperature, optical-depth contributions; fixed $\beta=1.969$, $T_{\rm obs}=20\,\mathrm{K}$)",
    fontsize=15,
    y=0.985
)

plt.tight_layout(rect=[0, 0, 1, 0.96])
fig.savefig(OUT, dpi=250, bbox_inches="tight")
print(f"Saved: {OUT}")
