from pathlib import Path
import re
import math
import matplotlib.pyplot as plt
import matplotlib.image as mpimg

BASE = Path("experiments/stellar_mass_grid_m2_rd1_v3")
FIGDIR_NAME = "figures_fixed_beta1p969_T20K"
OUT = BASE / "combined_mobile_mass_decomposition_contact.png"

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
    # remove duplicates while preserving order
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
for run in run_dirs:
    figdir = run / FIGDIR_NAME
    img = find_decomp_png(figdir)
    if img is not None:
        items.append((stellar_mass_from_name(run.name), img))

if not items:
    raise FileNotFoundError(
        "No decomposition PNGs found.\n"
        "Open one run's figures folder and check the exact filename, then adjust the patterns in this script if needed."
    )

n = len(items)
ncols = 2
nrows = math.ceil(n / ncols)

fig, axes = plt.subplots(nrows, ncols, figsize=(8.0*ncols, 5.8*nrows))
if nrows == 1 and ncols == 1:
    axes = [[axes]]
elif nrows == 1:
    axes = [axes]
elif ncols == 1:
    axes = [[ax] for ax in axes]

axes_flat = [ax for row in axes for ax in row]

for ax, (mstar, imgpath) in zip(axes_flat, items):
    img = mpimg.imread(imgpath)
    ax.imshow(img)
    ax.set_title(rf"$M_\star = {mstar:.1f}\,M_\odot$", fontsize=12)
    ax.axis("off")

for ax in axes_flat[len(items):]:
    ax.axis("off")

fig.suptitle(
    "Decomposition of observed vs true mobile-mass recovery\n"
    r"(opacity, temperature, optical-depth contributions; fixed $\beta=1.969$, $T_{\rm obs}=20\,\mathrm{K}$)",
    fontsize=16,
    y=0.985
)

plt.tight_layout(rect=[0, 0, 1, 0.96])
fig.savefig(OUT, dpi=250, bbox_inches="tight")
print(f"Saved: {OUT}")
