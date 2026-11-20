from pathlib import Path
import re
import math
import matplotlib.pyplot as plt
import matplotlib.image as mpimg

BASE = Path("experiments/stellar_mass_grid_m2_rd1_v3")
FIGDIR_NAME = "figures_fixed_beta1p969_T20K"
TARGET_NAME = "observable_mobile_mass_bias.png"
OUT = BASE / "combined_mobile_mass_recovery_contact.png"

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
for run in run_dirs:
    img = run / FIGDIR_NAME / TARGET_NAME
    if img.exists():
        items.append((stellar_mass_from_name(run.name), img))

if not items:
    raise FileNotFoundError(f"No {TARGET_NAME} files found under {BASE}")

n = len(items)
ncols = 3 if n > 3 else n
nrows = math.ceil(n / ncols)

fig, axes = plt.subplots(nrows, ncols, figsize=(5.2*ncols, 4.3*nrows))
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
    "Observed mobile-mass recovery across the 5 new stellar-mass simulations\n"
    r"(fixed observer opacity slope $\beta=1.969$, fixed $T_{\rm obs}=20\,\mathrm{K}$)",
    fontsize=16,
    y=0.98
)

plt.tight_layout(rect=[0, 0, 1, 0.95])
fig.savefig(OUT, dpi=250, bbox_inches="tight")
print(f"Saved: {OUT}")
