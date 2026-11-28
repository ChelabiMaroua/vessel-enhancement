"""Compare Frangi, Sato and Meijering on 2D and 3D synthetic phantoms.

Run:  python examples/demo.py
Saves figures to figures/ and prints a results table.
"""
import pathlib
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from vesselkit import vessel_tree_2d, tube_volume_3d, enhance, roc_auc, best_dice_threshold  # noqa: E402

OUT = pathlib.Path(__file__).resolve().parents[1] / "figures"
OUT.mkdir(exist_ok=True)
PINK = "#d63384"


def main():
    img, gt = vessel_tree_2d(seed=8)
    vol, gt3 = tube_volume_3d(seed=7)
    rows = []
    fig, axes = plt.subplots(1, 5, figsize=(17, 3.8))
    axes[0].imshow(img, cmap="gray"); axes[0].set_title("Synthetic angiogram")
    axes[1].imshow(gt, cmap="magma"); axes[1].set_title("Ground truth")
    for ax, method in zip(axes[2:], ["frangi", "sato", "meijering"]):
        r2 = enhance(img, method, sigmas=(1, 2, 3, 4))
        r3 = enhance(vol, method, sigmas=(1, 2, 3))
        auc2, (dice2, _) = roc_auc(r2, gt), best_dice_threshold(r2, gt)
        auc3, (dice3, _) = roc_auc(r3, gt3), best_dice_threshold(r3, gt3)
        rows.append((method, auc2, dice2, auc3, dice3))
        ax.imshow(r2, cmap="magma"); ax.set_title(f"{method.capitalize()}  AUC={auc2:.3f}")
        if method == "sato":
            mip = r3.max(axis=0)
    for ax in axes:
        ax.axis("off")
    fig.suptitle("Hessian vesselness filters on a 2D vessel tree", color=PINK, fontsize=14)
    fig.tight_layout(); fig.savefig(OUT / "comparison_2d.png", dpi=120)

    fig, axes = plt.subplots(1, 3, figsize=(11, 3.8))
    axes[0].imshow(vol.max(axis=0), cmap="gray"); axes[0].set_title("Volume MIP")
    axes[1].imshow(gt3.max(axis=0), cmap="magma"); axes[1].set_title("Ground truth MIP")
    axes[2].imshow(mip, cmap="magma"); axes[2].set_title("Sato response MIP")
    for ax in axes:
        ax.axis("off")
    fig.suptitle("3D tubes: maximum intensity projections", color=PINK, fontsize=14)
    fig.tight_layout(); fig.savefig(OUT / "mip_3d.png", dpi=120)

    print("| Filter | 2D AUC | 2D best Dice | 3D AUC | 3D best Dice |")
    print("|---|---|---|---|---|")
    for m, a2, d2, a3, d3 in rows:
        print(f"| {m.capitalize()} | {a2:.3f} | {d2:.3f} | {a3:.3f} | {d3:.3f} |")


if __name__ == "__main__":
    main()
