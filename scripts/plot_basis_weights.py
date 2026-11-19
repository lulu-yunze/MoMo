"""Weight of each basis (Fig. 4 of the paper): the motion coefficient of every basis averaged over the foreground Gaussians,
sorted in decreasing order per run, then averaged over runs (a rank averages only the runs with at least that many bases).

    python scripts/plot_basis_weights.py --runs <MoMo runs> --compare <SoM-10 runs> --out basis_weights.png
"""
import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from flow3d.scene_model import SceneModel


def sorted_weights(run):
    ckpt = torch.load(Path(run) / "checkpoints" / "last.ckpt", map_location="cpu", weights_only=False)
    return np.sort(SceneModel.init_from_state_dict(ckpt["model"]).fg.get_coefs().mean(0).detach().numpy())[::-1]


def curve(runs):
    ws = [sorted_weights(r) for r in runs]
    return [np.mean([w[k] for w in ws if len(w) > k]) for k in range(max(len(w) for w in ws))]


p = argparse.ArgumentParser()
p.add_argument("--runs", nargs="+", required=True, help="work dirs of MoMo runs")
p.add_argument("--compare", nargs="*", default=[], help="work dirs of SoM runs")
p.add_argument("--out", default="basis_weights.png")
a = p.parse_args()
fig, ax = plt.subplots(figsize=(4, 3))
for runs, label in ((a.runs, "MoMo"), (a.compare, "SoM")):
    if runs:
        c = curve(runs)
        ax.plot(range(1, len(c) + 1), c, "o-", label=label)
        print(label, " ".join(f"{v:.3f}" for v in c))
ax.set_xlabel("Basis rank (by weight)"), ax.set_ylabel("Mean motion coefficient"), ax.legend(), ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(a.out, dpi=150)
print("wrote", a.out)
