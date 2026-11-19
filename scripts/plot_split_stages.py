"""Visualize MoMo's growth of the motion bases (Fig. 1 of the paper) from a run trained (or initialized, --init-only) with
--momo.dump-stages. For every stage K = 1 .. B the tracked points visible at a frame are drawn at their 3D track position,
each coloured by the blend of its motion coefficients over the basis colours; the points of the basis added at stage K are
drawn larger. Writes <work_dir>/init_split/stages/K<k>_t<t>.png, strip_t<t>.png (all stages side by side) and
split_curve.png (track error and per-basis error against K). CPU only.

    python scripts/plot_split_stages.py --work_dir <OUTPUT_DIR> [--frame 40 80]
"""
import argparse
import glob
import os
import re
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from flow3d.vis.utils import basis_palette


def project(X, K, w2c):  # X (n, 3) world -> (n, 2) pixels, (n,) depth
    Xc = X @ w2c[:3, :3].T + w2c[:3, 3]
    uv = Xc @ K.T
    return uv[:, :2] / np.clip(uv[:, 2:3], 1e-6, None), Xc[:, 2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work_dir", required=True)
    ap.add_argument("--frame", type=int, nargs="+", help="frames to draw (default: T/4, T/2, 3T/4)")
    ap.add_argument("--point", type=int, default=3, help="point radius")
    ap.add_argument("--point_new", type=int, default=5, help="point radius of the newest basis' tracks")
    ap.add_argument("--sat", type=float, default=0.3, help="saturation of the frame behind the points")
    ap.add_argument("--bg_alpha", type=float, default=0.7, help="opacity of the frame over white")
    a = ap.parse_args()

    d = os.path.join(a.work_dir, "init_split")
    meta = np.load(os.path.join(d, "meta.npz"), allow_pickle=True)
    Ks, w2cs, wh = meta["Ks"], meta["w2cs"], tuple(int(x) for x in meta["wh"])
    names, T = list(meta["frame_names"]), Ks.shape[0]
    B = int(meta["N"])
    # One state per K: the fit at K bases; the cutoff stops before K = B's refit, so K<B>_split.npz stands in for it.
    stages = {}
    for f in sorted(glob.glob(os.path.join(d, "K*.npz"))):
        m = re.search(r"K(\d+)(_split|_final)?\.npz$", f)
        if m.group(2) != "_final" and int(m.group(1)) <= B:
            stages.setdefault(int(m.group(1)), np.load(f))
    stages = [stages[k] for k in sorted(stages)]
    pal = basis_palette(B) * 255
    fdir, out = str(meta["frame_dir"]), os.path.join(d, "stages")
    os.makedirs(out, exist_ok=True)
    ext = os.path.splitext(sorted(os.listdir(fdir))[0])[1]

    for t in a.frame or [T // 4, T // 2, 3 * T // 4]:
        img = np.asarray(Image.open(f"{fdir}/{names[t]}{ext}").convert("RGB").resize(wh)) / 255.0
        img = (img.mean(-1, keepdims=True) * (1 - a.sat) + img * a.sat) * a.bg_alpha + (1 - a.bg_alpha)
        row = []
        for s in stages:
            K = int(s["K"])
            uv, z = project(s["gt"][:, t], Ks[t], w2cs[t])
            c = (s["coefs"].astype(np.float32) @ pal[:K]).clip(0, 255)
            new, ok = s["coefs"].argmax(1) == K - 1, s["vis"][:, t] & (z > 0)
            cv = np.ascontiguousarray((img * 255).round().astype(np.uint8))
            for sel, r in ((ok & ~new, a.point), (ok & new, a.point_new)):  # earlier bases, then the newest on top
                for i in np.where(sel)[0][np.argsort(-z[sel])]:
                    cv2.circle(cv, tuple(int(round(v)) for v in uv[i]), r, tuple(float(x) for x in c[i]), -1, cv2.LINE_AA)
            row.append(cv)
            Image.fromarray(cv).save(f"{out}/K{K}_t{t:04d}.png")
        Image.fromarray(np.concatenate(row, 1)).save(f"{out}/strip_t{t:04d}.png")
        print(f"{out}/strip_t{t:04d}.png: K = 1..{B}")

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 2, figsize=(10, 3.4))
    ax[0].plot([int(s["K"]) for s in stages], [float(s["global_rms"]) for s in stages], "o-")
    ax[0].set_xlabel("K"), ax[0].set_ylabel("RMS track residual (scene units)"), ax[0].grid(alpha=0.3)
    last = stages[-1]
    ax[1].bar(range(int(last["K"])), last["basis_rms"], color=pal[: int(last["K"])] / 255)
    ax[1].set_xlabel("basis"), ax[1].set_ylabel("RMS residual of its tracks")
    fig.tight_layout()
    fig.savefig(os.path.join(d, "split_curve.png"), dpi=130)
    print(os.path.join(d, "split_curve.png"))


if __name__ == "__main__":
    main()
