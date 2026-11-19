"""Render the motion coefficients of trained runs (Fig. 3 of the paper): every foreground Gaussian takes the blend of its
bases' colours, from the training cameras. Writes <run>/coefs/coefs.mp4 (render | coefficients) or, with --frame,
<run>/coefs/coefs_<frame>.png (or under --out_root). With --match the runs are pairs (A B A B ...), e.g. SoM-10 and MoMo on the same scene, and
the bases of each pair are matched by Hungarian matching of their coefficient fields, so matching bases share a colour.

    python scripts/render_coefs.py --runs outputs/spin_som10 outputs/spin_momo --match --frame 100 --bg 1.0
"""
import argparse
import json
import os
import sys
from pathlib import Path

import imageio.v3 as iio
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from flow3d.scene_model import SceneModel
from flow3d.vis.utils import basis_palette, make_video_divisble, match_basis_colors, motion_coef_colors

p = argparse.ArgumentParser()
p.add_argument("--runs", nargs="+", required=True, help="work dirs of trained runs")
p.add_argument("--match", action="store_true", help="--runs are pairs whose matching bases share a colour")
p.add_argument("--frame", type=int, help="render only this training frame")
p.add_argument("--bg", type=float, default=0.5, help="grey level of the background Gaussians (1.0 = white)")
p.add_argument("--fps", type=float, default=15.0)
p.add_argument("--out_root", help="write to <out_root>/<run name>/coefs instead of <run>/coefs")
a = p.parse_args()
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def out(run):
    return (Path(a.out_root) / Path(run).name if a.out_root else Path(run)) / "coefs"


def load(run):
    ckpt = torch.load(Path(run) / "checkpoints" / "last.ckpt", map_location=dev, weights_only=False)
    return SceneModel.init_from_state_dict(ckpt["model"]).to(dev).eval()


palettes = {}
for ra, rb in zip(a.runs[::2], a.runs[1::2]) if a.match else []:
    with torch.no_grad():
        ms = [load(r) for r in (ra, rb)]
        ts = torch.linspace(0, ms[0].num_frames - 1, 5).long().to(dev)
        X = [m.compute_poses_fg(ts)[0].cpu().numpy() for m in ms]
        W = [m.fg.get_coefs().cpu().numpy() for m in ms]
    sub = np.random.default_rng(0).permutation(len(W[1]))[:50000]
    ca, cb, S = match_basis_colors(W[0], X[0], W[1][sub], X[1][sub])
    P = basis_palette(max(len(ca), len(cb)))
    palettes[ra], palettes[rb] = P[ca], P[cb]
    out(rb).mkdir(parents=True, exist_ok=True)
    json.dump(dict(pair=[ra, rb], colour_a=ca.tolist(), colour_b=cb.tolist(), corr=S.round(3).tolist()),
              open(out(rb) / "basis_match.json", "w"))
    del ms

for run in a.runs:
    model = load(run)
    img_wh = model.get_img_wh()
    colors = F.pad(motion_coef_colors(model, palettes.get(run, basis_palette(model.num_motion_bases))),
                   (0, 0, 0, model.num_bg_gaussians), value=a.bg)
    out_dir = out(run)
    out_dir.mkdir(parents=True, exist_ok=True)
    frames = [a.frame] if a.frame is not None else range(model.num_frames)
    video = []
    with torch.no_grad():
        for t in frames:
            rgb = model.render(t, model.w2cs[t][None], model.Ks[t][None], img_wh)["img"][0]
            coef = model.render(t, model.w2cs[t][None], model.Ks[t][None], img_wh, colors_override=colors)["img"][0]
            video.append(torch.cat([rgb, coef], 1).clamp(0, 1).cpu().numpy())
    video = (np.stack(video) * 255).astype(np.uint8)
    if a.frame is not None:
        iio.imwrite(out_dir / f"coefs_{a.frame:04d}.png", video[0][:, img_wh[0]:])
        print("wrote", out_dir / f"coefs_{a.frame:04d}.png")
    else:
        iio.imwrite(out_dir / "coefs.mp4", make_video_divisble(video), fps=a.fps)
        print("wrote", out_dir / "coefs.mp4", f"({model.num_motion_bases} bases)")
