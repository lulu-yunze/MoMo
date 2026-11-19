"""Render the 3D trajectories of the foreground Gaussians over the reconstructed video, from the checkpoint alone.
Tracks start on a pixel grid of the foreground at the reference frame and are drawn with a trailing window; colour them by
the blend of their motion bases with --color-by-bases. Writes <work_dir>/videos/tracks[_bases].mp4.

    python render_tracks.py --work-dir <OUTPUT_DIR> [--color-by-bases] [--novel-view-deg 0]
"""
import os
from dataclasses import dataclass

import imageio.v3 as iio
import numpy as np
import torch
import torch.nn.functional as F
import tyro
from loguru import logger as guru
from tqdm import tqdm

from flow3d.renderer import Renderer
from flow3d.trajectories import get_arc_w2cs, get_scene_lookat
from flow3d.vis.utils import draw_tracks_2d, make_video_divisble

torch.set_float32_matmul_precision("high")


@dataclass
class TrackVideoConfig:
    work_dir: str
    # Frame at which the tracks are seeded (-1: the canonical frame).
    ref_t: int = -1
    # Pixel spacing of the seed grid.
    grid: int = 16
    # Minimum rendered foreground opacity of a seed pixel.
    acc_thresh: float = 0.75
    # Number of past frames drawn as a trail.
    window: int = 20
    # Colour every track by the blend of its motion bases' colours (default: a rainbow over the tracks).
    color_by_bases: bool = False
    # 0: replay the training cameras; > 0: a camera arc of this many degrees around the scene instead.
    novel_view_deg: float = 0.0
    img_wh: tuple[int, int] | None = None
    fps: float = 15.0


def main(cfg: TrackVideoConfig):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_path = f"{cfg.work_dir}/checkpoints/last.ckpt"
    assert os.path.exists(ckpt_path), ckpt_path
    renderer = Renderer.init_from_checkpoint(ckpt_path, device, work_dir=cfg.work_dir, port=None)
    model = renderer.model
    T = model.num_frames
    train_w2cs, Ks = model.w2cs, model.Ks
    K = Ks[0]
    img_wh = cfg.img_wh or model.get_img_wh()
    ref_t = int(model.cano_t) if cfg.ref_t < 0 else cfg.ref_t
    ts = torch.arange(T, device=device)

    if cfg.novel_view_deg > 0:
        with torch.no_grad():
            lookat = get_scene_lookat(train_w2cs, model.compute_poses_fg(torch.tensor([ref_t], device=device))[0][:, 0])
        up = torch.tensor([0.0, 0.0, 1.0], device=device)
        w2cs = get_arc_w2cs(train_w2cs[ref_t], lookat, up, num_frames=T, degree=cfg.novel_view_deg)
    else:
        w2cs = train_w2cs

    with torch.inference_mode():
        out = model.render(ref_t, train_w2cs[ref_t][None], K[None], img_wh, target_ts=ts, fg_only=True, bg_color=0.0,
                           colors_override=renderer.basis_colors[: model.num_fg_gaussians])
    acc = out["acc"][0, ..., 0][:: cfg.grid, :: cfg.grid]
    tracks_3d = out["tracks_3d"][0][:: cfg.grid, :: cfg.grid]  # (h, w, T, 3) in world space
    mask = (acc > cfg.acc_thresh) & ~(tracks_3d == 0).all(dim=(-1, -2))
    tracks_3d = tracks_3d[mask]  # (N, T, 3)
    colors = (out["img"][0][:: cfg.grid, :: cfg.grid][mask] / acc[mask][:, None]).clamp(0, 1).cpu().numpy() * 255 if cfg.color_by_bases else None
    guru.info(f"{len(tracks_3d)} tracks seeded at frame {ref_t}")

    tracks_2d = torch.einsum("ij,bjk,nbk->nbi", K, w2cs[:, :3], F.pad(tracks_3d, (0, 1), value=1.0))
    tracks_2d = tracks_2d[..., :2] / tracks_2d[..., 2:].clamp(min=1e-6)

    video = []
    for i, w2c in enumerate(tqdm(w2cs)):
        i_min = max(0, i - cfg.window)
        if i - i_min < 1:
            continue
        with torch.inference_mode():
            img = model.render(i, w2c[None], K[None], img_wh)["img"][0].clamp(0, 1)
        video.append(draw_tracks_2d(img, tracks_2d[:, i_min:i], colors=colors))

    os.makedirs(f"{cfg.work_dir}/videos", exist_ok=True)
    path = f"{cfg.work_dir}/videos/tracks{'_bases' if cfg.color_by_bases else ''}{f'_arc{cfg.novel_view_deg:g}' if cfg.novel_view_deg > 0 else ''}.mp4"
    iio.imwrite(path, make_video_divisble(np.stack(video, 0)), fps=cfg.fps)
    guru.info(f"wrote {path}")


if __name__ == "__main__":
    main(tyro.cli(TrackVideoConfig))
