"""Render a video of a trained run along a novel camera trajectory, from the checkpoint alone (the training cameras are
stored in it). Writes <work_dir>/videos/<trajectory>_<time>[_bases].mp4.

    python run_video.py --work-dir <OUTPUT_DIR> trajectory:arc time:replay
    python run_video.py --work-dir <OUTPUT_DIR> --color-by-bases trajectory:fixed --trajectory.ref-t 0 time:replay
"""
import os
from dataclasses import asdict, dataclass
from typing import Annotated, Callable

import imageio.v3 as iio
import numpy as np
import torch
import torch.nn.functional as F
import tyro
from loguru import logger as guru
from tqdm import tqdm

from flow3d.renderer import Renderer
from flow3d.trajectories import (
    get_arc_w2cs,
    get_avg_w2c,
    get_lemniscate_w2cs,
    get_scene_lookat,
    get_spiral_w2cs,
    get_wander_w2cs,
)
from flow3d.vis.utils import make_video_divisble

torch.set_float32_matmul_precision("high")


@dataclass
class BaseTrajectoryConfig:
    num_frames: int = tyro.MISSING
    # Reference training frame of the trajectory (-1: the average training camera).
    ref_t: int = -1
    _fn: tyro.conf.SuppressFixed[Callable] = tyro.MISSING

    def get_w2cs(self, **kwargs) -> torch.Tensor:
        cfg_kwargs = asdict(self)
        _fn = cfg_kwargs.pop("_fn")
        cfg_kwargs.update(kwargs)
        return _fn(**cfg_kwargs)


@dataclass
class ArcTrajectoryConfig(BaseTrajectoryConfig):
    num_frames: int = 120
    degree: float = 15.0
    _fn: tyro.conf.SuppressFixed[Callable] = get_arc_w2cs


@dataclass
class LemniscateTrajectoryConfig(BaseTrajectoryConfig):
    num_frames: int = 240
    degree: float = 15.0
    _fn: tyro.conf.SuppressFixed[Callable] = get_lemniscate_w2cs


@dataclass
class SpiralTrajectoryConfig(BaseTrajectoryConfig):
    num_frames: int = 240
    rads: float = 0.5
    zrate: float = 0.5
    rots: int = 2
    _fn: tyro.conf.SuppressFixed[Callable] = get_spiral_w2cs


@dataclass
class WanderTrajectoryConfig(BaseTrajectoryConfig):
    num_frames: int = 120
    _fn: tyro.conf.SuppressFixed[Callable] = get_wander_w2cs


@dataclass
class FixedTrajectoryConfig(BaseTrajectoryConfig):
    num_frames: int = 120
    _fn: tyro.conf.SuppressFixed[Callable] = (
        lambda ref_w2c, num_frames, **_: ref_w2c[None].expand(num_frames, -1, -1)
    )


@dataclass
class BaseTimeConfig:
    _fn: tyro.conf.SuppressFixed[Callable] = tyro.MISSING

    def get_ts(self, **kwargs) -> torch.Tensor:
        cfg_kwargs = asdict(self)
        _fn = cfg_kwargs.pop("_fn")
        return _fn(**kwargs, **cfg_kwargs)


@dataclass
class ReplayTimeConfig(BaseTimeConfig):
    _fn: tyro.conf.SuppressFixed[Callable] = (
        lambda num_frames, traj_frames, device, **_: F.pad(
            torch.arange(num_frames, device=device)[:traj_frames],
            (0, max(traj_frames - num_frames, 0)),
            value=num_frames - 1,
        )
    )


@dataclass
class FixedTimeConfig(BaseTimeConfig):
    t: int = 0
    _fn: tyro.conf.SuppressFixed[Callable] = (
        lambda t, num_frames, traj_frames, device, **_: torch.tensor(
            [min(t, num_frames - 1)], device=device
        ).expand(traj_frames)
    )


@dataclass
class VideoConfig:
    work_dir: str
    trajectory: (
        Annotated[ArcTrajectoryConfig, tyro.conf.subcommand(name="arc")]
        | Annotated[LemniscateTrajectoryConfig, tyro.conf.subcommand(name="lemniscate")]
        | Annotated[SpiralTrajectoryConfig, tyro.conf.subcommand(name="spiral")]
        | Annotated[WanderTrajectoryConfig, tyro.conf.subcommand(name="wander")]
        | Annotated[FixedTrajectoryConfig, tyro.conf.subcommand(name="fixed")]
    )
    time: (
        Annotated[ReplayTimeConfig, tyro.conf.subcommand(name="replay")]
        | Annotated[FixedTimeConfig, tyro.conf.subcommand(name="fixed")]
    )
    # Colour every foreground Gaussian by the blend of its motion bases' colours instead of its RGB colour.
    color_by_bases: bool = False
    # Image size (W H); default: the training image size.
    img_wh: tuple[int, int] | None = None
    fps: float = 15.0


def main(cfg: VideoConfig):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_path = f"{cfg.work_dir}/checkpoints/last.ckpt"
    assert os.path.exists(ckpt_path), ckpt_path
    renderer = Renderer.init_from_checkpoint(ckpt_path, device, work_dir=cfg.work_dir, port=None)
    model = renderer.model
    guru.info(f"Rendering video from {renderer.global_step=}")

    train_w2cs = model.w2cs
    avg_w2c = get_avg_w2c(train_w2cs)
    train_c2ws = torch.linalg.inv(train_w2cs)
    with torch.no_grad():
        lookat = get_scene_lookat(train_w2cs, model.compute_poses_fg(torch.tensor([int(model.cano_t)], device=device))[0][:, 0])
    up = torch.tensor([0.0, 0.0, 1.0], device=device)
    K = model.Ks[0]
    img_wh = cfg.img_wh or model.get_img_wh()

    # get the radius of the bounding sphere of training cameras
    rc_train_c2ws = torch.einsum("ij,njk->nik", torch.linalg.inv(avg_w2c), train_c2ws)
    rc_pos = rc_train_c2ws[:, :3, -1]
    rads = (rc_pos.amax(0) - rc_pos.amin(0)) * 1.25

    w2cs = cfg.trajectory.get_w2cs(
        ref_w2c=(
            avg_w2c
            if cfg.trajectory.ref_t < 0
            else train_w2cs[min(cfg.trajectory.ref_t, model.num_frames - 1)]
        ),
        lookat=lookat,
        up=up,
        focal_length=K[0, 0].item(),
        rads=rads,
    )
    ts = cfg.time.get_ts(
        num_frames=model.num_frames,
        traj_frames=cfg.trajectory.num_frames,
        device=device,
    )

    colors = renderer.basis_colors if cfg.color_by_bases else None
    video = []
    for w2c, t in zip(tqdm(w2cs), ts):
        with torch.inference_mode():
            img = model.render(int(t.item()), w2c[None], K[None], img_wh, colors_override=colors)["img"][0]
        video.append((img.clamp(0, 1).cpu().numpy() * 255.0).astype(np.uint8))

    video_dir = f"{cfg.work_dir}/videos"
    os.makedirs(video_dir, exist_ok=True)
    name = f"{type(cfg.trajectory).__name__[:-16].lower()}_{type(cfg.time).__name__[:-10].lower()}{'_bases' if cfg.color_by_bases else ''}"
    iio.imwrite(f"{video_dir}/{name}.mp4", make_video_divisble(np.stack(video, 0)), fps=cfg.fps)
    guru.info(f"wrote {video_dir}/{name}.mp4")


if __name__ == "__main__":
    main(tyro.cli(VideoConfig))
