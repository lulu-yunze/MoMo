import json
import os
import shutil
import sys
from dataclasses import asdict, dataclass
from datetime import datetime
from typing import Annotated, Literal

import numpy as np
import torch
import tyro
import yaml
from loguru import logger as guru
from torch.utils.data import DataLoader
from tqdm import tqdm

from flow3d.configs import LossesConfig, MoMoConfig, OptimizerConfig, SceneLRConfig
from flow3d.data import (
    BaseDataset,
    CustomDataConfig,
    DavisDataConfig,
    NvidiaDataConfig,
    get_train_val_datasets,
    iPhoneDataConfig,
)
from flow3d.data.utils import to_device
from flow3d.gn_fit import GN
from flow3d.init_utils import init_bg, init_fg_from_tracks_3d, init_motion_params_with_procrustes, run_initial_optim
from flow3d.momo import dump_stage, init_motion_params_momo
from flow3d.scene_model import SceneModel
from flow3d.tensor_dataclass import StaticObservations, TrackObservations
from flow3d.trainer import Trainer
from flow3d.validator import Validator

torch.set_float32_matmul_precision("high")


def set_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)


@dataclass
class TrainConfig:
    work_dir: str
    """Output folder of the run (checkpoints, metrics, videos)."""
    data: (
        Annotated[iPhoneDataConfig, tyro.conf.subcommand(name="iphone")]
        | Annotated[NvidiaDataConfig, tyro.conf.subcommand(name="nvidia")]
        | Annotated[DavisDataConfig, tyro.conf.subcommand(name="davis")]
        | Annotated[CustomDataConfig, tyro.conf.subcommand(name="custom")]
    )
    lr: SceneLRConfig
    loss: LossesConfig
    optim: OptimizerConfig
    momo: MoMoConfig
    init: Literal["momo", "som"] = "momo"
    """Initialization of the motion bases: momo (ours, Sec. 3.2) or som (Shape of Motion: k-means + Procrustes with a fixed number of bases, `num_motion_bases`)."""
    num_motion_bases: int = 10
    """Number of bases of the SoM initialization (the MoMo cap is momo.max_bases)."""
    num_fg: int = 40_000
    """Number of 3D tracks sampled to initialize the foreground Gaussians."""
    num_bg: int = 100_000
    """Number of background points sampled to initialize the background Gaussians."""
    num_epochs: int = 500
    """Training epochs."""
    seed: int = 42
    """Random seed."""
    init_only: bool = False
    """Stop after the initialization of the motion bases, saved to <work_dir>/checkpoints/last.ckpt (MoMo also writes the
    chosen number of bases to chosen_N.txt). The same command without --init-only then trains from it."""
    port: int | None = None
    """Port of an interactive viewer during training (none by default)."""
    batch_size: int = 8
    """Training frames per step."""
    num_dl_workers: int = 4
    """Data loader workers."""
    validate_every: int = 50
    """Evaluate the held-out views every this many epochs (and at the last epoch)."""
    save_videos_every: int = 100
    """Write the training-view videos every this many epochs (and at the last epoch)."""


def main(cfg: TrainConfig):
    set_seed(cfg.seed)
    GN.update(iters=cfg.momo.gn_iters, cg_iters=cfg.momo.gn_cg_iters)
    os.makedirs(cfg.work_dir, exist_ok=True)
    backup_code(cfg.work_dir)
    with open(f"{cfg.work_dir}/command.txt", "a") as f:
        f.write(" ".join(sys.argv) + "\n")
    with open(f"{cfg.work_dir}/cfg.yaml", "w") as f:
        yaml.dump(asdict(cfg), f, default_flow_style=False)

    train_dataset, train_video_view, val_img_dataset, val_kpt_dataset = (
        get_train_val_datasets(cfg.data, load_val=True)
    )
    guru.info(f"Training dataset has {train_dataset.num_frames} frames")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # A finished or interrupted run resumes from its last checkpoint.
    ckpt_path = f"{cfg.work_dir}/checkpoints/last.ckpt"
    initialize_and_checkpoint_model(cfg, train_dataset, device, ckpt_path)

    trainer, start_epoch = Trainer.init_from_checkpoint(
        ckpt_path,
        device,
        cfg.lr,
        cfg.loss,
        cfg.optim,
        work_dir=cfg.work_dir,
        port=cfg.port,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=cfg.batch_size,
        num_workers=cfg.num_dl_workers,
        persistent_workers=True,
        collate_fn=BaseDataset.train_collate_fn,
    )

    validator = Validator(
        model=trainer.model,
        device=device,
        train_loader=(
            DataLoader(train_video_view, batch_size=1) if train_video_view else None
        ),
        val_img_loader=(
            DataLoader(val_img_dataset, batch_size=1) if val_img_dataset else None
        ),
        val_kpt_loader=(
            DataLoader(val_kpt_dataset, batch_size=1) if val_kpt_dataset else None
        ),
        save_dir=cfg.work_dir,
    )

    guru.info(f"Starting training from {trainer.global_step=}")
    for epoch in (
        pbar := tqdm(
            range(start_epoch, cfg.num_epochs),
            initial=start_epoch,
            total=cfg.num_epochs,
        )
    ):
        trainer.set_epoch(epoch)
        for batch in train_loader:
            batch = to_device(batch, device)
            loss = trainer.train_step(batch)
            pbar.set_description(f"Loss: {loss:.6f}")

        last = epoch == cfg.num_epochs - 1
        if (epoch > 0 and epoch % cfg.validate_every == 0) or last:
            val_logs = validator.validate(epoch)
            trainer.log_dict(val_logs)
            if val_logs:
                guru.info(f"epoch {epoch}: " + " ".join(f"{k} {float(v):.4f}" for k, v in val_logs.items()))
        if (epoch > 0 and epoch % cfg.save_videos_every == 0) or last:
            validator.save_train_videos(epoch)
    if start_epoch < cfg.num_epochs:  # the final model; a rerun of a finished run then does nothing
        trainer.set_epoch(cfg.num_epochs)
        trainer.save_checkpoint(ckpt_path)


def initialize_and_checkpoint_model(
    cfg: TrainConfig,
    train_dataset: BaseDataset,
    device: torch.device,
    ckpt_path: str,
):
    if os.path.exists(ckpt_path):
        guru.info(f"model checkpoint exists at {ckpt_path}")
        return

    Ks = train_dataset.get_Ks().to(device)
    w2cs = train_dataset.get_w2cs().to(device)
    tracks_3d = TrackObservations(*train_dataset.get_tracks_3d(cfg.num_fg))
    assert tracks_3d.check_sizes()
    cano_t = int(tracks_3d.visibles.sum(dim=0).argmax().item())
    guru.info(f"{cano_t=} {cfg.num_fg=} {cfg.num_bg=} {cfg.init=}")
    dump_dir = os.path.join(cfg.work_dir, "init_split") if cfg.momo.dump_stages and cfg.init == "momo" else None

    if cfg.init == "momo":
        motion_bases, fg_params, tracks_3d = init_motion_params_momo(tracks_3d, cano_t, Ks, w2cs, cfg.momo, dump_dir=dump_dir)
    else:
        motion_bases, motion_coefs, tracks_3d = init_motion_params_with_procrustes(tracks_3d, cfg.num_motion_bases, "6d", cano_t)
        fg_params = init_fg_from_tracks_3d(cano_t, tracks_3d, motion_coefs)
    motion_bases, fg_params, tracks_3d = motion_bases.to(device), fg_params.to(device), tracks_3d.to(device)

    bg_params = None
    if cfg.num_bg > 0:
        bg_points = StaticObservations(*train_dataset.get_bkgd_points(cfg.num_bg))
        assert bg_points.check_sizes()
        bg_params = init_bg(bg_points).to(device)

    # Final fit of every basis and motion coefficient (MoMo: at a tenth of the learning rate).
    momo = cfg.init == "momo"
    run_initial_optim(fg_params, motion_bases, tracks_3d, Ks, w2cs, num_iters=1000, lr_scale=cfg.momo.polish_lr if momo else 1.0,
                      opt="gn_cg" if momo and cfg.momo.refit_opt == "gn" else "adam")
    if momo:
        with open(os.path.join(cfg.work_dir, "chosen_N.txt"), "w") as f:
            f.write(f"{motion_bases.num_bases}\n")
        guru.info(f"MoMo chose {motion_bases.num_bases} motion bases")
    if dump_dir:
        sub_idx = torch.randperm(fg_params.num_gaussians, generator=torch.Generator().manual_seed(0))[:2000].sort().values.to(device)
        dump_stage(f"{dump_dir}/K{motion_bases.num_bases:02d}_final.npz", motion_bases, fg_params.get_coefs(), fg_params.params["means"], tracks_3d, sub_idx)
        np.savez(f"{dump_dir}/meta.npz", Ks=Ks.cpu().numpy(), w2cs=w2cs.cpu().numpy(), cano_t=cano_t, wh=np.array(train_dataset.get_img_wh()),
                 frame_names=np.array(train_dataset.frame_names), N=motion_bases.num_bases,
                 frame_dir=getattr(train_dataset, "img_dir", None) or f"{train_dataset.data_dir}/rgb/{train_dataset.factor}x")
    model = SceneModel(Ks, w2cs, fg_params, motion_bases, bg_params, cano_t=cano_t, img_wh=train_dataset.get_img_wh())
    guru.info(f"Saving initialization to {ckpt_path}")
    os.makedirs(os.path.dirname(ckpt_path), exist_ok=True)
    torch.save({"model": model.state_dict(), "epoch": 0, "global_step": 0}, ckpt_path + ".tmp")
    os.replace(ckpt_path + ".tmp", ckpt_path)
    if cfg.init_only:
        guru.info("--init-only: done")
        sys.exit(0)


def backup_code(work_dir):
    root_dir = os.path.abspath(os.path.dirname(__file__))
    dst_dir = os.path.join(work_dir, "code", datetime.now().strftime("%Y-%m-%d-%H%M%S"))
    shutil.copytree(os.path.join(root_dir, "flow3d"), os.path.join(dst_dir, "flow3d"), ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copy(__file__, dst_dir)


if __name__ == "__main__":
    main(tyro.cli(TrainConfig))
