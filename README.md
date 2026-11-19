# MoMo: Incremental Motion Modelling for Monocular 4D Gaussian Reconstruction

MoMo builds on [Shape of Motion](https://github.com/vye16/shape-of-motion) (SoM), which models the motion of every
Gaussian as a blend of a small set of shared rigid motion bases. Instead of initializing a fixed number of bases at once
(k-means on track velocities + Procrustes), MoMo grows the bases one at a time on the 3D tracks, adding a basis only
where the remaining track residual is high, and stops when another basis barely lowers the track error. Every scene gets
its own number of bases. The photometric training that follows is SoM's, unchanged.

This repository contains the code to run MoMo, the Shape of Motion baseline, the ablations of the paper, and the
visualization scripts.

## Contents

```
run_training.py              training entry point (MoMo or SoM initialization, then photometric training)
run_rendering.py             interactive viewer of a trained run
run_video.py                 novel-view videos of a trained run
render_tracks.py             videos of the 3D trajectories of the Gaussians
scripts/run_momo.sh          run one scene with the data flags of the paper
scripts/render_coefs.py      motion-coefficient renders (Fig. 3)
scripts/plot_split_stages.py growth of the bases, K = 1 .. B (Fig. 1)
scripts/plot_basis_weights.py weight of each basis (Fig. 4)
flow3d/momo.py               MoMo's incremental motion modelling (Sec. 3.2)
flow3d/gn_fit.py             Gauss-Newton refits (ablation)
flow3d/                      Shape of Motion's model, training and data loading
```

## 1. Installation

```bash
git clone <this repository> momo
cd momo
conda create -n momo python=3.10 -y
conda activate momo
pip install -r requirements.txt
# gsplat 1.5.3 compiles its CUDA kernels at install time; this needs the CUDA toolkit (nvcc, 12.x) on the PATH.
# Set TORCH_CUDA_ARCH_LIST to your GPU's compute capability to build faster (8.0 A100, 8.6 A6000/3090, 8.9 L40S/4090, 9.0 H100).
TORCH_CUDA_ARCH_LIST="9.0" pip install --no-build-isolation "git+https://github.com/nerfstudio-project/gsplat.git@v1.5.3"
```

On a cluster with environment modules, load a CUDA 12.x toolkit first (e.g. on Alliance clusters
`module load StdEnv/2023 gcc/12.3 cuda/12.2`). Any Python 3.10 environment works in place of conda (e.g.
`python3.10 -m venv momo && source momo/bin/activate`). `requirements.txt` pins every direct dependency to the version used for the paper and installs PyTorch from the PyTorch
CUDA 12.4 index. If you cannot compile gsplat at install time, `pip install gsplat==1.5.3` installs a version that
compiles the same kernels on first use instead (it still needs `nvcc` on the GPU machine).

The evaluation computes LPIPS with torchvision's AlexNet weights, which are downloaded to `$TORCH_HOME/hub/checkpoints`
(default `~/.cache/torch`) on first use. On a machine whose compute nodes have no internet access, download them once on a
login node:
`python -c "import torchvision; torchvision.models.alexnet(weights='IMAGENET1K_V1')"`, or without Python:
`curl -L --create-dirs -o $TORCH_HOME/hub/checkpoints/alexnet-owt-7be5be79.pth https://download.pytorch.org/models/alexnet-owt-7be5be79.pth`.

**Versions used for the paper.** Python 3.10.13, PyTorch 2.6.0 built against CUDA 12.2, torchvision 0.21.0, gsplat
1.5.3 compiled with the CUDA 12.2 toolkit and GCC 12, NumPy 2.2.2, on NVIDIA H100 80GB and L40S 48GB GPUs. The pinned
PyPI build of PyTorch 2.6.0 targets CUDA 12.4; any CUDA 12.x toolkit can compile gsplat against it (a minor-version
mismatch only prints a warning). We tested these instructions from scratch (Miniforge, Python 3.10.22, PyTorch
2.6.0+cu124 from `requirements.txt`, gsplat compiled with nvcc 12.2 and GCC 12.3, H100): Skating and paper-windmill
reproduce the reference results below within 0.1 dB.

**Resources.** One GPU. On an H100, an NVIDIA scene trains in about 30 minutes (5 GB of GPU memory, 64 GB of RAM), a
71-frame DAVIS video in 15 minutes (5 GB), and a DyCheck scene in 1.5 to 5 hours (3 to 8 hours on an L40S) with 15 to
45 GB of GPU memory, depending on the scene, and up to 120 GB of RAM (the images, depths and tracks are held in
memory). MoMo's fitting of the bases takes a few minutes of this.

## 2. Data

We use the data exactly as preprocessed by Shape of Motion. Put the scenes under `data/` (or anywhere, and set
`DATA_ROOT`):

```
data/
  iphone/{apple,block,paper-windmill,spin,teddy}/   DyCheck iPhone
  nvidia/{Balloon1,Balloon2,Jumping,Playground,Skating,Truck,Umbrella-fixed}/   NVIDIA Dynamic Scenes
  DAVIS/                                             DAVIS or your own videos, preprocessed with SoM's pipeline
```

**DyCheck iPhone.** Download SoM's preprocessed iPhone scenes from the link in the
[SoM README](https://github.com/vye16/shape-of-motion#evaluation-on-iphone-dataset)
([Google Drive](https://drive.google.com/drive/folders/1xJaFS_3027crk7u36cue7BseAX80abRe)). The folder holds one zip per
scene (e.g. paper-windmill 6.6 GB, block 50 GB); `unzip <scene>.zip -d data/iphone/` gives `data/iphone/<scene>`. The
zips can also be fetched from the command line with `gdown <file id>` (`pip install gdown`).
Following SoM, we evaluate on apple, block, paper-windmill, spin and teddy. For block we use the LiDAR depth and the
original cameras of the release with a fixed scene scale (`--data.depth-type lidar --data.camera-type original
--data.scene-scale-override 0.30`, set by `scripts/run_momo.sh`).

**NVIDIA Dynamic Scenes.** Download SoM's preprocessed NVIDIA scenes from the link in the
[SoM README](https://github.com/vye16/shape-of-motion#new)
([Google Drive](https://drive.google.com/drive/folders/1xzn-Mu_jyr-JTsrERRU-Mh2hQ-NWdfv8)), again one zip per scene
(1 to 4 GB each), and unzip them into `data/nvidia/`.
For Umbrella, the foreground mask `flow3d_preprocessed/track_anything/2x` also marks the bushes as moving; we use the
umbrella + person mask `track_anything/2x_hold` of the same folder instead. Make a copy of the scene that uses it, without
the track cache (`flow3d_preprocessed/cache`, sampled with the other mask; the first run samples a new one):

```bash
cd data/nvidia
mkdir -p Umbrella-fixed/flow3d_preprocessed/track_anything
for f in Umbrella/*; do [ "$(basename $f)" != flow3d_preprocessed ] && ln -s ../$f Umbrella-fixed/; done
for f in Umbrella/flow3d_preprocessed/*; do case $(basename $f) in track_anything|cache) ;; *) ln -s ../../$f Umbrella-fixed/flow3d_preprocessed/ ;; esac; done
ln -s ../../../Umbrella/flow3d_preprocessed/track_anything/2x_hold Umbrella-fixed/flow3d_preprocessed/track_anything/2x
```

**DAVIS and your own videos.** We did not change Shape of Motion's preprocessing: follow the
[SoM preprocessing README](https://github.com/vye16/shape-of-motion/blob/main/preproc/README.md) (metric depth with
UniDepth, monocular depth with Depth Anything, cameras with DROID-SLAM, 2D tracks with BootsTAPIR, and masks with
Track-Anything). For a DAVIS sequence, the ground-truth annotations replace the masks. Download DAVIS 2017 (480p,
[DAVIS-2017-trainval-480p.zip](https://data.vision.ee.ethz.ch/csergi/share/davis/DAVIS-2017-trainval-480p.zip)), unpack
it to `data/DAVIS`, and run SoM's pipeline from SoM's `preproc/` folder:

```bash
python process_custom.py --img-dirs <path>/data/DAVIS/JPEGImages/480p/<seq> --gpus 0 --img-name JPEGImages --mask-name Annotations
```

This writes `aligned_depth_anything/480p/<seq>`, `droid_recon/480p/<seq>.npy` and `bootstapir/480p/<seq>` next to
`JPEGImages/` (plus intermediate depth folders), which is what `data:davis` reads.

Notes from running SoM's preprocessing in its own environment, separate from MoMo's (`git clone --recursive
https://github.com/vye16/shape-of-motion`, then the steps of `preproc/setup_dependencies.sh` one at a time):
- Base: Python 3.10 with `pip install torch==2.2.0 torchvision==0.17.0 xformers==0.0.24 --index-url
  https://download.pytorch.org/whl/cu121` (UniDepth pins torch 2.2 and xformers 0.0.24), and `pip install tyro` (SoM's
  scripts use it; SoM's main environment already has it).
- DROID-SLAM: add your GPU's architecture (e.g. `-gencode=arch=compute_90,code=sm_90` for an H100) to the `nvcc` flags
  of both extensions in `DROID-SLAM/setup.py` before `python setup.py install`, and install `torch-scatter`
  (`pip install torch-scatter -f https://data.pyg.org/whl/torch-2.2.0+cu121.html`).
- `pip install "transformers==4.45.2"`: from 4.46 on, the Depth Anything pipeline returns depth already resized to
  the image, which `compute_depth.py` does not expect.
- Installing `tapnet` upgrades NumPy to 2.x; reinstall `numpy<2` afterwards (this only breaks the JAX version of TAPIR,
  which the default `compute_tracks_torch.py` does not use).
- For DAVIS, only the DROID-SLAM and BootsTAPIR checkpoints of `setup_dependencies.sh` are needed (SAM and XMem are for
  the mask GUI). The depth models come from Hugging Face: `hf download lpiccinelli/unidepth-v1-vitl14` and
  `hf download LiheYoung/depth-anything-large-hf`.
- `process_custom.py` exits with 0 even when a step fails, so check its outputs: for a sequence of T frames, T files in
  each of `unidepth_disp`, `depth_anything` and `aligned_depth_anything`, `unidepth_intrins/480p/<seq>.json`,
  `droid_recon/480p/<seq>.npy`, and T x T files in `bootstapir`.
- If the compute nodes have no internet access, download the checkpoints and Hugging Face models on a login node and set
  `HF_HUB_OFFLINE=1`. If your home directory is read-only on compute nodes, point `HOME`, `TORCH_HOME` and `HF_HOME` to
  writable folders (Triton 2.2, used by UniDepth, always writes to `$HOME/.triton`).

A video preprocessed with SoM's default layout (`<root>/images/<seq>`, `<root>/masks/<seq>`, ...) runs with
`data:custom --data.data-dir <root> --data.seq-name <seq>` (or `scripts/run_momo.sh custom/<seq>` with
`DATA_ROOT` containing `custom/`). Cameras and depth from MegaSaM (`megasam/<res>/<seq>.npz` with `cam_c2w`,
`intrinsic`, `depths`) are read with `--data.camera-type megasam`. DAVIS has no held-out views, so a DAVIS run reports
no metrics; use the visualizations of Section 5.

## 3. Running MoMo

```bash
bash scripts/run_momo.sh <scene>                  # e.g. teddy, Balloon1, davis/breakdance-flare
```

writes the run to `outputs/<scene>/momo_s42` (set `OUT`, `SEED`, `DATA_ROOT` to change it). It is
`run_training.py` with the scene's data flags; the same run by hand:

```bash
python run_training.py --work-dir outputs/teddy/momo_s42 --seed 42 \
  data:iphone --data.data-dir data/iphone/teddy --data.load-from-cache
python run_training.py --work-dir outputs/Balloon1/momo_s42 --seed 42 \
  data:nvidia --data.data-dir data/nvidia/Balloon1 --data.load-from-cache
python run_training.py --work-dir outputs/davis/bear --seed 42 \
  data:davis --data.data-dir data/DAVIS --data.seq-name bear --data.load-from-cache
```

Flags of `run_training.py` go before the `data:` subcommand, flags of the data after it; `python run_training.py --help`
lists all of them. The MoMo parameters are under `--momo.*` (`flow3d/configs.py`, `MoMoConfig`); the defaults are the
method of the paper (stopping cutoff tau = 0.05, at most 20 bases).

A run writes to its work directory:

| file | content |
|---|---|
| `chosen_N.txt` | the number of bases MoMo chose |
| `metrics_imgs.json` | held-out view PSNR / SSIM / LPIPS of the last epoch on the covisibility masks (`val/psnr`, `val/ssim`, `val/lpips`; `val/fg_*`, `val/bg_*` on the dynamic / static part) |
| `metrics_kpts.json` | keypoint PCK (DyCheck) |
| `checkpoints/last.ckpt` | the model (saved every 200 steps; an interrupted run resumes from it, a finished one is not retrained) |
| `results/rgb/` | held-out view renders |
| `videos/epoch_*/` | training-view videos (Section 5) |
| events file | TensorBoard logs (`tensorboard --logdir outputs`) |

`--data.load-from-cache` stores the sampled 3D tracks in `<scene>/flow3d_preprocessed/cache/` the first time and reuses
them, so all runs of a scene start from the same 40k tracks. Some scenes of SoM's download already contain such a cache;
for a few of them (e.g. paper-windmill) it is a different sample than the one of our experiments, which moves the
results by up to about 0.1 dB. `--init-only` stops after the bases are fitted (a few
minutes), e.g. to see the number of bases MoMo picks for a scene.

## 4. Reproducing the paper

All runs use 500 epochs and seed 42, 43 and 44 (`SEED=43 bash scripts/run_momo.sh ...`); we report the last epoch
(`metrics_imgs.json`).

**Table 1.** MoMo, and Shape of Motion with 10 bases (SoM-10) and with MoMo's number of bases (SoM, our B):

```bash
bash scripts/run_momo.sh teddy                                                             # MoMo
OUT=outputs/teddy/som10_s42 bash scripts/run_momo.sh teddy --init som --num-motion-bases 10  # SoM-10
OUT=outputs/teddy/somB_s42 bash scripts/run_momo.sh teddy --init som --num-motion-bases $(cat outputs/teddy/momo_s42/chosen_N.txt)
```

Numbers of bases MoMo chooses (seed 42):

| DyCheck | apple 5 | block 10 | paper-windmill 9 | spin 9 | teddy 8 |
|---|---|---|---|---|---|
| **NVIDIA** | **Balloon1 4, Balloon2 6, Jumping 8** | **Playground 7** | **Skating 5** | **Truck 6** | **Umbrella 6** |

These are from NVIDIA L40S GPUs. The cutoff is nearly tied on paper-windmill, and on H100 GPUs it picks 8 there (at the
same quality, 19.57 dB); the other scenes pick the same B on both.

**Table 2 (stopping cutoff).** `--momo.tau <t>` for t in 0.001, 0.005, 0.01, 0.05, 0.1, 0.5.

**Table 3 (design choices).** Each row changes one part of MoMo (MoMo at the number of bases it chooses, `--momo.tau 0
--momo.max-bases <B>`, which builds the same initialization as the cutoff, plus the flag; the Gauss-Newton row keeps the
cutoff, since it changes B):

| row | flags |
|---|---|
| Gauss-Newton refits instead of Adam | `--momo.refit-opt gn` |
| 2-means without PCA | `--momo.tau 0 --momo.max-bases <B> --momo.pca-dim 0` |
| No Procrustes | `--momo.tau 0 --momo.max-bases <B> --momo.no-procrustes-clone` |
| No logistic sharing of weights | `--momo.tau 0 --momo.max-bases <B> --momo.no-logistic-sharing` |

Reference results of MoMo with seed 42 (held-out PSNR / SSIM / LPIPS, last epoch); a rerun lands within about 0.1 dB:

| scene | PSNR / SSIM / LPIPS | scene | PSNR / SSIM / LPIPS |
|---|---|---|---|
| apple | 16.49 / 0.748 / 0.516 | Balloon1 | 23.86 / 0.792 / 0.060 |
| block | 16.98 / 0.637 / 0.413 | Balloon2 | 23.96 / 0.831 / 0.074 |
| paper-windmill | 19.55 / 0.553 / 0.199 | Jumping | 20.09 / 0.695 / 0.149 |
| spin | 17.14 / 0.695 / 0.287 | Playground | 17.03 / 0.554 / 0.160 |
| teddy | 14.05 / 0.562 / 0.500 | Skating | 27.68 / 0.910 / 0.052 |
| | | Truck | 27.78 / 0.879 / 0.049 |
| | | Umbrella | 23.29 / 0.571 / 0.165 |

Averaged over seeds 42 to 44: DyCheck 16.79 / 0.639 / 0.387, NVIDIA 23.38 / 0.748 / 0.102.

## 5. Visualization

**Training videos.** Every 100 epochs and at the end, a run writes `videos/epoch_<e>/` with `rgbs.mp4` (input | render),
`depths.mp4`, `masks.mp4`, `tracks_2d.mp4` (2D tracks of the rendered Gaussians) and `motion_coefs.mp4` (input |
Gaussians coloured by the blend of their bases' colours).

**Interactive viewer.** Scrub through time, move the camera and colour the Gaussians by their motion bases:

```bash
python run_rendering.py --work-dir outputs/teddy/momo_s42 --port 8890
```

and open `http://localhost:8890` (forward the port when running on a remote machine, e.g. `ssh -L 8890:localhost:8890
<host>`). The "Render tracks" overlay needs [nvdiffrast](https://github.com/NVlabs/nvdiffrast), which is optional.

**Novel-view videos.** A camera trajectory around the training cameras, replaying time (`arc`, `lemniscate`, `spiral`,
`wander` or `fixed`; `time:fixed --time.t <t>` freezes time); `--color-by-bases` colours the Gaussians by their bases.
The orbits look at the point the training cameras converge on, or at the median of the foreground when the cameras barely
move (e.g. DAVIS):

```bash
python run_video.py --work-dir outputs/teddy/momo_s42 trajectory:arc time:replay
python run_video.py --work-dir outputs/teddy/momo_s42 --color-by-bases trajectory:fixed --trajectory.ref-t 0 time:replay
```

**3D trajectories.** The trajectories of the foreground Gaussians drawn over the video (`--color-by-bases` colours them by
their bases, `--novel-view-deg 15` moves the camera along an arc):

```bash
python render_tracks.py --work-dir outputs/teddy/momo_s42 --color-by-bases
```

**Motion coefficients (Fig. 3).** Render | coefficients video, or one frame; `--match` pairs the bases of two runs of the
same scene by Hungarian matching so that matching bases share a colour:

```bash
python scripts/render_coefs.py --runs outputs/teddy/som10_s42 outputs/teddy/momo_s42 --match --bg 1.0          # coefs/coefs.mp4
python scripts/render_coefs.py --runs outputs/teddy/som10_s42 outputs/teddy/momo_s42 --match --bg 1.0 --frame 100
```

**Growth of the bases (Fig. 1).** Train or initialize with `--momo.dump-stages`, which saves every growth stage to
`<work_dir>/init_split/`, then draw the tracked points coloured by their blending weights after each added basis:

```bash
OUT=outputs/davis/breakdance-flare bash scripts/run_momo.sh davis/breakdance-flare --momo.dump-stages --init-only
python scripts/plot_split_stages.py --work_dir outputs/davis/breakdance-flare --frame 53
```

**Weight of each basis (Fig. 4).**

```bash
python scripts/plot_basis_weights.py --runs outputs/*/momo_s42 --compare outputs/*/som10_s42 --out basis_weights.png
```

## Acknowledgements

The model, training, data loading and visualization code is from [Shape of Motion](https://github.com/vye16/shape-of-motion)
(MIT license, see `LICENSE`), and the rendering is [gsplat](https://github.com/nerfstudio-project/gsplat).
