# MoMo: Incremental Motion Modelling for Efficient Monocular 4D Gaussian Reconstruction

**[Project Page](https://momo-4d.github.io/)**

[Yunze Wei*](https://lulu-yunze.github.io/), [Lily Goli](https://lilygoli.github.io/), [Alec Jacobson](https://www.cs.toronto.edu/~jacobson/)

University of Toronto

*Corresponding author: lulu.yunze@gmail.com

## Installation

```bash
git clone https://github.com/lulu-yunze/MoMo
cd MoMo
conda create -n momo python=3.10
conda activate momo
pip install -r requirements.txt
pip install git+https://github.com/nerfstudio-project/gsplat.git
```

## Data Preparation

We use the same preprocessing pipeline as Shape of Motion. Place the data under `./data/`. Please find the preprocessed iPhone and NVIDIA datasets at their [repo](https://github.com/vye16/shape-of-motion). For the umbrella scene only, we differ from SoM by removing the background bushes from the foreground mask.

### DAVIS and Custom Videos
Preprocess the video with SoM's pipeline, following the
[SoM preprocessing README](https://github.com/vye16/shape-of-motion/blob/main/preproc/README.md).

## Training
Training has two stages. MoMo optimizes the motion bases from tracks in the initialization phase (`--init-only`) then passes the bases parameters to photometric training. 

### iPhone Dataset
To run on the paper-windmill scene:
```bash
#MoMo
python run_training.py --work-dir outputs/paper-windmill --init-only data:iphone --data.data-dir data/iphone/paper-windmill --data.load-from-cache

#Photometric training
python run_training.py --work-dir outputs/paper-windmill data:iphone --data.data-dir data/iphone/paper-windmill --data.load-from-cache
```
*For block, we use ```--data.depth-type lidar --data.camera-type original --data.scene-scale-override 0.3```

### Nvidia Dataset
To run on the Balloon1 scene:
```bash
python run_training.py --work-dir outputs/Balloon1 --init-only data:nvidia --data.data-dir data/nvidia/Balloon1 --data.load-from-cache

python run_training.py --work-dir outputs/Balloon1 data:nvidia --data.data-dir data/nvidia/Balloon1 --data.load-from-cache
```

### DAVIS
To run on the breakdance-flare scene:
```bash
python run_training.py --work-dir outputs/breakdance-flare --init-only data:davis --data.data-dir data/DAVIS --data.seq-name breakdance-flare --data.load-from-cache

python run_training.py --work-dir outputs/breakdance-flare data:davis --data.data-dir data/DAVIS --data.seq-name breakdance-flare --data.load-from-cache
```
For a custom video, use `data:custom --data.data-dir data/custom --data.seq-name <seq>`.

MoMo hyperparameters and ablations can be found in ./flow3d/configs.py.

## Evaluation
After the last epoch,
`metrics_imgs.json` holds PSNR, SSIM and LPIPS on the covisibility masks
and `results/rgb/` the renders.

## Visualization
### Interactive Viewer
```bash
python run_rendering.py --work-dir outputs/teddy --port 8890
```

### Novel-View Videos
```bash
python run_video.py --work-dir outputs/teddy trajectory:arc time:replay
python run_video.py --work-dir outputs/teddy --color-by-bases trajectory:fixed --trajectory.ref-t 0 time:replay
```


### 3D Trajectories
```bash
python render_tracks.py --work-dir outputs/teddy --color-by-bases
```

## Acknowledgement
Our method builds on the code from [Shape of Motion](https://github.com/vye16/shape-of-motion)
and uses [gsplat](https://github.com/nerfstudio-project/gsplat) for rendering. We are thankful to their contributors for open-sourcing their work.
