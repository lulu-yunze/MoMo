from dataclasses import dataclass
from typing import Literal


@dataclass
class FGLRConfig:
    means: float = 1.6e-4
    opacities: float = 1e-2
    scales: float = 5e-3
    quats: float = 1e-3
    colors: float = 1e-2
    motion_coefs: float = 1e-2


@dataclass
class BGLRConfig:
    means: float = 1.6e-4
    opacities: float = 5e-2
    scales: float = 5e-3
    quats: float = 1e-3
    colors: float = 1e-2


@dataclass
class MotionLRConfig:
    rots: float = 1.6e-4
    transls: float = 1.6e-4


@dataclass
class SceneLRConfig:
    fg: FGLRConfig
    bg: BGLRConfig
    motion_bases: MotionLRConfig


@dataclass
class LossesConfig:
    w_rgb: float = 1.0
    w_depth_reg: float = 0.5
    w_depth_const: float = 0.1
    w_depth_grad: float = 1
    w_track: float = 2.0
    w_mask: float = 1.0
    w_smooth_bases: float = 0.1
    w_smooth_tracks: float = 2.0
    w_scale_var: float = 0.01
    w_z_accel: float = 1.0


@dataclass
class OptimizerConfig:
    max_steps: int = 10000
    ## Adaptive gaussian control
    warmup_steps: int = 1000
    control_every: int = 100
    reset_opacity_every_n_controls: int = 30
    stop_control_by_screen_steps: int = 4000
    stop_control_steps: int = 4000
    ### Densify.
    densify_xys_grad_threshold: float = 0.0002
    densify_scale_threshold: float = 0.01
    densify_screen_threshold: float = 0.05
    stop_densify_steps: int = 15000
    ### Cull.
    cull_opacity_threshold: float = 0.1
    cull_scale_threshold: float = 0.5
    cull_screen_threshold: float = 0.15


@dataclass
class MoMoConfig:
    """MoMo's incremental motion modelling (Sec. 3.2 of the paper), run on the 3D tracks before photometric training.

    The defaults are the method of the paper. The fields marked "ablation" reproduce Tables 2 and 3."""

    tau: float = 0.05
    """Stopping cutoff tau (Table 2): growth stops at the first added basis whose refit lowers the scene's track error E_K (Eq. 7) by less than this fraction (1 - E_K / E_{K-1} < tau). 0 disables the rule, so exactly `max_bases` are grown."""
    max_bases: int = 20
    """Cap on the number of bases. With tau = 0 this is the fixed number of bases."""
    pca_dim: int = 8
    """Ablation "2-means without PCA" (Table 3): number of PCA directions D of the residual patterns; 0 runs 2-means on the full patterns."""
    procrustes_clone: bool = True
    """Ablation "No Procrustes" (Table 3): False starts the new basis as a copy of its parent (plus small noise) instead of the parent composed with the Procrustes correction of the movers."""
    logistic_sharing: bool = True
    """Ablation "No logistic sharing of weights" (Table 3): False gives the movers' new basis 88 % of their blend weight instead of the logistic split of the parent's coefficient."""
    refit_opt: Literal["adam", "gn"] = "adam"
    """Ablation "Gauss-Newton refits instead of Adam" (Table 3): optimizer of the refits after every split and of the final polish. "gn" = damped Gauss-Newton with matrix-free conjugate gradients (flow3d/gn_fit.py)."""
    num_candidates: int = 3
    """Bases planned per split (the ones with the largest basis error S^(b)); the candidate with the largest gain wins."""
    refit_iters: int = 200
    """Adam iterations of the refit after every split."""
    polish_lr: float = 0.1
    """Learning-rate scale of the final 1000-iteration polish."""
    gn_iters: int = 20
    """Gauss-Newton steps per fit (refit_opt = "gn")."""
    gn_cg_iters: int = 50
    """Conjugate-gradient iterations per Gauss-Newton step (refit_opt = "gn")."""
    dump_stages: bool = False
    """Save every growth stage to <work_dir>/init_split/ for scripts/plot_split_stages.py."""
