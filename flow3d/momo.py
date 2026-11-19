"""MoMo: incremental motion modelling (Sec. 3.2 of the paper).

The motion bases are grown one at a time on the 3D tracks before photometric training. The first basis is fit to all
tracks. Each later basis is split from an existing one: for the `num_candidates` bases with the largest basis error
S^(b) (Eq. 5), the poorly fit half of the basis' members is divided by its residual pattern (PCA + 2-means) and the
higher-error group (the movers) gets a new basis, initialized as the parent composed with the weighted Procrustes
correction of the movers' residual. The candidate whose movers' error drops most is kept, its members share the
parent's motion coefficient with the new basis by a logistic step, and all bases and coefficients are refit. Growth
stops when the relative drop of the scene's track error E_K (Eq. 7) falls under tau.
"""
import os

import numpy as np
import roma
import torch
import torch.nn.functional as F
from loguru import logger as guru

from flow3d.configs import MoMoConfig
from flow3d.init_utils import init_fg_from_tracks_3d, run_initial_optim
from flow3d.params import IDENTITY_6D, GaussianParams, MotionBases
from flow3d.tensor_dataclass import TrackObservations
from flow3d.transforms import cont_6d_to_rmat, rmat_to_cont_6d, solve_procrustes


def blend_positions(bases, coefs, means, chunk=8192):
    """(G, T, 3) positions of `means` under the blended bases (MotionBases.compute_transforms), chunked."""
    ts = torch.arange(bases.num_frames, device=means.device)
    return torch.cat([
        torch.einsum("gtij,gj->gti", bases.compute_transforms(ts, coefs[i:i + chunk]),
                     F.pad(means[i:i + chunk], (0, 1), value=1.0))
        for i in range(0, means.shape[0], chunk)])


def track_residual(bases, coefs, means, tracks, center=True):
    """Residual r_g(t) = mu_g(t) - p_g(t) of every Gaussian g against its track g, optionally with the reliability-weighted
    temporal mean removed (Eq. 3). Returns (r (G, T, 3), w (G, T) = visibility * confidence, gt (G, T, 3) = pred - r)."""
    pred = blend_positions(bases, coefs, means)
    w = tracks.visibles.float() * tracks.confidences
    r = pred - tracks.xyz
    if center:
        r = r - (w[..., None] * r).sum(1, keepdim=True) / w.sum(1, keepdim=True).clamp_min(1e-8)[..., None]
    return r, w, pred - r


def track_error(r, w, mean=False, total=False):
    """Track error eps_g = sum_t w |r_t|^2 (Eq. 4); `mean` divides by the track's total reliability, `total` sums over tracks."""
    d = w * r.square().sum(-1)
    return d.sum() if total else d.sum(1) / (w.sum(1).clamp_min(1e-8) if mean else 1)


def basis_scores(weights, r, w):
    """Basis error S^(b) = sum_g w_g^(b) eps_g (Eq. 5), the RMS residual over the Gaussians each basis dominates, and the
    dominant basis of every Gaussian."""
    e = track_error(r, w)
    dom = weights.argmax(1)
    rms = torch.zeros(weights.shape[1], device=r.device)
    for k in range(weights.shape[1]):
        m = dom == k
        if m.any():
            rms[k] = (e[m].sum() / w[m].sum().clamp_min(1e-8)).sqrt()
    return weights.T @ e, rms, dom


def partition(r, w, pca_dim=8, iters=10):
    """Divide tracks into two groups by the pattern of their residual: reliability-weighted residuals scaled to unit length,
    projected on their `pca_dim` principal directions (0 = no projection), 2-means seeded by the sign of the first one.
    Returns the bool mask of the movers, the group with the larger mean error (all True if the clustering degenerates)."""
    X = (r * w[..., None]).flatten(1)
    X = X / X.norm(dim=1, keepdim=True).clamp_min(1e-8)
    X = X - X.mean(0)
    q = min(pca_dim if pca_dim > 0 else X.shape[1], *X.shape)
    Z = X @ torch.pca_lowrank(X, q=q, center=False)[2]
    lab = (Z[:, 0] > 0).long()
    for _ in range(iters):
        c = torch.stack([Z[lab == j].mean(0) if (lab == j).any() else Z.mean(0) for j in (0, 1)])
        lab = torch.cdist(Z, c).argmin(1)
    if not ((lab == 0).any() and (lab == 1).any()):
        return torch.ones_like(lab, dtype=torch.bool)
    e = track_error(r, w, mean=True)
    return lab == int(e[lab == 1].mean() > e[lab == 0].mean())


def _interp(x, xp, fp):
    """np.interp in torch: piecewise linear on the sorted sample points xp, constant beyond the ends."""
    if len(xp) == 1:
        return fp[0].expand(len(x)).clone()
    i = torch.searchsorted(xp, x).clamp(1, len(xp) - 1)
    x0, x1, f0, f1 = xp[i - 1], xp[i], fp[i - 1], fp[i]
    y = f0 + (f1 - f0) * (x - x0) / (x1 - x0).clamp_min(1e-8)
    return torch.where(x <= xp[0], fp[0], torch.where(x >= xp[-1], fp[-1], y))


def rigid_correction(pred, gt, w, min_weight=5.0):
    """Per-frame rigid transform (R_t, t_t) with gt_t ~= R_t pred_t + t_t over a group of trajectories (weighted Procrustes);
    frames with less than `min_weight` visible weight are interpolated (rotation vector / translation)."""
    T = pred.shape[1]
    R = torch.eye(3, device=pred.device).repeat(T, 1, 1)
    t = torch.zeros(T, 3, device=pred.device)
    ok = w.sum(0) >= min_weight
    for f in ok.nonzero().flatten().tolist():
        (R[f], t[f], _), _ = solve_procrustes(pred[:, f], gt[:, f], weights=w[:, f], enforce_se3=True, rot_type="mat")
    if ok.any() and not ok.all():
        x = torch.arange(T, device=pred.device, dtype=torch.float32)
        fill = lambda v: torch.stack([_interp(x, x[ok], v[ok, d]) for d in range(3)], -1)
        R, t = roma.rotvec_to_rotmat(fill(roma.rotmat_to_rotvec(R))), fill(t)
    return R, t


def informed_clone(rots_k, transls_k, dR, dt):
    """Compose the parent basis ((T, 6), (T, 3)) with a correction: R' = dR R, t' = dR t + dt."""
    return rmat_to_cont_6d(dR @ cont_6d_to_rmat(rots_k)), torch.einsum("tij,tj->ti", dR, transls_k) + dt


def pure_positions(rots, transls, means):
    """(n, T, 3) trajectories of `means` under one basis alone ((T, 6), (T, 3))."""
    return torch.einsum("tij,gj->gti", cont_6d_to_rmat(rots), means) + transls[None]


def split_logits(logits, k, group, margin, soft=None, share_margin=None):
    """In place on the motion-coefficient logits (G, K); returns the logit column (G, 1) of the new basis. Members of `group`
    move their k-th logit onto the new column, everyone else gets an inert entry there (parent logit - `margin`), so the
    blend is unchanged while the new basis equals its parent. `soft` = (member indices, s): logistic sharing instead of
    the move -- new:parent weight ratio e^s, the pair keeps the parent's weight. `share_margin` m: members of `group` keep
    their logits and the new column takes e^m / (1 + e^m) of their whole blend (88 % at m = 2; ablation)."""
    col = logits[:, k:k + 1].clone()
    inert = col - margin
    g = group[:, None]
    logits[:, k:k + 1] = torch.where(g, inert, col)
    new = torch.where(g, col, inert)
    if share_margin is not None:
        logits[:, k:k + 1] = col
        return torch.where(g, torch.logsumexp(logits, 1, keepdim=True) + share_margin, inert)
    if soft is not None:
        idx, s = soft
        new[idx, 0] = col[idx, 0] + F.logsigmoid(s)
        logits[idx, k] = col[idx, 0] + F.logsigmoid(-s)
    return new


def plan_split(bases, weights, means, r, w, gt, pca_dim=8, min_group=50, min_frac=0.02, clip_q=0.9, n_cand=3, soft_tau=0.5):
    """Plan the next split. `weights` (G, K) blend weights, `means` (G, 3), `r` / `w` / `gt` (G, T, *) the centred residual,
    reliability and target trajectories. Track errors are clipped at their `clip_q` quantile before the basis errors, so a
    few bad tracks cannot decide which basis looks worst. Each of the `n_cand` bases with the largest basis error is
    planned: its poorly fit members (error at least the median) are partitioned, the movers get a Procrustes-informed
    clone, and the candidate with the largest drop of the movers' error (Eq. 6) wins. A group needs at least
    max(min_group, min_frac * G) movers and stayers. The members' logistic sharing uses s = (error under the parent alone -
    error under the clone alone) / (soft_tau * median |difference|).
    Returns None or a dict: k, mover / members (indices), new_rots (1, T, 6), new_transls (1, T, 3), soft, rms, e_before,
    e_after, n_members."""
    _, rms, dom = basis_scores(weights, r, w)
    e_tot = track_error(r, w)
    S = weights.T @ e_tot.clamp(max=torch.quantile(e_tot, clip_q))
    e = track_error(r, w, mean=True)
    n_min = max(min_group, int(min_frac * len(r)))
    best = None
    for k in S.argsort(descending=True).tolist()[:n_cand]:
        loc = (dom == k).nonzero().flatten()
        if len(loc) < 2 * n_min:
            continue
        cand = loc[e[loc] >= e[loc].median()]
        mover = cand[partition(r[cand], w[cand], pca_dim)]
        if not n_min <= len(mover) <= len(loc) - n_min:
            mover = loc[e[loc].topk(len(loc) // 2).indices]
        rots0, transls0 = bases.params["rots"][k].detach(), bases.params["transls"][k].detach()
        e_before = e_tot[mover].sum()
        pred = gt[mover] + r[mover]
        dR, dt = rigid_correction(pred, gt[mover], w[mover])
        rots, transls = informed_clone(rots0, transls0, dR, dt)
        e_after = track_error(torch.einsum("tij,gtj->gti", dR, pred) + dt - gt[mover], w[mover], total=True)
        m = means[loc]
        de = track_error(pure_positions(rots0, transls0, m) - gt[loc], w[loc]) - track_error(pure_positions(rots, transls, m) - gt[loc], w[loc])
        soft = (loc, de / (soft_tau * de.abs().median()).clamp_min(1e-8))
        gain = (e_before - e_after).item()
        if best is None or gain > best["gain"]:
            best = dict(k=k, mover=mover, members=loc, new_rots=rots[None], new_transls=transls[None], soft=soft, rms=rms,
                        e_before=e_before.item(), e_after=e_after.item(), gain=gain, n_members=len(loc))
    return best


def dump_stage(path, bases, coefs, means, tracks, sub_idx):
    """Save one growth stage for scripts/plot_split_stages.py: predicted 3D trajectories of a fixed track subset `sub_idx`,
    their targets, visibility and blend weights, the dominant basis of every track and the per-basis RMS residual."""
    with torch.no_grad():
        r, w, _ = track_residual(bases, coefs, means, tracks, center=False)
        _, rms, dom = basis_scores(coefs, r, w)
        e = ((w * r.square().sum(-1)).sum(1) / w.sum(1).clamp_min(1e-8)).sqrt()
        pred = blend_positions(bases, coefs[sub_idx], means[sub_idx])
    np.savez_compressed(path, K=bases.num_bases, sub_idx=sub_idx.cpu().numpy(), pred=pred.cpu().numpy().astype("float32"),
                        gt=tracks.xyz[sub_idx].cpu().numpy().astype("float32"), vis=tracks.visibles[sub_idx].cpu().numpy(),
                        dom=dom.cpu().numpy().astype("int16"), coefs=coefs[sub_idx].detach().cpu().numpy().astype("float16"),
                        track_rms=e.cpu().numpy().astype("float32"), basis_rms=rms.cpu().numpy(), global_rms=float((e.square().mean()).sqrt()))


def init_motion_params_momo(
    tracks_3d: TrackObservations,
    cano_t: int,
    Ks: torch.Tensor,
    w2cs: torch.Tensor,
    cfg: MoMoConfig,
    dump_dir: str | None = None,
    margin: float = 8.0,
    min_group: int = 50,
) -> tuple[MotionBases, GaussianParams, TrackObservations]:
    """Grow the motion bases on the 3D tracks. Returns the bases, the foreground Gaussians (one per filtered track, with
    their motion coefficients) and the filtered tracks, all on the device of Ks. The final 1000-iteration polish is run by
    the caller."""
    device = Ks.device
    T = tracks_3d.xyz.shape[1]
    refit_opt = "gn_cg" if cfg.refit_opt == "gn" else "adam"
    # Same outlier filter as SoM's initialization: drop far-away and never-visible tracks.
    means_cano = tracks_3d.xyz[:, cano_t]
    dists = torch.norm(means_cano - means_cano.median(dim=0).values, dim=-1)
    tracks_3d = tracks_3d.filter_valid((dists < torch.quantile(dists, 0.95)) & tracks_3d.visibles.any(dim=1))
    # The first basis starts at the identity with a small random perturbation.
    bases = MotionBases(IDENTITY_6D.view(1, 1, 6).repeat(1, T, 1) + 1e-3 * torch.randn(1, T, 6), 1e-4 * torch.randn(1, T, 3))
    fg = init_fg_from_tracks_3d(cano_t, tracks_3d, torch.zeros(tracks_3d.xyz.shape[0], 1))
    fg, bases, tracks_3d = fg.to(device), bases.to(device), tracks_3d.to(device)
    if dump_dir:
        os.makedirs(dump_dir, exist_ok=True)
        sub_idx = torch.randperm(fg.num_gaussians, generator=torch.Generator().manual_seed(0))[:2000].sort().values.to(device)
    first, prev = True, None
    while bases.num_bases < cfg.max_bases:
        e2 = run_initial_optim(fg, bases, tracks_3d, Ks, w2cs, num_iters=cfg.refit_iters, opt=refit_opt)
        if cfg.tau > 0 and not first and 1 - e2 / prev < cfg.tau:
            guru.info(f"[momo] stopping at K={bases.num_bases}: 1 - E_K / E_(K-1) = {1 - e2 / prev:.4f} < tau = {cfg.tau}")
            break
        first, prev = False, e2
        if dump_dir:
            dump_stage(f"{dump_dir}/K{bases.num_bases:02d}.npz", bases, fg.get_coefs(), fg.params["means"], tracks_3d, sub_idx)
        with torch.no_grad():
            weights, means = fg.get_coefs(), fg.params["means"]
            r, w, gt = track_residual(bases, weights, means, tracks_3d)
            plan = plan_split(bases, weights, means, r, w, gt, pca_dim=cfg.pca_dim, min_group=min_group, n_cand=cfg.num_candidates)
        if plan is None:
            guru.info(f"[momo] stopping at K={bases.num_bases}: no basis has enough members to split")
            break
        group = torch.zeros(fg.num_gaussians, dtype=torch.bool, device=device)
        group[plan["mover"]] = True
        new_col = split_logits(fg.params["motion_coefs"].data, plan["k"], group, margin,
                               soft=plan["soft"] if cfg.logistic_sharing else None,
                               share_margin=None if cfg.logistic_sharing else 2.0)
        if cfg.procrustes_clone:
            bases.append_basis(plan["new_rots"], plan["new_transls"])
        else:
            bases.append_basis(*[(p := bases.params[n][plan["k"]].detach()[None]) + s * torch.randn_like(p)
                                 for n, s in (("rots", 1e-3), ("transls", 1e-4))])
        fg.expand_coefs(new_col)
        guru.info(f"[momo] K={bases.num_bases}: split basis {plan['k']} (RMS {plan['rms'][plan['k']]:.4f}, {plan['n_members']} "
                  f"members) -> {len(plan['mover'])} movers; their error {plan['e_before']:.4f} -> {plan['e_after']:.4f}")
    if dump_dir:
        dump_stage(f"{dump_dir}/K{bases.num_bases:02d}_split.npz", bases, fg.get_coefs(), fg.params["means"], tracks_3d, sub_idx)
    return bases, fg, tracks_3d
