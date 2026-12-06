"""
MoMo incremental initialization method on tracks.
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
    ts = torch.arange(bases.num_frames, device=means.device)
    return torch.cat([
        torch.einsum("gtij,gj->gti", bases.compute_transforms(ts, coefs[i:i + chunk]),
                     F.pad(means[i:i + chunk], (0, 1), value=1.0))
        for i in range(0, means.shape[0], chunk)])


def track_residual(bases, coefs, means, tracks, center=True):
    """Compute track residual r_g(t) = mu_g(t) - p_g(t)"""
    pred = blend_positions(bases, coefs, means)
    w = tracks.visibles.float() * tracks.confidences
    r = pred - tracks.xyz
    if center:
        r = r - (w[..., None] * r).sum(1, keepdim=True) / w.sum(1, keepdim=True).clamp_min(1e-8)[..., None]
    return r, w, pred - r


def track_error(r, w, mean=False, total=False):
    """Compute track error eps_g = sum_t w |r_t|^2 (Eq. 4)"""
    d = w * r.square().sum(-1)
    return d.sum() if total else d.sum(1) / (w.sum(1).clamp_min(1e-8) if mean else 1)


def basis_scores(weights, r, w):
    """Compute basis error S^(b) = sum_g w_g^(b) eps_g."""
    e = track_error(r, w)
    dom = weights.argmax(1)
    rms = torch.zeros(weights.shape[1], device=r.device)
    for k in range(weights.shape[1]):
        m = dom == k
        if m.any():
            rms[k] = (e[m].sum() / w[m].sum().clamp_min(1e-8)).sqrt()
    return weights.T @ e, rms, dom


def partition(r, w, pca_dim=8, iters=10):
    """Apply PCA and 2-means on tracks to find movers to fit a new basis."""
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
    if len(xp) == 1:
        return fp[0].expand(len(x)).clone()
    i = torch.searchsorted(xp, x).clamp(1, len(xp) - 1)
    x0, x1, f0, f1 = xp[i - 1], xp[i], fp[i - 1], fp[i]
    y = f0 + (f1 - f0) * (x - x0) / (x1 - x0).clamp_min(1e-8)
    return torch.where(x <= xp[0], fp[0], torch.where(x >= xp[-1], fp[-1], y))


def rigid_correction(pred, gt, w, min_weight=5.0):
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
    return rmat_to_cont_6d(dR @ cont_6d_to_rmat(rots_k)), torch.einsum("tij,tj->ti", dR, transls_k) + dt


def pure_positions(rots, transls, means):
    return torch.einsum("tij,gj->gti", cont_6d_to_rmat(rots), means) + transls[None]


def split_logits(logits, k, group, margin, soft=None, share_margin=None):
    """Calculate new logits for Gaussians belonging to the new split basis k+1, based on how well the new basis explains their motion"""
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
    """Save tracks for visualizations"""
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
    """Entry point for running MoMo's initialization."""
    device = Ks.device
    T = tracks_3d.xyz.shape[1]
    refit_opt = "gn_cg" if cfg.refit_opt == "gn" else "adam"

    means_cano = tracks_3d.xyz[:, cano_t]
    dists = torch.norm(means_cano - means_cano.median(dim=0).values, dim=-1)
    tracks_3d = tracks_3d.filter_valid((dists < torch.quantile(dists, 0.95)) & tracks_3d.visibles.any(dim=1))

    bases = MotionBases(IDENTITY_6D.view(1, 1, 6).repeat(1, T, 1) + 1e-3 * torch.randn(1, T, 6), 1e-4 * torch.randn(1, T, 3))
    fg = init_fg_from_tracks_3d(cano_t, tracks_3d, torch.zeros(tracks_3d.xyz.shape[0], 1))
    fg, bases, tracks_3d = fg.to(device), bases.to(device), tracks_3d.to(device)
    if dump_dir:
        os.makedirs(dump_dir, exist_ok=True)
        sub_idx = torch.randperm(fg.num_gaussians, generator=torch.Generator().manual_seed(0))[:2000].sort().values.to(device)
    first, prev = True, None
    while bases.num_bases < cfg.max_bases:

        #Run initialial optim: helper for Adam fitting iterations with L1 tracks (+ auxiliary) losses)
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
