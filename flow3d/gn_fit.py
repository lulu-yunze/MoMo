"""Gauss-Newton fits for MoMo's refits (ablation of Table 3, --momo.refit-opt gn): minimise run_initial_optim's objective (SoM's
track objective, flow3d/init_utils.py) with damped Gauss-Newton steps (Levenberg-Marquardt) instead of Adam. The L1 and unsquared-norm terms become least squares at the current iterate by IRLS weights
(c|r| -> c r^2 / 2|r_k|, the majoriser that touches at r_k), the squared ray term is least squares already, and the concave sparsity
term enters only the gradient. Step: (J^T W J + mu D) d = -g, g = exact gradient, D = per-group mean diagonal of J^T W J (Hutchinson);
mu shrinks after a step that lowers the loss and grows after one that does not (the step is then re-solved).
Solvers: direct = J^T W J materialised by n Jacobian-vector products and solved by torch.linalg.solve (dense n x n: small problems
only, GN["max_direct"]); cg = matrix-free preconditioned conjugate gradients on J^T (W (J v)) (torch.func.jvp + vjp)."""
import time

import torch
import torch.nn.functional as F
from loguru import logger as guru

from flow3d.transforms import cont_6d_to_rmat

GN = dict(iters=20, cg_iters=50, damping=1e-3, max_direct=30000, chunk=64)  # run_training sets iters / cg_iters (--momo.gn-*)


def _q95(e):  # loss_utils.masked_l1_loss's trimming threshold (torch.quantile, sorted interpolation above 16M elements)
    e = e.reshape(-1)
    if e.numel() < 16_000_000:
        return torch.quantile(e, 0.95)
    s, f = e.sort().values, 0.95 * e.numel()
    return s[int(f)] + (s[int(f) + 1] - s[int(f)]) * (f - int(f))


def terms(p, d, lam, Q=None):
    """p: rots (K,T,6), transls (K,T,3), motion_coefs (G,K), means (G,3); d: data (gn_fit). Returns the loss terms
    [(residual, coefficient, kind)] (l1: sum c|r|, norm: sum c||r|| over the last dim, sq: sum c r^2), the sparsity loss and Q."""
    w = d["act"](p["motion_coefs"])
    pos = torch.einsum("gtij,gj->gti", cont_6d_to_rmat(torch.einsum("gk,ktd->gtd", w, p["rots"])), p["means"]) \
        + torch.einsum("gk,ktd->gtd", w, p["transls"])  # (G, T, 3) = MotionBases.compute_transforms applied to the means
    G, T, K = pos.shape[0], pos.shape[1], w.shape[1]
    cam = torch.einsum("tij,gtj->gti", d["w2cs"][:, :3, :3], pos) + d["w2cs"][:, :3, 3]
    uv = torch.einsum("tij,gtj->gti", d["Ks"], cam)
    r2 = uv[..., :2] / uv[..., 2:].clamp(min=1e-5) - d["gt_2d"]
    if Q is None:
        with torch.no_grad():
            e = r2.abs().mean(-1)
            Q = (e < _q95(e)).float()
    m2 = d["m2"] * Q
    acc = lambda x: 2 * x[:, 1:-1] - x[:, :-2] - x[:, 2:]
    pn, pc, pp = pos[:, d["tc"] - 1], pos[:, d["tc"]], pos[:, d["tc"] + 1]
    ray = F.normalize(pc - d["centres"], p=2.0, dim=-1)
    ws = w / w.sum(-1, keepdim=True).abs().clamp_min(1e-8)
    return ([(pos - d["xyz"], d["c3"], "l1"), (r2, 0.5 / d["f"] * m2[..., None] / (2 * m2.sum() + 1e-8), "l1"),
             (acc(p["rots"]), lam / (K * (T - 2)), "norm"), (acc(p["transls"]), 2 * lam / (K * (T - 2)), "norm"),
             (acc(pos), 0.5 * lam / (G * (T - 2)), "norm"),
             (((pc - pn) * ray).sum(-1), 0.1 / (G * T), "sq"), (((pp - pc) * ray).sum(-1), 0.1 / (G * T), "sq")],
            0.01 * (1 - (ws ** 2).sum(-1).mean()), Q)


def _value(r, c, kind):
    return (c * (r.abs() if kind == "l1" else r.norm(dim=-1) if kind == "norm" else r ** 2)).sum()


def objective(p, d, lam, Q=None):  # run_initial_optim's loss (up to its 1e-8 guards) and its terms, as in its history rows
    ts, sparse, Q = terms(p, d, lam, Q)
    v = [_value(*t) for t in ts]
    return sum(v) + sparse, [v[0], v[1], sparse, v[2] + v[3], v[4], v[5] + v[6]], Q


def _irls(r, c, kind):  # weights W of the quadratic model 1/2 W r^2 (same value gradient at r)
    if kind == "sq":
        return 2 * c * torch.ones_like(r)
    a = r.abs() if kind == "l1" else r.norm(dim=-1, keepdim=True)
    return c / (a + 1e-3 * a.mean() + 1e-12)  # broadcasts against r (norm: one weight per row)


def _pcg(Av, b, M, iters, tol=1e-3):
    x, r = torch.zeros_like(b), b.clone()
    z = r / M
    q, rz = z.clone(), r @ z
    for _ in range(iters):
        Aq = Av(q)
        a = rz / (q @ Aq)
        x, r = x + a * q, r - a * Aq
        if r.norm() < tol * b.norm():
            break
        z = r / M
        rz, rz0 = r @ z, rz
        q = z + rz / rz0 * q
    return x


def setup(fg, bases, tracks_3d, Ks, w2cs, gt_2d):  # (data dict of terms(), current parameters); gt_2d = run_initial_optim's
    om, T = (tracks_3d.visibles.float() * tracks_3d.confidences)[..., None], bases.num_frames
    d = dict(act=fg.motion_coef_activation, xyz=tracks_3d.xyz, c3=om / (3 * om.sum() + 1e-8), gt_2d=gt_2d, Ks=Ks, w2cs=w2cs, f=Ks[0, 0, 0],
             m2=tracks_3d.invisibles.float() * tracks_3d.confidences, tc=torch.clamp(torch.arange(T, device=Ks.device), 1, T - 2),
             centres=torch.linalg.inv(w2cs)[:, :3, 3])
    return d, {k: m.params[k].detach().clone() for m, ks in ((bases, ("rots", "transls")), (fg, ("motion_coefs", "means"))) for k in ks}


def gn_fit(fg, bases, tracks_3d, Ks, w2cs, gt_2d, num_iters, w_smooth, solver="cg", optimize_means=True, history=None):
    """In place on fg / bases: GN["iters"] damped Gauss-Newton steps on run_initial_optim's objective; the smoothness weight follows
    run_initial_optim's schedule over num_iters (w_smooth(i)), mapped onto the GN iterations."""
    assert solver in ("direct", "cg") and "motion_coefs" in fg.params
    names = ["rots", "transls", "motion_coefs"] + ["means"] * optimize_means
    d, p0 = setup(fg, bases, tracks_3d, Ks, w2cs, gt_2d)
    shapes, sizes = [p0[n].shape for n in names], [p0[n].numel() for n in names]
    unflat = lambda x: {**p0, **{n: v.view(s) for n, v, s in zip(names, x.split(sizes), shapes)}}
    x, n = torch.cat([p0[k].reshape(-1) for k in names]), sum(sizes)
    if solver == "direct" and n > GN["max_direct"]:
        raise RuntimeError(f"gn_direct: {n} parameters -> a dense {n} x {n} system ({4 * n * n / 1e9:.0f} GB); use gn_cg")
    mu, t0, grp = GN["damping"], time.time(), torch.repeat_interleave(torch.arange(len(sizes), device=x.device), torch.tensor(sizes, device=x.device))
    for i in range(GN["iters"]):
        lam = w_smooth(i * num_iters / GN["iters"])
        xg = x.detach().requires_grad_(True)
        loss, parts, Q = objective(unflat(xg), d, lam)
        g = torch.autograd.grad(loss, xg)[0]
        if history is not None:
            history.append([loss.item()] + [v.item() for v in parts])
        Ws = [_irls(r, c, k).sqrt() for r, c, k in terms(unflat(x), d, lam, Q)[0]]
        res = lambda y: torch.cat([(s * r).reshape(-1) for s, (r, _, _) in zip(Ws, terms(unflat(y), d, lam, Q)[0])])
        _, vjp = torch.func.vjp(res, x)
        ggn = lambda v: vjp(torch.func.jvp(res, (x,), (v,))[1])[0]
        D = torch.zeros(n, device=x.device)  # per-group mean diagonal of J^T W J, 2 Rademacher probes per group (no torch.no_grad:
        # nothing here requires grad, and the torch.func transforms must not run under an outer mode)
        for k in range(len(sizes)):
            for _ in range(2):
                z = (torch.randint(0, 2, (n,), device=x.device) * 2.0 - 1) * (grp == k)
                D += (grp == k) * (z * ggn(z)).sum() / (2 * sizes[k])
        D = D.clamp_min(1e-12 * D.max())
        if solver == "direct":
            A = torch.zeros(n, n, device=x.device)
            for s in range(0, n, GN["chunk"]):
                E = F.one_hot(torch.arange(s, min(s + GN["chunk"], n), device=x.device), n).float()
                A[s:s + len(E)] = torch.func.vmap(ggn)(E)
            A = (A + A.T) / 2
        for _ in range(8):  # Levenberg-Marquardt: re-solve with a larger mu until the loss decreases
            dx = (torch.linalg.solve(A + torch.diag(mu * D), -g) if solver == "direct"
                  else _pcg(lambda v: ggn(v) + mu * D * v, -g, (1 + mu) * D, GN["cg_iters"]))
            new = objective(unflat(x + dx), d, lam)[0]
            if new < loss:
                x, mu = x + dx, max(mu / 3, 1e-8)
                break
            mu *= 4
        guru.info(f"[gn-{solver}] it {i}: loss {loss.item():.5f} -> {new.item():.5f}, mu {mu:.1e}, {time.time() - t0:.0f} s")
    for k, v in unflat(x).items():
        if k in names:
            (bases if k in ("rots", "transls") else fg).params[k].data.copy_(v)
