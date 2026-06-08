"""
DDBM 2D toy reimplementation (VE schedule).

A study-oriented port of the core of upstream ddbm/karras_diffusion.py to 2D.
Instead of an image (64x64 UNet) we use a 2D point distribution + a small MLP,
so the same equations can be verified visually and trained in seconds.

Correspondence (see study/notes/01_bridge_math_and_sampler.md):
  - bridge_sample_ve   <-> KarrasDenoiser.training_bridge_losses.bridge_sample (ve branch)
  - bridge_scalings_ve <-> KarrasDenoiser.get_bridge_scalings (ve branch)
  - weightings_ve      <-> KarrasDenoiser.get_weightings  (bridge_karras, ve)
  - denoise            <-> KarrasDenoiser.denoise
  - to_d_ve            <-> karras_diffusion.to_d  (ve)
  - sample_heun_ve     <-> karras_diffusion.sample_heun (ve, with churn)

Core idea: learn a diffusion bridge connecting two endpoints, x0 (target
distribution) and xT (source distribution). The marginal is pinned at both ends:
x0 at t=0 and xT at t=sigma_max. Standard diffusion has xT = pure Gaussian noise;
a bridge allows xT to be an arbitrary distribution.
"""

import argparse
import math
import os

import numpy as np
import torch as th
import torch.nn as nn
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


# ---------------------------------------------------------------------------
# 0. Data: a paired 2D translation task.
#    x0 = two-moons (target),  xT = g(x0) + blur (source).
#    g is a fixed rotation+scale, so each xT is paired with a specific x0
#    (paired coupling) -- we test whether the bridge learns source->target
#    transport while preserving the pairing, not just unconditional generation.
# ---------------------------------------------------------------------------
def two_moons(n, noise=0.08, rng=None):
    rng = rng or np.random
    n_a = n // 2
    n_b = n - n_a
    t_a = np.pi * rng.rand(n_a)
    moon_a = np.stack([np.cos(t_a), np.sin(t_a)], axis=1)
    t_b = np.pi * rng.rand(n_b)
    moon_b = np.stack([1 - np.cos(t_b), 1 - np.sin(t_b) - 0.5], axis=1)
    x = np.concatenate([moon_a, moon_b], axis=0)
    label = np.concatenate([np.zeros(n_a), np.ones(n_b)])
    x = x + noise * rng.randn(*x.shape)
    # center + normalize scale (easier to match sigma_data)
    x = (x - np.array([0.5, 0.0])) / 1.2
    return x.astype(np.float32), label.astype(np.int64)


def source_transform(x0, blur=0.10, rng=None):
    """Fixed map g: rotate 90deg + scale + translate, plus mild blur noise."""
    rng = rng or np.random
    theta = np.pi / 2
    R = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]], dtype=np.float32)
    xT = x0 @ R.T * 0.9 + np.array([1.5, -0.3], dtype=np.float32)
    xT = xT + blur * rng.randn(*xT.shape).astype(np.float32)
    return xT.astype(np.float32)


def make_dataset(n, seed=0):
    rng = np.random.RandomState(seed)
    x0, label = two_moons(n, rng=rng)
    xT = source_transform(x0, rng=rng)
    return th.from_numpy(x0), th.from_numpy(xT), th.from_numpy(label)


# ---------------------------------------------------------------------------
# 1. VE bridge equations (upstream ve branch verbatim, cov_xy=0, c=1)
# ---------------------------------------------------------------------------
class VEBridge:
    def __init__(self, sigma_data=0.5, sigma_max=80.0, sigma_min=0.002, cov_xy=0.0):
        self.sigma_data = sigma_data
        self.sigma_data_end = sigma_data
        self.sigma_max = sigma_max
        self.sigma_min = sigma_min
        self.cov_xy = cov_xy
        self.c = 1.0

    def _A(self, sigma):
        sd, se, sm, cxy, c = self.sigma_data, self.sigma_data_end, self.sigma_max, self.cov_xy, self.c
        return (
            sigma**4 / sm**4 * se**2
            + (1 - sigma**2 / sm**2) ** 2 * sd**2
            + 2 * sigma**2 / sm**2 * (1 - sigma**2 / sm**2) * cxy
            + c**2 * sigma**2 * (1 - sigma**2 / sm**2)
        )

    def bridge_scalings(self, sigma):
        """c_skip, c_out, c_in: input/output preconditioning (bridge version of Karras 2022)."""
        sd, se, sm, cxy, c = self.sigma_data, self.sigma_data_end, self.sigma_max, self.cov_xy, self.c
        A = self._A(sigma)
        c_in = 1 / A**0.5
        c_skip = ((1 - sigma**2 / sm**2) * sd**2 + sigma**2 / sm**2 * cxy) / A
        c_out = (
            (sigma / sm) ** 4 * (se**2 * sd**2 - cxy**2) + sd**2 * c**2 * sigma**2 * (1 - sigma**2 / sm**2)
        ) ** 0.5 * c_in
        return c_skip, c_out, c_in

    def weightings(self, sigma):
        """bridge_karras (ve) loss weighting."""
        sd, se, sm, cxy, c = self.sigma_data, self.sigma_data_end, self.sigma_max, self.cov_xy, self.c
        A = self._A(sigma)
        denom = (sigma / sm) ** 4 * (se**2 * sd**2 - cxy**2) + sd**2 * c**2 * sigma**2 * (1 - sigma**2 / sm**2)
        return A / denom

    def bridge_sample(self, x0, xT, sigma, noise):
        """Sample the bridge marginal at t=sigma (ve).
        mu_t = (s^2/sm^2) xT + (1 - s^2/sm^2) x0,  std_t = s sqrt(1 - s^2/sm^2)."""
        sm = self.sigma_max
        s = sigma
        mu_t = s**2 / sm**2 * xT + (1 - s**2 / sm**2) * x0
        std_t = s * th.sqrt(th.clamp(1 - s**2 / sm**2, min=0.0))
        return mu_t + std_t * noise


# ---------------------------------------------------------------------------
# 2. Model: conditional MLP denoiser, conditioned on xT (source) and on
#    Fourier features of log-sigma.
# ---------------------------------------------------------------------------
class FourierTime(nn.Module):
    def __init__(self, dim=64, scale=4.0):
        super().__init__()
        self.register_buffer("freqs", th.randn(dim // 2) * scale)

    def forward(self, t):  # t: (B,) log-sigma scalar
        ang = t[:, None] * self.freqs[None, :] * 2 * math.pi
        return th.cat([ang.sin(), ang.cos()], dim=-1)


class Denoiser(nn.Module):
    def __init__(self, data_dim=2, hidden=256, t_dim=64):
        super().__init__()
        self.time = FourierTime(t_dim)
        in_dim = data_dim + t_dim + data_dim  # c_in*x_t , time emb , xT
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU(),
            nn.Linear(hidden, data_dim),
        )

    def forward(self, x_in, log_sigma, xT):
        h = th.cat([x_in, self.time(log_sigma), xT], dim=-1)
        return self.net(h)


def denoise(model, bridge, x_t, sigma, xT):
    """Mirrors KarrasDenoiser.denoise. denoised = c_out F + c_skip x_t."""
    c_skip, c_out, c_in = bridge.bridge_scalings(sigma)
    c_skip, c_out, c_in = c_skip[:, None], c_out[:, None], c_in[:, None]
    rescaled_t = 0.25 * th.log(sigma + 1e-44)  # upstream: 1000*0.25*log(sigma); drop 1000 for the MLP
    F = model(c_in * x_t, rescaled_t, xT)
    return c_out * F + c_skip * x_t


# ---------------------------------------------------------------------------
# 3. Sampler: Karras sigma schedule + Heun (+ stochastic churn), as upstream.
# ---------------------------------------------------------------------------
def get_sigmas_karras(n, sigma_min, sigma_max, rho=7.0, device="cpu"):
    ramp = th.linspace(0, 1, n)
    min_inv_rho = sigma_min ** (1 / rho)
    max_inv_rho = sigma_max ** (1 / rho)
    sigmas = (max_inv_rho + ramp * (min_inv_rho - max_inv_rho)) ** rho
    return th.cat([sigmas, sigmas.new_zeros(1)]).to(device)


def to_d_ve(x, sigma, denoised, x_T, sigma_max, w=1.0, stochastic=False):
    """Denoiser output -> probability-flow ODE (or SDE) drift. Mirrors upstream to_d.
    grad_pxtlx0: score toward the data,  grad_pxTlxt: drift toward the endpoint xT."""
    grad_pxtlx0 = (denoised - x) / sigma**2
    grad_pxTlxt = (x_T - x) / (sigma_max**2 - sigma**2)
    gt2 = 2 * sigma
    coef = 1.0 if stochastic else 0.5
    endpoint = 0.0 if stochastic else 1.0
    d = -coef * gt2 * (grad_pxtlx0 - w * grad_pxTlxt * endpoint)
    if stochastic:
        return d, gt2
    return d


@th.no_grad()
def sample_heun_ve(model, bridge, xT, steps=40, rho=7.0, churn_step_ratio=0.0, w=1.0, record_path=False):
    device = xT.device
    sm = bridge.sigma_max
    sigmas = get_sigmas_karras(steps, bridge.sigma_min, sm - 1e-4, rho, device=device)
    x = xT.clone()
    s_in = x.new_ones(x.shape[0])
    path = [x.clone().cpu()] if record_path else None

    def dn(xx, sig):
        return th.clamp(denoise(model, bridge, xx, sig * s_in, xT), -3, 3)

    for i in range(len(sigmas) - 1):
        if churn_step_ratio > 0:
            sigma_hat = (sigmas[i + 1] - sigmas[i]) * churn_step_ratio + sigmas[i]
            denoised = dn(x, sigmas[i])
            d1, gt2 = to_d_ve(x, sigmas[i], denoised, xT, sm, w=w, stochastic=True)
            dt = sigma_hat - sigmas[i]
            x = x + d1 * dt + th.randn_like(x) * (dt.abs() ** 0.5) * gt2.sqrt()
            if record_path:
                path.append(x.clone().cpu())
        else:
            sigma_hat = sigmas[i]

        denoised = dn(x, sigma_hat)
        d = to_d_ve(x, sigma_hat, denoised, xT, sm, w=w)
        dt = sigmas[i + 1] - sigma_hat
        if sigmas[i + 1] == 0:
            x = x + d * dt
        else:
            x2 = x + d * dt
            d2 = to_d_ve(x2, sigmas[i + 1], dn(x2, sigmas[i + 1]), xT, sm, w=w)
            x = x + (d + d2) / 2 * dt
        if record_path:
            path.append(x.clone().cpu())
    return x, path


# ---------------------------------------------------------------------------
# 4. Training + evaluation / figures
# ---------------------------------------------------------------------------
def train(model, bridge, x0, xT, steps, bs, lr, device):
    model.train()
    opt = th.optim.Adam(model.parameters(), lr=lr)
    n = x0.shape[0]
    hist = []
    for it in range(steps):
        idx = th.randint(0, n, (bs,), device=device)
        b0, bT = x0[idx], xT[idx]
        sigma = th.rand(bs, device=device) * (bridge.sigma_max - bridge.sigma_min) + bridge.sigma_min
        noise = th.randn_like(b0)
        x_t = bridge.bridge_sample(b0, bT, sigma[:, None], noise)
        denoised = denoise(model, bridge, x_t, sigma, bT)
        w = bridge.weightings(sigma)[:, None]
        loss = (w * (denoised - b0) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        hist.append(loss.item())
        if (it + 1) % max(1, steps // 10) == 0:
            print(f"  step {it+1:5d}/{steps}  loss {np.mean(hist[-200:]):.4f}")
    return hist


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=6000)
    p.add_argument("--bs", type=int, default=512)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--n_data", type=int, default=4000)
    p.add_argument("--sigma_max", type=float, default=80.0)
    p.add_argument("--sigma_data", type=float, default=0.5)
    p.add_argument("--sample_steps", type=int, default=40)
    p.add_argument("--outdir", type=str, default=os.path.join(os.path.dirname(__file__), "..", "figures"))
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    th.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = "cuda" if th.cuda.is_available() else "cpu"
    os.makedirs(args.outdir, exist_ok=True)
    print(f"device={device}")

    x0, xT, label = make_dataset(args.n_data, seed=args.seed)
    x0, xT, label = x0.to(device), xT.to(device), label.to(device)
    bridge = VEBridge(sigma_data=args.sigma_data, sigma_max=args.sigma_max)

    # --- Fig 1: dataset (source xT vs target x0) ---
    lab = label.cpu().numpy()
    fig, ax = plt.subplots(1, 2, figsize=(9, 4.2))
    for a, (pts, ttl) in zip(ax, [(x0, "target  x0  (two moons)"), (xT, "source  xT  (rotated + blurred)")]):
        pc = pts.cpu().numpy()
        a.scatter(pc[lab == 0, 0], pc[lab == 0, 1], s=5, c="#3b6fb0", alpha=0.6)
        a.scatter(pc[lab == 1, 0], pc[lab == 1, 1], s=5, c="#c25a3c", alpha=0.6)
        a.set_title(ttl); a.set_aspect("equal"); a.grid(alpha=0.2)
    fig.suptitle("Fig 1. Paired translation task: xT -> x0")
    fig.tight_layout(); fig.savefig(os.path.join(args.outdir, "fig1_dataset.png"), dpi=130); plt.close(fig)

    # --- Fig 2: forward bridge marginal pinned at both ends ---
    #   leftmost panel is the std_t(t) curve: it goes to 0 at t=0 and t=sigma_max.
    sm = args.sigma_max
    fig, ax = plt.subplots(1, 6, figsize=(17, 3.2))
    tt = th.linspace(0, sm, 400)
    std_curve = tt * th.sqrt(th.clamp(1 - tt**2 / sm**2, min=0.0))
    ax[0].plot((tt / sm).numpy(), std_curve.numpy(), c="k")
    ax[0].set_title("std_t(t)  (->0 at both ends)"); ax[0].set_xlabel("t/sigma_max")
    ax[0].grid(alpha=0.2)
    ts = [1e-3 * sm, 0.3 * sm, sm / math.sqrt(2), 0.85 * sm, sm - 1e-3]
    sub = th.randperm(args.n_data)[:1500]
    for a, t in zip(ax[1:], ts):
        sig = th.full((sub.numel(), 1), float(t), device=device)
        std_t = t * math.sqrt(max(1 - t**2 / sm**2, 0.0))
        xt = bridge.bridge_sample(x0[sub], xT[sub], sig, th.randn(sub.numel(), 2, device=device))
        xtc = xt.cpu().numpy()
        a.scatter(xtc[:, 0], xtc[:, 1], s=4, c=lab[sub.cpu().numpy()], cmap="coolwarm", alpha=0.5)
        a.set_title(f"t/sm={t/sm:.2f}  std_t={std_t:.2f}"); a.set_aspect("equal"); a.grid(alpha=0.2)
    fig.suptitle("Fig 2. Forward bridge marginal  (t->0: pinned to x0,   t->sigma_max: pinned to xT)")
    fig.tight_layout(); fig.savefig(os.path.join(args.outdir, "fig2_forward_bridge.png"), dpi=130); plt.close(fig)

    # --- train ---
    model = Denoiser().to(device)
    n_param = sum(p.numel() for p in model.parameters())
    print(f"training denoiser ({n_param} params) for {args.steps} steps ...")
    hist = train(model, bridge, x0, xT, args.steps, args.bs, args.lr, device)

    # --- Fig 3: loss curve ---
    fig, a = plt.subplots(figsize=(5, 3.4))
    a.plot(hist, lw=0.6, alpha=0.5)
    k = 100
    if len(hist) > k:
        ma = np.convolve(hist, np.ones(k) / k, mode="valid")
        a.plot(range(k - 1, len(hist)), ma, c="k", lw=1.5, label=f"MA{k}")
    a.set_yscale("log"); a.set_xlabel("step"); a.set_ylabel("weighted MSE"); a.legend()
    a.set_title("Fig 3. Training loss"); a.grid(alpha=0.2)
    fig.tight_layout(); fig.savefig(os.path.join(args.outdir, "fig3_loss.png"), dpi=130); plt.close(fig)

    # --- eval: recover x0 from test xT via the reverse bridge ---
    x0te, xTte, labte = make_dataset(2000, seed=args.seed + 777)
    x0te, xTte = x0te.to(device), xTte.to(device)
    labte_np = labte.numpy()

    det, det_path = sample_heun_ve(model, bridge, xTte, steps=args.sample_steps, churn_step_ratio=0.0, record_path=True)
    sto, _ = sample_heun_ve(model, bridge, xTte, steps=args.sample_steps, churn_step_ratio=0.33, record_path=False)

    def mmd_like(a, b):
        # simple distribution-distance proxy: per-dim mean/std differences
        return float(((a.mean(0) - b.mean(0)) ** 2 + (a.std(0) - b.std(0)) ** 2).sum())

    print(f"  det  dist-to-target  = {mmd_like(det, x0te):.4f}")
    print(f"  stoch dist-to-target = {mmd_like(sto, x0te):.4f}")

    # --- Fig 4: generated samples (deterministic / stochastic) vs target ---
    fig, ax = plt.subplots(1, 3, figsize=(13.5, 4.4))
    panels = [(x0te, "true target x0"), (det, "DDBM ODE (churn=0)"), (sto, "DDBM SDE (churn=0.33)")]
    for a, (pts, ttl) in zip(ax, panels):
        pc = pts.cpu().numpy()
        a.scatter(pc[labte_np == 0, 0], pc[labte_np == 0, 1], s=6, c="#3b6fb0", alpha=0.55)
        a.scatter(pc[labte_np == 1, 0], pc[labte_np == 1, 1], s=6, c="#c25a3c", alpha=0.55)
        a.set_title(ttl); a.set_aspect("equal"); a.grid(alpha=0.2)
        a.set_xlim(-2.2, 2.2); a.set_ylim(-2.2, 2.2)
    fig.suptitle("Fig 4. Reverse bridge: start at test xT, integrate to x0  (color = moon id preserved)")
    fig.tight_layout(); fig.savefig(os.path.join(args.outdir, "fig4_samples.png"), dpi=130); plt.close(fig)

    # --- Fig 5: transport trajectories for a few points ---
    fig, a = plt.subplots(figsize=(6, 6))
    P = th.stack(det_path, dim=0).numpy()  # (T, N, 2)
    nshow = 60
    sel = np.random.choice(P.shape[1], nshow, replace=False)
    for j in sel:
        col = "#3b6fb0" if labte_np[j] == 0 else "#c25a3c"
        a.plot(P[:, j, 0], P[:, j, 1], c=col, lw=0.5, alpha=0.5)
    a.scatter(P[0, sel, 0], P[0, sel, 1], s=18, c="k", marker="x", label="start (xT)", zorder=3)
    a.scatter(P[-1, sel, 0], P[-1, sel, 1], s=18, c="lime", edgecolor="k", label="end (x0)", zorder=3)
    a.set_title("Fig 5. Transport trajectories (ODE sampler)"); a.legend(); a.set_aspect("equal"); a.grid(alpha=0.2)
    fig.tight_layout(); fig.savefig(os.path.join(args.outdir, "fig5_trajectories.png"), dpi=130); plt.close(fig)

    print(f"\nsaved figures to {os.path.abspath(args.outdir)}")


if __name__ == "__main__":
    main()
