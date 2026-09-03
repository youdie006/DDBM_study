"""
VP bridge variant of the 2D toy, with a VE-vs-VP comparison.

Ports the VP branch of upstream ddbm/karras_diffusion.py to 2D:
  - vp_logsnr / vp_logs                 -> log-SNR and log-scaling of the VP process
  - VPBridge.bridge_sample              <-> training_bridge_losses bridge_sample (vp branch)
  - VPBridge.bridge_scalings/weightings <-> get_bridge_scalings / get_weightings (vp branch)
  - get_d_vp                            <-> karras_diffusion.get_d_vp
  - sample_heun_vp                      <-> sample_heun (vp branch)

VPBridge exposes the same interface as VEBridge (bridge_sample / bridge_scalings /
weightings / sigma_min / sigma_max), so the shared train() and denoise() from
ddbm_toy.py are reused unchanged. For VP the variable named `sigma` is the diffusion
time t in [sigma_min, sigma_max=1], not a noise std.
"""

import argparse
import math
import os

import numpy as np
import torch as th
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from ddbm_toy import make_dataset, VEBridge, Denoiser, train, denoise, get_sigmas_karras, sample_heun_ve
from sampler_study import energy_distance


# --- VP process scalars (upstream verbatim) ---
def vp_logsnr(t, beta_d, beta_min):
    t = th.as_tensor(t)
    return -th.log((0.5 * beta_d * (t**2) + beta_min * t).exp() - 1)


def vp_logs(t, beta_d, beta_min):
    t = th.as_tensor(t)
    return -0.25 * t**2 * beta_d - 0.5 * t * beta_min


class VPBridge:
    def __init__(self, sigma_data=0.5, sigma_max=1.0, sigma_min=1e-4, beta_d=2.0, beta_min=0.1, cov_xy=0.0):
        self.sigma_data = sigma_data
        self.sigma_data_end = sigma_data
        self.sigma_max = sigma_max
        self.sigma_min = sigma_min
        self.beta_d = beta_d
        self.beta_min = beta_min
        self.cov_xy = cov_xy
        self.c = 1.0

    def _abc(self, sigma):
        bd, bm, sm = self.beta_d, self.beta_min, self.sigma_max
        logsnr_t = vp_logsnr(sigma, bd, bm)
        logsnr_T = vp_logsnr(sm, bd, bm)
        logs_t = vp_logs(sigma, bd, bm)
        logs_T = vp_logs(sm, bd, bm)
        a_t = (logsnr_T - logsnr_t + logs_t - logs_T).exp()
        b_t = -th.expm1(logsnr_T - logsnr_t) * logs_t.exp()
        c_t = -th.expm1(logsnr_T - logsnr_t) * (2 * logs_t - logsnr_t).exp()
        std_t = (-th.expm1(logsnr_T - logsnr_t)).sqrt() * (logs_t - logsnr_t / 2).exp()
        return a_t, b_t, c_t, std_t

    def _A(self, sigma):
        sd, se, cxy, c = self.sigma_data, self.sigma_data_end, self.cov_xy, self.c
        a_t, b_t, c_t, _ = self._abc(sigma)
        return a_t**2 * se**2 + b_t**2 * sd**2 + 2 * a_t * b_t * cxy + c**2 * c_t

    def bridge_sample(self, x0, xT, sigma, noise):
        a_t, b_t, c_t, std_t = self._abc(sigma)
        return a_t * xT + b_t * x0 + std_t * noise

    def bridge_scalings(self, sigma):
        sd, se, cxy, c = self.sigma_data, self.sigma_data_end, self.cov_xy, self.c
        a_t, b_t, c_t, _ = self._abc(sigma)
        A = self._A(sigma)
        c_in = 1 / A**0.5
        c_skip = (b_t * sd**2 + a_t * cxy) / A
        c_out = (a_t**2 * (se**2 * sd**2 - cxy**2) + sd**2 * c**2 * c_t) ** 0.5 * c_in
        return c_skip, c_out, c_in

    def weightings(self, sigma):
        sd, se, cxy, c = self.sigma_data, self.sigma_data_end, self.cov_xy, self.c
        a_t, b_t, c_t, _ = self._abc(sigma)
        A = self._A(sigma)
        denom = a_t**2 * (se**2 * sd**2 - cxy**2) + sd**2 * c**2 * c_t
        return A / denom


def _vp_helpers(beta_d, beta_min):
    snr_recip = lambda t: (th.exp(0.5 * beta_d * t**2 + beta_min * t) - 1) ** 0.5  # sigma_t (noise std)
    snr_recip_deriv = lambda t: 0.5 * (beta_min + beta_d * t) * (snr_recip(t) + 1 / snr_recip(t))
    s = lambda t: (1 + snr_recip(t) ** 2).rsqrt()
    s_deriv = lambda t: -snr_recip(t) * snr_recip_deriv(t) * (s(t) ** 3)
    logs = lambda t: -0.25 * t**2 * beta_d - 0.5 * t * beta_min
    std = lambda t: snr_recip(t) * s(t)
    logsnr = lambda t: -2 * th.log(snr_recip(t))
    return snr_recip, snr_recip_deriv, s, s_deriv, logs, std, logsnr


def get_d_vp(x, denoised, x_T, std_t, logsnr_t, logsnr_T, logs_t, logs_T, s_t_deriv, sigma_t, sigma_t_deriv, w, stochastic=False):
    """upstream get_d_vp verbatim."""
    a_t = (logsnr_T - logsnr_t + logs_t - logs_T).exp()
    b_t = -th.expm1(logsnr_T - logsnr_t) * logs_t.exp()
    mu_t = a_t * x_T + b_t * denoised
    grad_logq = -(x - mu_t) / std_t**2 / (-th.expm1(logsnr_T - logsnr_t))
    grad_logpxTlxt = -(x - th.exp(logs_t - logs_T) * x_T) / std_t**2 / th.expm1(logsnr_t - logsnr_T)
    f = s_t_deriv * (-logs_t).exp() * x
    gt2 = 2 * (logs_t).exp() ** 2 * sigma_t * sigma_t_deriv
    d = f - gt2 * ((0.5 if not stochastic else 1) * grad_logq - w * grad_logpxTlxt)
    if stochastic:
        return d, gt2
    return d


@th.no_grad()
def sample_heun_vp(model, bridge, xT, steps=40, rho=7.0, churn_step_ratio=0.0, w=1.0, record_path=False):
    device = xT.device
    sm = bridge.sigma_max
    bd, bm = bridge.beta_d, bridge.beta_min
    sigmas = get_sigmas_karras(steps, bridge.sigma_min, sm - 1e-4, rho, device=device)
    snr_recip, snr_recip_deriv, s, s_deriv, logs, std, logsnr = _vp_helpers(bd, bm)
    logsnr_T = logsnr(th.as_tensor(float(sm)))
    logs_T = logs(th.as_tensor(float(sm)))

    x = xT.clone()
    s_in = x.new_ones(x.shape[0])
    path = [x.clone().cpu()] if record_path else None

    def dn(xx, sig):
        return th.clamp(denoise(model, bridge, xx, sig * s_in, xT), -3, 3)

    def drift(xx, t, stoch=False):
        return get_d_vp(xx, dn(xx, t), xT, std(t), logsnr(t), logsnr_T, logs(t), logs_T,
                        s_deriv(t), snr_recip(t), snr_recip_deriv(t), w, stochastic=stoch)

    for i in range(len(sigmas) - 1):
        if churn_step_ratio > 0:
            sigma_hat = (sigmas[i + 1] - sigmas[i]) * churn_step_ratio + sigmas[i]
            d1, gt2 = drift(x, sigmas[i], stoch=True)
            dt = sigma_hat - sigmas[i]
            x = x + d1 * dt + th.randn_like(x) * (dt.abs() ** 0.5) * gt2.sqrt()
            if record_path:
                path.append(x.clone().cpu())
        else:
            sigma_hat = sigmas[i]
        d = drift(x, sigma_hat)
        dt = sigmas[i + 1] - sigma_hat
        if sigmas[i + 1] == 0:
            x = x + d * dt
        else:
            x2 = x + d * dt
            d2 = drift(x2, sigmas[i + 1])
            x = x + (d + d2) / 2 * dt
        if record_path:
            path.append(x.clone().cpu())
    return x, path


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=6000)
    p.add_argument("--bs", type=int, default=512)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--n_data", type=int, default=4000)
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
    x0, xT = x0.to(device), xT.to(device)
    lab = label.cpu().numpy()
    x0te, xTte, labte = make_dataset(2000, seed=args.seed + 777)
    x0te, xTte = x0te.to(device), xTte.to(device)
    labte_np = labte.numpy()

    ve = VEBridge(sigma_data=0.5, sigma_max=80.0)
    vp = VPBridge(sigma_data=0.5, sigma_max=1.0, beta_d=2.0, beta_min=0.1)

    # --- VP forward marginal pinning (compare with VE Fig 2) ---
    fig, ax = plt.subplots(1, 6, figsize=(17, 3.2))
    tt = th.linspace(1e-4, 1.0, 400)
    std_curve = vp._abc(tt[:, None])[3].squeeze(-1)
    ax[0].plot(tt.numpy(), std_curve.numpy(), c="k")
    ax[0].set_title("VP std_t(t)  (->0 at both ends)"); ax[0].set_xlabel("t (sigma_max=1)"); ax[0].grid(alpha=0.2)
    ts = [1e-3, 0.3, 0.5, 0.7, 0.999]
    sub = th.randperm(args.n_data)[:1500]
    for a, t in zip(ax[1:], ts):
        sig = th.full((sub.numel(), 1), float(t), device=device)
        xt = vp.bridge_sample(x0[sub], xT[sub], sig, th.randn(sub.numel(), 2, device=device))
        xtc = xt.cpu().numpy()
        stdv = float(vp._abc(th.tensor(t))[3])
        a.scatter(xtc[:, 0], xtc[:, 1], s=4, c=lab[sub.cpu().numpy()], cmap="coolwarm", alpha=0.5)
        a.set_title(f"t={t:.3f}  std_t={stdv:.2f}"); a.set_aspect("equal"); a.grid(alpha=0.2)
    fig.suptitle("Fig 8. VP forward bridge marginal (note bounded std vs the VE explosion in Fig 2)")
    fig.tight_layout(); fig.savefig(os.path.join(args.outdir, "fig8_vp_forward.png"), dpi=130); plt.close(fig)

    # --- train VE and VP with identical settings ---
    results = {}
    for name, bridge, sampler in [("VE", ve, sample_heun_ve), ("VP", vp, sample_heun_vp)]:
        th.manual_seed(args.seed)  # same init for fairness
        model = Denoiser().to(device)
        print(f"training {name} ...")
        train(model, bridge, x0, xT, args.steps, args.bs, args.lr, device)
        det, _ = sampler(model, bridge, xTte, steps=args.sample_steps, churn_step_ratio=0.0)
        ed = energy_distance(det, x0te)
        results[name] = (det.cpu().numpy(), ed)
        print(f"  {name} ODE energy_dist = {ed:.4f}")

    # --- comparison figure ---
    fig, ax = plt.subplots(1, 3, figsize=(13.5, 4.4))
    tgt = x0te.cpu().numpy()
    ax[0].scatter(tgt[labte_np == 0, 0], tgt[labte_np == 0, 1], s=6, c="#3b6fb0", alpha=0.55)
    ax[0].scatter(tgt[labte_np == 1, 0], tgt[labte_np == 1, 1], s=6, c="#c25a3c", alpha=0.55)
    ax[0].set_title("true target x0")
    for a, name in zip(ax[1:], ["VE", "VP"]):
        sc, ed = results[name]
        a.scatter(sc[labte_np == 0, 0], sc[labte_np == 0, 1], s=6, c="#3b6fb0", alpha=0.55)
        a.scatter(sc[labte_np == 1, 0], sc[labte_np == 1, 1], s=6, c="#c25a3c", alpha=0.55)
        a.set_title(f"{name} bridge (ODE)\nED={ed:.3f}")
    for a in ax:
        a.set_aspect("equal"); a.set_xlim(-2.2, 2.2); a.set_ylim(-2.2, 2.2); a.grid(alpha=0.2)
    fig.suptitle("Fig 9. VE vs VP bridge on the same paired translation task")
    fig.tight_layout(); fig.savefig(os.path.join(args.outdir, "fig9_ve_vs_vp.png"), dpi=130); plt.close(fig)

    print(f"\nsaved figures to {os.path.abspath(args.outdir)}")
    print(f"summary: VE ED={results['VE'][1]:.4f}   VP ED={results['VP'][1]:.4f}")


if __name__ == "__main__":
    main()
