"""
Sampler study on the 2D VE bridge toy.

DDBM's sampler is a hybrid: an optional stochastic Euler "churn" step followed by a
deterministic 2nd-order Heun step. This script quantifies two trade-offs that the
qualitative figures in ddbm_toy.py only hinted at:

  1. churn_step_ratio sweep  -> deterministic (ODE) vs stochastic (SDE) sampling
  2. number-of-steps sweep   -> NFE vs sample quality (ODE)

Quality is measured with the energy distance (parameter-free, lower = closer to the
target distribution), not the crude mean/std proxy used in ddbm_toy.py.

Reuses the verified building blocks from ddbm_toy.py (no retraining logic copied).
"""

import argparse
import os

import numpy as np
import torch as th
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from ddbm_toy import make_dataset, VEBridge, Denoiser, train, sample_heun_ve


def energy_distance(a, b, max_n=2000):
    """Energy distance between two point sets a,b (each (N,2)).
    ED^2 = 2 E||X-Y|| - E||X-X'|| - E||Y-Y'||.  Returns ED (>=0, 0 iff equal dist)."""
    a = a[:max_n]
    b = b[:max_n]
    def pdist_mean(x, y):
        return th.cdist(x, y).mean()
    d_ab = pdist_mean(a, b)
    d_aa = pdist_mean(a, a)
    d_bb = pdist_mean(b, b)
    ed2 = 2 * d_ab - d_aa - d_bb
    return float(th.clamp(ed2, min=0.0).sqrt())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=6000)
    p.add_argument("--bs", type=int, default=512)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--n_data", type=int, default=4000)
    p.add_argument("--sigma_max", type=float, default=80.0)
    p.add_argument("--outdir", type=str, default=os.path.join(os.path.dirname(__file__), "..", "figures"))
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    th.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = "cuda" if th.cuda.is_available() else "cpu"
    os.makedirs(args.outdir, exist_ok=True)
    print(f"device={device}")

    # train once on the paired two-moons task
    x0, xT, label = make_dataset(args.n_data, seed=args.seed)
    x0, xT = x0.to(device), xT.to(device)
    bridge = VEBridge(sigma_data=0.5, sigma_max=args.sigma_max)
    model = Denoiser().to(device)
    print(f"training denoiser for {args.steps} steps ...")
    train(model, bridge, x0, xT, args.steps, args.bs, args.lr, device)

    # fixed held-out test source/target
    x0te, xTte, labte = make_dataset(2000, seed=args.seed + 777)
    x0te, xTte = x0te.to(device), xTte.to(device)
    labte_np = labte.numpy()

    # ---- 1. churn sweep at fixed steps ----
    churns = [0.0, 0.1, 0.33, 0.6]
    sample_steps = 40
    ed_churn = []
    samples_churn = []
    for cr in churns:
        s, _ = sample_heun_ve(model, bridge, xTte, steps=sample_steps, churn_step_ratio=cr)
        ed = energy_distance(s, x0te)
        ed_churn.append(ed)
        samples_churn.append(s.cpu().numpy())
        print(f"  churn={cr:.2f}  steps={sample_steps}  energy_dist={ed:.4f}")

    fig, ax = plt.subplots(1, len(churns) + 1, figsize=(3.0 * (len(churns) + 1), 3.4))
    for a, cr, sc, ed in zip(ax[:-1], churns, samples_churn, ed_churn):
        a.scatter(sc[labte_np == 0, 0], sc[labte_np == 0, 1], s=5, c="#3b6fb0", alpha=0.5)
        a.scatter(sc[labte_np == 1, 0], sc[labte_np == 1, 1], s=5, c="#c25a3c", alpha=0.5)
        a.set_title(f"churn={cr}\nED={ed:.3f}"); a.set_aspect("equal")
        a.set_xlim(-2.2, 2.2); a.set_ylim(-2.2, 2.2); a.grid(alpha=0.2)
    ax[-1].plot(churns, ed_churn, "o-", c="k")
    ax[-1].set_xlabel("churn_step_ratio"); ax[-1].set_ylabel("energy distance")
    ax[-1].set_title("ED vs churn"); ax[-1].grid(alpha=0.2)
    fig.suptitle(f"Fig 6. Churn sweep (steps={sample_steps}): more churn = more stochastic = higher ED here")
    fig.tight_layout(); fig.savefig(os.path.join(args.outdir, "fig6_churn_sweep.png"), dpi=130); plt.close(fig)

    # ---- 2. steps (NFE) sweep, deterministic ODE ----
    steps_list = [4, 8, 16, 40, 80]
    ed_steps, nfe_list = [], []
    for st in steps_list:
        s, _ = sample_heun_ve(model, bridge, xTte, steps=st, churn_step_ratio=0.0)
        ed = energy_distance(s, x0te)
        # heun: ~2 NFE per interval, last interval 1; intervals = st
        nfe = 2 * st - 1
        ed_steps.append(ed); nfe_list.append(nfe)
        print(f"  steps={st:3d}  nfe~{nfe:3d}  energy_dist={ed:.4f}")

    fig, ax = plt.subplots(1, 2, figsize=(9.5, 3.6))
    ax[0].plot(nfe_list, ed_steps, "o-", c="#3b6fb0")
    ax[0].set_xlabel("NFE (~2*steps-1)"); ax[0].set_ylabel("energy distance")
    ax[0].set_title("ODE: quality vs compute"); ax[0].grid(alpha=0.2)
    for x_, y_, st in zip(nfe_list, ed_steps, steps_list):
        ax[0].annotate(f"{st}", (x_, y_), textcoords="offset points", xytext=(4, 4), fontsize=8)
    # show roughest vs finest
    for st, c in [(4, "#c25a3c"), (40, "#3b6fb0")]:
        s, _ = sample_heun_ve(model, bridge, xTte, steps=st, churn_step_ratio=0.0)
        sc = s.cpu().numpy()
        ax[1].scatter(sc[:, 0], sc[:, 1], s=5, alpha=0.4, c=c, label=f"steps={st}")
    ax[1].set_title("4 steps vs 40 steps (ODE)"); ax[1].legend(); ax[1].set_aspect("equal")
    ax[1].set_xlim(-2.2, 2.2); ax[1].set_ylim(-2.2, 2.2); ax[1].grid(alpha=0.2)
    fig.suptitle("Fig 7. Step-count sweep: Heun reaches good quality at low NFE")
    fig.tight_layout(); fig.savefig(os.path.join(args.outdir, "fig7_steps_sweep.png"), dpi=130); plt.close(fig)

    print(f"\nsaved figures to {os.path.abspath(args.outdir)}")


if __name__ == "__main__":
    main()
