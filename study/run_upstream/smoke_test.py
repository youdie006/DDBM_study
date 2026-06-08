"""
Upstream DDBM smoke test (single GPU, no MPI / no flash-attn).

Goal: confirm the *actual* alexzhou907/DDBM code (EDM/ADM UNet + KarrasDenoiser)
builds, takes a training step, and samples on this machine -- using dummy tensors
only, with no dataset/checkpoint downloads.

upstream train_ddbm.sh assumes mpiexec + dist_util (mpi4py) + flash-attn.
This script bypasses both:
  - MPI: do not import dist_util / TrainLoop; call training_bridge_losses directly
  - flash-attn: attention_type='legacy' (QKVAttentionLegacy, standard attention)

Correspondence (see study/notes):
  create_model            -> builds the real UNetModel (adm)
  KarrasDenoiser          -> holds bridge losses / scalings / sampler
  training_bridge_losses  -> one training step
  karras_sample           -> Heun sampler
"""

import argparse
import time

import torch as th

from ddbm.script_util import create_model
from ddbm.karras_diffusion import KarrasDenoiser, karras_sample
from ddbm.resample import RealUniformSampler


def human_mb(x):
    return f"{x/1024/1024:.0f}MB"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--image_size", type=int, default=64)
    p.add_argument("--num_channels", type=int, default=64)
    p.add_argument("--num_res_blocks", type=int, default=2)
    p.add_argument("--bs", type=int, default=4)
    p.add_argument("--pred_mode", type=str, default="ve", choices=["ve", "vp"])
    p.add_argument("--train_steps", type=int, default=3)
    p.add_argument("--sample_steps", type=int, default=6)
    args = p.parse_args()

    device = "cuda" if th.cuda.is_available() else "cpu"
    print(f"device={device}  torch={th.__version__}")

    # 1) Build the real upstream UNet (legacy attention instead of flash)
    model = create_model(
        image_size=args.image_size,
        in_channels=3,
        num_channels=args.num_channels,
        num_res_blocks=args.num_res_blocks,
        unet_type="adm",
        attention_resolutions="16",
        attention_type="legacy",  # != 'flash'
        condition_mode="concat",  # concat xT along channels
        use_scale_shift_norm=True,
        num_head_channels=32,
        use_fp16=False,
    ).to(device)
    n_param = sum(t.numel() for t in model.parameters())
    print(f"[build] UNetModel OK  params={n_param/1e6:.2f}M  attention=legacy  condition=concat")

    # 2) KarrasDenoiser (loss_norm='l2' avoids the LPIPS/VGG download; loss is MSE)
    sm = 80.0 if args.pred_mode == "ve" else 1.0
    sn = 0.002 if args.pred_mode == "ve" else 0.0001
    diff = KarrasDenoiser(
        sigma_data=0.5, sigma_max=sm, sigma_min=sn,
        beta_d=2, beta_min=0.1, cov_xy=0.0,
        image_size=args.image_size, weight_schedule="bridge_karras",
        pred_mode=args.pred_mode, loss_norm="l2",
    )
    print(f"[build] KarrasDenoiser OK  pred_mode={args.pred_mode}  sigma_max={sm}")

    # 3) Training step (dummy data, real training_bridge_losses path)
    opt = th.optim.Adam(model.parameters(), lr=1e-4)
    sampler = RealUniformSampler(diff)
    if device == "cuda":
        th.cuda.reset_peak_memory_stats()
    t0 = time.time()
    for it in range(args.train_steps):
        x0 = th.randn(args.bs, 3, args.image_size, args.image_size, device=device)
        xT = th.randn(args.bs, 3, args.image_size, args.image_size, device=device)
        sigmas, _ = sampler.sample(args.bs, device)
        terms = diff.training_bridge_losses(model, x0, sigmas, model_kwargs={"xT": xT})
        loss = terms["loss"].mean()
        opt.zero_grad(); loss.backward(); opt.step()
        print(f"[train] step {it+1}/{args.train_steps}  loss={loss.item():.4f}  xs_mse={terms['xs_mse'].mean().item():.4f}")
    dt = time.time() - t0
    print(f"[train] {args.train_steps} steps OK  ({dt:.1f}s, {dt/args.train_steps*1000:.0f}ms/step)")

    # 4) Sampling step (real karras_sample/Heun; untrained so output is meaningless, path only)
    model.eval()
    with th.no_grad():
        xT = th.randn(2, 3, args.image_size, args.image_size, device=device)
        x0 = th.randn(2, 3, args.image_size, args.image_size, device=device)
        out, path, nfe = karras_sample(
            diff, model, xT, x0, steps=args.sample_steps,
            clip_denoised=True, sampler="heun", churn_step_ratio=0.33,
            sigma_min=sn, sigma_max=sm, rho=7.0, guidance=1,
            model_kwargs={"xT": xT}, device=device,
        )
    print(f"[sample] karras_sample OK  out={tuple(out.shape)}  nfe={nfe}  path_len={len(path)}")

    if device == "cuda":
        print(f"[mem] peak CUDA = {human_mb(th.cuda.max_memory_allocated())}")
    print("\nSMOKE TEST PASSED: upstream DDBM runs (build + train step + heun sample).")


if __name__ == "__main__":
    main()
