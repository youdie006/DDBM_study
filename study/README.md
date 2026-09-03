# DDBM study

A personal study layer on top of the upstream
[alexzhou907/DDBM](https://github.com/alexzhou907/DDBM) implementation of
*Denoising Diffusion Bridge Models* (ICLR 2024,
[arXiv:2309.16948](https://arxiv.org/abs/2309.16948)).

The repository root is the upstream code, kept as an unmodified reference. This
`study/` directory is my own work: notes that map the code to the paper math, and
small experiments that I can actually run and inspect on a single consumer GPU.

## Layout

```
study/
  notes/
    00_overview.md                 # what DDBM is; paper <-> repo file map; roadmap
    01_bridge_math_and_sampler.md  # VE/VP bridge, preconditioning, weighting, Heun+churn
    02_sampler_study.md            # churn vs ODE, step count vs quality (energy distance)
    03_vp_bridge.md                # VP schedule ported to 2D; VE vs VP head-to-head
  toy/
    ddbm_toy.py                    # from-scratch 2D DDBM (VE), faithful to the upstream core
    sampler_study.py               # energy-distance sweeps over churn and step count
    ddbm_toy_vp.py                 # VP bridge port + VE/VP comparison
  run_upstream/
    smoke_test.py                  # builds the real UNet+KarrasDenoiser, runs train+sample
    README.md                      # how to run upstream here (no MPI, no flash-attn)
  figures/                         # generated outputs (committed as study deliverables)
```

## Quick start

Single GPU, the conda `base` env (torch 2.x + CUDA) is enough.

```sh
# 1) 2D toy: trains in ~1 min on a small GPU, writes study/figures/fig{1..5}_*.png
python study/toy/ddbm_toy.py

# 1b) sampler sweeps (fig6-7) and the VP port + VE/VP comparison (fig8-9)
python study/toy/sampler_study.py
python study/toy/ddbm_toy_vp.py

# 2) Upstream smoke test: real UNet + KarrasDenoiser, one train step + Heun sampling
pip install piq blobfile            # only deps the smoke test needs beyond torch/torchvision
python study/run_upstream/smoke_test.py --pred_mode ve
python study/run_upstream/smoke_test.py --pred_mode vp
```

The toy experiment and the smoke test together cover the two study goals:
understanding the method by re-deriving and re-implementing its core in 2D, and
confirming the actual upstream code runs on this hardware.

## What is and isn't done here

- Done: code/math walkthrough, a faithful 2D reimplementation of the VE bridge
  (forward marginal, Karras preconditioning, bridge-karras weighting, Heun + stochastic
  churn sampler), a VP port with a like-for-like VE/VP comparison, energy-distance
  sampler sweeps, and a single-GPU smoke test of the real upstream model (VE and VP).
- Not done: full image-scale reproduction (e2h 64x64 / DIODE 256x256). Upstream trains
  for 4e5+ steps at batch 192; that needs multi-GPU and dataset/checkpoint downloads.
  See `run_upstream/README.md` for what a small local run would take.
