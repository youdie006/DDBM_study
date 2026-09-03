# 00 - Overview: what DDBM is, and where it lives in this repo

## The one-paragraph idea

Standard diffusion models learn to transport a fixed Gaussian prior to the data
distribution: the forward process always ends at pure noise. **Denoising Diffusion
Bridge Models (DDBM)** generalize this to transport between *two arbitrary
distributions*. The forward process is a *diffusion bridge* pinned at both
endpoints: at time `t=0` it is the data sample `x0`, and at `t=sigma_max` it is the
other endpoint `xT` (for image translation, `xT` is the paired source image, e.g. an
edge map). Training learns a denoiser of the bridge; sampling integrates a reverse
SDE/ODE that starts from a real `xT` and lands on `x0`. This makes image-to-image
translation a first-class diffusion task rather than a conditioning hack.

Two noise schedules are supported, both reusing the EDM/Karras machinery:
- **VE** (Variance Exploding): `sigma` is the noise level directly, `sigma_max=80`.
- **VP** (Variance Preserving): noise level derived from `beta_d, beta_min`,
  `sigma_max=1`. The released checkpoints and the README recommendation use VP.

## Forward bridge marginal (the heart of it)

For VE, the bridge marginal at level `sigma` interpolates the two endpoints and adds
a variance that vanishes at both ends:

```
mu_t  = (sigma^2 / sigma_max^2) * xT + (1 - sigma^2 / sigma_max^2) * x0
std_t = sigma * sqrt(1 - sigma^2 / sigma_max^2)
x_t   = mu_t + std_t * noise
```

- `sigma -> 0`:        `mu_t -> x0`,  `std_t -> 0`   (pinned to data)
- `sigma -> sigma_max`: `mu_t -> xT`, `std_t -> 0`   (pinned to source)
- the variance peaks at `sigma = sigma_max / sqrt(2)`.

`study/figures/fig2_forward_bridge.png` visualizes exactly this: the `std_t(t)`
curve is zero at both ends, and the scatter snapshots morph from the two-moons
target into the source distribution.

## Paper <-> repo file map

| Concept (paper)                              | File / symbol |
|----------------------------------------------|---------------|
| Bridge forward marginal, training objective  | `ddbm/karras_diffusion.py: KarrasDenoiser.training_bridge_losses` (`bridge_sample`) |
| Network preconditioning `c_in,c_out,c_skip`  | `KarrasDenoiser.get_bridge_scalings` (ve / vp branches) |
| Loss weighting `lambda(sigma)`               | `KarrasDenoiser.get_weightings` (`bridge_karras`) |
| Denoiser wrapper `D = c_out*F + c_skip*x`    | `KarrasDenoiser.denoise` |
| Reverse SDE/ODE drift                        | `to_d` (VE), `get_d_vp` (VP) |
| Hybrid sampler (stochastic churn + Heun)     | `sample_heun`, `karras_sample` |
| Karras sigma schedule                        | `get_sigmas_karras` |
| Network backbone                             | `ddbm/unet.py: UNetModel` (adm), `ddbm/edm_unet.py: SongUNet` (edm) |
| Time-step / schedule sampling                | `ddbm/resample.py: RealUniformSampler` |
| Model/diffusion wiring + CLI defaults        | `ddbm/script_util.py` |
| Distributed setup (MPI)                      | `ddbm/dist_util.py` |
| Train loop, EMA, checkpointing               | `ddbm/train_util.py: TrainLoop` |
| Entry points                                 | `scripts/ddbm_train.py`, `scripts/image_sample.py` |
| Datasets (e2h, DIODE, ...)                   | `datasets/`, `ddbm/image_datasets.py` |
| FID/LPIPS evaluation                         | `evaluations/evaluator.py` |

## Conditioning mechanism

The source `xT` enters the network by channel concatenation: with
`condition_mode='concat'`, `UNetModel` doubles its input channels and does
`x = cat([x_t, xT], dim=1)` (see `ddbm/unet.py`). So the denoiser always sees the
source image while denoising the bridge state.

## Study roadmap

1. [x] Read the core (`karras_diffusion.py`) and map it to the paper - this note.
2. [x] Re-derive + re-implement the VE bridge in 2D and verify it trains/samples -
   `notes/01`, `toy/ddbm_toy.py`, `figures/`.
3. [x] Confirm the real upstream model runs on this machine (VE + VP) -
   `run_upstream/smoke_test.py`.
4. [x] Quantitative metric (energy distance) + sampler study on the toy -
   `notes/02`, `toy/sampler_study.py`.
5. [x] VP toy variant and a like-for-like VE/VP comparison - `notes/03`,
   `toy/ddbm_toy_vp.py`.
6. [ ] (optional) small local image run if a dataset is downloaded.
