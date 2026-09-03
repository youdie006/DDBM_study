# 01 - Bridge math and the sampler, grounded in the code

This note derives the VE bridge that the toy (`study/toy/ddbm_toy.py`) reimplements,
and walks the reverse sampler line by line against
`ddbm/karras_diffusion.py`. VP differences are summarized at the end.

Notation: `x0` = data endpoint (`t=0`), `xT` = source endpoint (`t=sigma_max`),
`sigma` = noise level (for VE it is also the "time"), `sigma_data` = data scale,
`cov_xy` = covariance between the two endpoints (0 in all our runs), `c = 1`.

---

## 1. Forward bridge marginal (VE)

```
mu_t  = (sigma^2/sigma_max^2) xT + (1 - sigma^2/sigma_max^2) x0
std_t = sigma * sqrt(1 - sigma^2/sigma_max^2)
x_t   = mu_t + std_t * eps,   eps ~ N(0, I)
```

Code: `KarrasDenoiser.training_bridge_losses.bridge_sample`, `ve` branch
(`karras_diffusion.py`). Toy: `VEBridge.bridge_sample`.

Why this is a "bridge": it is the distribution of a variance-exploding diffusion
`dx = sqrt(2 sigma) dW` *conditioned to hit `xT` at `sigma_max`*. Conditioning a
Gaussian process on a future value gives the linear-in-endpoints mean and the
`sigma*sqrt(1 - sigma^2/sigma_max^2)` "Brownian-bridge" standard deviation above.
Both `mu` and `std` collapse to the endpoints at `t=0` and `t=sigma_max`.

![Fig 2](../figures/fig2_forward_bridge.png)

The leftmost panel is `std_t(t)`; it is 0 at both ends and peaks at
`sigma = sigma_max/sqrt(2)`. With `sigma_max=80` the mid-bridge std is huge (~40)
relative to data scale ~1 -- that is genuine VE behaviour, and the preconditioning
below is what makes it trainable.

---

## 2. Preconditioning: c_in, c_out, c_skip

The network `F_theta` never predicts the clean image directly. As in EDM, the
denoiser is

```
D(x_t, sigma) = c_out(sigma) * F_theta(c_in(sigma) * x_t, t_rescaled) + c_skip(sigma) * x_t
```

Code: `KarrasDenoiser.denoise` and `get_bridge_scalings`. Toy: `denoise`,
`VEBridge.bridge_scalings`. With `cov_xy=0, c=1`, define

```
A      = (sigma/sm)^4 * sigma_data^2
       + (1 - sigma^2/sm^2)^2 * sigma_data^2
       + sigma^2 * (1 - sigma^2/sm^2)                 # sm = sigma_max

c_in   = 1 / sqrt(A)
c_skip = (1 - sigma^2/sm^2) * sigma_data^2 / A
c_out  = sqrt( (sigma/sm)^4 * sigma_data^4 + sigma_data^2 * sigma^2 * (1 - sigma^2/sm^2) ) * c_in
```

Intent (same logic as Karras 2022, adapted to the bridge variance `A`):
- `c_in = 1/sqrt(A)` normalizes the network input to unit variance regardless of
  how noisy `x_t` is (at the mid-bridge `A ~ 1600`, so `c_in ~ 0.025` tames the ~40-scale input).
- `c_skip` lets the network *keep* part of `x_t` when that is already a good estimate
  of `x0` (large near `t=0`, where `x_t` is basically `x0`).
- `c_out` scales the learned residual so the overall target variance is ~1.

The time fed to the network is `t_rescaled = 1000 * 0.25 * log(sigma)` (the toy
drops the `1000` since the MLP uses its own Fourier features of `log sigma`).

---

## 3. Loss and its weighting

```
L = E_{x0, xT, sigma, eps} [ lambda(sigma) * || D(x_t, sigma) - x0 ||^2 ]
```

Code: `training_bridge_losses` (`terms["mse"]`), weighting from
`get_weightings` with `weight_schedule="bridge_karras"`. For VE,

```
lambda(sigma) = A / ( (sigma/sm)^4 * sigma_data^4 + sigma_data^2 * sigma^2 * (1 - sigma^2/sm^2) )
              = A / c_out_unscaled^2     # exactly cancels c_out, so the effective target is unit-variance
```

i.e. the weighting is the EDM "uncertainty" weighting transported to the bridge:
it makes the *effective* regression target have unit variance at every `sigma`, so
no single noise level dominates the gradient. `sigma` is drawn uniformly on
`[sigma_min, sigma_max]` by `RealUniformSampler` (`resample.py`).

The toy loss curve (still decreasing, ~5e-2 plateau set by the irreducible
bridge noise) :

![Fig 3](../figures/fig3_loss.png)

---

## 4. Reverse drift: the two gradient terms

To sample, integrate a reverse process from `sigma_max` (where `x = xT`) down to 0.
The drift combines two scores (code: `to_d`, VE):

```
grad_pxtlx0 = (D - x) / sigma^2                          # pull toward the denoised data estimate
grad_pxTlxt = (xT - x) / (sigma_max^2 - sigma^2)         # pull toward the fixed endpoint xT
g_t^2       = 2 * sigma

# probability-flow ODE (deterministic):
d = -0.5 * g_t^2 * (grad_pxtlx0 - w * grad_pxTlxt)

# stochastic (Euler "churn") step:
d = -1.0 * g_t^2 * grad_pxtlx0          # endpoint term dropped, noise injected separately
```

- `grad_pxtlx0` is the usual diffusion score toward the data.
- `grad_pxTlxt` is what makes it a *bridge*: a drift that keeps the trajectory
  consistent with hitting `xT`. It is unique to DDBM.
- `w` (`guidance`) scales the endpoint term. README: use `w=1` for VP; for VE it
  matters little. Toy default `w=1`.

VP uses the same structure but with `logsnr`/`logs` scalings; code: `get_d_vp`.

---

## 5. The hybrid Heun sampler (`sample_heun`)

For each interval `[sigma[i], sigma[i+1]]` of the Karras schedule
(`get_sigmas_karras`, decreasing, with a trailing 0):

1. **Optional stochastic churn** (`churn_step_ratio > 0`): pick an intermediate
   `sigma_hat` between `sigma[i]` and `sigma[i+1]`, take one Euler step with the
   *stochastic* drift and inject `N(0, |dt| * g_t^2)` noise. This re-randomizes the
   state and is what trades off between the deterministic ODE and a full SDE.
2. **Heun (2nd-order) deterministic step** from `sigma_hat` to `sigma[i+1]`:
   evaluate the drift, take an Euler predictor `x2`, evaluate the drift again at
   `x2`, and average the two (trapezoidal correction). On the final step
   (`sigma[i+1]==0`) it falls back to plain Euler.

`churn_step_ratio` ~ 0.33 is the README recommendation; lower degrades quality.
NFE per step is 2 (Heun) plus 1 if churn is on -> ~17 for 6 steps with churn, which
matches what the smoke test prints.

---

## 6. Does it actually work? (toy results)

Trained the 2D denoiser (150k params, 6000 steps, ~1 min on an RTX 3060 Ti) on the
paired two-moons translation task:

![Fig 1](../figures/fig1_dataset.png)

Starting from held-out test `xT` and integrating the reverse bridge recovers the
target two-moons, with the moon identity (color) preserved -- i.e. the bridge
learned the paired transport, not just the marginal:

![Fig 4](../figures/fig4_samples.png)

- ODE (churn=0) is crisp; per-dim mean/std distance to target ~ 0.0018.
- SDE (churn=0.33) is more diffuse (distance ~ 0.011): the injected noise trades
  sharpness for stochastic diversity, exactly as expected.

Transport trajectories from source (black x) to target (green):

![Fig 5](../figures/fig5_trajectories.png)

---

## 7. VE vs VP at a glance

| | VE | VP |
|---|---|---|
| `sigma_max` | 80 | 1 |
| noise level | `sigma` directly | from `beta_d, beta_min` via `logsnr` |
| forward mean | linear in `sigma^2/sm^2` | `a_t xT + b_t x0` (logsnr scalings) |
| scalings | `get_bridge_scalings` ve branch | vp branch (`a_t,b_t,c_t`) |
| reverse drift | `to_d` | `get_d_vp` |
| released checkpoints | - | e2h, DIODE |

The toy implements VE for transparency. The smoke test exercises both VE and VP on
the real network. The VP toy port and a like-for-like VE/VP comparison are in
`notes/03`.
