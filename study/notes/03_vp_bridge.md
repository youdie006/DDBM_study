# 03 - VP bridge: the second schedule, ported to the toy

Code: `study/toy/ddbm_toy_vp.py` (ports the VP branch of upstream
`ddbm/karras_diffusion.py` down to 2D). It reuses `make_dataset`, `Denoiser`,
`train` and `denoise` from `ddbm_toy.py`, and the energy distance from
`sampler_study.py`, unchanged.

`notes/01` section 7 put VE and VP side by side as a table and left the toy VE-only.
This note closes that gap: same data, same network, same init, same budget - only
the noise schedule differs.

## 1. What actually changes

VE parametrizes the noise level directly (`sigma`, up to `sigma_max=80`). VP derives
it from `beta_d, beta_min` through the log-SNR, with `sigma_max=1`. So in the VP code
path the variable named `sigma` is a **diffusion time `t`**, not a noise std. That
renaming trap is most of the reason this port is worth writing out explicitly.

```
vp_logsnr(t) = -log(exp(0.5*beta_d*t^2 + beta_min*t) - 1)
vp_logs(t)   = -0.25*beta_d*t^2 - 0.5*beta_min*t

a_t   = exp(logsnr_T - logsnr_t + logs_t - logs_T)
b_t   = -expm1(logsnr_T - logsnr_t) * exp(logs_t)
std_t = sqrt(-expm1(logsnr_T - logsnr_t)) * exp(logs_t - logsnr_t/2)

x_t   = a_t*xT + b_t*x0 + std_t*noise
```

Compare with the VE marginal in `notes/01` section 1. The *structure* is identical -
mean interpolates `xT` and `x0`, plus a variance that vanishes at both ends - and
only the coefficients change, from polynomials in `sigma^2/sigma_max^2` to log-SNR
exponentials. `VPBridge` therefore exposes exactly the same
`bridge_sample / bridge_scalings / weightings` surface as `VEBridge`, which is why
`train()` and `denoise()` are reused with zero modification. That reuse is the
concrete evidence that VE and VP really are one bridge with two parametrizations.

## 2. The forward marginal is still pinned at both ends

![Fig 8](../figures/fig8_vp_forward.png)

| | VE (`sigma_max=80`) | VP (`sigma_max=1`) |
|---|---:|---:|
| peak `std_t` | 40.000 | 0.518 |
| located at | `sigma = 56.569` (`= sm/sqrt(2)`) | `t = 0.693` |
| `std_t` at the ends | 0 / 0 | 0.010 / 0.046 |

**Reading:** the left panel is the whole point of the name. VP's `std_t` rises to
**0.518** and comes back down; VE's peaks at `sigma_max/2 = 40`, about **77x
larger** - the "explosion". Both are genuinely pinned, which is what makes either
one a bridge rather than a plain diffusion.

The scatter snapshots show the bridge doing its job. At `t=0.001` the two moons are
crisp - that is `x0`. By `t=0.3-0.7` the blue and red populations have inflated and
overlap almost completely. At `t=0.999` they re-separate into the *source* geometry
`xT`. The middle of a bridge is deliberately uninformative; the endpoints carry all
the structure, and the denoiser's job is to walk that back.

Where the bounded range pays off is preconditioning. `c_in = 1/sqrt(A)` has to
normalize the network input to unit variance at every noise level, and `A` spans:

| | `A` range |
|---|---|
| VP | `[0.250, 0.384]` |
| VE | `[0.250, 1600.125]` |

roughly a **4200x** difference at the top end. VP hands the network an input whose
scale barely moves; VE asks the same preconditioner to cover four orders of
magnitude. That is a plausible part of why upstream ships VP checkpoints.

## 3. Reverse drift, and one interface repair

`get_d_vp` is ported verbatim. It keeps the two-term structure from `notes/01`
section 4 - a `grad_logq` score term and a `w`-weighted `grad_logpxTlxt` endpoint
term - but expresses both through `logsnr`/`logs` and the scaling derivative
`s_t_deriv` instead of raw `sigma`.

Wiring the comparison surfaced a real bug worth recording: `sample_heun_ve` returns
`(x, path)`, while the new `sample_heun_vp` returned a bare `x`. Driving both through
one loop variable meant `energy_distance` received a tuple and crashed. `sample_heun_vp`
now takes `record_path` and returns `(x, path)` like its VE counterpart, so the
"same interface as VEBridge" claim in the module docstring holds for the sampler as
well as the bridge - and VP trajectories can be plotted the way Fig 5 does for VE.

## 4. VE vs VP on the same task

Identical for both runs: same seed and network init, 6000 training steps, batch 512,
`lr=2e-4`, deterministic Heun at `steps=40` with `churn=0`, evaluated on 2000 held-out
pairs.

| schedule | energy distance |
|---|---:|
| VE | 0.0655 |
| VP | **0.0436** |

![Fig 9](../figures/fig9_ve_vs_vp.png)

**Reading:** VP lands about 33% lower, and the picture agrees with the number - the
VE moons are visibly thicker and bleed into the gap between the two arcs, while VP
reproduces the crisp target geometry.

Two sanity checks worth keeping:

- The VE number reproduces `notes/02` exactly (0.066 at `churn=0, steps=40`). That is
  the cross-check that this script's training and evaluation path is the same one
  used in the sampler study, so the VE/VP gap is not an artifact of a different setup.
- Fig 8 regenerates byte-identical across runs, so the forward-marginal panel is
  deterministic given the seed.

I would not over-read the ranking. This is one 2D task at one budget with one
network, and the honest claim is "VP is at least as good here, over a far smaller
dynamic range" rather than "VP beats VE". A single toy cannot rank two schedules for
image-scale translation. But the direction is consistent with upstream's choice, and
the `A`-range argument above gives a mechanism rather than just a number.

## Takeaways

- VE and VP are the same bridge with different interpolation coefficients; sharing
  `train()` and `denoise()` verbatim across both is the proof.
- "Variance preserving" is literal: peak `std_t` of 0.518 against 40, and a
  preconditioner input variance range ~4200x narrower.
- Under identical settings VP reaches a lower energy distance than VE on this toy
  (0.0436 vs 0.0655), but one toy is not a schedule ranking.
- Naming trap: in the VP code path `sigma` is diffusion time in `[0, 1]`, not a noise
  level. Read `get_d_vp` with that in mind.
