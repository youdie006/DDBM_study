# 02 - Sampler study: churn and step count

Code: `study/toy/sampler_study.py` (reuses the trained VE toy from
`ddbm_toy.py`). Quality is the **energy distance** to the target distribution
(parameter-free, lower = closer):

```
ED^2 = 2 E||X-Y|| - E||X-X'|| - E||Y-Y'||
```

a much better proxy than the per-dim mean/std distance used in `ddbm_toy.py`.

## 1. Churn (stochastic) vs deterministic ODE

`churn_step_ratio` controls the stochastic Euler step that precedes each Heun step
(see `notes/01` section 5). Sweep at fixed `steps=40`:

| churn | energy distance |
|------:|----------------:|
| 0.00  | 0.066 |
| 0.10  | 0.120 |
| 0.33  | 0.116 |
| 0.60  | 0.129 |

![Fig 6](../figures/fig6_churn_sweep.png)

**Reading:** on this clean *paired, near-deterministic* translation task the ODE
(`churn=0`) is best, and injecting noise only scatters samples off the moons. This
is the opposite of what helps for hard image generation, and that contrast is the
point:

- Churn re-randomizes the state so errors from earlier steps are not locked in. It
  buys **diversity / robustness** when the target is a complex high-dimensional
  distribution and the learned score is imperfect (the e2h / DIODE regime, where the
  README recommends `churn ~ 0.33`).
- Here the map source->target is essentially a function, the small MLP fits it well,
  and there is nothing for stochasticity to fix - so it only adds variance and ED
  rises. A toy correctly shows churn is a tool, not a free win.

## 2. Step count (NFE) vs quality (ODE)

Deterministic sweep over `steps`:

| steps | NFE (~2*steps-1) | energy distance |
|------:|-----------------:|----------------:|
| 4     | 7   | 0.320 |
| 8     | 15  | 0.089 |
| 16    | 31  | 0.070 |
| 40    | 79  | 0.066 |
| 80    | 159 | 0.065 |

![Fig 7](../figures/fig7_steps_sweep.png)

**Reading:** a clean elbow. The 2nd-order Heun integrator reaches near-best quality
by ~16 steps (~31 NFE); going to 80 steps barely moves ED. At 4 steps the
discretization error is visible (right panel: the orange 4-step cloud is fuzzy,
the blue 40-step cloud forms crisp moons). This is the expected behaviour of a
higher-order solver on a smooth probability-flow ODE, and it mirrors why DDBM can
sample image translations in tens (not thousands) of steps.

## Takeaways

- The ODE/SDE choice is a bias-variance knob, not a quality ranking: deterministic
  for clean/low-dim, stochastic churn for hard/high-dim.
- Heun's 2nd-order step makes the bridge cheap to sample; quality saturates at low NFE.
- Energy distance is a clean, parameter-free way to make these statements
  quantitative on a toy.
