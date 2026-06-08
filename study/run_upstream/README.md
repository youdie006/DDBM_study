# Running upstream DDBM on a single consumer GPU

The upstream entry points (`scripts/ddbm_train.py`, `scripts/image_sample.py`,
driven by `train_ddbm.sh` / `sample_ddbm.sh`) assume a multi-GPU cluster:
`mpiexec` + `dist_util` (which hard-imports `mpi4py`) + `flash-attn`. None of that
is needed just to study the model. `smoke_test.py` here bypasses all three and runs
the *real* `UNetModel` + `KarrasDenoiser` on one GPU with dummy tensors.

## What the smoke test verifies

```sh
pip install piq blobfile          # the only extra deps the model code needs here
python study/run_upstream/smoke_test.py --pred_mode ve
python study/run_upstream/smoke_test.py --pred_mode vp
```

It builds the ADM UNet (legacy attention), runs N training steps through
`training_bridge_losses`, and runs the Heun sampler through `karras_sample`.
Observed on an RTX 3060 Ti (8 GB):

```
[build] UNetModel OK  params=21.72M  attention=legacy  condition=concat
[train] 3 steps OK  (~0.4-0.5 s/step at 64x64, num_channels=64, bs=4)
[sample] karras_sample OK  out=(2, 3, 64, 64)  nfe=17
[mem] peak CUDA = 746MB
```

## The three friction points and how they are bypassed

1. **MPI (`mpi4py`).** `ddbm/dist_util.py` does `from mpi4py import MPI` at module
   import time, and the training/sampling scripts import `dist_util`. The smoke
   test simply does not import `dist_util`/`TrainLoop`; it calls
   `training_bridge_losses` and `karras_sample` directly. To run the *actual*
   scripts you would need `conda install -c conda-forge mpi4py openmpi` and launch
   with `mpiexec -n 1`.

2. **flash-attn.** `ddbm/unet.py` only imports `flash_attn` when
   `attention_type == "flash"`; any other value uses `QKVAttentionLegacy` (standard
   attention). The smoke test passes `attention_type="legacy"`. The bash scripts
   default to `ATTN_TYPE=flash`, so for a real local run set `--attention_type`
   to something else (or edit `args.sh`). Note: a checkpoint trained with one
   attention implementation still loads into the other (same weights), so this only
   affects speed, not correctness.

3. **LPIPS / piq download.** `KarrasDenoiser.__init__` builds a `piq.LPIPS` (which
   pulls VGG weights) when `loss_norm == "lpips"` (the default). The bridge training
   loss is plain MSE and never touches LPIPS, so the smoke test constructs the
   denoiser with `loss_norm="l2"` to skip the download entirely.

## What a full local reproduction would additionally require

Studying the model is done; reproducing the paper numbers is a separate, heavier
task and is out of scope for this study repo. For the record:

- **Data.** Edges2Handbags (64x64) via the pix2pix dataset scripts, or DIODE
  (256x256). Set `DATA_DIR`/`DATASET` in `args.sh`.
- **Checkpoints.** For sampling without training, the released VP checkpoints +
  reference FID stats are on the
  [HF repo](https://huggingface.co/alexzhou907/DDBM).
- **Compute.** Upstream trains ~4.2e5 (e2h) / 4.4e5 (DIODE) steps at batch 192 / 16.
  On 8 GB you would have to drop `num_channels`, `batch_size`, and image size and
  accept it will not match published quality. A faithful run is multi-GPU.
- **Eval.** `evaluations/evaluator.py` computes FID/LPIPS against the reference
  `.npz` stats.
