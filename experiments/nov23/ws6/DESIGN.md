# WS6: exact engineering speedups

## What question does this answer?

How much faster can the existing CPIC training run, **without changing what it
computes**? The Nov 23 plan needs hundreds of CPIC fits (WS1 arms × sessions × seeds,
WS2 multi-session pretraining up to K≈25 sessions). The lab asked us to keep the CPIC
architecture and training (`src/cpic/CPIC.py`) as they are, so every change here must
give the same numbers as the current code, up to float32 rounding, and the legacy
reproduction (seed 0, indy_20160627_01, `m1_scaling_benchmark`: I_pred 2.18142,
R² 0.31076 / 0.32278 / 0.27369) must not move.

## What did we choose?

Three changes, each with its own switch so the "before" path stays runnable:

| Change | Default | Exact? | Switch back to the old path |
|---|---|---|---|
| 1. Factorized first critic layer (`ConcatCritic`) | **off** since Nov 18 (opt-in; see the decision note below) | yes (float32 summation order only) | it is opt-in: `cpic.models.use_factorized_critic()` turns it on |
| 2. Vectorized minibatches (`PastFutureDataset.get_batch`, `make_past_future_loader`) | on | **bit-identical** | `cpic.utils.data.VECTORIZED_BATCHES = False` |
| 3. Noise sampled on the GPU (`CPIC(noise_on_device=True)`) | **off** | same distribution, **different random stream** on CUDA | it is opt-in |

Plus one report-only, explicitly non-exact option: TF32 matmuls (section 5).

### 1. Factorized first critic layer

`ConcatCritic` scores every (past, future) pair of a batch with one MLP
f([x; y]) = W₃ ReLU(W₂ ReLU(W₁ [x; y] + b₁) + b₂) + b₃.
The original code builds all B² pairs explicitly: it tiles x and y into two
B×B×Td tensors, concatenates them into a B²×2Td matrix (B = 512, Td = T·d = 128:
262,144 rows of 256 numbers), and runs the whole MLP on it.

**Derivation.** Split the first weight matrix by columns, W₁ = [W_x | W_y], where
W_x multiplies the first Td inputs (the x half of the concatenated vector) and W_y
the last Td (the y half). Matrix–vector multiplication is linear in the blocks of the
vector, so for every pair

  W₁ [x_a; y_b] + b₁ = W_x x_a + W_y y_b + b₁ = (W_x x_a) + (W_y y_b + b₁).

The first term depends only on a and the second only on b. So we compute
P = X W_xᵀ (B×h) and Q = Y W_yᵀ + b₁ (B×h) once, and the B×B×h first-layer
output is the broadcast sum H[a, b, :] = P[a, :] + Q[b, :]. The remaining layers
(ReLU, W₂, ReLU, W₃) run on H unchanged.

**Why it is exact.** It is the same function: the identity above holds for every
input, every weight value and every pair, so f([x_a; y_b]) is the same number either
way. Gradients are the same too, since autograd differentiates the same function
(the backward of the broadcast add is a sum over the other batch axis, which is what
the chain rule through the tile gives). The only difference is floating-point
summation order: the original adds 2Td products and the bias inside one dot product;
the factorized path adds two Td-length dot products and then the bias. In float32
this moves scores by ~1e-7 (measured below).

**Orientation.** The original returns `transpose(reshape(scores, [B, B]))`, whose
entry [a, b] is f([x_a; y_b]) (x index first; the diagonal holds the true pairs).
The factorized path builds H with the x index first, so it returns the same layout
directly; a unit test checks entry [2, 5] against f evaluated on the concatenated vector.

**Parameters unchanged.** Both paths read the same `self._f` (`nn.Sequential`
Linear–ReLU–Linear–ReLU–Linear). Nothing is added, renamed or reshaped, so
`state_dict` keys (`_f.0.weight`, `_f.0.bias`, `_f.2.*`, `_f.4.*`), saved models,
frozen critics, and `random_critic_like` (which calls `reset_parameters` on each
submodule in order) behave exactly as before. `factorized` is a class attribute,
so critics unpickled from before WS6 use it too.

**What it saves.** Per training step, the original first layer costs a
B²×2Td×h GEMM forward and two of the same size backward (weight gradient and input
gradient), plus the tile/concat. The factorized layer costs two B×Td×h GEMMs
(512× smaller) and a B²×h add; its backward is two B²×h sums. With Td = 128 and
h = 256 the first layer was as large as the second (2Td·h = h·h = 65,536 MACs per
pair), so roughly half of the critic FLOPs disappear. Memory: the B²×2Td pair matrix
(268 MB at B = 512) is no longer built or saved for backward, nor are the two
B²×Td tiles (134 MB each).

### 2. Vectorized minibatches

`DataLoader(dataset, batch_size=512, shuffle=True)` calls `PastFutureDataset.__getitem__`
512 times per batch (each scans the segment list and slices two windows) and then
the default collate converts and stacks 1,024 small arrays. `get_batch(indices)` does
the same with one fancy-index gather: row indices `start[:, None] + arange(W)` into the
series, for the past window and the past+W window.

**Same windows, same order, same RNG.** `make_past_future_loader` builds exactly the
sampler `DataLoader(shuffle=True)` builds internally (`RandomSampler` → `BatchSampler(drop_last=False)`)
and hands each list of indices to `get_batch`. The indices therefore come from the same
generator calls, and the global torch RNG is advanced at the same points (the
`RandomSampler` seed draw and the iterator's base-seed draw). The tests check that
batches are `torch.equal` (values and dtype) over three epochs, with and without
shuffle, for one series and for several series of different lengths, and that the
global RNG state afterwards is identical; a full 2-epoch fit with only this change is
bit-identical to the old code (losses and every parameter).

**Several series.** They are concatenated once into one buffer, and `ts_list` is
re-pointed to views of it, so the dataset still holds one copy (one transient extra
copy during construction). Windows never cross series boundaries: each window index
maps to a start row inside its own series. If series differ in dtype or feature
shape, the loader falls back to the old per-item path.

Used by `CPIC.fit`, `CPIC.compute_encoded_mean_stats` and `SparseCPIC.fit`. Other
datasets (e.g. `InputOutputPastFutureDataset`) get the plain `DataLoader`.

### 3. Noise on the GPU (opt-in, labeled)

The reparameterization noise was `torch.randn(size).to(device)`: drawn by the CPU
generator, then copied to the GPU every forward (two or three times per step).
`noise_on_device=True` draws `torch.randn(size, device=device)` instead.

- **Distribution:** identical (i.i.d. N(0, 1), float32).
- **Random stream:** on CUDA it comes from the CUDA generator, so a given seed gives
  *different but equally valid* samples. Second-order effect: the CPU generator is no
  longer advanced by the noise, so the minibatch shuffle from epoch 2 on also differs.
  Runs with the flag on are therefore **not bit-comparable** to legacy runs and must be
  labeled `noise_on_device=True`.
- **On CPU** the two settings use the same generator and are bit-identical (tested).
- **Default: off.** The legacy reproduction and anything compared against older
  numbers keep the old stream.

## What else could we have done, and why not?

- **SeparableCritic** (score = g(x)ᵀh(y)) is much cheaper, but it is a different
  model: it changes the critic's function class and every result. Not allowed by the
  "keep the architecture" rule.
- **Smaller batch or fewer negatives**: changes the InfoNCE bound itself (log B term).
- **Mixed precision (bf16/fp16 autocast)**: large speedup on A100 but not exact;
  logsumexp over 512 scores is sensitive. Same status as TF32 at best; not pursued.
- **`torch.compile` / custom fused kernel for add+ReLU+GEMM**: could save the B²×h
  pre-activation tensor, but adds a compile step and toolchain risk on NERSC for a
  smaller gain than the factorization. A possible follow-up.
- **Factorizing further**: impossible exactly; after the first ReLU the pair terms no
  longer separate.
- **Keeping the legacy RNG while sampling on GPU** (e.g. CPU generator with pinned
  memory and async copy): saves the copy latency but not the CPU sampling, and adds
  complexity for a small part of step time. Not worth it.

## What would each outcome mean?

- Parity tests pass and the NERSC legacy rerun prints 2.18142 and the same R²: WS6
  can merge as the default, and all later runs are comparable to all earlier ones.
- Legacy rerun differs only in the last printed digit: float32 summation order,
  amplified over ~1,500 Adam steps (see the note on the critic's output bias below).
  Report both numbers; it is the same kind of difference as rerunning the legacy
  code on a different CPU type. If the lab wants the old digits exactly, set
  `ConcatCritic.factorized = False` for that one run.
- Large measured speedup on A100: WS2 can afford more sessions K or more seeds;
  small speedup: the bottleneck is elsewhere (data loading, DCA, evaluation), which
  the per-phase timings show.

### Note: the critic's output bias is a gauge direction

The InfoNCE lower bound uses diag(S) − logsumexp_j(S); adding a constant to every
score cancels. So the critic's last bias (`_f.4.bias`) has exactly zero gradient and
no effect on the loss. In float32 its gradient is roundoff (~1e-8), and Adam
normalizes any nonzero gradient to a step of size ~lr, so this one parameter performs
a roundoff-driven random walk that differs between *any* two float implementations,
including the legacy code on two different CPUs. In the 2-epoch parity test it ends
~1e-3 apart while every loss and every other parameter agree to 1e-5. The test
checks that this parameter's gradient is zero and that shifting it leaves the bound
unchanged, and it is excluded from the 1e-5 parameter comparison for that reason
only.

## 4. Parity tests

`tests/test_ws6_parity.py` (CPU; two extra CUDA tests run on GPU nodes):

- critic scores and gradients (inputs and every parameter) equal the original to
  1e-5 for several shapes, including the benchmark shape (Td = 128, h = 256) and
  x_dim ≠ y_dim; output orientation; factorized path is the default;
- `state_dict` keys and module structure unchanged; old state dicts load strictly;
  `random_critic_like` unchanged;
- `get_batch` equals stacked `__getitem__`; the loader is bit-identical to `DataLoader`
  (order, dtype, global RNG state) over three epochs;
- a 2-epoch benchmark-style fit (critic-only warm-up epoch, then joint epoch, DCA-like
  init): with only vectorized batches, bit-identical; with all WS6 defaults, every
  per-step loss/I_compress/I_pred and every parameter within 1e-5 (except the gauge
  bias above), and `fit()` returns the same values;
- `noise_on_device=True` is bit-identical on CPU; on CUDA it uses the CUDA generator.

Run: `PYTHONPATH=src python -m pytest tests/test_ws6_parity.py -q`

## Measured speedups

**A100 (NERSC, `results/ws6`, seed 0, indy_20160627_01, full legacy config with DCA init):**

| arm | device | train s | speedup | I_pred | R² (5/10/15) |
|---|---|---|---|---|---|
| legacy | cpu | 822.6 | 1.00 | 2.17764 | 0.31001 0.32256 0.27371 |
| legacy | cuda | 31.2 | 1.00 | **2.18142** | 0.31076 0.32278 0.27369 |
| ws6 (factorized + vectorized) | cpu | 559.3 | 1.47 | 2.18158 | 0.31033 0.32296 0.27410 |
| ws6 | cuda | 21.5 | 1.45 | 2.17730 | 0.31059 0.32307 0.27412 |
| ws6 + noise on GPU | cuda | 21.0 | 1.48 | 2.18205 | 0.30993 0.32271 0.27399 |
| ws6 + TF32 (non-exact) | cuda | 16.7 | 1.87 | 2.18191 | 0.31080 0.32298 0.27382 |

Critic alone (B = 512, Td = 128, h = 256, forward + backward): concat 18.2 ms → factorized
9.5 ms (**1.92×**), max |score difference| 1.8e-7, peak memory 1299 → 1043 MB. With TF32 the
score difference grows to 5e-5.

Reading:
- The legacy code reproduces 2.18142 exactly on the A100. The same legacy code on a CPU gives
  2.17764: the platform alone moves I_pred by 0.004, which is the size of the factorized
  critic's drift (2.17730). This is the measured basis for calling the drift "about one seed".
- After WS6, DCA initialization (about 21 s) takes as long as training (about 21 s) on the
  A100. Further training speedups would barely change wall time; DCA is now the bottleneck.

Local measurements so far (Apple-silicon CPU, float32; indicative only):

- Critic forward+backward at the benchmark shape (B=512, Td=128, h=256):
  concat 566 ms vs factorized 321 ms (**1.76x**); max |score difference| 2.0e-7.
- Full pipeline, legacy code paths, `--skip-dca` (DCA package not installed locally,
  so NOT the legacy config): train 863 s for 10 epochs, eval 12 s, data 2 s;
  I_pred 1.92192, R² 0.28904 / 0.30335 / 0.25761.
- The matching WS6 arm (factorized critic + vectorized batches): train 640 s
  (**1.35x** end to end), I_pred 1.91917, R² 0.28760 / 0.30498 / 0.26083.

**Decision (Nov 18): the original critic stays the default; the factorized critic is opt-in.**
The factorized critic is the same function, but its ~2e-7 summation-order differences
compound over ~2,000 Adam steps into a 0.003-nat / ≤0.003-R² change after 10 epochs. That is
about one seed's worth of variation, not a bug, but it would break the 5-digit legacy
reproduction (2.18142) and make old and new numbers non-identical. So:

- `ConcatCritic.factorized = False` by default; every past result reproduces exactly.
- Vectorized minibatches stay ON by default: they are bit-identical (tested).
- A new experiment may opt in with `cpic.models.use_factorized_critic()`, but then it must
  use it for **every arm it compares**, and record `"factorized_critic": true` in its config.
  Never compare a factorized arm against an original-critic arm.
- WS1 and WS3 (already written) use the default. WS2, which runs the most compute, opts in.

## 5. Optional, non-exact: TF32

On A100, `torch.backends.cuda.matmul.allow_tf32 = True` runs float32 GEMMs on tensor
cores with 10-bit mantissas for the inputs (accumulation stays float32). That is
typically several times faster for the large B²×h×h GEMM, but every product is
rounded to ~3 decimal digits, so scores change by ~1e-3 relative, not ~1e-7. It is
**not enabled anywhere by default**. The benchmark has a `--tf32` arm only to report
its speed and its effect on I_pred and R²; any result produced with it would need to
be labeled and could not be pooled with float32 results.

## How to run

Local parity: `PYTHONPATH=src python -m pytest tests/test_ws6_parity.py -q`

NERSC (from `/global/homes/i/imysore/CPIC_dev`, on branch `ws6-exact-speedups`):

```bash
mkdir -p ~/CPIC_dev/logs
sbatch scripts/nersc/ws6_benchmark.sbatch      # A100 before/after, all arms
sbatch scripts/nersc/ws6_legacy_repro.sbatch   # unmodified legacy script on the WS6 code
PYTHONPATH=src uv run python experiments/nov23/ws6_benchmark.py --summarize results/ws6
```

## Follow-ups (not done here; also exact)

- `reduce_logmeanexp_nodiag` (`src/cpic/utils/math.py`) builds `torch.ones(B)` and
  `torch.tensor(n)` on the CPU and copies them to the GPU every step; creating them on
  the device is exact.
- `decoderscores` (compression term) tiles three B×B×Td tensors; it could use
  broadcasting without the tiles (elementwise, same arithmetic).
