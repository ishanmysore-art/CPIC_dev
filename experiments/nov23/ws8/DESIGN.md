# WS8 design: a population-invariant set encoder for CPIC

**Binding text:** the two WS8 amendments at the end of `experiments/nov23/PREREG.md`.

**Code:**
- `src/cpic/set_encoder.py`: the encoders, context features, and pooled training.
- `experiments/nov23/ws8_set_encoder.py`: commands, readouts, and the gates.
- `tests/test_ws8_set_encoder.py`.

`CPIC.py` is unchanged. The new encoder is assigned as the `encoder` of a CPIC built without one. CPIC only ever calls `encoder(window) → (mean, variance)` per bin, so the objective, critic and bounds are exactly those of the benchmark.

## 1. Why a set encoder

**What linear CPIC assumes.** The benchmark read-in is z_t = W x_t. Column j of W is "the weight of input j", which only means something if input j is the same physical thing in every session.
- Within one Utah array, electrode j is the same wire every day. That is why WS1 and WS2 transfer works in electrode space, and why WS1 found CPIC ≈ PCA ≈ raw for zero-shot: the correspondence does the work.
- Sorted units, a second animal (Loco) or a second lab (Perich C) break this. There is no "column j" to carry over.

**The alternatives for a new population:**
- **Fit a new read-in** under the frozen critic (the Nov 9 critic-anchored alignment).
  - It needs a starting point. WS3 picks it by critic-scored rotations of the target's PCs.
  - It trains per target.
- **Make the read-in not care which neuron is which.**
  - A function of the *set* of neurons, f({u_1, …, u_N}), is the same for any ordering and any N.
  - One model can then be applied to a population it has never seen, with no training on it.

WS8 tests the second option. This is the data-driven reason the group's "keep CPIC's architecture" rule allows a change: without correspondence there is no fixed column meaning, so the read-in cannot be a fixed matrix. The objective and critic stay.

## 2. Tokens and context features

Each neuron is one token, u_{i,t} = [x_{i,t}, c_i]:
- **x_{i,t}:** the same preprocessed activity linear CPIC sees.
- **History k = 0.** The read-in stays per-bin like linear CPIC, so any difference cannot come from a longer temporal window. The critic alone scores time.

**c_i is the neuron's description.** A neuron's activity value means different things for different neurons: a 2-spike bin is large for a 1 Hz neuron and small for a 40 Hz one. Without a description, the shared MLP must treat every neuron the same.

The 7 features are chosen to be:
- **unlabeled**, with no behavior and no tuning;
- **from the train split only**, so nothing about val or test leaks (tested);
- **cheap**;
- **meaningful in any recording.**

| Feature | What it says |
|---|---|
| log10 firing rate (Hz), raw train counts | Scale of the activity values |
| Autocorrelation at lags 1–5 bins (50–250 ms), preprocessed train signal | Fast temporal structure: bursty vs smooth vs irregular. Slow drift is already removed by preprocessing |
| log10 Fano factor of raw 50 ms train counts | Variability beyond Poisson |

- They are standardized with the mean and SD over all training-pool units. These constants are frozen and applied unchanged to Loco and Perich.
- Before use, the raw counts are checked to reproduce the cached preprocessed train split, so a wrong file or column order fails loudly.

**Not used:**
- Electrode position: not comparable across arrays or labs.
- Waveform shape: not in all datasets.
- Tuning: behavior.
- Pairwise correlations: these would make c_i depend on which other neurons were recorded.

## 3. The encoder

```
h_i = φ([x_i, c̃_i])                    shared MLP 8 → 64 → 64 (ReLU between)
p   = [ mean_i h_i ; PMA_4(h) ]        64 + 4×64 = 320
p̃   = SessionNorm(p)                   per-session standardization (§6)
z   ~ N(W_μ p̃ + b_μ, exp(W_v p̃ + b_v)) linear heads to R^32
```

**Why mean plus attention pooling.**
- **Mean pooling** (Deep Sets) is the simplest symmetric summary. It is the average embedded neuron, and it does not scale with N: populations range from 64 to 181 units, so sum pooling would change scale with N.
- **What the mean misses.** It weights every neuron equally, so a small informative subpopulation is diluted by the rest.
- **PMA** (Set Transformer: pooling by multihead attention) adds 4 learned queries. Each query attends over the neurons and can weight the ones that matter for one aspect of the state, for example "the neurons that are bursting now".
- **Mean and PMA together** give a robust average plus a few content-addressable summaries.
- **Order and population size.** Both are sums over neurons, so the output is independent of neuron order and defined for any N.

**Sizes** (64 hidden, K = 4, 4 heads, linear heads) are fixed in the amendment. They were never searched. Linear heads match CPIC's linear read-in: the nonlinearity is only in how neurons are summarized.

**Numerics.** Neurons are sorted by context before pooling. This does not change the math (pooling is symmetric). It makes float32 sums order-independent, so the permutation test holds at ≤ 1e-5.

## 4. The population-statistics baseline

Without it, a set encoder "working" cannot be told apart from "any symmetric summary works". The baseline is CPIC on 9 fixed statistics of the population per bin:
- mean and SD across neurons;
- quantiles 10/25/50/75/90;
- fraction above their own train mean;
- synchrony: the mean pairwise product.

Then the same SessionNorm, an MLP 9→64→64, and the same heads. It has no context and no per-neuron learning. **Gate (a)** asks whether learning per-neuron features before pooling beats this. If not, the set encoder's machinery is not doing anything a histogram of the population couldn't.

## 5. Known limitation

Symmetric pooling over weakly identified tokens loses neuron-specific tuning.
- **Linear CPIC** gives each neuron its own weight, learned from that neuron's history.
- **The set encoder** can only treat two neurons differently if their tokens differ, and the 7 context numbers describe firing statistics, not what a neuron encodes. Two neurons with the same rate, burstiness and variability but opposite preferred directions are, to the encoder, the same kind of neuron. Their contributions can cancel in the mean.
- **What remains.** The encoder can represent population-level state (overall drive, synchrony, which "types" of neuron are active) and whatever PMA's queries can pick out from activity patterns. It cannot represent the direction-specific code a per-neuron read-in exploits.
- **Expected results.** Within a session, the `linear` reference (its own read-in) should beat the set encoder on refit R², and that gap is reported. The interesting question is whether the set encoder beats fixed statistics (gate a) and matches a trained target read-in zero-shot (gate b).

## 6. Smoke-test finding and the SessionNorm fix (amendment 2)

**The finding.** As first specified (no normalization after pooling), the set encoder did not train. Over 1,020 steps on two training-pool sessions:

| Model | Latent SD | Train I_pred |
|---|---|---|
| set encoder | ~0.001 | 0.000 every epoch |
| stats baseline | — | 1.40 |

**Measured at initialization on Indy:**
- Per-feature temporal SD of the pooled vector: ~0.004 in the mean block, ~0.01 in the PMA block.
- PMA feature means: ~0.7.

**Why, in two parts:**
1. A mean over N neurons shrinks independent fluctuations by about 1/√N (~1/12 here).
2. The pooled vector is dominated by a session-constant part: which neurons were recorded, through their context, plus the PMA queries.

At the start, the latent noise (variance ≈ 1) therefore swamps a signal ~100× smaller, the critic sees noise, and there is no gradient.

- **Linear CPIC avoids this** because DCA initialization gives latents with SD ~1–5.
- **The stats baseline avoided it** because its statistics were standardized.

**Fixes tried:**
- **Fixed standardization** of the pooled features at initialization (constants from the training pool). The loss went non-finite: once φ changes, a fixed ×100–1000 amplification is far too large.
- **SessionNorm (adopted).** Standardize the summary per session:
  - in training, by the current single-session minibatch's statistics;
  - in evaluation, by the session's own train-split statistics.

  This is the latent analog of §0.8's per-session centering. It removes the session-constant offset and sets the scale adaptively as training proceeds. With it, the same check gives train I_pred rising steadily to 3.82 and held-out 3.04.

**Why SessionNorm is legitimate:**
- It is unlabeled.
- It is train-split only: evaluation never normalizes with test data, and the code raises if train statistics are missing.
- It is applied identically to the baseline, so gate (a) compares only "learned tokens vs fixed statistics".

**The cost.** Each new session needs one pass over its unlabeled train split to compute summary statistics. This is the same level of adaptation as the centering every WS2 "zero-shot" number already uses.

**Batch statistics and InfoNCE.** Every candidate future in a batch is normalized with the same statistics, so normalization cannot help the critic pick the positive. This is unlike the BatchNorm leak known from contrastive learning, where positives and negatives are normalized in different groups.

## 7. Alternatives rejected

- **Identity embeddings (POYO-style unit tokens).** Each unit gets a learned embedding vector.
  - A new population's units must be identified first: unit embeddings are learned per unit, with a gradient step on the target (POYO does this with behavior labels in its few-shot setting).
  - It is therefore not zero-shot. With behavior it breaks rule §0.1, and without behavior it is the adapter in another form.
  - WS8's context features are the label-free, training-free substitute.
- **Padding to a maximum N, with availability bits.** Forbidden by §0.2. It also gives column j a meaning again ("the j-th unit as listed"), which is arbitrary for sorted units.
- **Electrode or array-position embeddings.** Not comparable across animals or labs.
- **A nonlinear CPIC read-in on PCA of the target.** PCs are ordered by variance, not by function, so the PC basis does not correspond across populations. WS3 shows the orientation problem this leaves.
- **Sum pooling.** Its scale changes with N (64–181 units).
- **Larger k (token history), deeper φ, more queries.** Not searched, so as not to tune on outcomes. A follow-up needs a new amendment.

## 8. Comparators and what each outcome means

**Comparators:**
- **`stats`**: the symmetric-summary floor (gate a).
- **`adapter`**: a linear read-in trained on the target's unlabeled train split against the **same** frozen set-encoder critic, started from the WS3 critic-selected rotation of the target's PCs. It is the best "fit a new read-in" answer under the same critic (gate b).
  - WS3's own records cannot be compared on set (2): its 8 targets are all WS8 training sessions.
- **`linear`**: the per-session upper reference.

| (a) | (b) | (c) | Meaning | Next |
|---|---|---|---|---|
| fail | any | any | Per-neuron learning adds nothing over population statistics. The context-token design is not the answer | Stop WS8. Populations without correspondence use the adapter |
| pass | fail | any | The set encoder learns real structure, but zero-shot it is worse than adapting a linear read-in under the frozen critic | Use the set encoder as the adapter's start (new amendment) |
| pass | pass | fail | Scientifically worth it, too slow as built | Engineering first (e.g. compute φ on context once per session) |
| pass | pass | pass | Worth pursuing | Train on Indy + Loco, test on Perich |

- **Scope.** (b) on Loco and Perich decides whether a pass extends to a second animal and to a second lab.
- **Perich frozen-decoder R².** Cursor units and task differ across labs, so this number is flagged, not interpreted.
- **Before reading any R²:** WS4 found Perich velocity at offsets 5/10/15 has a low ceiling (~0.09 for raw units).

## 9. Running it (NERSC)

```bash
# once, on a login node: registry + context caches for all 59 sessions
uv run --extra dca python experiments/nov23/ws8_set_encoder.py prepare
# then (the evaluation array waits for training)
jid=$(sbatch --parsable scripts/nersc/ws8_train.sbatch)
sbatch --dependency=afterok:$jid scripts/nersc/ws8_eval.sbatch
sbatch scripts/nersc/ws8_linear.sbatch
sbatch scripts/nersc/ws8_cost.sbatch
# afterwards
uv run --extra dca python experiments/nov23/ws8_set_encoder.py summarize results/nov23
```
