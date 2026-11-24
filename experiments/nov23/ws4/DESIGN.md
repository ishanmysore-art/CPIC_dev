# WS4 design: within-session missing neurons on a second dataset

Code:
- loader: `src/cpic/exp_utils/perich.py`;
- experiment: `experiments/nov23/ws4_masking.py`;
- tests: `tests/test_perich_loader.py`, `tests/test_ws4_masking.py`.

Pre-registration: the WS4 amendment in `experiments/nov23/PREREG.md`. Session list: `experiments/nov23/ws4_sessions.json`.

## 1. What question does this answer?

> If some of a session's sorted units go missing (zero-filled), does a CPIC model trained with zero-fill dropout keep its latent coordinates usable by a decoder that was fit on the clean recording? Does that hold on a second, public dataset?

This answers the group's Nov 9 request: "run the masking strategy on another dataset for initial findings". It is deliberately **not** the cross-session question. On Nov 9, a dropout-trained source did not improve transfer to a new session. WS4 asks the narrower question that dropout was designed for (section 5).

## 2. The second dataset: Perich, Miller et al. (DANDI 000688)

### 2.1 What the files contain

Inspected with pynwb and h5py on three files:
- sub-C 2013-10-22, sub-M 2015-06-12, sub-T 2013-08-19;
- DANDI version 0.250122.1735, sha256-verified by `scripts/fetch/fetch_public.py`.

| Part | Content |
|---|---|
| Electrodes | One or two 96-channel Utah arrays (`electrode_group_M1`, `electrode_group_PMd`), with label (`elecM1bankApin1`), bank, pin and location |
| Units | **Sorted units only**: spike times, one electrode per unit, waveforms. No quality labels. No unsorted threshold crossings |
| Behavior | `cursor_pos` (cm), `cursor_vel`, `cursor_acc`, all on one 100 Hz clock with **no gaps** |
| Trials | Start/stop, target onset, go cue, target id, outcome (R/A/F/I). Trials tile the recording with about 0.25 s inter-trial intervals and cover 87–94% of it |

Spikes continue through inter-trial intervals and before the first trial. No 1 s window in any inspected file is free of spikes.

### 2.2 Why the loader reads with h5py, not pynwb

pynwb's `io.read()` took **412 s** to open one 36 MB file on this machine: it builds the full object tree and loads the namespace. The loader needs four arrays and never needs the per-spike waveforms. So `load_perich_session` reads the standard NWB paths directly with h5py:
- `units/spike_times[_index]`;
- `units/electrodes[_index]`;
- the electrodes table;
- `processing/behavior/Position/cursor_pos`.

This also means NERSC runs need no extra package.

pynwb is still used where it is the right tool:
- inspection;
- writing the synthetic test file.

The test checks the h5py reader against pynwb's own view of the same file (`test_matches_pynwb_view`). pynwb is the optional extra `nwb`.

### 2.3 Representations

| Representation | Columns |
|---|---|
| `unit` | One column per sorted unit on the region's electrodes, ordered by (electrode, unit id) |
| `electrode` | One column per electrode of the region, summing its sorted units. An electrode without a sorted unit is all zeros |

The `electrode` representation is **not** the Sabes one: Sabes "electrode" columns include unsorted threshold crossings, and this dataset stores none.

WS4 uses `unit` only, so the difference does not matter here.

## 3. Why continuous binning

The loader bins the whole recording into uniform 50 ms bins:
- bins start at the first behavior-clock sample (the file's time base, as Sabes' `t`) and end at its last;
- trial intervals are never used to choose bins;
- inter-trial intervals and pre-trial periods are kept.

Reasons:
1. **Segmenting by trials uses behavior to choose the training data.** Trial boundaries are behavioral events (target onset, go cue, reward). Training only on within-trial windows conditions the pretraining distribution on the task. That is behavior entering pretraining by the back door, which §0.1 forbids. The group's earlier MC_Maze loader did exactly this, so it is not reused.
2. **CPIC predicts the future from the past across all time.** Cutting at trial edges would discard every window that crosses an edge. It would also make the windows the model sees depend on task timing.
3. **Same contract as the Sabes loader**, so `prepare_session`, the chronological 70/10/20 split, the 30-bin gaps and the train-only preprocessing are unchanged.
4. **The recordings are continuous.** The 100 Hz behavior clock has no jumps in any inspected file, and spikes continue between trials. So uniform bins describe real recorded time, not padding.

### What would happen with a gap

If a behavior clock jumped:
- the bins inside the jump would still exist;
- spikes in it would be counted;
- kinematics would be linearly interpolated across it;
- the causal 30 s drift filter would run straight through it, so a long pause would put a step into the drift estimate.

So the loader reports every jump longer than 1 s (`clock_gaps_s`, kept in the cache and the inventory). WS4 **excludes** any session with such a jump rather than patching it. The loader also reports the longest run of bins with no spike in any region column (`longest_silent_run_s`).

### Velocity audit (readout only)

The readout velocity is the finite difference of the binned cursor position: the same function, `cpic.evaluation.cursor_velocity`, as for Sabes.

Its correlation with the file's own `cursor_vel` (interpolated to bin centers) was 0.81 / 0.86 (C, x/y), 0.83 / 0.97 (M) and 1.00 / 1.00 (T). The file's velocity is presumably filtered differently.

Both arms of every comparison share the same target, so this cannot bias a paired gap. It does put a ceiling on Perich R² that differs from Sabes. That is one reason the three-way comparison is reported per dataset, not pooled.

## 4. Which sessions, and why only monkey C from Perich

Before any modeling, sorted-unit counts were read for every center-out (CO) session of C and M. The same loader and the same train-split preprocessing ran over HTTP range reads; only neural metadata and spike times were read.

| Subject | M1 sorted units per CO session | Notes |
|---|---|---|
| C | 36–95 (53 sessions) | Both arrays only from Sep 2016 |
| M | 10–52 (22 sessions) | |
| T | ≤ 12 | Essentially a PMd monkey |
| J | ≤ 38 | Essentially a PMd monkey |
| Indy (Sabes) | ~110–130 | |
| Loco (Sabes) | 103–181 | |

**Rule (neural-only, fixed before any WS4 run):** a session is included if it has
- at least **64 = 2 × ydim** sorted M1 units passing the train-split 0.5 Hz filter;
- no behavior-clock jump longer than 1 s;
- where the loader reports it (Perich), no stretch longer than 5 s without any spike.

None of the 75 C/M center-out files has a clock jump. One, `sub-M_ses-CO-20150512`, has a 599 s stretch with no M1 spike at all: a recording dropout that continuous binning would otherwise feed to the model as real silence. It already fails the unit rule; the silent-run rule exists so that such a session can never enter.

Why 2 × ydim:
- **The latent stays a compression.** With ydim 32 and close to 32 units, the linear encoder is nearly square. DCA initialization fails outright below 32 units, because it needs d ≤ N.
- **Kept units still cover the latent at the highest masking level.** At 50% missing, at least 32 units remain, so the masked encoder is not forced to be rank-deficient by construction, and the retrained-subset ceiling (section 6.3) can still be fit with the protocol's ydim.

The rule is applied identically to all three datasets.

Consequences:
- Perich contributes only monkey C: **21 sessions** (64–95 units, 2013–2016), listed in `ws4_sessions.json` under `expected_included` together with the per-session counts behind them.
- M has no CO session with 64 M1 units.
- Generality across animals comes from the three-way comparison instead: C, Indy and Loco are three monkeys from two labs, all M1 Utah arrays.

Alternatives considered and rejected:

| Alternative | Why rejected |
|---|---|
| Use ydim 16 for Perich | Changes the model between datasets, so a dataset difference could not be separated from a model difference. Also changes the benchmark recipe that every other workstream uses |
| Pool M1+PMd for M | Changes the region between datasets and mixes two areas with different dynamics. It would let M in, but answer a different question |
| A lower threshold (for example 40) | Admits nearly square encoders, where "robustness of the latent" is close to "robustness of the raw units" |
| A seeded subset of C | Unnecessary: all of C's eligible sessions cost about 5 GPU-hours |

All 28 Indy dev sessions and all 10 Loco sessions are candidates. Lockbox sessions are never candidates (tested).

## 5. How masking differs from cross-session change

| | Within-session missing units (WS4) | A new session (Nov 9, WS1–WS3) |
|---|---|---|
| Which units | The same neurons, minus a known subset | Different neurons on many electrodes |
| Column identity | Unchanged: missing column j is still unit j | Unit columns have no correspondence; electrode columns are re-sorted neurons |
| Rates, offsets | Unchanged for kept units | Drift, gains and offsets change |
| Dynamics, task | Identical | Can change (for example the workspace shift on Apr 19 / Jun 22) |
| What zero-fill means | The unit is at its training mean (centered per column) | Nothing: it is not the right model of the change |

Zero-fill dropout trains the encoder to tolerate exactly the left column: coordinates that disappear and sit at their mean. A new session mostly changes *what the kept coordinates contain*, which dropout never simulates.

So the Nov 9 null result (dropout did not help transfer) does not predict the WS4 result. WS4 tests dropout on the perturbation it actually models.

## 6. The experiment

### 6.1 Training arms

All arms use the CPIC benchmark recipe unchanged:
- linear encoder, ydim 32, T 4, β 1e-3, batch 512, lr 1e-3, 10 epochs;
- DCA initialization **on the clean training split**.

| Arm | Dropout during training |
|---|---|
| `none` | none |
| `iid` | each minibatch: p ~ U(0, 0.5), each unit zeroed independently with probability p |
| `grouped` | each minibatch: p ~ U(0, 0.5), each **electrode** zeroed with probability p, with all its units |
| `iid_p25` (secondary) | `CPIC.fit(neuron_dropout_p=0.25)` exactly as-is: the monograph's setting |
| `subset` (ceiling) | no dropout, retrained on only the units kept by the first iid evaluation mask at 10/25/50% missing |

**How the dropout is applied.**
- `CPIC.fit` already has zero-fill dropout: `neuron_dropout_p`. Each minibatch it draws one uniform per unit from its own generator and keeps the unit if the uniform is at least p. One mask is shared by every window, time step, past and future.
- It only supports a fixed p and independent units. `CPIC.py` must not change.
- So `MinibatchDropout` registers a forward pre-hook on the CPIC module for the duration of `fit`. `fit` calls the module once per minibatch, so the hook applies the same operation (same mask shape, generator placement and comparison), with two generalizations:
  - p is drawn per minibatch from its own numpy generator;
  - the uniforms can be drawn per group (electrode) instead of per unit.
- `test_fixed_p_hook_reproduces_neuron_dropout_p` shows that with p fixed and per-unit groups, the hook gives **bit-identical** trained weights to `neuron_dropout_p`. The hook is CPIC's own mechanism, not a new one.
- Its generators are separate from torch's global RNG. So batch order, latent noise and DCA init are identical across arms of a seed, and **the only difference between arms is the masks**.

**Why p ~ U(0, 0.5) and not a fixed p.**
- At evaluation the model faces 10%, 25% and 50% missing. A fixed training p teaches one missingness level.
- A uniform p over [0, 0.5] covers the whole evaluated range, with an expected kept fraction of 0.75.
- The monograph's fixed 25% is kept as the secondary arm `iid_p25`, so the two are directly comparable.

**Why grouped.**
- On a Utah array, a lost electrode (broken channel, noise, a failed sort) takes all of its units at once.
- Units on one electrode are correlated (shared noise, sorting splits). Iid dropout can be "cheated" by a model that reads the same signal from two units on one electrode.
- Grouped dropout removes that redundancy during training and tests whether a model can be robust to the realistic failure.
- Units per electrode: 1–4 in both datasets.

### 6.2 Evaluation masks

Masks:
- iid: exactly round(q·N) units;
- grouped: whole electrodes in a random order until at least round(q·N) units are dropped. The overshoot is at most one electrode's units minus one, and the actual fraction is recorded.

Levels and repeats:
- q ∈ {10, 25, 50}% for both kinds;
- plus iid at 75% and 90% for the redundancy curve;
- 5 masks per (kind, level).

Every mask is seeded only by (`EVAL_MASK_SEED`, kind, level, repeat). So all arms and all three training seeds face the **same masks**, and the comparisons are paired.

A mask zero-fills the same columns in the train, val and test splits: a recording that lacks those units throughout.

### 6.3 Readouts

Behavior enters only here, after training.

| Readout | What it measures |
|---|---|
| **Frozen decoder (primary)** | Linear decoders (window 3, offsets 5/10/15) fit on the model's **clean** train latents, applied unchanged to **masked** test latents. "Do the latent coordinates keep their meaning when units go missing?" This is the readout a downstream decoder or BCI would actually experience |
| Frozen decoder at offset 0 (secondary) | The same frozen decoder at offset 0. Concurrent decoding has a much higher ceiling on Perich's short center-out reaches (section 6.5) |
| Refit probe | Decoders refit on masked train latents, scored on masked test latents: how much behavioral information survives, whatever the coordinates |
| Held-out bound | InfoNCE predictive bound of masked test data under the model's own critic: the neural-only view of the same question |
| Latent change | Clean vs masked test latents: mean shift, rms displacement, variance ratio. Separates *translation* of the latent (the monograph's failure mechanism) from *attenuation* |
| Subset ceiling | A no-dropout CPIC trained only on the kept units (10/25/50% iid, mask 0). This is what those units can support when the model knows its population |

The subset ceiling allows a decomposition:

> clean − masked frozen = (clean − ceiling) [information truly lost] + (ceiling − masked frozen) [robustness gap]

Dropout can only close the robustness gap.

**Redundancy curve.** Bound and velocity R² vs the number of kept units:
- for every arm under masking (evaluation only, 0–90% missing);
- for the retrained subset ceiling (10–50%).

### 6.5 Why the offsets matter on Perich

The §0.5 protocol decodes velocity 5, 10 and 15 bins (250–750 ms) **after** the latent window. On the excluded smoke session (C 2013-10-22, 40 units), a linear decoder on the raw units reached:

| Decoding offset | Finite-difference velocity | File `cursor_vel` |
|---|---|---|
| 0 | 0.292 | 0.278 |
| −5, −2 | 0.218 | 0.206 |
| 5/10/15 (protocol) | 0.087 | 0.074 |

Two conclusions:
- **The low R² comes from the offsets, not the velocity definition.** The finite difference matches the file's velocity.
- **The protocol readout has a low ceiling on Perich.** Center-out reaches last well under a second, so 250–750 ms ahead is mostly the next movement phase, and gaps between arms are compressed.

§0.5 binds the primary readout, so it stays. Offset 0 is pre-registered as a secondary readout, the more sensitive one on this dataset.

### 6.4 Primary endpoint and decision rule

Per session:
- Δ = frozen-decoder velocity R² of `iid` minus `none`, at 25% iid missing;
- each value is averaged over the 5 masks, then over the 3 seeds.

**Supported on a dataset if** Δ > 0 in at least 75% of its sessions **and** a two-sided Wilcoxon signed-rank p < 0.05. This is the same form as PREREG §1, and Wilcoxon is used only with 10 or more sessions (§0.6); below that, the sign test is reported and the verdict is "n/a".

Datasets:
- **Perich is the pre-registered primary dataset**, because it is the group's question;
- Indy and Loco get the same rule as replications.

Secondary endpoints are listed in the amendment.

## 7. Relation to the monograph's results

`CPIC_Research_Monograph_Missing_Neurons.pdf` asked the same frozen-vs-refit question. Its setting:
- one Indy session (2016-06-27), the 109-unit legacy pipeline, one seed;
- a fixed 25% zero-fill dropout.

Its linear findings:
- dropout and explicit availability bits kept clean R² near 0.30;
- they left frozen R² at 50% missing near **0.157 in all four conditions**;
- dropout "did not meaningfully improve frozen decoding".

The nonlinear (MLP) failures traced to availability features and β, which are not in scope here: WS4 is linear and has no availability bits, by rule.

What WS4 changes:
1. **Corrected pipeline.** The monograph's preprocessing subtracted **one scalar mean**, not a mean per neuron. So a zero-filled unit was not at its own baseline, and masking translated the latent. Its own diagnosis was that large paired latent translations explained catastrophic frozen error. Here every column is centered with its own train mean, so zero-fill is mean imputation in a known coordinate. The mean shift should be much smaller; the latent-change readout checks this.

   The code smoke run (an excluded 40-unit session, no DCA, one seed; not evidence) behaved this way. At 25% iid missing, the latent mean shifted by 0.05 against a clean latent spread of 3.5, while latent variance fell to 63%. Masking attenuated the latent rather than translating it.
2. The 0.5 Hz unit filter is fit on the train split, not the whole session, and the last-sorted-unit-row bug is fixed.
3. **3 seeds, many sessions, three datasets**, so the claim is session-level with a test, not one run.
4. **Uniform p and grouped dropout**, not one fixed p.
5. A **retrained-subset ceiling**, so "dropout did not help" can be read as "nothing could have helped" or "a robustness gap remained".

## 8. What each outcome would mean

| Outcome | Reading | Next |
|---|---|---|
| Primary supported on Perich, and on Indy/Loco | Zero-fill dropout buys within-session robustness of the latent coordinates on every dataset. The monograph's null was a property of its pipeline (scalar centering) or its single run | Use dropout-trained models wherever units can drop out. Report the clean-cost endpoint alongside |
| Supported on Perich only | Robustness gains depend on the population: Perich's populations are about half the size of Sabes', so each unit matters more and there is more to gain | Relate Δ to units per latent dim across sessions (exploratory) |
| Not supported anywhere, robustness gap ≈ 0 (masked frozen ≈ subset ceiling) | The no-dropout model is already as robust as possible. The loss under masking is real information loss, not coordinate fragility | Masking is not a problem worth solving for linear CPIC under per-unit centering |
| Not supported, gap large | Linear zero-fill dropout cannot make the coordinates robust. Something in the representation (not the training perturbation) must change | Revisit the encoder family. Availability bits stay off-limits |
| Grouped > iid on grouped masks | Matching the training perturbation to the real failure structure matters; electrode-mates carry redundant signal | Prefer grouped dropout for array data |
| Clean cost significant (iid < none at 0%) | Robustness is bought with clean performance | Report both, and do not adopt dropout by default |
| `iid_p25` ≈ `iid` | The p distribution does not matter | Simplest setting suffices |

## 9. Compute and commands

- 21 Perich + 10 Loco + 28 Indy = 59 sessions × 5 arms × 3 seeds = 885 commands.
- A local CPU run of one arm on a 40-unit, 10-minute session took about 170 s (113 s training, 49 s for 41 evaluation masks). An A100 should be much faster; the 60-minute C sessions from March 2015 are the longest.
- The `subset` arm fits 3 models; the others fit 1 and evaluate 41 masks.
- Packed 8 per A100 with `scripts/nersc/pack_runs.py`.
- The commands are in `scripts/nersc/ws4_masking_commands.txt`, packed into `scripts/nersc/ws4_masking.sbatch` (111 array tasks, 8 runs per A100, 3 h each).

### Exact NERSC sequence

Run from `~/CPIC_dev`, on the merged branch:

```bash
# 1. Data, once (skips files already present and verified). Only the 75 candidate sessions are needed.
python scripts/fetch/fetch_public.py perich --dest $SCRATCH/cpic-data/dandi/000688

# 2. Inclusion check: fills the session cache (CPU, login node is fine), writes
#    results/nov23/ws4_masking/selection.json, and prints whether the committed sbatch matches.
export CPIC_SABES_DIR=$SCRATCH/cpic-data/real_data/M1 CPIC_PERICH_DIR=$SCRATCH/cpic-data/dandi/000688 \
       CPIC_CACHE_DIR=$SCRATCH/cpic-cache PYTHONPATH=src
uv run --extra dca python experiments/nov23/ws4_masking.py select --out results/nov23

# 3. Only if step 2 printed "selection equals the forecast":
sbatch scripts/nersc/ws4_masking.sbatch

# 4. After the array finishes:
uv run python experiments/nov23/ws4_masking.py summarize --out results/nov23
```

If step 2 reports a difference:
1. Do not launch.
2. Inspect `selection.json`.
3. If the difference is understood, regenerate the commands with `ws4_masking.py commands --out results/nov23 --path scripts/nersc/ws4_masking_commands.txt` (no `--forecast`), then re-run `pack_runs.py`.

Every `run` re-checks the rule anyway, so an excluded session never writes a record.

## 10. Incident: loco_20170213_02 trained to NaN (fixed Nov 23)

**What happened.** The session has 33,793 train windows = 66 × 512 + 1. `CPIC.fit` keeps the partial last minibatch, so every epoch ended with a minibatch of one window. The leave-one-out `infonce_upper` compression bound needs at least one other window in the minibatch: on one window it is 0/0, so the loss was NaN. From the first joint epoch the gradients, and then the weights, were NaN too.

**The fix.** `CPIC.fit` (and `SparseCPIC.fit`) now skip a minibatch with fewer than 2 windows when `infonce_upper` is used.

**Why the fix changes no existing result.**
- A run with such a minibatch could never finish: every epoch loss was NaN, so `fit` raised.
- Every run that did finish never enters the new branch.

Only the 15 runs of this session are rerun (PREREG amendment of Nov 23).

## 11. Known limitations

- **Smaller populations.** Perich's populations (64–95 units) are smaller than Sabes' (100–180). The d/N ratio is therefore larger on Perich, which is a dataset difference, not a nuisance to remove.
- **Different velocity convention.** Perich's finite-difference velocity is a different (noisier) target than its stored `cursor_vel` (section 3).
- **Unmasked DCA init.** DCA initialization sees unmasked training data in every arm. It is identical across arms, so it cannot create a paired difference.
- **Own critic.** The held-out bound uses each model's own critic. Dropout-trained critics learned on masked inputs, so bound gaps compare objectives as well as encoders.
- **Not tested here.** Session-to-session electrode transfer on Perich (PLAN WS4 item 4) is not part of this amendment.
