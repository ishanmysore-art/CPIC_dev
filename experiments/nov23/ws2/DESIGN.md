# WS2 multi-session pretraining: design note

- **Code:**
  - `src/cpic/multisession.py`: `fit_pooled`, `pooled_epoch_batches`, `steps_per_epoch`;
  - `experiments/nov23/ws2_scaling.py`.
- **Tests:** `tests/test_ws2_scaling.py`.
- **NERSC:** `scripts/nersc/ws2_scaling_{small,mid,large}_commands.txt` and the matching `.sbatch` files.
- **Binding rules:** `experiments/nov23/PREREG.md`:
  - §0;
  - §2;
  - the Wed Nov 18 WS2 amendment, with sessions in `ws2_split.json`;
  - the second Nov 18 WS2 amendment, which fixes the implementation details below.

## 1. The question

On Nov 9, one CPIC model trained on one Indy session transferred zero-shot to other sessions in electrode space, and critic refinement improved it in 8/8 sessions.

WS2 asks the scaling question: **if CPIC is pretrained on K sessions instead of one, does it transfer better to sessions it has never seen, and does that improve as K grows?**

Rules that hold throughout:
- **Behavior-free.** Behavior never enters training, adaptation or model selection. It appears only in the decoders that read out the frozen model.
- **Unseen sessions.** The 7 evaluation sessions are never sources.

Pre-registered predictions (PREREG §2):
- **Primary.** Zero-shot frozen-decoder velocity R² on the evaluation sessions rises with K. The test is a Spearman ρ > 0 with permutation p < 0.05, *and* K=all beats K=1 in ≥ 6 of 7 sessions.
- **Secondary.** The gain from critic refinement shrinks as K grows: a model that has seen more sessions should need less per-session adaptation.

## 2. What is held fixed

| | |
|---|---|
| **Model** | CPIC benchmark recipe, unchanged: linear stochastic encoder, ydim 32, T 4, β 1e-3, batch 512, lr 1e-3, 10 epochs, DCA init. `CPIC.py` is not edited: every training step calls `model(past, future)`, the same forward pass `CPIC.fit` uses. |
| **Critic** | The WS6 factorized ConcatCritic, for every arm (`use_factorized_critic()`, recorded as `factorized_critic: true`). It computes the same function as the original critic; only the floating-point summation order differs. |
| **Data** | `get_session(name, PrepConfig(representation="electrode", fixed_coordinates=True))`: all 96 M1 electrodes, chronological 70/10/20 split with 30-bin gaps, √ + causal 30 s drift removal + per-session centering, all fit on that session's train split. |
| **Readout** | Linear decoders, window 3, offsets 5/10/15 bins, R² averaged over offsets. Cursor velocity is primary. Position, re-standardized per session, is reported for continuity with Nov 9. |
| **Seeds** | 0, 1, 2. |

## 3. Choices, alternatives, and why

### 3.1 One shared electrode read-in for all sessions (not per-session read-ins)

- **Chosen.** One linear encoder z = W x over the fixed 96 electrode columns, shared by every source session and applied unchanged to the evaluation sessions.
- **Why.** Within one Utah array, column *j* is the same physical channel every day, so a single 96-d read-in is well defined. It is also the only design that gives a **zero-shot** model for an unseen session: there is no read-in to learn for the new day.
- **Alternative rejected: per-session read-ins with a shared critic** (the LFADS "stitching" pattern).
  - It needs a read-in fit on each new session before anything can be evaluated, so it has no zero-shot arm.
  - It would also spend the electrode correspondence that Nov 9 showed carries most of the zero-shot transfer.
  - It stays listed as an optional ablation if Gate C holds (PLAN, WS2).
- **Caveat.** Because the read-in is shared through electrode correspondence, a WS2 gain can come from the objective *or* from averaging electrode statistics over more days. WS1's raw and PCA arms bound the second. The few-shot comparison against raw electrodes and PCA (§4.3) speaks to it here.

### 3.2 Single-session minibatches (the most important engineering choice)

- **Chosen.** Every minibatch holds windows from **one** session.
  1. Each epoch, each session's windows are shuffled and cut into full batches of 512.
  2. The order of all batches is then shuffled with the run's seed, so sessions are interleaved and each is visited in proportion to its length (`pooled_epoch_batches`).
- **Why.** The InfoNCE bound scores each true (past, future) pair against the *other futures in the same batch*.
  - **Mixed batches.** Many of those negatives come from other sessions. They differ from the positive in easy, non-dynamical ways: which electrodes are silent, residual rate offsets, noise level. The critic can pick out the positive by recognizing "same session" rather than "this future follows this past", which raises the bound without learning dynamics.
  - **Single-session batches.** Every negative shares the positive's session, so session identity carries no information and the critic must use the dynamics.
- **Alternative rejected: mixed batches.** Kept as the pre-registered ablation (§3.6), which tests this argument directly.
- **Remainder handling.** A session's last `n mod 512` windows do not fill a batch, so they are skipped *for that epoch*. A new shuffle each epoch skips different windows, so every window is used in expectation.
  - We do not pad or merge the leftovers, because a partial or merged batch would either change the log(batch) ceiling of the bound or mix sessions.
  - At K = 1 this differs from `CPIC.fit`, which keeps one partial batch per epoch. K = 1 therefore uses `fit_pooled` like every other K, so the comparison across K stays within one code path.
- **Windows never cross sessions.** A window starting at w spans bins [w, w + 2T) of its own session (w < n − 2T). Sessions are concatenated in memory only for indexing, never for windowing. Tests check that every window's bins are consecutive and from one session, in both modes.

### 3.3 Per-session centering ("normalization adaptation")

- **Chosen.** Each session, source or evaluation, is centered with its own train-split means.
  - Electrodes silent in a session are then exactly 0. This is zero-fill in a known, fixed coordinate.
  - There are no availability-indicator inputs (PREREG §0.2).
- **Why.** Day-to-day offset drift in electrode rates is the simplest nuisance between sessions. Removing it per session uses no labels.
- **Alternatives rejected:**
  - **Pooled centering**, one mean over all sources: it leaves a per-session offset, which is a session-identity cue for the critic (§3.2) and a bias for the decoder.
  - **Per-session z-scoring:** not the Nov 9 protocol. It also inflates near-silent electrodes.
  - **Learned per-session affine adapters:** these are adaptation, not normalization. In WS2, adaptation lives in the refinement arm.

### 3.4 DCA initialization on the list of sessions

- **Chosen.** `DCA_init` receives the list of source train arrays.
- **Why.** DCA computes its covariance matrices per array, so no lag window spans two sessions.
- **Rest of the schedule.** `fit_pooled` reproduces the rest of `CPIC.fit`: with an initialized encoder, only the critic trains (its own Adam) for epochs e < epochs/4, which is epochs 0–2 of 10. All parameters then train with a fresh Adam. β follows `_beta_at_epoch` (constant in the benchmark).

### 3.5 A frozen decoder fit on pooled source latents

- **Chosen.** For each readout and offset, one linear decoder is fit on the train latents of **all** source sessions together, then applied unchanged to every evaluation session.
  - The lag and offset design is built per session and stacked, so no decoding window or offset pairs a latent from one day with behavior from another.
  - Position is re-standardized with each session's own train statistics.
- **Why.** The decoder should be as much a product of "K sessions" as the encoder. A decoder fit on one arbitrary source would make the readout depend on which session was picked.
- **Alternative rejected: averaging one decoder per source session.** That is not a least-squares fit to any data, and with very different session lengths it overweights short sessions.

### 3.6 The step-matched control and the mixed-batch ablation (both at K = all)

- **Problem.** Ten epochs over pooled windows means K = all takes about 21× more optimizer steps than K = 1, so a K effect could simply be a "trained longer" effect.
- **Step-matched control.** K = all is trained for **exactly** the step count of a K = 1 run (`max_steps`).
  - There is one run per (K = 1 subset, seed). Each is paired with the K = 1 run it matches: 10 × floor((n − 8) / 512) steps for that subset's session.
  - These runs are averaged like K = 1: seeds first, then the matched subsets.
  - The critic-only warm-up keeps the same 30 % fraction of steps.
  - About 0.5 of one K = all epoch is seen, spread over all 21 sessions.
  - **Reading:** step-matched > K = 1 means *diversity* helps at fixed compute. K = all > step-matched means more steps on diverse data help further.
- **Mixed-batch ablation.** K = all with mixed minibatches; the prediction is a higher training bound without better transfer.
  - **Diagnostic.** For every model, the frozen critic's held-out bound on the source **test** windows is computed twice: with single-session batches and with mixed batches (`session_identity_bounds`).
  - A large mixed − single gap means the critic tells sessions apart. We expect that gap for the mixed-trained model.

### 3.7 Evaluation arms (per evaluation session, inside the same run)

- **Run structure.** Training happens once per (K, subset, seed, variant). That single model is evaluated on all 7 evaluation sessions in the same command, and its `state_dict` is saved to `$SCRATCH/cpic-ws2-models/ws2_scaling/<run_id>.pt` for the lockbox and figure steps.
- **Restarts.** A resubmitted run whose model exists but whose record does not reuses the saved model instead of retraining.

| arm | what it is | what it tells us |
|---|---|---|
| `zero_shot` | frozen pooled model; target centered with its own train means | the primary endpoint |
| `refine_pretrained` | read-in initialized at the pooled encoder, trained 10 epochs on the target's unlabeled train split against the **frozen pooled critic** (`fit_readin`, as Nov 9 Gate 3) | unsupervised adaptation |
| `refine_random` | same, with a matched frozen random critic | is it the *pretrained* critic? |
| `refine_fresh` | same, with a fresh critic trained jointly | is it pretraining at all? |
| `refine_pretrained_shuffled` | pretrained critic, trained on the target with every electrode circularly shifted (marginals kept, shared dynamics destroyed); evaluated on real data | does refinement need real dynamics? |
| `few_shot` | linear decoder fit on the **first** k minutes of the target's train split (k = 0.5, 1, 2, 5, full) on: frozen zero-shot latents, raw electrodes (96 × window 3), and target-fit PCA (d = 32, fit on the whole unlabeled train split) | how much labeled data the representation saves |
| bound | InfoNCE of the target test split under the frozen pooled critic: mean latents (primary neural metric) and sampled latents | a neural-only transfer metric |

**Few-shot details.**
- The labels come from the start of the split. That is what a user would have after recording for k minutes.
- The decoder is the same plain least-squares decoder for all three representations: no ridge, no tuning.
- Position is standardized with the labeled window's own statistics, so no label from beyond k minutes is used.
- Raw electrodes have 288 features. At 0.5 min (600 bins) that decoder is expected to overfit. That is the honest cost of having no representation, not a handicap we added.

### 3.8 What each run records

One `cpic.results` record per run: `results/nov23/ws2_scaling/<run_id>.json`. It contains:
- **Config:** K, subset, seed, variant, `factorized_critic: true`, `single_session_batches`, model config, PrepConfig, and the model path.
- **Training:** steps per epoch, total steps, warm-up steps, per-session window counts, final training bound, and the per-epoch history (in `extra`).
- **Per source session:** the held-out bound and in-distribution frozen-decoder R².
- **The session-identity diagnostic.**
- **Per evaluation session:** every arm above.
- **Exclusions:** sessions excluded for electrode-name mismatch (none expected).

## 4. Statistics (PREREG §2 as amended)

1. **Cells.** For each (K, evaluation session), average seeds within each subset, then average subsets. That gives 6 K values × 7 sessions.
2. **Primary ρ.** The mean of the 7 within-session Spearman correlations between K and zero-shot velocity R². "All" is coded as K = 21, the source-pool size; it only matters as the largest rank.
   - **Null.** K labels are permuted independently within each session, with 20,000 draws. The p-value is two-sided.
   - This is what "evaluation sessions as blocks" means: sessions differ a lot in overall R², and that level difference says nothing about K, so only each session's own ranking of K counts.
   - The pooled ρ over all 42 cells, under the same blocked null, is reported alongside but not used for the decision.
3. **Gap rule.** K = all − K = 1 must be > 0 in ≥ 6 of 7 sessions.
4. **Verdict.** *Supported* iff ρ > 0, p < 0.05, and the gap rule holds. No verdict is printed until every cell has data.
5. **Secondary curves.** The same blocked Spearman is applied to each of these vs K:
   - refined R²;
   - refinement gain (refined − zero-shot; predicted ρ < 0);
   - the random, fresh and shuffled controls;
   - the pooled-critic bound;
   - position R².

   Few-shot curves are reported per K, as means over sessions, against raw and PCA.
6. **Ablation comparisons** are reported per session, descriptively: step-matched − K = 1, K = all − step-matched, mixed − standard, and the training-bound and session-identity comparisons.

## 5. What each outcome would mean

| outcome | reading | next |
|---|---|---|
| ρ > 0, p < 0.05, ≥ 6/7 positive; refinement gain shrinks | Behavior-free multi-session pretraining improves transfer to unseen days; the model needs less per-day adaptation as it sees more days | Lockbox at K = all (Sat Nov 21); scale to Loco and Perich–Miller; per-session read-in ablation |
| Same, and step-matched ≈ K = all > K = 1 | The gain comes from **data diversity**, not extra training | Strong form of the claim |
| K = all > K = 1 but step-matched ≈ K = 1 | Diversity alone does not help at fixed steps; the gain needs both more data and more steps | Report as "more data and compute"; diversity is not shown |
| ρ ≈ 0 (flat curve) | One session's critic already captures the shared dynamics; the bottleneck is alignment, not pretraining scale | Invest in alignment (WS3) |
| Zero-shot flat but refined rises with K | Pretraining improves the critic as a refiner, not the zero-shot read-in | Report refined as the useful product |
| Few-shot: CPIC ≫ raw/PCA at 0.5–2 min, the advantage grows with K | The representation saves labeled data, which is useful even if zero-shot is modest | Lead with few-shot in the deck |
| CPIC ≈ PCA in few-shot and zero-shot | Gains come from electrode correspondence and averaging, not the objective (consistent with a WS1 "fail") | Say so; focus on the no-correspondence setting |
| Mixed batches: higher training bound, large mixed − single gap, transfer no better | Confirms that single-session batches are needed: the critic exploits session identity when allowed | Keep single-session batches; a slide for the "why" question |
| Mixed batches transfer *better* | Session identity is not the shortcut we feared, or cross-session negatives help as harder contrasts | Report; revisit the batch design before Fri freeze, on dev only |

## 6. Compute

- **Commands.** 60 in total, all from `ws2_scaling.py make-commands scripts/nersc`:

  | tier | runs |
  |---|---|
  | small | K = 1, 2, 4: 27 runs |
  | mid | K = 8, 16: 18 runs |
  | large | K = all: 3 runs, plus mixed (3) and step-matched (9) |

- **Per-run estimate**, on one A100 alone, from WS6's ~30 s per 50 k bins × 10 epochs:

  | phase | estimate |
  |---|---|
  | pooled training | ~0.4 min per source session (K = all ≈ 8 min); DCA init on the CPU adds ≲ 1–2 min |
  | refinement | 7 sessions × 4 arms × ~0.4 min ≈ 11 min (this dominates small K) |
  | few-shot and bounds | ~1 min |

  That is about 13 min at K = 1, 19 min at K = 16, and 22 min at K = all. Packing 4 runs per GPU roughly doubles wall time per run.
- **Time limits:** small 1 h 30, mid 2 h, large 2 h 30.
- **Restarts.** A timed-out run is resubmitted safely: records are never overwritten, and a saved model is reused.

**Launch on NERSC** (from the repo root, after pulling this branch):

```bash
uv sync --extra dca
export CPIC_SABES_DIR=$SCRATCH/cpic-data/real_data/M1 CPIC_CACHE_DIR=$SCRATCH/cpic-cache
PYTHONPATH=src uv run python experiments/nov23/ws2_scaling.py prepare      # fills/checks the cache for all 28 WS2 sessions; skips quickly if the inventory job already cached them
sbatch scripts/nersc/ws2_scaling_small.sbatch    # K = 1, 2, 4  (7 array tasks)
sbatch scripts/nersc/ws2_scaling_mid.sbatch      # K = 8, 16    (5 array tasks)
sbatch scripts/nersc/ws2_scaling_large.sbatch    # K = all, mixed, step-matched (4 array tasks)
PYTHONPATH=src uv run python experiments/nov23/ws2_scaling.py summarize results/nov23
```

Submit in the order shown so the small-K runs queue first and their results arrive first. Models land in `$SCRATCH/cpic-ws2-models/ws2_scaling/`, records in `results/nov23/ws2_scaling/`, the summary in `results/nov23/ws2_scaling_summary.json`.

## 7. Known limitations

- **Electrode correspondence is assumed.** Any WS2 gain may partly reflect averaging electrode statistics. WS1 baselines and the few-shot raw/PCA arms are the checks.
- **K = all is a single subset**, so its seed spread is the only uncertainty at that K.
- **Subsets are not nested across K.** They are drawn independently, date-stratified. A K = 2 subset need not contain the K = 1 session. The Spearman test treats each K's mean over 3 subsets as one value.
- **Step counts grow with K by design.** The step-matched control addresses this at K = all only, not at intermediate K.
