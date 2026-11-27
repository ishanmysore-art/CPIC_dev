# Nov 23 milestone: pre-registration

**Committed Mon Nov 16, 2026, before any session beyond the 9 Nov 9 sessions was loaded.** Git history timestamps this file.

How amendments work:
- Each workstream adds a dated section *before* its main runs.
- A later change is a new dated amendment that says what changed and why. Earlier text is never edited.

## 0. Global rules

1. **No behavior in representation learning.**
   - No behavioral variable or label may enter pretraining, read-in adaptation, alignment, consistency losses, or model or hyperparameter selection.
   - Behavior appears only in readouts: frozen decoders, refit probes, and few-shot decoders.
   - Inventory audits may read it.
2. **Inputs.**
   - No availability-indicator inputs.
   - Zero-filling is used only inside known, fixed coordinates. Example: an electrode that is silent in a session is exactly 0 after per-session centering.
3. **Lockbox.**
   - `session_roles.json`, produced by `lockbox.py` with seed 20261116, assigns 9 Indy sessions on 8 days to the lockbox. The draw is from names and dates only.
   - The registry refuses to load lockbox sessions unless `CPIC_LOCKBOX_UNLOCKED=1`.
   - Lockbox sessions are evaluated **once**, Sat Nov 21, with the recipe frozen at Fri Nov 20 23:59.
   - Lockbox numbers are reported whatever they show.
4. **Development pool.** The 28 remaining Indy sessions, including the 9 seen on Nov 9. All method choices are made here, using neural-only criteria.
5. **Primary readout.** For every new experiment it is **frozen-decoder cursor-velocity R²**, averaged over decoder offsets 5/10/15 bins (window 3).
   - Re-standardized position R² is reported for continuity with Nov 9.
   - Reason, declared before any new run: on Nov 9, sessions with a shifted cursor workspace (Apr 19, Jun 22) confounded position R² with task-layout change. Velocity is insensitive to workspace offset.
6. **Units of analysis.**
   - Cross-session claims use sessions as the unit, with seeds averaged first.
   - Seeds and block bootstraps give within-session CIs only.
   - Session-level tests are two-sided: sign counts, exact binomial or sign test, and Wilcoxon signed-rank with 10 or more sessions.
7. **Protocol.** Inherited from Nov 9 and unchanged:
   - preprocessing: chronological 70/10/20 split, 30-bin gaps, train-only preprocessing (√, causal 30 s drift removal, per-feature centering);
   - model: CPIC benchmark config (linear encoder, ydim 32, T 4, β 1e-3, batch 512, lr 1e-3, 10 epochs, DCA init);
   - three seeds.
8. **Session-dependent processing.** Within one array, multi-session work uses all channels of the region (fixed coordinates). Each session is centered with its own training-split means. This is labeled "normalization adaptation" and is unlabeled.

## 1. WS1 baselines: does the CPIC objective matter for cross-session transfer?

**Setting.** Nov 9 electrode-space transfer, source `indy_20160627_01`, with every dev-pool target.

**Arms.** Every arm uses the same inputs, splits and readout.
- Latent-predictive and neural-only: DCA (d=32, T=4), CPC (CPIC with β=0), CEBRA-Time (single-session per target, then neural-only Procrustes).
- References: raw-electrode linear decoder (no representation), PCA (d=32), and an FA stabilizer (Degenhart et al. 2020: FA d=32, Procrustes on the loadings of stable electrodes).
- Zero-shot for every arm. Neural-only refinement where it is defined.

**Primary endpoint.** For each baseline b, the per-session paired gap Δ_b is CPIC zero-shot minus b zero-shot, in frozen-decoder velocity R².

**Decision.** "CPIC objective adds to zero-shot transfer over b" requires Δ_b > 0 in at least 75% of dev sessions *and* a two-sided Wilcoxon p < 0.05.
- If this fails for every reference baseline (raw electrodes, PCA, FA), we report that electrode correspondence, not the objective, carries zero-shot transfer.
- The refined arm is analyzed the same way as a secondary endpoint.

## 2. WS2 multi-session pretraining: does transfer to unseen sessions improve with the number of pretraining sessions K?

**Model.** CPIC unchanged, trained on K dev sessions pooled in the fixed 96-electrode coordinate system.
- Every minibatch comes from one session; sessions are interleaved across batches.
- Windows never cross session or segment boundaries.
- The frozen decoder is fit on pooled source latents.

**Design.**
- K ∈ {1, 2, 4, 8, 16}, plus "all" (every dev session except the evaluation set).
- For each K, 3 seeds × 3 date-stratified random source subsets.
- Evaluation on a fixed held-out set of 6 dev sessions, chosen by seeded date-stratified draw and recorded in the WS2 amendment before training.
- Evaluation is once more on the lockbox, for K="all" only.

**Primary endpoint.** Spearman ρ between K and zero-shot frozen-decoder velocity R². R² is averaged over seeds and subsets per (K, evaluation session). The test is a two-sided permutation test over K with evaluation sessions as blocks.

**Supported if:** ρ > 0 with p < 0.05, *and* the K="all" minus K=1 gap is positive in at least 5 of 6 held-out evaluation sessions.

**Secondary:**
- critic-refined frozen R² vs K;
- refinement gain vs K (predicted to shrink);
- the few-shot decoding curve (k labeled target minutes ∈ {0.5, 1, 2, 5, full}) on frozen latents vs raw electrodes and PCA;
- held-out InfoNCE under the frozen critic on unseen sessions.

**Ablation.** Mixed-session minibatches at K="all". The prediction is that they inflate the training bound without improving transfer.

## 3. WS3 alignment without correspondence: can the frozen critic select the right orientation?

**Setting.**
- The Nov 9 synthetic two-population Lorenz system.
- Pseudo-populations at overlaps 0, 0.5 and 1 (3 partitions × 3 seeds).
- Then sorted-unit representations of dev sessions, where no correspondence is assumed.

**Method.**
1. Initialize the target read-in as R · PCA_B (the target's own top-32 PCs, unlabeled).
2. Draw M Haar-random orthogonal R.
3. Select the start with the highest frozen source critic bound on the target's unlabeled training data (neural-only).
4. Refine with a rotation-only parametrization, then optionally per-feature gain.

M ∈ {1, 8, 32, 128}.

**Controls:** the same selection with a matched random critic, and random selection (M=1).

**Primary endpoint.** Direct latent R² against simultaneous source latents (pseudo-populations), at overlap 0 and M=128.

**Supported if:** R² ≥ 0.8 in at least 2 of 3 partitions (seed-median) *and* the random-critic selector stays below 0.5 in all partitions.
- **Secondary:** selection accuracy (whether the chosen start lies within 60° per plane of the oracle rotation), and frozen-decoder velocity R².
- **Side hypothesis:** Haar-start failures in the Nov 9 basin test come from planes near 180°. Tested with controlled starts at 150°, 165° and 180° in one plane. Supported if recovery falls below 50% at 165–180° and stays at or above 90% at 150°.

## 4. WS4 and WS5

Their sections are added as dated amendments before their main runs:
- WS4: Perich–Miller masking.
- WS5: Loco replication, the powered predictor test, and mechanism.

The powered predictor test reuses the Nov 9 hypothesis and decision rule unchanged, with all dev sessions as targets.

## Amendment, Mon Nov 16, 2026: WS3 implementation details (before any WS3 run)

Nothing in §3's primary endpoint, thresholds or controls changes. This amendment fixes details that §3 leaves open, adds secondary readouts, and adds one secondary arm. Rationale: `experiments/nov23/ws3/DESIGN.md`.

1. **"R · PCA_B" made exact.**
   - The read-in is z = C Q S⁻¹P(x − m) + μ, with S⁻¹P(x − m) the target's whitened top-32 PC scores. C and μ are the symmetric square root of the source latent covariance and the source latent mean, both from source training latents (neural-only).
   - Q is the searched orthogonal matrix (Haar over O(d)).
   - With this, every candidate matches the source latent mean and covariance on training data.
2. **Candidates and scores.**
   - 128 Haar draws per run, nested across M (M = k uses the first k).
   - Each candidate is scored on the same 8 × 512 target training windows.
   - M = 1 takes the first draw.
3. **Refinement.**
   - Rotation stage: Q ← expm(A − Aᵀ)Q₀, 600 Adam steps, learning rate 1e-2, batch 512 (the Nov 9 basin-test settings).
   - Optional gain stage: per-input-feature gain, 300 steps, with Q fixed.
   - **The primary endpoint uses the rotation stage.** The gain stage is secondary.
4. **Random-critic control.** The matched random critic (`random_critic_like`, seed + 10000) both selects and refines.
5. **Oracle.** Q* is orthogonal Procrustes from whitened target scores to whitened simultaneous source latents (train split). It is a reference, never a method.
6. **Selection accuracy.** It is reported as pre-registered: every plane within 60° of Q*. At d = 32 this is about 0 by construction, because no Haar draw comes within 60° in every plane (DESIGN.md §4.2). It is therefore supplemented by these secondary readouts:
   - determinant agreement with Q*;
   - basin accuracy: the refined Q within 60° of Q*;
   - mean angle to Q*;
   - the percentile of Q*'s own score among the 128 candidate scores, per critic.
7. **Secondary arm (top-k).** Refine the k = 4 best-scoring of M starts, then keep the one with the highest refined training bound. It is evaluated with the same thresholds and its own matched random-critic arm, and labeled secondary.
8. **Extra readouts.**
   - Direct R² against point-reflected source latents (2μ − z).
   - Synthetic setting only: direct R² against Lorenz-symmetry-mapped source latents.
   - The target PCA refit-probe ceiling.
9. **Sessions and seeds.**
   - Sorted-unit setting: source `indy_20160627_01`; targets are the 8 Nov 9 targets (all in the dev pool), 3 seeds.
   - Synthetic setting: 3 seeds.
10. **Side test.** Primary cells: one plane at 150°, 165° and 180° (other planes 0), orthogonal map, 10 starts × 3 source seeds. The §3 rule is applied unchanged. Added starts:
    - all planes at 120°, 150° and 180°;
    - a single reflection;
    - Haar starts split by determinant.

## Amendment, Wed Nov 18, 2026: WS2 design details (before any WS2 code or run)

Nothing in §2's primary endpoint or decision rule changes. This amendment fixes the details §2 left open.

1. **Sessions.** `ws2_split.py` (seed 20261118) fixes the evaluation sessions and the source subsets from names only. Its committed output, `ws2_split.json`, is binding.
   - Six date-stratified evaluation days, with same-day sessions kept together. These sessions are never pretraining sources.
   - For each K ∈ {1, 2, 4, 8, 16}: 3 date-stratified source subsets drawn from the remaining dev sessions.
   - K = "all": the whole source pool.
   - The lockbox is evaluated only for K = "all", on Sat Nov 21.
2. **Coordinates.**
   - All 96 M1 electrodes of the array (`PrepConfig(representation="electrode", fixed_coordinates=True)`).
   - Each session is centered with its own train-split means (normalization adaptation, unlabeled).
   - Electrodes silent in a session are exactly 0.
   - Sessions whose channel names differ from the source pool's are excluded and listed. None are expected.
3. **Training.**
   - The CPIC benchmark recipe is unchanged.
   - DCA initialization is fit on the list of source train arrays.
   - 10 epochs over the pooled source train windows. The step count therefore grows with K, and it is recorded.
   - Every minibatch is drawn from one session, with sessions visited in a seeded shuffled order.
   - The WS6 factorized critic is used for **every** WS2 arm and recorded in the config.
4. **Step-matched control.** K = "all" trained for the same number of optimizer steps as K = 1. This separates data diversity from training length.
5. **Mixed-batch ablation.** K = "all" with minibatches mixed across sessions. Prediction: a higher training bound without better transfer.
6. **Frozen decoder.**
   - Fit on pooled source-train latents, targeting cursor velocity (primary).
   - Re-standardized position is also fit, each session standardized with its own train statistics.
   - Window 3, offsets 5/10/15.
7. **Evaluation arms per evaluation session.**
   - **Zero-shot:** the frozen model, with the target's own centering.
   - **Critic-refined:** the Nov 9 Gate 3 refinement (full read-in initialized from the pooled encoder), with the pretrained, random, fresh and time-shuffled controls.
   - **Few-shot decoding:** k ∈ {0.5, 1, 2, 5 minutes, full train split} of labeled target data taken from the *start* of the target's train split. A linear decoder is fit on frozen zero-shot latents and compared against the same decoder on raw electrodes and on target-fit PCA (d=32). Labels enter only this decoder.
   - **Neural metric:** held-out InfoNCE of the target test split under the frozen pooled critic.
8. **Seeds.** 3 seeds × 3 subsets per K (1 subset for K = "all"). Seeds are averaged first, then subsets, per (K, evaluation session).
9. **Threshold restated for the actual draw.** The draw gave 7 evaluation sessions on 6 days: `indy_20160407_02`, `indy_20160627_01`, `indy_20160930_02`, `indy_20160930_05`, `indy_20161014_04`, `indy_20161206_02` and `indy_20170123_02`. §2's "positive in at least 5 of 6" (83%) therefore becomes **positive in at least 6 of 7**. The Spearman/permutation criterion is unchanged.

## Amendment (2), Wed Nov 18, 2026: WS2 implementation details (before any WS2 run)

Nothing in §2's endpoint, thresholds, arms or sessions changes, and nothing in the first Nov 18 amendment changes. This amendment fixes details that both leave open. Rationale: `experiments/nov23/ws2/DESIGN.md`.

1. **The ρ statistic.**
   - The primary ρ is the mean over the 7 evaluation sessions of the within-session Spearman ρ between K and zero-shot velocity R² (cells as in item 8 of the first amendment; K = "all" coded as 21).
   - Null: K labels permuted independently within each session, 20,000 draws, two-sided.
   - The pooled ρ over all 42 cells is reported under the same null but is not used for the decision.
   - No verdict is issued until every (K, evaluation session) cell has data.
2. **Single-session batches.**
   - Each epoch, each session's windows are shuffled and cut into full batches of 512. The remainder of fewer than 512 windows is skipped for that epoch.
   - The order of all batches is then shuffled (seeded).
   - The mixed-batch ablation shuffles all pooled windows together and cuts full batches.
   - Every K, including K = 1, uses this one training function (`cpic.multisession.fit_pooled`).
3. **Schedule.**
   - As `CPIC.fit`: with DCA initialization, only the critic trains for epochs e < epochs/4 (epochs 0–2), then all parameters train with a fresh Adam.
   - Under `max_steps`, the critic-only phase is the same fraction (30%) of the steps.
4. **Step-matched control.**
   - One run per (K = 1 subset, seed): K = "all" trained for exactly the step count of that K = 1 run, 10 × floor((n_train − 8)/512).
   - Averaged like K = 1 (seeds, then matched subsets).
5. **Frozen decoder.**
   - Ordinary least squares on pooled source train latents.
   - Lag and offset designs are built per session and stacked, so nothing pairs across sessions.
6. **Few-shot.**
   - The same OLS decoder (no regularization, nothing tuned) on frozen zero-shot latents, on all 96 electrodes, and on PCA (d = 32) fit on the target's whole unlabeled train split.
   - Velocity is computed from the labeled window's positions. Position is standardized with the labeled window's statistics.
   - A k with more bins than the train split is recorded as unavailable.
7. **Neural metric.**
   - The primary neural metric is the mean-latent InfoNCE of the target test split under the frozen pooled critic: seeded batches of 512, with the remainder dropped.
   - The sampled-latent bound is recorded alongside.
   - Added diagnostic: the frozen critic's held-out bound on source test windows with single-session vs mixed batches.

## Amendment, Wed Nov 18, 2026: WS5 replication, powered predictor test, and mechanism (before any WS5 run)

Committed before any WS5 code is written and before any session other than `indy_20160627_01` is loaded by WS5. Rationale and the meaning of each outcome: `experiments/nov23/ws5/DESIGN.md`. Driver: `experiments/nov23/ws5_replication.py`.

### 5a. Powered predictor test (confirmatory; exact replication of the Nov 9 test)

1. **Sessions.**
   - Source `indy_20160627_01` (the Nov 9 source).
   - Targets: every other Indy dev session in `session_roles.json` (27). The lockbox is excluded, and the registry refuses it.
   - The 8 Nov 9 targets are **re-run** with the other 19, so every row comes from the same code and software version. Old Nov 9 runs are not pooled in. They are compared with the re-runs only as a reproducibility check.
2. **Runs.** `transfer_sessions.run_pair`, **unchanged**:
   - same arms;
   - plain source (no source dropout);
   - seeds 0, 1, 2;
   - the CPIC benchmark config with DCA initialization and the original (unfactorized) critic.

   Sessions are loaded with the Nov 9 loader (`load_sabes_session`, electrode representation, M1, 50 ms bins). The path comes from `registry.session_path`, and the lockbox guard runs first.
3. **Hypothesis and decision rule: the Nov 9 (Nov 4) rule, unchanged** (`transfer_sessions.predictor_tests`).
   - Seeds are averaged per target session.
   - Predictor: the zero-shot bound under A's frozen critic (`zero_shot_target_norm`, test split).
   - Outcome: the zero-shot frozen-decoder R².
   - Controls: training-split electrode-rate correlation on A's kept electrodes (`electrode_rates.py`), and −|days apart|.
   - **Supported** if Spearman ρ > 0, two-sided permutation p < 0.05 (20,000 permutations), and |ρ| exceeds |ρ| of both controls.
   - The same tests with the refined R² as outcome are reported, as on Nov 9.
4. **Readouts.**
   - **Primary:** re-standardized position R², as on Nov 9, so that this is an exact replication.
   - **Secondary (labeled as such):** the identical test with frozen-decoder velocity R². Velocity is the §0.5 primary readout for new experiments; it is secondary *here only* because 5a replicates a test whose outcome was declared in position.
5. **Sessions that cannot be analyzed.**
   - A run that fails for a technical reason is resubmitted, never dropped.
   - The test uses every target with all 3 seeds. Any target missing at summary time is listed.
   - No target is excluded on the basis of its results.

### 5b. Loco replication of Gate 3 (confirmatory)

1. **Source rule, from names alone:** the earliest Loco session, `loco_20170210_03`.
   - Targets: the other 9 sessions in `session_roles.json` → `loco.replication`.
2. **Channels.**
   - Loco has an M1 array and an S1 array. Only M1 channels are used (`region="M1"`, the loader's channel-name prefix).
   - Before any Loco transfer run, `ws5_replication.py check-channels` compares every Loco session's M1 channel names with the source's, using the electrode-rate files.
   - A session whose M1 names differ is excluded and listed. The decision is from metadata only.
   - If a Loco file has no `M1`-prefixed channels, nothing is run, and a new amendment is required.
3. **Runs.** Identical to 5a: `run_pair` unchanged, every arm, seeds 0, 1, 2.
4. **Decision rule: the Nov 9 Gate 3 sign rule.**
   - For each target, take the seed-mean gap Δ = `refine_pretrained` − control.
   - **Nov 9 core** (as pre-registered for Gate 3): Δ > 0 in **every** target session against `refine_random` *and* against `refine_fresh`.
   - **WS5 rule** (adds the two controls Nov 9 also reported, at 8/8): additionally Δ > 0 in every target session against `zero_shot_target_norm` and against `refine_pretrained_shuffled`.
   - **"Gate 3 replicates on Loco"** requires the WS5 rule. The core verdict is reported alongside.
5. **Readouts.**
   - **Primary:** frozen-decoder velocity R², per §0.5.
   - **Secondary:** re-standardized position R² under the same rule. This is the Nov 9 Indy readout, so it gives a like-for-like comparison.
6. **Also reported.**
   - Sign counts per control, with an exact two-sided sign test with sessions as units. With 9 sessions, Wilcoxon is not used (§0.6).
   - The Loco predictor test (5a's rule, both readouts), labeled **descriptive**, because n = 9 is underpowered, as Nov 9's n = 8 was.

### 5c. Mechanism analyses (EXPLORATORY / post hoc; no decision rule; never presented as confirmatory)

Settings are fixed here so the analyses are not tuned after seeing results.

1. **Leave-group-out electrode ablation by rate stability.** Run with `ws5_replication.py mechanism`.
   - Same source fit and target preprocessing as `run_pair`, seeds 0, 1, 2, for the 27 Indy targets and the Loco targets.
   - **Stability** of each of A's kept electrodes is s_j = |ln((r_B,j + 0.5)/(r_A,j + 0.5))|, from training-split rates in Hz. It is neural-only.
   - Electrodes are sorted by s_j and split into 4 equal groups, Q1 (most stable) to Q4 (least stable).
   - At **test time**, each group is set to 0 in B's preprocessed test data. This is mean imputation in fixed coordinates; no model is retrained.
   - The ablation is applied to two models: zero-shot (B's centering) and `refine_pretrained` (refined on intact B).
   - Control: one random electrode group of the same size per quartile and seed.
   - Readout: the change in frozen-decoder R² (velocity and re-standardized position).
   - Summary: the paired difference Q1 − Q4 across sessions, and Q1 vs its random group.
2. **Jun 30 diagnostics** (`indy_20160630_01`). These are descriptive.
   - Its rate correlation, silent and unstable electrodes, stability distribution, workspace shift, critic bound and latent-dynamics distances are placed as percentile ranks among the 27 targets.
   - Its Q4-ablation ("remove unstable electrodes") change is also reported.
3. **Latent dynamics.**
   - Fit VAR(1) by least squares on centered training-split latents: z_{t+1} = A z_t, at 50 ms bins.
   - Fit for three latent sets: source latents, B's zero-shot latents and B's refined latents.
   - Report the eigenvalues, the spectral radius, and a rotation index ‖skew(A − I)‖_F / ‖A − I‖_F.
   - Report the Hungarian-matched mean eigenvalue distance to the source. This is invariant to any invertible linear change of latent coordinates.
   - Report the one-step R² of B's test latents under the source's A, relative to B's own A. This is coordinate-dependent.
   - Report exploratory Spearman correlations of these quantities with zero-shot R², refined R² and the refinement gain.
4. **Workspace-shift stratified reanalysis.**
   - Shift = ‖train-split cursor mean of B − that of A‖ in (x, y), in mm. For Indy it is taken from the WS0 inventory (`results/nov23/inventory/inventory_summary.json`). For Loco, and if the inventory is missing, it is taken from the run records' `behavior_conventions`, which hold the same quantity.
   - **Shifted** means shift > 15 mm, the inventory's flag threshold, fixed before WS5.
   - Report the 5a predictor test (both readouts) restricted to unshifted targets.
   - Report per-stratum seed-mean zero-shot and refined R² (position and velocity), with a two-sided Mann–Whitney test between strata.

## Amendment, Wed Nov 18, 2026: WS4 within-session masking (before any WS4 main run)

This fills §4's placeholder for WS4. Rationale and alternatives: `experiments/nov23/ws4/DESIGN.md`. Code: `experiments/nov23/ws4_masking.py`, `src/cpic/exp_utils/perich.py`.

**What has been run before this amendment.**
- Loader inspection on three downloaded Perich files (C 2013-10-22, M 2015-06-12, T 2013-08-19).
- Neural-only unit counts for every C and M center-out session (HTTP range reads of spike times and clock metadata).
- CPU code smoke runs of `ws4_masking.py` on `sub-C_ses-CO-20131022`. That session is excluded by the rule below (40 units), and the runs had no DCA init.

Nothing below was chosen from a masking result.

**Question.** Does zero-fill dropout training improve the robustness of CPIC's latent coordinates to *within-session* missing units, read out by a frozen decoder?

### 1. Sessions

Rule (neural-only, applied identically to every dataset):
- at least **64 = 2 × ydim** sorted M1 units passing the train-split 0.5 Hz filter;
- no behavior-clock jump longer than 1 s;
- where the loader reports it, no stretch longer than 5 s without any spike.

| Dataset | Candidates | Expected included |
|---|---|---|
| **Perich–Miller** (DANDI 000688 v0.250122.1735) | Every center-out session of subjects C and M (75 sessions) | The 21 C sessions in `experiments/nov23/ws4_sessions.json` → `expected_included`. No M session has ≥ 64 M1 units (max 52); T and J have ≤ 38 |
| Indy | The 28 dev sessions | All |
| Loco | The 10 Loco sessions in `session_roles.json` | All (103–181 units) |

- Perich is the **primary dataset**.
- Lockbox sessions are never candidates.
- `ws4_masking.py select` recomputes the rule on NERSC. A run whose session fails the rule writes no record.

### 2. Representation

- Sorted M1 units, `PrepConfig(representation="unit", fixed_coordinates=False)`.
- Continuous 50 ms bins over the whole recording; trials are never used to choose bins.
- The §0.7 split and train-only preprocessing (√, causal 30 s drift removal, per-column centering), with the train-split 0.5 Hz unit filter.
- A zero-filled unit therefore sits at its own training mean.

### 3. Model

The §0.7 CPIC benchmark recipe, unchanged:
- linear encoder, ydim 32, T 4, β 1e-3, batch 512, lr 1e-3, 10 epochs;
- DCA initialization on the clean train split;
- original critic;
- seeds 0, 1, 2.

### 4. Training arms

Every arm uses the same seed-matched initialization, batch order and latent noise; only the masks differ.

| Arm | Dropout |
|---|---|
| `none` | No dropout |
| `iid` | Per minibatch, p ~ U(0, 0.5); each unit zeroed independently with probability p |
| `grouped` | Per minibatch, p ~ U(0, 0.5); each electrode zeroed with probability p, with all its units |
| `iid_p25` (secondary) | `CPIC.fit(neuron_dropout_p=0.25)` exactly as-is (the monograph setting) |
| `subset` (ceiling) | No-dropout CPIC retrained on only the units kept by iid evaluation mask 0 at 10/25/50% missing |

The `iid` and `grouped` arms use CPIC's own mechanism:
- one mask per minibatch, shared by every window, time step, past and future;
- applied by a forward pre-hook during `fit`, so CPIC.py is unchanged;
- with p fixed and per-unit groups, it reproduces `neuron_dropout_p` bit for bit (tested).

### 5. Evaluation masks

- **iid:** exactly round(q·N) units.
- **grouped:** whole electrodes in random order until ≥ round(q·N) units are dropped.
- q ∈ {0, 10, 25, 50}% for both kinds, plus iid at 75% and 90% for the curve.
- 5 masks per (kind, q), seeded only by (20261118, kind, q, repeat), so every arm and seed sees the same masks.
- A mask zero-fills the same units in the train, val and test splits.

### 6. Readouts

Behavior is used only here.

- **Frozen decoder (primary readout).** Decoders fit on the model's unmasked train latents, applied to masked test latents. Cursor velocity (finite difference, as §0.5), window 3, offsets 5/10/15. Re-standardized position is secondary.
- **Frozen decoder at offset 0 (secondary).** The same frozen decoder fit at offset 0 only.
  - On the excluded smoke session, raw-unit velocity R² was 0.29 at offset 0 but 0.09 at 5/10/15: on short center-out reaches, predicting 250–750 ms ahead has a low ceiling.
  - §0.5 binds the primary to 5/10/15, so offset 0 is a secondary, more sensitive readout.
  - The finite-difference target matched the file's own `cursor_vel` there (0.29 vs 0.28).
- **Refit probe.** Decoders fit on masked train latents, scored on masked test latents.
- **Held-out bound.** InfoNCE on masked test data under the model's own critic.
- **Latent change.** Mean shift, rms displacement and variance ratio of masked vs clean test latents.

### 7. Redundancy curve (descriptive)

Bound and velocity R² against the number of kept units, for:
- every arm under iid masks at 0–90% missing;
- the retrained `subset` ceiling at 10/25/50%.

### 8. Primary endpoint and decision rule

Per session:
- Δ = frozen-decoder velocity R² of `iid` minus `none`, at 25% iid missing;
- averaged over the 5 masks, then the 3 seeds.

**Supported on a dataset if** Δ > 0 in ≥ 75% of its sessions **and** a two-sided Wilcoxon signed-rank p < 0.05.
- This is the same form as §1; Wilcoxon is used only with ≥ 10 sessions (§0.6).
- With fewer sessions, the sign test is reported and the verdict is "n/a".
- The headline is the **Perich** verdict. Indy and Loco are evaluated with the same rule and reported as the three-way comparison, not pooled.

### 9. Secondary endpoints

Same rule, labeled secondary. Each is a per-session Δ:

| Δ | Readout | Masks |
|---|---|---|
| `grouped` − `none` | Frozen velocity | 25% grouped |
| `grouped` − `iid` | Frozen velocity | 25% grouped |
| `iid` − `none` | Velocity (clean cost) | 0% |
| `iid` − `none` | Frozen velocity | 10% iid |
| `iid` − `none` | Frozen velocity | 50% iid |
| `iid` − `none` | Refit velocity | 25% iid |
| `iid` − `none` | Held-out bound | 25% iid |
| `iid` − `none` | Frozen position | 25% iid |
| `iid` − `none` | Frozen velocity at offset 0 | 25% iid |
| `iid_p25` − `iid` | Frozen velocity | 25% iid |

Descriptive only: the robustness-gap decomposition at 25% iid. The information lost is clean minus `subset`; the robustness gap is `subset` minus masked.

### 10. Deviations from the WS4 brief

Only monkey C enters from Perich, by the rule in item 1, instead of "two subjects". Two subjects with M1 populations large enough for the unchanged ydim 32 do not exist in this dataset. DESIGN.md §4 lists the alternatives and why each was rejected.

## Amendment, Mon Nov 23, 2026: WS4 fix for loco_20170213_02 (after the main WS4 run, before its rerun)

**What failed.** All 15 WS4 runs of `loco_20170213_02` (5 arms × 3 seeds; job 61873829, tasks 41–43) stopped with "Training did not produce a finite epoch loss". The other 870 runs finished.

**Cause.**
- The session's train split has 33,801 bins, so 33,793 windows = 66 × 512 + 1.
- `CPIC.fit`'s loader keeps the partial last minibatch, so every epoch ended with a minibatch of **one** window.
- On one window the leave-one-out `infonce_upper` compression bound is 0/0: the log-mean-exp runs over zero negatives. Every score in that minibatch was finite (−62.8); only the estimator's normalizer is undefined.
- The NaN made every epoch's mean loss NaN. From the first joint epoch it also made the gradients NaN, and so the weights. The data, the DCA initialization and the encoder outputs were all finite.
- Diagnosed on a NERSC login node.

**Fix (in `src/cpic/CPIC.py`; a clear bug, as the existing check shows).** `fit` already requires `batch_size ≥ 2` when `infonce_upper` is used, but only checked the nominal batch size, never the remainder.
- Now `CPIC.fit` and `SparseCPIC.fit` skip a minibatch with fewer than 2 windows when `infonce_upper` is used, and count the skips (`n_skipped_single_window_batches`, recorded in WS4 records).
- For `loco_20170213_02` this means one randomly placed window per epoch is not trained on: 33,792 of 33,793. Nothing else about the protocol changes.

**Effect on other runs: none.**
- Any run with a size-1 final minibatch had NaN in every epoch and raised, so no existing result comes from such a run.
- Every other run never enters the new branch, so its arithmetic and RNG use are unchanged. The WS6 parity and legacy-reproduction tests pass unchanged.
- This holds for every workstream that calls `CPIC.fit`, not only WS4.
- Regression test: `tests/test_single_window_batch.py`.

**Rerun.** Only the 15 `loco_20170213_02` commands (`scripts/nersc/ws4_masking_rerun_0213.sbatch`). They use the same seeds, masks and decision rule.
- The pre-registered summary is recomputed once those records exist. Loco then has 10 sessions, so its Wilcoxon test is defined.
- No other WS4 record is touched.

## Amendment, Mon Nov 23, 2026: WS2b per-session read-ins with a shared critic (before any WS2b code or run)

Nothing in §2, the WS2 amendments or the WS2 verdict changes. This adds a follow-up to WS2. Rationale and the meaning of each outcome: `experiments/nov23/ws2b/DESIGN.md`. Driver: `experiments/nov23/ws2b_readins.py`.

**Known before this amendment.**
- All WS2 records and the WS2 summary (Gate C supported; zero-shot velocity R² 0.010 at K = 1 → 0.116 at K = all; plateau around K ≈ 8–16).
- WS1: zero-shot transfer is carried by electrode correspondence (CPIC ≈ PCA ≈ raw), while critic refinement beats every baseline's own alignment.
- No model with per-session read-ins has been trained, and no WS2b code exists.

**Question.** With K source sessions, does giving each session its **own** linear read-in, with **one shared critic** (the LFADS "stitching" pattern), transfer better to unseen sessions than WS2's single shared read-in?

1. **Arms.**
   - **(i) Shared read-in.** The WS2 `standard` records at K = 4 and K = all, read unchanged from `results/nov23/ws2_scaling/`. Nothing is retrained or re-evaluated.
   - **(ii) Per-session read-ins, shared critic.** `cpic.multisession.fit_pooled_per_session`. It is `fit_pooled` with one change: each source session has its own linear stochastic read-in (mean and log-variance heads), used for every batch of that session, in both the predictive and the compression term. Everything else is WS2's recipe:
     - the same source train arrays, seed, DCA initialization (item 2), single-session batch schedule, 10 epochs, critic-only warm-up (epochs 0–2), factorized critic, step count, β, learning rate and batch size;
     - every batch holds one session (required: a batch passes through one read-in);
     - a step updates the shared critic and that batch's session's read-in only; the other read-ins get no gradient and their Adam state does not advance.
   - With K = 1, (ii) is (i) exactly. This is tested (identical parameters).
2. **Initialization: shared DCA.** One DCA fit on the list of source train arrays, exactly as WS2, copied into every read-in.
   - (ii) therefore starts at the same point as (i) and sees the same batches in the same order. The only difference is that read-ins are not tied.
   - Per-session DCA is rejected. DCA identifies a subspace, not a basis, so independent fits put sessions in unrelated latent coordinates. The mean read-in (item 4) would then average incompatible bases, the critic's warm-up would see K inconsistent latent spaces, and (ii) − (i) would confound untying with a different initialization.
3. **K, sessions and seeds.**
   - K = 4 (the 3 WS2 subsets) and K = all (the 21-session pool), seeds 0, 1, 2: 9 + 3 = 12 runs.
   - The 7 WS2 evaluation sessions in `ws2_split.json`. They are never sources.
   - Development pool only. The lockbox is not loaded and not evaluated (§0.3: it was evaluated once, Sat Nov 21).
4. **How a held-out session gets a read-in under (ii).** Neural-only; there is no source read-in for an unseen session.
   - **Primary: the mean read-in.** The unweighted elementwise mean of the K source read-ins: mean-head weights and bias, log-variance-head weights and bias. It is well defined because every read-in acts on the same 96 electrode columns. The target is centered with its own train means, as in WS2.
   - **zero_shot:** the mean read-in, frozen.
   - **Refinement:** WS2's arms, unchanged (`fit_readin`, 10 epochs on the target's unlabeled train split, initialized at the mean read-in): `refine_pretrained` (the frozen shared critic), `refine_random`, `refine_fresh` and `refine_pretrained_shuffled`.
   - **Secondary, zero-shot only: the selected source read-in.** Among the K source read-ins, the one with the highest frozen-shared-critic InfoNCE (mean latents) on the target's **unlabeled train split**. It is scored on the test split like every other arm.
5. **Frozen decoder for (ii).** OLS on pooled source train latents, **each source session encoded with its own read-in**. The lag and offset design is built per session and stacked (WS2 amendment (2), item 5). Velocity is primary, window 3, offsets 5/10/15. Position re-standardized per session is reported.
6. **Primary endpoint.** At **K = all**: per evaluation session s, Δ_s = refined (`refine_pretrained`) frozen-decoder velocity R² of (ii) minus that of (i). Each arm's cell averages seeds (and, at K = 4, then subsets), as in WS2.
7. **Decision rule (K = all).**
   - **"Per-session read-ins better"** if Δ_s > 0 in ≥ 6 of 7 sessions **and** the exact two-sided Wilcoxon signed-rank p < 0.05.
   - **"Shared read-in better"** if Δ_s < 0 in ≥ 6 of 7 sessions **and** p < 0.05.
   - Otherwise **"no detectable difference"**.
   - No verdict until all 7 sessions have all 3 seeds in both arms.
   - **Declared deviation from §0.6**, which reserves Wilcoxon for ≥ 10 sessions. The test is the exact signed-rank distribution over 7 sessions, with no normal approximation. It is valid but coarse: p < 0.05 needs the minority sign's rank sum ≤ 2 (smallest attainable p = 1/64). The ≥ 6 of 7 threshold is WS2's restated 83 %. The exact two-sided sign test is reported alongside.
8. **Secondary endpoints.** Same per-session Δ, sign counts, Wilcoxon and sign test; descriptive labels only:
   - refined velocity Δ at K = 4;
   - zero-shot velocity Δ ((ii) mean read-in − (i) shared read-in) at K = 4 and K = all;
   - the held-out bound under the frozen critic: zero-shot and refined test bound of each arm under its own critic (descriptive: the two critics differ, so this is not a like-for-like scale);
   - within (ii): `refine_pretrained` − `refine_random` / `refine_fresh` / `refine_pretrained_shuffled` and − `zero_shot`, sign counts (the Gate 3 form);
   - within (ii): selected source read-in − mean read-in, zero-shot velocity;
   - position R² versions of the primary and zero-shot Δ;
   - few-shot curves on frozen mean-read-in latents (WS2's protocol).
9. **Diagnostics (neural-only, descriptive).** For each source read-in: relative change from the shared initialization, and relative distance to the mean read-in. For each source session: test bound and in-distribution decoder R² with its own read-in vs the mean read-in.
10. **Nothing is tuned.** No hyperparameter differs from WS2. No behavioral variable enters training, initialization, the held-out read-in, its selection or its refinement; behavior appears only in the frozen, few-shot and source decoders.

## Amendment, Mon Nov 23, 2026: WS8 population-invariant set encoder (before any WS8 code or run)

The go decision is in `notes/nov23/PLAN.md` §10. Design rationale and rejected alternatives: `experiments/nov23/ws8/DESIGN.md`. Code: `src/cpic/set_encoder.py`, `experiments/nov23/ws8_set_encoder.py`.

**What has been read before this amendment.** Neural-only bookkeeping, for sizing:
- WS2 K = "all" training records: 4,150 steps, 21 sessions;
- WS4 unit counts: Indy 91–157 units, Loco 104–181, Perich C 64–95.

No WS8 model has been trained. Nothing below was chosen from a WS8 result.

**Question.** A linear read-in z_t = W x_t needs a fixed column meaning. Without electrode correspondence (sorted units, other animals, other labs) it has no meaningful starting point. Can a read-in that is invariant to neuron order, trained on many Indy sessions, give a useful CPIC latent for an unseen population with no target training?

### 1. Sessions

| Set | Sessions | Role |
|---|---|---|
| Training pool | The 21 `source_pool` sessions of `ws2_split.json` | Pretraining; test splits = evaluation set (1) |
| (1) Within-session | The same 21 sessions, test splits only | Gate (a) |
| (2) Indy unseen | The 7 `evaluation` sessions of `ws2_split.json` | Gate (b), binding |
| (3) Loco (cross-animal) | The 10 `loco.replication` sessions of `session_roles.json` | Gate (b) on Loco, scope claim |
| (4) Perich C (cross-lab) | The 21 `expected_included` sessions of `ws4_sessions.json` | Gate (b) on Perich, scope claim |

- Lockbox sessions are never loaded.
- A session where any compared arm yields a non-finite readout is dropped from that comparison for every arm, and listed. (WS4 saw a NaN on `loco_20170213_02`.)

### 2. Representation

- Sorted M1 units: `PrepConfig(representation="unit", fixed_coordinates=False)`.
- The §0.7 split and train-only preprocessing, including the train-split 0.5 Hz unit filter.
- Inputs are identical for every arm. Column order carries no meaning for the WS8 arms.

### 3. Models

Every arm uses the CPIC objective and critic unchanged:
- the `make_cpic` settings: ydim 32, T 4, β 1e-3, ConcatCritic with hidden 256, InfoNCE upper/lower bounds;
- the WS6 factorized critic, which is exact.

`CPIC.py` is unchanged. A CPIC model is built without an encoder and the WS8 encoder module is assigned to it. The module has the same interface: past/future windows in, per-bin latent mean and variance out.

**Set encoder (`set`).** Applied to each bin independently, like the linear read-in.
- **Tokens.** Neuron i at bin t is one token u_{i,t} = [x_{i,t}, c_i].
  - x is the preprocessed activity. History k = 0: one bin.
  - c_i ∈ R^7 is computed from that session's **train split** only, unlabeled:
    - log10 of the train firing rate (Hz);
    - autocorrelation of the preprocessed train signal at lags 1–5 bins;
    - log10 of the Fano factor of raw 50 ms train counts.
  - c is standardized with the mean and SD over all training-pool units. These constants are fixed at training and applied unchanged to every session.
  - No identity embedding, no availability bit, no behavior.
- **φ.** A shared MLP applied to every token: Linear(8→64), ReLU, Linear(64→64).
- **Pooling.** Two pooled vectors, concatenated into R^320:
  - the mean over neurons (64);
  - PMA with K = 4 learned queries, 4 heads, Set Transformer MAB form (H = LN(S + MHA(S, h, h)), out = LN(H + rFF(H)), rFF 64→64→64) (4 × 64).
- **Heads.** Linear(320→32) for the mean; Linear(320→32) for the log-variance.

**Population-statistics baseline (`stats`).** The same CPIC on a fixed symmetric feature map. Per bin, 9 statistics of the activity across neurons:
- mean;
- SD;
- quantiles 10/25/50/75/90;
- fraction of units above their own train mean (x > 0);
- synchrony: the mean pairwise product over i ≠ j.

The statistics are standardized with training-pool train statistics. Then an MLP 9→64→64 (ReLU after each layer), and Linear(64→32) heads for the mean and log-variance.

**Linear CPIC per session (`linear`, upper reference).** The §0.7 benchmark recipe (`fit_standard`, DCA init) on each evaluated session's own train split. It has its own read-in, so it is not a zero-shot method.

**Critic-anchored adapter (`adapter`).** The comparator for gate (b). This is the Nov 9 critic-anchored alignment: a new linear read-in for the target, trained on its unlabeled train split against the frozen critic. Without correspondence, it starts from the WS3 selection under the **same** frozen critic as the `set` model it is compared with:
1. Read-in family C Q S⁻¹P(x − m) + μ: the target's whitened top-32 PCs; C and μ from the `set` model's pooled source-train latents.
2. 128 Haar draws (seed 20261123 + model seed), each scored on the same 8 × 512 target train windows; the best is kept.
3. `fit_readin(critic_arm="pretrained")` for 10 epochs, initialized at that read-in.

### 4. Training

- `set` and `stats` are each trained once per seed on the 21-session pool.
- Single-session minibatches of 512 (`cpic.multisession.pooled_epoch_batches`, the WS2 rule) for 10 epochs: 4,150 steps, as WS2 K = "all".
- No DCA initialization (the encoders are nonlinear). `CPIC.fit`'s schedule for nonlinear encoders is used:
  - critic only for epochs 0–2;
  - then all parameters with a fresh Adam (lr 1e-3).
- **Seeds:** 0, 1, 2 for `set`, `stats`, `linear` and `adapter`. The adapter uses the seed of its `set` model.
- **No hyperparameter is searched.** Every size above is fixed here.

### 5. Readouts (behavior only here)

- **Held-out I_pred.** Mean-latent InfoNCE on the session's test split under the named critic. Seeded batches of 512, remainder dropped, as WS2 Amendment (2) item 7. The sampled-latent bound is recorded alongside.
  - Evaluation set (1): each model's own critic.
  - Unseen sets (2)–(4): the frozen pooled critic.
- **Refit probe.** OLS decoders fit on the session's own train latents and scored on its test latents.
  - Cursor velocity (primary): window 3, offsets 5/10/15, averaged over offsets.
  - Re-standardized position: secondary.
- **Frozen decoder.** The same OLS fit once on the pooled source-train latents of the 21 training sessions (designs built per session, then stacked), applied to each session's test latents.
  - Across labs the cursor units and the task differ, so Perich frozen-decoder R² is reported but flagged.
- **Few-shot.** The WS2 `few_shot` decoders, k ∈ {0.5, 1, 2, 5 min, full}, on:
  - frozen `set` latents;
  - frozen `stats` latents;
  - raw units;
  - target-fit PCA (d = 32).

### 6. Statistics

- **Unit of analysis: the session.** Seeds are averaged first. For each comparison, Δ(s) = mean over seeds of arm A minus mean over seeds of arm B.
- **CI.** The 95% percentile bootstrap over sessions of mean Δ: 10,000 resamples, `numpy.random.default_rng(20261123)`.
- Sign counts are reported, plus a two-sided Wilcoxon signed-rank test when n ≥ 10 (§0.6).

### 7. Gates and decision rule

**(a) Primary, evaluated first.** On evaluation set (1), 21 sessions, `set` − `stats`:
- Δ_I: held-out I_pred under each model's own critic;
- Δ_R: refit-probe velocity R².

(a) **passes iff the 95% CI lower bound is > 0 for both** Δ_I and Δ_R.

**(b) Zero-shot vs the adapter.** On evaluation set (2), 7 sessions:
- Δ_b = zero-shot `set` held-out I_pred minus `adapter` held-out I_pred;
- both on the target test split under the same frozen `set` critic.

(b) **passes iff mean Δ_b ≥ 0.** Its CI is reported. The same quantity on sets (3) and (4) gives (b_Loco) and (b_Perich), with the same rule.

**(c) Cost.** Measured by `ws8_set_encoder.py cost` alone on one A100:
- source session `indy_20160418_01`, batch 512, factorized critic;
- 300 joint-phase optimizer steps through the same loop, timed per step with `torch.cuda.synchronize`;
- the median over steps 50–299.

r_c = median step time of `set` / median step time of linear CPIC (`make_cpic` on the same units). The pooled runs take the same number of steps for every encoder, so r_c is also the training-time ratio on the same data. (c) **passes iff r_c ≤ 3.0.**

**Verdict.**
- WS8 is **worth pursuing iff (a), (b) and (c) all pass.**
- If (a) fails, the verdict is "not worth pursuing", whatever (b) and (c) show. They are still reported.
- (b_Loco) and (b_Perich) do not change the verdict. They set its scope: "extends to a second animal" and "extends to a second lab".

| (a) | (b) | (c) | Reading |
|---|---|---|---|
| fail | any | any | Learned tokens add nothing over fixed population statistics. Stop WS8; populations without correspondence use the adapter. |
| pass | fail | any | The set encoder learns more than population statistics, but zero-shot it does not reach a target read-in trained under the frozen critic. Possible next step: the set encoder as the adapter's starting point (new amendment). |
| pass | pass | fail | Worth it scientifically, too slow as built. Engineering comes before scaling. |
| pass | pass | pass | Worth pursuing. Next: train on Indy + Loco and test on Perich, under a new amendment. |

### 8. Secondary endpoints (no decision; same Δ and CI form)

| Δ | Readout | Sets |
|---|---|---|
| `set` − `stats` | Zero-shot held-out I_pred under each model's own frozen critic | (2), (3), (4) |
| `set` − `stats` | Frozen-decoder velocity R² | (1)–(4) |
| `set` − `stats` | Refit-probe velocity R² | (2), (3), (4) |
| `set` − `stats` | Few-shot velocity R² at each k | (2), (3), (4) |
| `set` − `adapter` | Refit-probe velocity R² | (2), (3), (4) |
| `set` − `linear` | Held-out I_pred (own critics), refit velocity R² | (1)–(4): distance to the per-session upper reference |
| `set` frozen − PCA, `set` frozen − raw units | Few-shot velocity R² at each k | (2), (3), (4) |

The re-standardized position versions of every R² row are also reported.

### 9. WS3 comparison

The brief asks for WS3's critic-selected linear read-in on evaluation set (2) "where its results exist". WS3's sorted-unit targets are the 8 Nov 9 targets, and all 8 are in the WS2 source pool, so none of them is in set (2). The overlap is empty by construction.
- The `adapter` arm (the WS3 selection, then critic-anchored training under the WS8 critic) is therefore the WS3-type comparator.
- WS3's own records, where they exist, are shown side by side on its 8 targets. They are labeled "not like-for-like": those sessions are WS8 training sessions, and WS3 used a single-session source critic.

### 10. Sizes

| Job | Count | Notes |
|---|---|---|
| Training | 6 runs | `set`, `stats` × seeds 0–2 |
| Evaluation | 24 runs | 6 models × 4 sets. The adapter runs only for `set` models |
| `linear` reference | 177 runs | 59 sessions × 3 seeds |
| Cost | 1 run | Gate (c) |

### 11. Deviations from the brief

- **History k = 0.** The plan writes tokens as x_{i,t−k..t} and leaves k open. k = 0 keeps the WS8 read-in per-bin, exactly like linear CPIC, so a `set` − `linear` or `set` − `stats` difference cannot come from a longer temporal receptive field: the critic alone scores time. Larger k needs a new amendment.
- **Adapter definition.** Above. The brief names the adapter without fixing its initialization when no correspondence exists.
- **Gate (b) on set (2).** It binds there because that is the cleanest no-correspondence test (same animal and array type, no correspondence assumed). Loco and Perich set the scope.

## Amendment (2), Mon Nov 23, 2026: WS8 implementation details (before any WS8 main run)

Nothing in the first WS8 amendment's sessions, arms, readouts, statistics, gates, thresholds or verdict table changes. This amendment records what the implementation fixed in §3 (Models) and what it left open. Rationale: `experiments/nov23/ws8/DESIGN.md` §6.

**What has been run since the first amendment.** Code checks only. Nothing was trained on more than 2 sessions or for more than 1,020 steps:
- **Unit tests**, on synthetic data.
- **A 60-step pipeline check.** It ran every readout on `indy_20160407_02` (set 2), `loco_20170210_03` (set 3) and `sub-C_ses-CO-20131003` (set 4). Those were models that had barely trained (I_pred ≈ 0). The numbers were used only to see that the code runs.
- **A 1,020-step training check** on two training-pool sessions (`indy_20160418_01`, `indy_20160419_01`), run for the encoder as first specified and for the corrected one (below).
  - Readouts: training-loss history, latent SD across bins, and held-out I_pred on `indy_20160418_01`'s test split. That session is in evaluation set (1).
  - Corrected `set`: train I_pred 3.82, held-out 3.04.
  - `stats`: train 1.40, held-out 1.44.
  - These are disclosed here. No choice below was made from them: the correction was fixed before this check, which only confirmed that training starts.
- **Step timing on a shared login-node A100** (not the gate (c) measurement): `set` / linear ≈ 2.3–2.6.

### 1. Change to §3: per-session normalization of the population summary (both WS8 arms)

**Finding.** The `set` encoder as first specified does not train. Over 1,020 steps its latent SD across bins stayed ~0.001 and its train I_pred was 0.000 in every epoch. The `stats` baseline on the same data reached 1.40.

**Cause.**
- A mean over N neurons shrinks each neuron's fluctuation by about 1/√N.
- The session-constant part of the pooled vector (which neurons were recorded, carried by the context) is ~100× larger than its bin-to-bin variation. Measured temporal SD: ~0.004 in the mean block, ~0.01 in the PMA block, against PMA feature means near 0.7.
- So the latent noise (variance ≈ 1 at initialization) swamps the signal and the critic gets no gradient.

**Rejected fix.** A fixed post-pooling standardization, with constants computed once at initialization. It produced a non-finite loss: the amplification goes stale once the features change.

**Adopted fix: `SessionNorm`.** It sits directly after the symmetric summary, has no learned parameters, and is applied identically in both arms:
- `set`: [mean; PMA] (320) → SessionNorm → linear heads.
- `stats`: the 9 statistics → SessionNorm → MLP 9→64→64 → heads. This **replaces** the first amendment's fixed training-pool standardization of the 9 statistics, so the two arms differ only in how the summary is made.

Statistics used:
- **Training:** the mean and variance of each summary feature over the rows of the current call. Every training minibatch holds one session (512 windows × T bins), so these are that session's statistics.
- **Every evaluation, including zero-shot on unseen sessions:** the session's own **train-split** statistics, computed with the frozen encoder.
  - The test split is never used to normalize. Without train statistics the encoder raises.
  - This is unlabeled, train-only normalization adaptation, the latent analog of §0.8 (each session centered with its own training means). "Zero-shot" in WS8 therefore means: no parameter is trained on the target, and the target's own unlabeled train split sets its centering (§0.8) and its summary normalization.
- **eps:** 1e-8, below the summaries' real variances (~1e-6 to 1e-4).

### 2. Numerics: canonical neuron order (`set` only)

The `set` encoder sorts a session's neurons lexicographically by their context vector before pooling.
- Pooling is order-invariant in exact arithmetic. The sort only makes the float32 sums order-independent; without it, SessionNorm amplifies rounding to ~1e-5.
- Real context vectors are continuous, so ties do not occur.
- The permutation-invariance test now holds at ≤ 1e-5 in float32 and ≤ 1e-10 in float64.

### 3. Details the first amendment left open, now fixed

- **Context features.**
  - Fano factor: variance (ddof = 1) / mean of the raw 50 ms train counts of the kept units.
  - Autocorrelation: computed on the re-centered preprocessed train signal.
  - The raw counts are checked to reproduce the cached preprocessed train split before use.
  - Cached once per session (`$CPIC_CACHE_DIR/ws8_context/`).
- **Initialization.** PyTorch defaults, seeded by the run seed; PMA queries ~ N(0, 1/64).
- **Adapter.**
  - Its log-variance head starts at the seed's default initialization: the one `fit_readin` draws.
  - Selection scores use the WS2 mean-latent bound on 8 × 512 train windows (seed = model seed).
- **Gate (c).** Each timed step includes building that minibatch: gathering windows for linear CPIC; gathering plus token construction for `set` and `stats`. Timing uses `torch.cuda.synchronize`.
- **Run structure.**
  - Training and evaluation are separate jobs. Evaluation reads the saved model (`$SCRATCH/cpic-ws8-models`).
  - Records: `ws8_training`, `ws8_set_encoder` (one per arm × seed × set), `ws8_linear`, `ws8_cost`; summary `ws8_summary.json`.
  - Run counts unchanged: 6 + 24 + 177 + 1.

## Amendment, Tue Nov 24, 2026: lockbox schedule (correction of record; no rule changes)

1. **The lockbox has not been evaluated.** §0.3 scheduled the freeze for Fri Nov 20, 23:59 and the evaluation for Sat Nov 21. The milestone moved to an open-ended schedule, and neither happened on those dates. As of Tue Nov 24:
   - no lockbox session appears in the NERSC preprocessing cache (152 entries) or the local cache (empty);
   - no lockbox job appears in the NERSC job history since Nov 14;
   - no lockbox result exists;
   - no experiment script, sbatch file or runbook command sets `CPIC_LOCKBOX_UNLOCKED`. Only unit tests set it, temporarily, to test the guard.
2. **Correction.** The WS2b amendment (Mon Nov 23, item 3) says the lockbox "was evaluated once, Sat Nov 21". That is an error: it had not been evaluated, and it still hasn't been.
3. **New schedule.** The dates in §0.3, in the WS2 amendment (§2, item "evaluated only for K = all, on Sat Nov 21") and in `session_roles.json` → `rule` are replaced by this sequence:
   - (a) a dated method-freeze amendment that names the final recipe;
   - (b) a single lockbox evaluation with `lockbox_eval.py`, run after (a) is committed.

   Everything else in §0.3 is unchanged:
   - evaluated once;
   - the recipe is frozen before the evaluation;
   - the numbers are reported whatever they show;
   - the registry guard stays in place.

   `session_roles.json` is not edited, because its draw must stay reproducible by `lockbox.py --check`. This amendment supersedes its `rule` text.

## Amendment, Wed Nov 25, 2026: WS2c pooled linear controls (before any WS2c code or run)

**Why this is added.**
- WS2 (Gate C) showed that zero-shot transfer to unseen sessions rises with the number K of pooled source sessions.
- The step-matched control showed that the gain comes from data diversity, not training length.
- WS2 had no pooled *linear* arm. WS1 found that, from one source, zero-shot CPIC ≈ PCA ≈ DCA ≈ raw electrodes (electrode correspondence carries zero-shot transfer).
- So WS2 cannot say whether its K-gain needs the CPIC objective, or whether any pooled linear representation, or simply a decoder fit on more days, gains as much.
- WS2c answers this. It is decided after the WS2 results were seen, which is why it is a new dated amendment with its own rule and nothing in WS2's verdict changes.

1. **Arms.** Each arm replaces only the representation; everything else is WS2's.
   - `pca_pooled`: PCA (d = 32, full SVD) fit on the concatenated train splits of the K source sessions.
   - `dca_pooled`: the DCA projection that WS2's `fit_pooled` computes as CPIC's initialization, reproduced exactly: `seed_everything(seed)`, then `DCA_init(list of source train arrays, T = 4, d = 32, n_init = 5)`. Latents are X·V. This is **CPIC before any training**, up to a constant offset that the decoder's intercept absorbs.
   - `raw_pooled`: no representation; the decoder reads the 96 electrodes directly.
2. **Everything else is WS2's, unchanged.**
   - Sessions: `ws2_split.json`, the same subsets for each K, and the 7 evaluation sessions, which are never sources.
   - Seeds: 0, 1, 2. PCA and raw are deterministic, so their three seeds are identical copies; they are kept so that every cell is averaged the same way.
   - Preprocessing: the registry electrode representation with fixed coordinates and per-session centering.
   - Readout: one frozen linear decoder per offset, fit on the pooled source train latents (`fit_pooled_decoders`), applied to each evaluation session's test split. Window 3, offsets 5/10/15. **Velocity R² is primary**; re-standardized position is secondary.
   - Cells: seeds averaged within each subset, then subsets averaged, per (K, evaluation session).
   - The CPIC values are WS2's existing `zero_shot` records. WS2 is not rerun.
3. **Primary rule (P1), per baseline b ∈ {PCA, DCA, raw}.**
   - At K = all, Δ_b = CPIC zero-shot − b zero-shot velocity R², per evaluation session.
   - **"The CPIC objective adds over pooled b at scale"** iff Δ_b > 0 in **≥ 6 of 7** sessions. This mirrors WS2's gap rule.
   - The exact two-sided sign test is reported. Wilcoxon is not used with 7 sessions (§0.6).
4. **Secondary.**
   - (S1) Each baseline's own K-curve, with WS2's blocked Spearman (ρ, 20,000 within-session permutations).
   - (S2) Δ_b vs K with the same blocked Spearman: does CPIC's advantage grow with K?
   - (S3) Everything above on re-standardized position R².
5. **What each outcome means.**
   - P1 fails for all three: WS2's gain is a pooling effect available to any linear map, and the CPIC objective is not needed for it.
   - P1 fails for raw only: a decoder fit on more days explains the gain; no 32-d representation adds to it.
   - P1 passes for PCA and raw, fails for DCA: the gain lives in DCA's predictive subspace, and CPIC training adds nothing beyond its initialization.
   - P1 passes for all three: CPIC training adds to multi-session transfer beyond pooled linear statistics and its own initialization.
6. **Compute.** CPU only: no network training, and the DCA fits use n_init = 5. Records go to `results/nov23/ws2c_linear_pooled/`, and existing records are never overwritten. Lockbox sessions are never loaded.

## Amendment, Thu Nov 26, 2026: method freeze and lockbox evaluation plan (before any lockbox code change or run)

This is step (a) of the Tue Nov 24 schedule amendment. It names the final recipe and fixes, before any lockbox session is loaded, everything the one-time lockbox evaluation reports and how each number is judged. No lockbox session has been loaded, cached or evaluated as of this commit.

### 1. The frozen recipe

- **Model.** WS2's K = "all" CPIC: the benchmark config (§0.7), one shared read-in over all 96 M1 electrodes (fixed coordinates, per-session centering, §0.8), single-session minibatches, DCA initialization on the list of source train arrays, the factorized critic path that every WS2 run used.
- **Sources.** The 21 sessions of `ws2_split.json` → K = "all", subset 0.
- **Instances.** The three models already trained and saved by `ws2_scaling.py run` on Mon Nov 23 (`$SCRATCH/cpic-ws2-models/ws2_scaling/Kall_sub0_seed{0,1,2}.pt`). The lockbox evaluation never trains a source model.
- **Decoders.** WS2's frozen pooled decoders (`fit_pooled_decoders` on pooled source train latents; window 3, offsets 5/10/15), refit deterministically from the frozen model and the source sessions.
- **Adaptation.** The method is `refine_pretrained`: the read-in refined on the target's unlabeled train split against the frozen pooled critic (`ws2_scaling.evaluate_target`, unchanged). Its controls are WS2's: `refine_random`, `refine_fresh`, `refine_pretrained_shuffled`.
- **Not in the recipe, and why** (each decided on dev data with the pre-registered rules):
  - per-session read-ins (WS2b: no gain at K = all, worse at K = 4);
  - mixed-session minibatches (WS2 ablation: no transfer gain);
  - dropout training (WS4: not supported on any dataset);
  - WS3 critic-selected alignment (Gate B not supported);
  - the WS8 set encoder (gate a failed).

### 2. Arms evaluated on the lockbox

- The four WS2 arms above, plus WS2's few-shot decoding and pooled-critic bound, exactly as `evaluate_target` computes them for the dev evaluation sessions.
- **Two pooled linear comparisons**, decided by the user on Thu Nov 26 after WS2c:
  - `pca_pooled`: PCA (d 32) on the concatenated train splits of the 21 sources;
  - `raw_pooled`: the 96 electrodes, no representation.
  - Each uses the same frozen pooled-decoder procedure, fit on its own pooled source train latents. Both are deterministic, so each is fit once and scored once. The code is WS2c's (`ws2c_linear_pooled.build_representations`), unchanged.
- Pooled DCA is not added. WS2c found CPIC ≈ its DCA initialization on dev; the lockbox comparisons are the two the user chose.

### 3. Validity of a session's test segment (behavior used only to check the readout)

- **The problem, found on dev and replication data before this amendment:** in `loco_20170216_02` the cursor barely moves in the test segment (test/train cursor-velocity SD 0.08), and R² against a near-constant target is meaningless (−47).
- **The rule.** For each lockbox session, r = SD(test velocity) / SD(train velocity), with the WS2 preprocessing. A session with **r < 0.5** is flagged "degenerate test segment".
  - It is reported in every table, with its r.
  - It is left out of the sign counts below, which are then also printed with it included.
- **Why 0.5.** Across the 28 Indy dev sessions r is 0.74–1.24, and across the 8 other Loco targets 0.61–1.06. The threshold was set from those values only.
- This uses behavior to decide whether a readout is measurable, never to fit, select or adapt anything, so §0.1 is respected.

### 4. Decision rules (sessions as units, seeds averaged first, primary readout frozen velocity R²)

Let n be the number of valid lockbox sessions (9 unless §3 flags one) and m = ⌈0.75 n⌉ (7 of 9). This is §1's 75% fraction; with n < 10, Wilcoxon is not used (§0.6) and the exact two-sided sign test is reported for every count.

- **L1, zero-shot transfer (Gate C's headline).** Zero-shot R² > 0 in ≥ m sessions.
  - Also reported: the lockbox mean next to the dev K = all mean (0.116), as the dev-to-lockbox generalization gap.
- **L2, refinement.** `refine_pretrained` − `zero_shot` > 0 in ≥ m sessions; and `refine_pretrained` − c > 0 in ≥ m sessions for each control c ∈ {`refine_random`, `refine_fresh`, `refine_pretrained_shuffled`}. Each comparison gets its own verdict.
- **L3, pooled linear comparisons (WS2c on untouched sessions).** For b ∈ {`pca_pooled`, `raw_pooled`}: CPIC zero-shot − b > 0 in ≥ m sessions.
  - The dev predictions, from WS2c: supported against PCA (7/7, +0.007); not supported against raw (2/7, −0.004).
  - L3 failing against raw confirms WS2c: the K-gain is pooling, not the objective. L3 passing against raw would contradict WS2c, and both would be reported.
- **Secondary (no verdict):** every rule above on re-standardized position R²; the few-shot curve; the pooled-critic bound.

### 5. Procedure

1. This amendment is committed first.
2. `lockbox_eval.py` gains the §2 linear arms, the §3 flag and the §4 summary, tested on fake sessions only. That is committed and synced to NERSC.
3. The user gives the go-ahead. Then the three seeds run once, with `CPIC_LOCKBOX_UNLOCKED=1` and `--i-confirm-final-recipe-is-frozen`. Records are never overwritten.
4. The summary is written and reported whatever it shows (§0.3). After this, no method change may be evaluated on the lockbox.

### 6. Result, Thu Nov 26, 2026 (the one-time lockbox evaluation, reported as it came out)

- **Run.** Slurm job 62051468, GPU shared QOS, 21 min, exit 0. Seed 0 ran first, then seeds 1 and 2. Each seed record holds the NERSC checkout commit `d1e389b`, marked dirty, because the code is synced with rsync. Before submission, the 11 files the run depends on were checksum-identical to `32f4238`. Records: `results/nov23/ws2_lockbox/lockbox_Kall_sub0_seed{0,1,2}.json` and `lockbox_summary.json`.
- **Validity (§3).** One session is flagged: `indy_20160426_01`, r = 0.31 (zero-shot velocity R² −1.03). The other eight have r 0.88–1.13. So n = 8 and m = 6.
- **Every verdict is the same with the flagged session included** (n = 9, m = 7).

| rule (velocity, primary) | valid sessions | mean Δ | sign p | verdict | incl. flagged |
|---|---|---|---|---|---|
| L1 zero-shot > 0 | 7/8 | +0.093 | 0.070 | SUPPORTED | 7/9 |
| L2 refined vs zero-shot | 8/8 | +0.012 | 0.008 | SUPPORTED | 8/9 |
| L2 refined vs `refine_random` | 7/8 | +0.060 | 0.070 | SUPPORTED | 8/9 |
| L2 refined vs `refine_fresh` | 8/8 | +0.008 | 0.008 | SUPPORTED | 9/9 |
| L2 refined vs `refine_pretrained_shuffled` | 7/8 | +0.015 | 0.070 | SUPPORTED | 7/9 |
| L3 CPIC vs `pca_pooled` | 7/8 | +0.006 | 0.070 | SUPPORTED | 7/9 |
| L3 CPIC vs `raw_pooled` | 2/8 | −0.005 | 0.289 | NOT SUPPORTED | 3/9 |

- **The rules are counts.** With n = 8, the exact sign test cannot go below 0.070 for 7/8. Only the two 8/8 comparisons have p < 0.05.
- **Generalization gap (L1).** The lockbox zero-shot mean is +0.093 on the 8 valid sessions, against +0.116 on the 7 dev sessions: a gap of −0.023. With the flagged session included, the lockbox mean is −0.031.
- **L3 matches the WS2c dev prediction exactly.** Against PCA: 7/7 and +0.007 on dev; 7/8 and +0.006 here. Against raw: 2/7 and −0.004 on dev; 2/8 and −0.005 here. The K-gain is pooling, not the CPIC objective. On untouched sessions, CPIC is slightly better than pooled PCA and slightly worse than pooled raw electrodes.
- **The one valid L1 failure.** `indy_20170124_01` has zero-shot −0.055 and refined −0.053, with r 0.92, so its test segment is normal. It is also the single loss against `refine_random` and against `refine_pretrained_shuffled`. It is not near the edge of the source date range: sources include 20170127 and 20170131.
- **Secondary (no verdict).**
  - **Re-standardized position.** L1 7/8 (+0.21). L2: 7/8 against each of the four comparisons. L3 against PCA 6/8 (+0.012); against raw 6/8 (+0.001).
  - **Pooled-critic bound (nats, seeds averaged).** 1.79–2.15 in the 7 sessions where transfer worked. 1.27 in the flagged session. **0.57 in `indy_20170124_01`.** The lowest bound is the session where zero-shot transfer failed. This is descriptive and matches the WS5a predictor; no lockbox rule was written for it.
  - **Few-shot curve.** The summary's means include the flagged session, so they are dominated by it (full data: CPIC −0.006, PCA +0.015, raw −0.025). On the 8 valid sessions, seeds averaged (CPIC / PCA / raw):
    - 0.5 min: −0.08 / −0.06 / −0.58
    - 2 min: +0.10 / +0.11 / +0.05
    - full: +0.14 / +0.15 / +0.15

    CPIC latents need no more labels than PCA, and they are not better with labels. Raw electrodes catch up by 5 min.
- **The lockbox is now spent.** No method change may be evaluated on it.
