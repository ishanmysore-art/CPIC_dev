# WS1 baselines: design note

Code: `experiments/nov23/ws1_baselines.py`. Tests: `tests/test_ws1_baselines.py`.
NERSC: `scripts/nersc/ws1_baselines_commands.txt` and `scripts/nersc/ws1_baselines.sbatch`.
Binding rules: `experiments/nov23/PREREG.md`, sections 0 and 1.

## 1. The question

On Nov 9, CPIC transferred from `indy_20160627_01` to 8 other sessions in electrode space. Critic-refined read-ins beat zero-shot in 8/8 sessions.

That result has two possible explanations:
- **The objective.** CPIC's compressive, latent-predictive objective learns a representation that survives day-to-day change.
- **The electrode correspondence.** Column *j* is the same physical Utah-array channel every day. Any linear map fit on the source might transfer about as well, because it reads the same channels.

WS1 tells these apart. Every baseline gets the same inputs, splits and readout as CPIC. Only the representation changes.

## 2. What is held fixed (the Nov 9 protocol)

- **Coordinates.** The source's electrodes with train-split rate ≥ 0.5 Hz define the columns. The target uses the same columns.
- **Normalization.** Each session is centered with its own train-split means. This is "normalization adaptation"; it uses no labels.
- **Silent electrodes.** An electrode that is silent in the target is exactly 0 after centering. This is zero-fill in a known, fixed coordinate, with no availability indicator.
- **Data path.** Data come from `registry.get_session` (fixed coordinates, all M1 channels). The script then keeps the source's active columns. Preprocessing works per column, so this gives the same arrays as Nov 9's `run_pair`. `test_matches_run_pair_preprocessing` checks this.
- **Splits.** Chronological 70/10/20 with 30-bin gaps. Only train and test are used.
- **Fitting.** Every representation is fit on the **source train split, neural data only**.
- **Behavior.** Behavior enters only in the readouts, after every representation is frozen.

## 3. The arms

Every learned representation has d = 32 (CPIC's `ydim`). Every predictive one uses T = 4 (CPIC's window).

| arm | zero-shot | refined (neural-only) | why it is here |
|---|---|---|---|
| `cpic` | source CPIC benchmark model applied to the target | read-in initialized at the source encoder, trained on unlabeled target data against the frozen source critic (as Nov 9) | Rerun, so every comparison is paired on identical code and data |
| `cpc` | CPIC with β = 0, otherwise identical (DCA init, critic, epochs) | same critic refinement | Isolates the **compression** term |
| `dca` | DCA projection (d 32, T 4, 5 inits, seeded) | DCA refit on the target, then Procrustes onto the zero-shot latents | Linear Gaussian predictive information; the lab's predecessor and CPIC's own initialization |
| `cebra` | source CEBRA-Time model applied to target electrodes | CEBRA-Time refit on the target alone, then Procrustes onto the zero-shot latents | External latent-contrastive method; nonlinear encoder |
| `pca` | PCA (d 32) | PCA refit on the target, then Procrustes onto the zero-shot latents | Non-predictive linear reference |
| `fa` | source FA posterior mean applied to the target | **FA stabilizer** (Degenhart et al. 2020) | The standard unsupervised BCI day-to-day alignment |
| `raw` | the electrodes themselves | none | No representation at all: the floor that electrode correspondence alone gives |

### What "refined" means for each arm

- **CPIC and CPC:** the Nov 9 critic refinement, unchanged.
- **DCA, PCA and CEBRA ("refit + Procrustes onto zero-shot"):**
  1. Fit the method on the target's train split alone.
  2. Rotate its latents onto the zero-shot latents of the *same target bins*, using an orthogonal map plus a mean shift.

  Both sides come from target neural data, so this is unlabeled. It is the "single-session per target, then neural-only Procrustes" the pre-registration specifies for CEBRA. It is applied to DCA and PCA too, so those arms get a matched refinement where one is defined.
- **FA:** the stabilizer itself.
  1. Fit FA (d 32) on the source and on the target separately.
  2. Start from every electrode active in both sessions. Procrustes-align the target loadings to the source loadings, measure each electrode's loading-row mismatch, and drop the worst electrode.
  3. Repeat step 2 until half the candidates remain.
  4. Map target latents through the final rotation.
- **Raw:** nothing to adapt.

### Fixed hyperparameters (none tuned, none chosen by looking at behavior)

- **CPIC, CPC:** the frozen benchmark config (`multisession.BENCHMARK`); CPC changes only β → 0.
- **DCA:** `cpic.utils.helpers.DCA_init(X, T=4, d=32, n_init=5, rng_or_seed=seed)`; latents = X @ V.
- **CEBRA-Time:**
  - CEBRA's standard neural-data settings: `offset10-model`, temperature 1, learning rate 3e-4, batch 512, cosine distance, `conditional="time"`;
  - output 32;
  - 5000 iterations, chosen for compute;
  - `time_offsets = 4`, matched to CPIC's T so both objectives look the same distance ahead.
- **FA stabilizer:**
  - keeps 50% of usable electrodes as "stable", removing one per iteration;
  - never fewer than d = 32 electrodes, the minimum for a well-posed rotation;
  - electrodes silent in a session get zero loading and zero precision in that session's FA, so they are ignored rather than imputed.
- **PCA:** full SVD, d 32.

## 4. Readouts

For each arm and variant:
- **Frozen source decoder (the transfer claim).**
  - Linear decoders are fit on *that arm's* source train latents and scored on target test latents.
  - **Cursor velocity is primary** (PREREG §0.5).
  - Position re-standardized with each session's own train stats is also reported, for continuity with Nov 9; so is raw position.
- **Refit probe (representation content only).** Decoders are refit on the target's own latents.

Both use window 3 and offsets 5/10/15 bins, averaged (`transfer_common`). CPIC and CPC also report the InfoNCE bound under the frozen source critic, and how far the refined read-in moved from its initialization.

## 5. Decision rule (implemented in `--summarize`)

1. **Average seeds first.** Average seeds within each (target, arm, variant). Sessions are the unit.
2. **Primary.** For each baseline b, compute Δ_b(session) = CPIC zero-shot − b zero-shot, in frozen-decoder velocity R².
3. **Verdict.** "CPIC objective adds over b" requires both:
   - Δ_b > 0 in ≥ 75% of sessions (ties count as not positive);
   - two-sided Wilcoxon signed-rank p < 0.05.

   The Wilcoxon test is only run with ≥ 10 sessions (PREREG §0.6); below that the verdict is "n/a". The exact two-sided sign-test p is reported alongside.
4. **Reference reading.** If the rule fails for every reference baseline (raw, PCA, FA), the summary states that electrode correspondence, not the objective, carries zero-shot transfer.
5. **Secondary.** The same rule on refined variants (CPIC refined − b refined) for arms that have one.
6. **Exploratory, labeled as such.** These are not pre-registered:
   - CPIC zero-shot vs the FA stabilizer, since the stabilizer is FA's published method;
   - CPIC refined vs CPIC zero-shot.

The rule is run on position R² too, as a reported but non-primary readout. The output is a printed table plus `<out>/ws1_baselines_summary.json`.

## 6. Alternatives considered and rejected

- **Reuse the Nov 9 CPIC numbers instead of rerunning.**
  - Rejected. Nov 9 covered only 8 targets and used a different code path (direct `.mat` loading in float64, not the registry).
  - A paired gap is only clean when both arms come from the same pipeline.
  - The rerun's zero-shot should reproduce Nov 9's `zero_shot_target_norm` on the 8 shared targets, which serves as a regression check.
- **Fit each source model once per seed and reuse it for all targets.**
  - That would be about 27× less source fitting. It needs a model cache shared by concurrently running processes, which adds a race condition and more code.
  - Each command instead refits the source, exactly as Nov 9's `run_pair` did. Commands stay independent and resubmittable. The extra cost is a few GPU-minutes per command.
- **One command per (target, arm, seed).**
  - 567 tiny jobs, each reloading data. Rejected.
  - Instead, one command per (target, seed) writes one record per arm, and skips any arm whose record already exists. A crash in one arm does not lose the others on rerun.
- **Align baselines with behavior (e.g. Procrustes on decoded kinematics, CEBRA-Behavior).** Forbidden by PREREG §0.1.
- **Multi-session CEBRA.** This is pretraining on many sessions, which is WS2's question, not a single-source baseline.
- **CEBRA `offset1-model`, a per-bin MLP closer to CPIC's per-bin read-in.**
  - Rejected for the main run. Reviewers expect CEBRA as its authors run it.
  - It can be added later with an `options["cebra"]` override. That would be a new, labeled arm, not a swap.
- **FA stabilizer with a mismatch threshold instead of a fixed stable fraction.**
  - A threshold needs a scale that depends on the data.
  - A fixed fraction of 50% is declared up front and cannot be tuned toward a result.
- **Calling the β = 0 arm "CPC" without qualification.**
  - Classic CPC uses an autoregressive context network.
  - Here "CPC" means *CPIC's InfoNCE objective without the compression term*, with the same linear read-in and critic. That is the controlled comparison the question needs.
- **Faking DCA/CEBRA when the package is missing.**
  - Rejected. A missing package skips the arm with a printed reason and writes no record.
  - The summary compares only sessions where both arms exist, and lists incomplete ones.
  - The CPIC and CPC arms also skip, rather than silently dropping DCA initialization, unless `--no-dca-init` (debug only) is given.

## 7. What each outcome would mean

- **CPIC beats raw, PCA and FA by the rule.** The objective adds to zero-shot transfer beyond what electrode correspondence gives any linear map. The Tier 1 gaps then say which ingredient matters:
  - **vs CPC:** compression. A null result means β is irrelevant for transfer.
  - **vs DCA:** CPIC training moving beyond its own DCA initialization (the nonlinear critic and the stochastic encoder).
  - **vs CEBRA:** latent-predictive vs time-contrastive learning.
- **CPIC beats none of raw, PCA or FA.** This is the pre-registered fallback: "physical electrode correspondence, not the objective, carries zero-shot transfer". It is still a clean, reportable result. The next question becomes whether the *refined* (critic) step adds what the objective alone does not (the secondary endpoint).
- **CPIC beats raw but not PCA or FA.** Any 32-dimensional linear summary of the electrodes transfers as well. Dimensionality reduction helps; the predictive objective does not.
- **Zero-shot ties but refined CPIC wins (secondary).** The value of the CPIC objective lies in the frozen critic as an unsupervised refiner, consistent with Gate 3, not in the zero-shot representation.
- **FA stabilizer beats CPIC zero-shot (exploratory).** A standard, cheap BCI alignment already captures the day-to-day change. CPIC would need to justify itself through refinement or multi-session pretraining (WS2).

**Caveat for the raw arm.** Its decoder has about 3× more inputs (window 3 × ~90 electrodes vs 3 × 32 latents). It can fit source-specific detail that does not transfer, or use information the 32-d arms discard. Either way, it is a reference, not a method.

## 8. Running it on NERSC

The NERSC checkout needs this branch (`ws1-baselines`), and the registry cache must be filled. The WS0 inventory job (`scripts/nersc/inventory.sbatch`) does this; otherwise the first concurrent loads of a session race to write the same cache file. Then, on a login node:

```bash
cd ~/CPIC_dev && git fetch && git checkout ws1-baselines
uv sync --extra dca --extra cebra
uv run --extra dca --extra cebra python -c "import dca, cebra; print('dca ok, cebra', cebra.__version__)"
mkdir -p logs
sbatch --array=0 scripts/nersc/ws1_baselines.sbatch     # one packed task first: check logs/ws1-baselines/task000_*.log and timings
sbatch --array=1-20 scripts/nersc/ws1_baselines.sbatch  # the rest
PYTHONPATH=src uv run python experiments/nov23/ws1_baselines.py --summarize results/nov23
```

**Scale.** The job covers 27 dev targets (`session_roles.json` dev list minus the source; lockbox sessions are not in it) × 3 seeds = 81 commands. They are packed 4 per A100 into 21 array tasks with a 3 h limit each.

**Regenerating after a change.** Rebuild the command file and the sbatch:
```bash
PYTHONPATH=src python experiments/nov23/ws1_baselines.py --make-commands scripts/nersc/ws1_baselines_commands.txt
python scripts/nersc/pack_runs.py scripts/nersc/ws1_baselines_commands.txt --name ws1-baselines --per-gpu 4 --time 03:00:00 > scripts/nersc/ws1_baselines.sbatch
```
