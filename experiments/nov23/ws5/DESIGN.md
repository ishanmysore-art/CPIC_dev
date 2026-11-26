# WS5 design: power, a second monkey, and mechanism

Pre-registration: `experiments/nov23/PREREG.md`, the WS5 amendment (Wed Nov 18, 2026). It was committed before any WS5 code or run.
Code: `experiments/nov23/ws5_replication.py`. Tests: `tests/test_ws5_replication.py`.

WS5 asks three separate questions. Each is confirmatory or exploratory, and that label is fixed in advance:

| Part | Question | Status | Readout |
|---|---|---|---|
| 5a | Does the frozen critic's zero-shot score predict which sessions transfer well, once there is enough power? | Confirmatory, exact replication of Nov 9 | Re-standardized position (primary), velocity (secondary) |
| 5b | Does Gate 3 (critic refinement beats its controls) hold in a second monkey? | Confirmatory | Velocity (primary), re-standardized position (secondary) |
| 5c | *Why* does transfer work where it works, and why does Jun 30 fail? | Exploratory, post hoc | Both |

---

## 1. Shared choice: reuse the Nov 9 code unchanged

**Decision.**
- Every transfer run calls `transfer_sessions.run_pair` exactly as on Nov 9.
- The predictor test calls `cross_session_table` and `predictor_tests` exactly as on Nov 9.
- The only changes to `transfer_sessions.py` are additions: `cross_session_table` gained `metric`, `source` and `targets` arguments, whose defaults reproduce the Nov 9 table. It also gained a guard that refuses a target reached from two different sources (previously the first source would have been silently used).
- `ws5_replication.py` loads sessions with the Nov 9 loader: `load_sabes_session`, electrode representation, M1, 50 ms bins. It finds the file through `registry.session_path`, after the registry's lockbox guard.

**Why.**
- "Exact replication" has to mean the same arms, preprocessing, model config, seeds and readout. Only then is a change in the verdict attributable to more sessions, not to new code.
- Going through the registry's *path* (not its cached, preprocessed arrays) adds the lockbox guard and NERSC paths without changing the arrays the model sees.

**Alternative rejected: build 5a on the WS0 registry cache (`get_session`).**
- The registry keeps *all 96* M1 electrodes (fixed coordinates).
- Nov 9 instead keeps the source's ≥ 0.5 Hz electrodes, and centers the target on that subset.
- These are different inputs. Using the registry would turn the replication into a new experiment.

**Alternative rejected: pool the old Nov 9 runs for the 8 Nov 9 targets with 19 new ones.**
- All 27 targets are re-run in one batch, on the same code and software version.
- The old runs serve only as a reproducibility check (`summarize-predictor --nov9-dir`). It prints old → new seed means for the 8 overlapping targets.
- Cost: 24 extra runs. Benefit: no row of the test depends on which software version produced it.

---

## 2. 5a: the powered predictor test

**What it asks.**
- Take the source's frozen critic.
- Score how well it predicts the *unlabeled* target's latent future at zero-shot (`zero_shot_target_norm`, bound under A's critic, test split).
- Does this score rank target sessions by how well A's frozen decoder works there?
- Does it rank them better than two neural-only controls: the electrode firing-rate correlation, and −|days apart|?

If yes, the critic is a behavior-free **transfer-readiness score**. You could tell, before collecting labels, whether a new session will transfer.

**Rule (Nov 9, unchanged).**
- Seeds are averaged per session.
- Supported if Spearman ρ > 0, the two-sided permutation p < 0.05, and |ρ| exceeds both controls' |ρ|.

**Choices.**
- **27 targets.** Every Indy dev session except the source. The lockbox is excluded by `design()`, and the registry refuses it anyway.
- **Primary readout: re-standardized position.**
  - This was the readout of the Nov 9 test. Changing it would make the replication non-exact.
  - Velocity, the §0.5 primary for *new* experiments, is run through the identical rule and labeled **secondary**.
  - If the two disagree, that disagreement is itself informative; see the workspace analysis (§4.4).
- **Failed runs are resubmitted, not dropped.** No target is excluded because of its numbers.

**Power: what n = 27 buys.**

| n | \|ρ\| needed for two-sided p < 0.05 |
|---|---|
| 8 | ≈ 0.74 |
| 27 | ≈ 0.38 |

- On Nov 9 the critic score had ρ = +0.40 (p 0.32). If that effect is real, n = 27 can just detect it.
- The rule also needs |ρ| to beat both controls. On Nov 9 the controls were at |0.50|.
- So "supported" requires the critic score to be both detectably related to transfer *and* more related than rate similarity and elapsed time.

**What each outcome means.**

- **SUPPORTED.**
  - The critic score is a behavior-free transfer-readiness signal, and it carries information beyond "the electrodes fire similarly" and "the sessions are close in time".
  - This is a strong claim for the deck: the same object that drives alignment also says when to trust it.
- **NOT SUPPORTED, critic ρ > 0 and p < 0.05, but a control matches or beats it.**
  - The critic score tracks transfer, but no better than a trivial rate statistic.
  - The honest framing is that the critic adds no *readiness* information beyond rate similarity. Its value is as a refinement objective (Gate 3), not as a predictor.
- **NOT SUPPORTED, no significant critic correlation at n = 27.**
  - At this power, a correlation as large as Nov 9's point estimate (0.40) would probably have been detected.
  - A null therefore means the critic's zero-shot bound is, at best, a weak predictor of frozen-decoder transfer.
  - This is consistent with the Nov 9 picture: the bound measures whether target latents are *predictable under A's critic*, not whether they sit in *A's decoder coordinates*.
  - Example: Jun 22 had the highest critic score and only 0.13 zero-shot R².
  - The claim we keep is Gate 3 (refinement helps), not readiness prediction.
- **Position and velocity disagree.**
  - Position R² is confounded by workspace shifts (Apr 19 and Jun 22 on Nov 9).
  - If only one readout supports the test, the stratified reanalysis (§4.4) shows whether the shifted sessions drive the difference. It is exploratory, so it explains the result but does not overturn it.

---

## 3. 5b: Gate 3 on Loco

**What it asks.** Does the Nov 9 result reproduce in a second monkey, recorded with a different array? The result: refining a new session's read-in against the source's frozen critic beats the matched controls, in every session.

**Choices.**

- **Source rule: the earliest Loco session (`loco_20170210_03`).**
  - It is fixed from names alone. No data were inspected, so the choice cannot be tuned to make transfer look good.
  - *Rejected: the middle session by date*, which mirrors Indy's source sitting mid-range. Loco's 10 sessions span only 20 days (Feb 10 – Mar 2, 2017), so the gain in a ± spread is small. "Earliest" is the simplest rule to state and defend.
  - With this rule, all targets are 3–20 days later. So Loco cannot test "transfer does not decay with time" the way Indy's −69 to +218 days could. That is a limitation to state.
- **M1 only.**
  - Loco has an M1 array and an S1 array. The loader keeps channels whose name prefix is `M1`.
  - `check-channels` confirms, from the electrode-rate files (metadata only), that every Loco session has the same M1 channel names as the source. A mismatch excludes that session before it runs. `run_pair` would also refuse it, by raising an error.
- **Rule.**
  - **Nov 9 core:** refine_pretrained beats `refine_random` and `refine_fresh` (seed means) in **every** session. This is what Gate 3 pre-registered on Nov 9.
  - **WS5 rule:** additionally beats `zero_shot_target_norm` and `refine_pretrained_shuffled` in every session.
  - The WS5 rule is stricter. All four comparisons were 8/8 on Nov 9 and are each needed for the claim:
    - vs zero-shot: refinement helps at all;
    - vs random critic: it is the *trained* critic that helps;
    - vs fresh critic: it is the *source's* critic, not just any CPIC objective;
    - vs shuffled: it needs the target's real temporal dynamics.
  - "Gate 3 replicates on Loco" means the WS5 rule passes. The core verdict is printed alongside.
- **Primary readout: velocity.**
  - This follows §0.5: workspace offsets don't affect velocity.
  - Re-standardized position is secondary, for a like-for-like comparison with Indy's Nov 9 Gate 3, which was read in position.
- **Statistics.**
  - The rule is the all-sessions sign rule.
  - An exact sign test is reported as a graded summary: 9/9 gives p = 0.004, and 8/9 gives p = 0.04.
  - With n = 9 < 10, Wilcoxon is not used (§0.6).
  - The Loco predictor test is printed as **descriptive** only. n = 9 has the same power problem Nov 9 had.

**What each outcome means.**

- **WS5 rule PASS (velocity).** Gate 3 replicates in a second animal and array, on the stricter readout. Critic refinement is not an Indy-specific accident.
- **Core PASS, WS5 FAIL.** The source critic beats other critics, but against zero-shot or the shuffled control it is not consistent. The claim narrows to "the source critic is the right critic", not "refinement always improves on zero-shot".
- **PASS in position, FAIL in velocity.** This is the Indy Nov 9 pattern: there, the velocity gain appeared only in the four later sessions. Refinement mostly corrects a slowly varying mapping that position captures. The velocity claim stays unestablished, in both animals.
- **FAIL in both.** Nov 9's Gate 3 does not generalize beyond Indy. Candidate reasons, in rough order of how testable they are:
  1. Loco's M1 electrode correspondence is weaker: more silent or unstable electrodes, low rate correlation. Check this with the 5c Loco ablation and the rates files.
  2. The source session is poor. A single source with a weak critic makes every target fail; Indy's Jun 30 shows that one session can fail every arm.
  3. The effect is Indy-specific.

  A Loco failure would not retract the Indy result. It would downgrade it from "a property of CPIC transfer" to "a property of this array/animal pair", and point to WS2 (multi-session sources) as the remedy to try.

---

## 4. 5c: mechanism (exploratory)

Nothing in 5c has a decision rule, and nothing is presented as confirmatory. Settings were fixed in the amendment anyway, so the analyses cannot be tuned after seeing results.

### 4.1 Which electrodes carry transfer? (Leave-group-out ablation by rate stability)

- **Stability** of electrode j is s_j = |ln((r_B + 0.5)/(r_A + 0.5))|, computed from training-split rates.
  - It is neural-only.
  - The 0.5 Hz pseudo-count (the Nov 9 rate cut) keeps near-silent electrodes from producing huge ratios.
- Electrodes are split into quartiles, Q1 (most stable) to Q4 (least stable). At **test time**, each group is set to 0 in the target's preprocessed data, which is its training mean (mean imputation in a fixed coordinate). Then the frozen decoder is rescored, on both the zero-shot model and the refined model.
- **Control:** a random group of the same size.
- **Reading:**
  - If ablating Q1 costs more than Q4 (and more than random), transfer rides on the electrodes whose firing is preserved. That supports "electrode correspondence carries transfer, through the stable electrodes".
  - If Q1 ≈ Q4 ≈ random, transfer is distributed.
  - If Q4 ablation *raises* R², the unstable electrodes actively hurt. That is a concrete, testable fix: down-weight unstable electrodes, a neural-only choice.
- **Rejected: retraining without each group.** That costs four times the compute and answers a different question (what the model could learn without those electrodes). Test-time ablation asks what the trained models *use*.

### 4.2 Why does Jun 30 fail?

- The summary places Jun 30 among the 27 Indy targets, as a value and a percentile rank, on:
  - rate correlation;
  - silent electrodes;
  - the fraction of electrodes whose rate changed more than 2×;
  - workspace shift;
  - critic bound;
  - eigenvalue distance;
  - source-dynamics R² ratio;
  - the Q4 "rescue" (Δ R² when the least stable electrodes are removed).
- Nov 9's working hypothesis: a recording-setup change, not drift. Jun 30 has rate correlation 0.07 and 6 silent electrodes, 3 days after the source.
- That hypothesis predicts:
  - extreme percentile ranks on the rate features;
  - unremarkable latent-dynamics distances;
  - possibly a positive Q4 rescue.
- If the dynamics distance is also extreme, the failure is in the latent dynamics, not only the read-in.

### 4.3 Do source and target share latent dynamics?

- Fit a VAR(1), z_{t+1} = A z_t, to centered training latents of three sets: the source, the target under the zero-shot read-in, and the target under the refined read-in.
- Two complementary distances:

  | Distance | What it is | What it asks |
  |---|---|---|
  | Eigenvalue distance | Hungarian-matched mean \|λ_A − λ_B\| | Same dynamics *up to any linear change of latent coordinates*? Eigenvalues are invariant to similarity transforms |
  | Source-dynamics R² ratio | One-step R² of the target's test latents under the source's A ÷ under the target's own A | Same dynamics *in the source's coordinates*? This is what the frozen decoder needs |

- Also reported: the rotation index ‖skew(A − I)‖/‖A − I‖, a crude measure of rotational structure, and the spectral radius.
- **Reading:**
  - Small eigenvalue distance but low R² ratio means the dynamics are shared but misaligned. Better alignment (WS3) is the fix.
  - Large eigenvalue distance means the dynamics themselves differ, and no read-in can fix it.
- **Caveat:** refinement maximizes predictability under A's critic. So refined latents will look more source-like *partly by construction*. The zero-shot latents are the cleaner comparison.
- **Rejected: jPCA.** It adds a fitting choice (planes, normalization) without adding a coordinate-free comparison. The eigenvalue spectrum already contains the rotation frequencies.

### 4.4 Workspace-shift stratified reanalysis

- **Shift** is the distance between the target's and the source's training-split cursor means in (x, y), in mm.
  - For Indy it comes from the WS0 inventory.
  - Otherwise it comes from the run record, which holds the identical quantity.
- **Threshold:** 15 mm, the inventory's flag, fixed before WS5. Apr 19 and Jun 22 sit at ≈ 35–39 mm, so the exact threshold matters little.
- **Reported:**
  - zero-shot and refined R² by stratum, in position and velocity, with Mann–Whitney tests;
  - the predictor rule re-run on unshifted sessions only.
- **Reading:**
  - If shifted sessions are worse in position but not in velocity, Nov 9's suspicion holds: the shift confounds position R². That justifies velocity as the primary readout after the fact.
  - If the predictor test only works on unshifted sessions, the shift was masking a real relation. This would be a hypothesis for the lockbox or a future pre-registration, *not* a rescue of 5a.

---

## 5. Compute and order of operations (NERSC)

| Job | Commands | Packing | Notes |
|---|---|---|---|
| `ws5_rates` | 38 (source + 27 Indy dev + 10 Loco) | 8/GPU, 5 tasks | CPU-bound HDF5 reads |
| `ws5_predictor` | 27 targets × 3 seeds = 81 | 4/GPU, 21 tasks | Nov 9: 10–15 min per run alone |
| `ws5_loco` | 9 × 3 = 27 | 4/GPU, 7 tasks | After `check-channels` |
| `ws5_mechanism_indy` | 81 | 4/GPU, 21 tasks | One source fit and one refinement per run |
| `ws5_mechanism_loco` | 27 | 4/GPU, 7 tasks | After `check-channels` |

Rough cost: about 230 runs. At roughly 4 concurrent runs per A100, that is about 20–25 A100-hours of allocation, most of it in 5a.

**Order:**
1. Rates.
2. `check-channels`, on a login node.
3. The Loco jobs.

The Indy jobs need nothing first. Every command skips an existing record, so resubmitting an array is safe.

**Exact commands** (NERSC login node, repo root `~/CPIC_dev`, after pulling this branch). The command files and sbatch scripts are committed; they were generated by `make-commands` and `pack_runs.py` (see the commit). Prerequisite: the WS0 data download is under `$SCRATCH/cpic-data/real_data/M1` (Indy *and* Loco `.mat` files).

```bash
mkdir -p logs
sbatch scripts/nersc/ws5_rates.sbatch
sbatch scripts/nersc/ws5_predictor.sbatch
sbatch scripts/nersc/ws5_mechanism_indy.sbatch
```

When the rates job has finished:

```bash
env PYTHONPATH=src uv run python experiments/nov23/ws5_replication.py check-channels --rates-dir results/nov23/ws5/electrode_rates
```

If it lists no Loco exclusions (or after noting them), submit:

```bash
sbatch scripts/nersc/ws5_loco.sbatch
sbatch scripts/nersc/ws5_mechanism_loco.sbatch
```

Summaries (after the inventory summary exists: `uv run python experiments/nov23/inventory.py --summarize results/nov23/inventory`):

```bash
env PYTHONPATH=src uv run python experiments/nov23/ws5_replication.py summarize-predictor --out results/nov23 --nov9-dir results/transfer_sessions
env PYTHONPATH=src uv run python experiments/nov23/ws5_replication.py summarize-loco --out results/nov23
env PYTHONPATH=src uv run python experiments/nov23/ws5_replication.py summarize-mechanism --out results/nov23 --inventory results/nov23/inventory
```

These write `results/nov23/ws5/{predictor,loco,mechanism}_summary.json`.

---

## 6. What WS5 cannot say

- Loco tests replication across animals *within the same lab, task and array type*. It does not test across datasets; that is WS4 on Perich–Miller.
- The predictor test is within one source session. A readiness score that works for `indy_20160627_01` might not work for other sources.
- 5c correlations across ~27 sessions, with many readouts, are hypothesis-generating. No multiple-comparison correction is applied, so none of them should be reported as a finding without a new pre-registration.

---

## 7. 5b result (Thu Nov 26, 2026): Gate 3 does not replicate on Loco

Job 61873746, 9/9 targets × 3 seeds complete. Summary: `results/nov23/ws5/loco_summary.json`.

**Verdict: FAIL, under both the Nov 9 core rule and the WS5 rule, in both readouts.** Sign counts, `refine_pretrained` − control:

| control | velocity (primary) | position (secondary) |
|---|---|---|
| `refine_random` | 9/9 (p 0.004) | 9/9 (p 0.004) |
| `refine_fresh` | 8/9 (p 0.04) | 8/9 (p 0.04) |
| `zero_shot_target_norm` | 6/9 (p 0.51) | 6/9 (p 0.51) |
| `refine_pretrained_shuffled` | 8/9 (p 0.04) | 6/9 (p 0.51) |

- **One session is numerically broken.** `loco_20170216_02` has zero-shot velocity R² −47 and refined −91. It accounts for every velocity failure against the fresh and shuffled controls. It is *not* excluded: the rule is "every session" and no exclusion rule was pre-registered.
  - **Diagnosis (Thu Nov 26, post hoc):** the cursor barely moves in this session's test segment, the last 20%, about 9 minutes. Its test-split velocity SD is 2.5 against 31 in training (ratio 0.08). Median test speed is 0.02, and the 99th percentile is 1.0, against 192 in training.
  - R² against a near-constant target divides by almost zero, hence −47. The neural data are normal: the largest test/train channel SD ratio is 1.22, inside the range of the other sessions.
  - It is a property of the recording, not of preprocessing or the model.
  - For comparison, the ratio in the other 8 Loco targets is 0.61–1.06, and in all 28 Indy development sessions 0.74–1.24 (WS2 preprocessing).
- **The WS5 rule fails without it too.** Refinement is worse than zero-shot in `loco_20170214_02` and `loco_20170217_02` (velocity −0.06 and −0.05).
- **Loco transfer barely works at all.** Zero-shot velocity R² is at most +0.011 in every session, and refined at most +0.053. Refinement beats the controls near the floor.
- Read against §3's outcome table, and only descriptively with the broken session set aside, the pattern is "core pass, WS5 fail": the source critic beats other critics, but refinement does not reliably improve on zero-shot.
- **Predictor test (descriptive, n = 9):** no positive relation. Critic bound vs zero-shot R²: ρ −0.17 (velocity), −0.45 (position).
- **5c on Loco** (`mechanism_summary.json`): the ablation and workspace-shift readouts are dominated by the broken session (ablation changes of +0.3 to +4.8 R²). They are not interpretable until it is diagnosed.

Consequence, per §3: the Indy Gate 3 result is downgraded from "a property of CPIC transfer" to "a property of this array/animal pair". The remedy §3 names is a multi-session source (WS2-style) for Loco.
