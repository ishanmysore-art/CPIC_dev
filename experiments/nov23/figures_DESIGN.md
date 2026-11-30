# Nov 23 figures: what each one shows and what it can claim

`experiments/nov23/figures.py` renders every figure from the result records in `results/nov23/` (and `results/ws6/`).

- **One source of truth.** Every number that a decision rests on comes from the workstream script's own summarizer, called on the same records: `ws1_baselines.summarize_records`, `ws2_scaling.summarize_records`, `ws3_alignment.gate_b` and `summarize_basin180`, `ws4_masking.summarize_records`, `ws5_replication.predictor_block` and `gate3_reading`, `ws6_benchmark.pipeline_table`, `lockbox_eval.summarize_lockbox`. A figure therefore cannot disagree with the pre-registered verdict. If a rule changes in a script, the figure follows.
- **Captions.** They follow the Nov 9 discipline: dataset, training setup, split, metric, uncertainty and n. They go to `results/nov23/figures/captions.md`. A single-figure run replaces only its own section.
- **Missing results.** A figure whose records do not exist is skipped with a message.
- **Non-record JSON.** JSON in a records folder that is not a schema record is ignored and named. Examples: `ws4_masking/selection.json` and `ws2_lockbox/lockbox_summary.json`, which their scripts write there.

**Three readouts, never conflated.**

| Readout | What it is | What it measures |
|---|---|---|
| Frozen decoder | Fit on source (or pooled-source) latents and behavior, applied unchanged to the target | **Transfer** (the claim) |
| Refit probe | Refit on the target's own latents | Representation **content** |
| Few-shot decoder | Fit on k labeled target minutes | **Data efficiency** |

The primary readout everywhere is frozen-decoder cursor-velocity R² (PREREG §0.5). Sessions are the unit of every cross-session claim, with seeds averaged first (§0.6).

```bash
PYTHONPATH=src python experiments/nov23/figures.py --all
```

```bash
PYTHONPATH=src python experiments/nov23/figures.py B
```

## A. `figA_ws1_baselines`: CPIC vs baselines, electrode-space zero-shot

**What it shows.**
- **Left panel:** for each baseline (CPC, DCA, CEBRA-Time, PCA, FA, raw electrodes), one dot per target session (27 dev sessions from `indy_20160627_01`) for the paired gap Δ = CPIC zero-shot − baseline zero-shot, in frozen-decoder velocity R², with the median. Above each column are the sign count, the Wilcoxon p and the pre-registered verdict (Δ > 0 in ≥ 75% of sessions *and* p < 0.05).
- **Right panel:** absolute zero-shot and neural-only refined R² for every arm.

**How to read it.** Dots above zero are sessions where CPIC's representation carries the source decoder better than the baseline's. Raw, PCA and FA are the *reference* baselines. If CPIC beats none of them by the rule, the pre-registered reading is that electrode correspondence, not the objective, carries zero-shot transfer. The caption quotes the summarizer's own sentence.

**It supports:** whether the CPIC *objective* adds to zero-shot electrode-space transfer over each baseline, on this array and this source.

**It does not support:**
- a claim about representation quality (no refit probe is shown);
- a claim about refinement (the refined gaps are a secondary endpoint, in the summary JSON);
- any claim without electrode correspondence;
- any claim beyond one source session.

## B. `figB_ws2_scaling`: transfer vs number of pretraining sessions (headline)

**What it shows.** Zero-shot velocity R² on the 7 unseen WS2 evaluation sessions as a function of K, the number of pooled pretraining sessions (1, 2, 4, 8, 16, all = 21, log x).
- One thin grey line per evaluation session, with the bold mean.
- The blocked Spearman ρ and permutation p (K permuted within session).
- The "K=all − K=1 > 0 in ≥ 6/7" count and the verdict.
- Beside the curve, at K=all: the step-matched control (same optimizer steps as K=1) and the mixed-batch ablation, as separate markers.
- Middle panel: the refined curve, on the same y scale, with the zero-shot mean dashed.
- Right panel: the refinement gain vs K.

**How to read it.** A rising bold line, most grey lines rising and a small p mean that more pretraining sessions transfer better to unseen sessions.

| If… | Then… |
|---|---|
| Step-matched ≈ K=all | The gain comes from data diversity, not training length |
| Step-matched ≈ K=1 | Training length explains it |
| Mixed-batch below standard at K=all | Single-session batches matter (the pre-registered prediction) |
| Refinement gain shrinks with K | The pretrained model already does what per-session refinement did |

**It supports:** the pre-registered scaling claim for a behavior-free pooled model, with the frozen pooled decoder, on these 7 Indy sessions.

**It does not support:**
- scaling beyond 21 sessions;
- scaling across subjects or arrays;
- anything about labeled-data efficiency (that is fig C);
- a causal attribution of the gain, unless the step-matched control says so.

## C. `figC_ws2_fewshot`: few-shot decoding

**What it shows.** Velocity R² of a decoder fit on the first k labeled minutes (0.5, 1, 2, 5, full train split) of each evaluation session, on three representations of the same target data:
- frozen pooled CPIC latents;
- all 96 electrodes;
- PCA (d=32) fit on the target's unlabeled train split.

The panels are K=1 and K=all.

**How to read it.** If the CPIC curve lies above the raw and PCA curves at small k, frozen pooled latents need fewer labels for the same accuracy. If K=all lies above K=1 at small k, pooling helps data efficiency too. Raw and PCA do not depend on K, so they repeat across panels as references. At "full", the gap shows what the representation costs or gains when labels are plentiful.

**It supports:** a data-efficiency claim for a new session's decoder.

**It does not support:**
- a transfer claim: the decoder here is fit on the target (that is fig B);
- a claim about other decoders: OLS only, nothing tuned.

The "full" point mixes different train lengths across sessions (median shown), so the x axis is categorical.

## D. `figD_ws3_alignment` and `figD2_ws3_side180`: alignment without correspondence

**What D shows.** On pseudo-populations at overlap 0, 0.5 and 1 (simultaneous recordings, so the true source latents are known), the direct latent R² of the target read-in after rotation refinement. It is plotted vs M, the number of Haar-random candidate rotations the frozen critic scored.
- Pretrained critic vs a matched random critic.
- Pre-registered select-then-refine (solid) vs the secondary top-4 refine-then-select (dashed).
- Small markers are seed-medians per partition; lines are medians over partitions.
- The overlap-0 panel carries the Gate B verdict from `gate_b` (≥ 0.8 in ≥ 2/3 partitions and the random critic < 0.5 everywhere) and the secondary verdicts.

**How to read D.** A pretrained line rising with M while the random line stays low means the critic's score *selects* orientation from temporal structure alone. A flat pretrained line at M ≥ 8 means selection does not help.

**What D2 shows.** For the side hypothesis, the fraction of controlled starts recovered (direct R² vs identity ≥ 0.9) for:
- one plane at 150°, 165° and 180° (shaded: the primary cells);
- all planes at 120°, 150° and 180°;
- a reflection;
- Haar starts split by determinant.

Pretrained vs random critic, with the verdict (< 50% at 165–180° and ≥ 90% at 150°).

**It supports:** whether a frozen critic can identify latent coordinates without unit correspondence, on simultaneously recorded subsets of one session (D). Whether Haar-start failures come from near-180° planes or from det −1 starts that no rotation can reach (D2).

**It does not support:**
- cross-session alignment: the sorted-unit session setting is in the WS3 summary, not plotted, because direct latent R² is undefined there;
- any behavioral claim: direct R² is a latent-agreement readout.

## E. `figE_ws4_masking`: dropout training vs within-session missing units

**What it shows.** One column per dataset (Perich–Miller monkey C = primary, Indy, Loco), each analyzed on its own and never pooled.
- **Top row:** frozen-decoder velocity R² vs the fraction of units missing (0, 10, 25 and 50%).
  - Color is the training arm: none, iid dropout, electrode-grouped dropout, fixed p = 0.25.
  - Line style is the mask type: iid units solid, whole electrodes dashed.
  - The primary cell (25% iid) is shaded, and the panel title carries the pre-registered verdict for iid − none there.
- **Bottom row:** the redundancy curve, iid masks out to 90%. Hollow squares are the no-dropout model retrained on only the kept units.

**Points are medians over sessions, with error bars spanning the 25th–75th percentiles.** A mean would let Loco's broken session (`loco_20170216_02`, clean R² about −47) set the whole Loco column. The verdicts are paired Wilcoxon tests on per-session Δ, so this display choice doesn't change them.

**How to read it.** The decoder is fit on clean latents and applied to masked latents. A flatter curve for a dropout arm means its latent coordinates move less when units go missing, which is what dropout training is supposed to buy.
- The clean point (0%) shows the cost of dropout training.
- In the bottom row:
  - clean minus the retrained "subset" = the information lost with the units;
  - "subset" minus the masked curve = the robustness gap a better method could still close.

**It supports:** a within-session robustness claim about missing units in fixed coordinates, per dataset, by the pre-registered rule.

**It does not support:**
- cross-session transfer;
- missing *electrodes across sessions* (that is WS1/WS2);
- monkey M or other Perich subjects: they have too few M1 units for ydim 32 (see the WS4 amendment);
- offset-0 decoding, which is a secondary readout in the summary JSON.

Perich velocity R² at offsets 5/10/15 has a low ceiling: on the excluded smoke session, raw-unit R² was 0.09 there vs 0.29 at offset 0. Small absolute values are therefore expected, and the comparison between arms is what matters.

## F. `figF_ws5_predictor` and `figF2_ws5_loco_gate3`

**What F shows.** The powered predictor test, n = 27 Indy dev targets from `indy_20160627_01`, one point per session (seeds averaged).
- **Columns:** zero-shot frozen-decoder R² against each neural-only predictor:
  - the zero-shot bound under A's frozen critic (the hypothesis);
  - train-split electrode-rate correlation (control);
  - −|days apart| (control).
- Each panel shows Spearman ρ, permutation p and n.
- **Rows:**
  - top: re-standardized position, the 5a primary because it replicates the Nov 9 test declared in position;
  - bottom: velocity, secondary here.
- The row header gives the pre-registered verdict: critic ρ > 0, p < 0.05, and |ρ| above both controls.
- Jun 30, the Nov 9 outlier, is ringed and labeled with a leader line.

**What F2 shows.** Gate 3 on Loco, styled like the Nov 9 fig6: per target session, ordered by date with days from the source.
- **Markers, frozen-decoder R²:**
  - zero-shot;
  - refined against the pretrained critic;
  - refined against a fresh critic;
  - refined against a time-shuffled B;
  - refined against a random critic.
- **Grey bars:** the B-only refit probe.
- **Panel titles:**
  - the sign counts of refined − control per control;
  - the Nov 9 core rule (random, fresh) and the WS5 rule (plus zero-shot and shuffled) as PASS/FAIL.
- **Panels:** velocity (primary) and position (secondary).
- **Axis floor at R² = −1.** One broken session, `loco_20170216_02` (marked †), reaches R² around −1500 in one arm. Values below the floor are drawn on it with the true value printed, so the other sessions stay readable. The caption gives the diagnosis: its test segment has almost no cursor movement. It is not excluded, because no Loco exclusion rule was written beforehand.

**How to read them.**
- **F:** the critic bound "predicts transfer" only if its column shows a positive, significant ρ that is larger in magnitude than both controls. A positive ρ that the rate correlation matches says the bound tracks electrode-rate similarity, nothing more.
- **F2:** Gate 3 replicates on a second monkey only if the pretrained-critic refinement beats every control in every Loco session. Error bars are seed SDs, within-session only; the rule uses session-level signs.

**What they support.**
- **F:** whether a behavior-free quantity can rank target sessions by expected zero-shot transfer, on one Indy source.
- **F2:** whether critic-anchored refinement generalizes to a second animal and array.

**What they do not support.**
- **F:** a causal mechanism (that is the exploratory 5c analysis, not plotted).
- **F2:** Loco's own predictor test, which is descriptive at n = 9.

## G. `figG_ws6_speedup`: exact speedups

**What it shows.**
- **Left:** per-phase wall time (data, DCA init, training, evaluation) of the legacy benchmark pipeline for each implementation arm, labeled "exact" or "NOT exact", with the training speedup over legacy on the same device.
- **Right:** the critic forward and backward pass alone (concat vs factorized), with the speedup and the maximum score difference between the two critics.

**How to read it.** Only arms marked "exact" are interchangeable with the legacy code (parity-tested). GPU-noise and TF32 arms are faster but change the numbers.

**It supports:** "WS6 made CPIC training N× faster without changing results", for the exact arms, on the benchmarked hardware.

**It does not support:**
- speed claims on other hardware or problem sizes;
- any accuracy claim: these are single timing runs with no error bars.

## H. `figH_lockbox`: the frozen K=all recipe on the lockbox

**What it shows.** The one-time lockbox evaluation of the frozen WS2 K=all models, with the method-freeze amendment's rules (PREREG, Thu Nov 26). Seeds are averaged first. Black bars are mean ± SEM over *valid* sessions.

| Panel | Contents | Rule |
|---|---|---|
| Left | Absolute zero-shot and refined velocity R²: the 7 WS2 dev evaluation sessions next to the 9 lockbox sessions | L1: lockbox zero-shot > 0 |
| Middle | Per lockbox session: refined − zero-shot, − `refine_random`, − `refine_fresh`, − `refine_pretrained_shuffled` | L2, one verdict each |
| Right | Per lockbox session: CPIC zero-shot − pooled PCA, − pooled raw electrodes (same frozen pooled-decoder procedure) | L3, one verdict each |

- **The validity flag.** A session whose test/train velocity SD ratio is below 0.5 is drawn hollow and left out of the counts and means (§3 of the amendment). The caption names it with its ratio and gives every count with it included.
- **Clipping.** Values outside the axis range are drawn at its edge (▼ below, ▲ above) with the true value printed. The flagged session (R² about −1, and a +4.5 gain over the random critic) would otherwise squash every other point.
- **Annotations.** Each column carries its count against ⌈0.75 n⌉, the exact sign-test p (reported, not used for the verdict) and the verdict from `lockbox_eval.summarize_lockbox`.

**How to read it.** Lockbox dots in the same range as the dev dots mean the dev result was not an artifact of choices made on the dev pool; the gap between the two means is the honest generalization gap. Middle-panel dots above zero are sessions where refining against the pretrained critic beat that comparison. Right-panel dots above zero are sessions where CPIC beat a pooled linear readout of the same sources.

**It supports:** confirmation, or failure to confirm, of the dev-set K=all result, the refinement result and the WS2c pooling reading on sessions no decision ever saw.

**It does not support:**
- a new hypothesis test: there is no K curve on the lockbox, which is evaluated for K=all only;
- claims for other K values, other subjects or other arrays;
- any p < 0.05 claim for a 7/8 count: the sign test cannot reach it at n = 8.
