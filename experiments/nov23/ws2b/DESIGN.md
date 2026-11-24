# WS2b per-session read-ins with a shared critic: design note

- **Code:**
  - `src/cpic/multisession.py`: `fit_pooled_per_session`, `mean_encoder_state`, `with_encoder` (additions only; `fit_pooled` and `CPIC.py` are untouched);
  - `experiments/nov23/ws2b_readins.py` (`run`, `summarize`, `make-commands`). It reuses `ws2_scaling.py`'s loaders, decoders and `evaluate_target`.
- **Tests:** `tests/test_ws2b_readins.py`.
- **NERSC:** `scripts/nersc/ws2b_readins_commands.txt` and `scripts/nersc/ws2b_readins.sbatch`.
- **Binding rules:** `experiments/nov23/PREREG.md`: §0, and the amendment of Mon Nov 23 (WS2b). Sessions and subsets come from `ws2_split.json`.

## 1. The question

WS2 trained **one** linear read-in z = W x over the 96 fixed electrode columns, shared by all K source sessions, plus one critic. Zero-shot transfer to unseen sessions rose with K (0.010 → 0.116 velocity R²).

Two facts frame the follow-up:
- WS1 showed that zero-shot transfer is carried by **electrode correspondence**: CPIC ≈ PCA ≈ raw electrodes. What CPIC adds is the **critic**: critic refinement beats every baseline's own alignment.
- A single shared read-in must serve every day at once. If an electrode's tuning or noise drifts between days, the shared W can only average it.

**WS2b asks: if each source session gets its *own* read-in, and only the critic is shared (the LFADS "stitching" pattern), is transfer to unseen sessions better?** The idea: separate read-ins absorb per-session electrode drift, so the shared critic is left to carry what is common across days, the latent dynamics.

What makes it a fair question: arm (ii) changes **one** thing relative to WS2. Same data, seed, initialization, batch order, step count, critic, objective and evaluation. Only the read-in is untied.

## 2. Arms

| | read-in during training | read-in for an unseen session | where it comes from |
|---|---|---|---|
| **(i) shared** | one W for all sources | that same W | WS2 `standard` records, read unchanged |
| **(ii) per-session** | W_s for source s, one shared critic | mean of the W_s, then refinement | `ws2b_readins.py run` |

### 2.1 Arm (i) is not rerun

- WS2's records already contain every number arm (i) needs (zero-shot, the four refinement arms, bounds, few-shot), produced by the code that WS2b reuses.
- Rerunning would spend GPU time to reproduce numbers already reported, and any nondeterminism would create two versions of "the WS2 result".
- Arm (ii)'s record uses the **same run id** as its WS2 partner (`K4_sub1_seed2`, …), in its own folder. The summarizer pairs runs by (K, subset, seed) and drops any WS2 run that has no WS2b partner, so both arms always average the same seeds and subsets.
- The WS2 models in `$SCRATCH/cpic-ws2-models/ws2_scaling/` are not needed. The new models go next to them in `…/ws2b_readins/`.

## 3. Choices, alternatives, and why

### 3.1 How per-session read-ins are trained (`fit_pooled_per_session`)

- **Chosen.** `fit_pooled` with one change. Session s has its own linear stochastic read-in (mean head and log-variance head). Every batch of session s goes through W_s, in both the predictive term (past and future windows) and the compression term (whose density bound uses the same read-in). The critic is one module shared by all sessions.
- **How it is done without editing `CPIC.py`.** Before each step, `model.encoder` is set to the batch's read-in, then `model(past, future)` is called, exactly as WS2 does.
- **Single-session batches** are not just kept from WS2; they are required. A batch must pass through one read-in. (WS2's mixed-batch ablation also showed that mixed batches inflate the bound without improving transfer.)
- **Updates.** A step updates the shared critic and that batch's read-in only. The other read-ins get no gradient (`zero_grad(set_to_none=True)`), so Adam skips them and their moment estimates do not advance. This is tested step by step.
- **Step count.** Identical to WS2 (10 epochs over the pooled windows). Each read-in receives exactly the steps its own session contributes, which is what a K = 1 model of that session would get. The critic sees all of them.
- **K = 1 check.** With one session, (ii) is (i): the code gives the same parameters bit for bit as `fit_pooled` (tested, with and without DCA). So (ii) − (i) cannot come from a code-path difference.
- **What the function returns.** A CPIC whose critic is the shared critic and whose encoder is the **mean** read-in (the zero-shot model for an unseen session), plus the list of session read-ins, plus training info: steps per session, and each read-in's relative distance to the shared initialization and to the mean.

### 3.2 Initialization: one shared DCA, copied into every read-in

- **Chosen.** DCA is fit once on the list of source train arrays, exactly as WS2, and the result is copied into all K read-ins.
- **Why.**
  1. **It isolates the question.** Arm (ii) starts at the same parameters as arm (i) and sees the same batches in the same order (tested). The only difference is that the read-ins are free to diverge.
  2. **It keeps the read-ins in one latent basis.** All start in the same coordinates and are trained against one critic, so averaging them (§3.3) and fitting one decoder across them (§3.4) are meaningful.
  3. **The critic-only warm-up (epochs 0–2) sees one consistent latent space.** During warm-up the read-ins do not move, so the critic first learns dynamics in the shared DCA coordinates. It is tested that the read-ins are frozen for exactly the warm-up steps.
- **Alternative rejected: per-session DCA.** DCA identifies a subspace, not a basis: each independent fit returns an arbitrary rotation and sign of its latent axes. With K fits:
  - the critic's warm-up would see K unrelated coordinate systems;
  - the mean read-in would average incompatible bases, with weights cancelling toward 0;
  - (ii) − (i) would confound "untied read-ins" with "different initialization".
- **Alternative rejected: LFADS-style read-in initialization.** LFADS initializes each read-in by regressing session data onto a common PCA space built from *condition-averaged* activity. Condition averages need trial and target labels, which is behavior entering initialization (PREREG §0.1).
- **Alternative rejected: random initialization.** That is not WS2's recipe, and it would make (ii) − (i) partly a DCA-vs-random comparison.

### 3.3 The read-in for an unseen session: the mean of the source read-ins

An unseen session has no read-in of its own under (ii), and behavior cannot be used to make one.

- **Chosen (primary).** The unweighted elementwise mean of the K source read-ins: both heads, weights and biases.
  - **Why it is well defined.** Every read-in acts on the same 96 electrode columns. Column j is the same physical channel every day, and all read-ins started from one initialization and were trained against one critic.
  - **Why the mean.** It is the natural "typical day" read-in, and it uses nothing from the target. Weights are equal because each read-in is one session's solution. Length-weighting would let the longest sessions dominate, and the decoder (§3.4) already weights by length.
  - The log-variance head is averaged in log space, i.e. a geometric mean of noise variances.
- Then **exactly WS2's evaluation** (`ws2_scaling.evaluate_target`, unchanged), with the mean read-in in the role of WS2's shared read-in:

| arm | what it is |
|---|---|
| `zero_shot` | the mean read-in, frozen; target centered with its own train means |
| `refine_pretrained` | read-in initialized at the mean, refined 10 epochs on the target's unlabeled train split against the **frozen shared critic** |
| `refine_random`, `refine_fresh` | same init and steps; a matched frozen random critic, or a fresh critic trained jointly |
| `refine_pretrained_shuffled` | shared critic, target electrodes circularly shifted (no shared dynamics); evaluated on real data |
| `few_shot`, bound | as WS2, on frozen mean-read-in latents |

- **Secondary: the selected source read-in** (zero-shot only). Among the K source read-ins, take the one whose latents of the target's **unlabeled train split** score highest under the frozen shared critic, then score it on the test split.
  - It is neural-only (the critic bound needs no labels) and cheap.
  - It answers "is the right day's read-in better than the average one?"
  - It is not refined, to keep the run at WS2's cost. If it beats the mean, refining from it is the natural next step.
- **Alternative rejected: a fresh random read-in for the target, then refinement.** It discards electrode correspondence and the decoder's coordinates. Nov 9's basin tests showed refinement from far-away starts does not reliably recover.
- **Alternative rejected: a learned regression from session statistics to read-in weights.** It is a new model with its own choices, trained on 4–21 examples.

### 3.4 Frozen decoder: pooled source latents, each source through its own read-in

- **Chosen.** For each readout and offset, one OLS decoder is fit on the train latents of all source sessions, **each encoded with its own read-in**. The lag and offset design is built per session and stacked (`ws2_scaling.fit_pooled_decoders`, unchanged). It is applied unchanged to every unseen session.
- **Why.** Under (ii), "the model's latent space" for a source session is what its own read-in produces. A decoder fit on mean-read-in latents of the sources would evaluate a model nobody trained.
- **What this tests implicitly.** Nothing in training forces different sessions' read-ins to put behavior along the same latent axes, except the shared critic and the common initialization. If read-ins drift into different coordinates, one pooled decoder fits all sources worse, and the transfer numbers show it. That is part of what (ii) costs, and it is reported (diagnostic: source in-distribution R² with own read-in vs the mean read-in).

### 3.5 K values

- **K = all (primary).** The WS2 headline model, at the plateau where the shared read-in is strongest. Each per-session read-in there trains on one day while the critic sees 21. That is where untied read-ins have the most drift to absorb, and beating the shared read-in there is the claim that matters.
- **K = 4 (secondary).** The same 3 subsets as WS2. It asks whether the answer depends on how many days the critic sees.
- **Not run.** K = 1 is identical by construction (tested). K = 2, 8, 16 add cost without changing the decision.
- **Seeds 0, 1, 2:** 3 runs at K = all and 9 at K = 4, 12 in total.

### 3.6 Primary endpoint and decision rule

- **Endpoint.** Refined (`refine_pretrained`) frozen-decoder velocity R². Refinement is primary rather than zero-shot because:
  - WS1 showed the critic, used through refinement, is CPIC's contribution;
  - under (ii), the zero-shot read-in is a crude average and was never trained as such, while the refined read-in is what a user would deploy.
- **Statistic.** Per evaluation session s, Δ_s = R²(ii) − R²(i), with seeds averaged first (then subsets at K = 4), as in WS2.
- **Rule at K = all.**
  - **Per-session better:** Δ > 0 in ≥ 6 of 7 sessions **and** exact two-sided Wilcoxon p < 0.05.
  - **Shared better:** the mirror image.
  - Otherwise: **no detectable difference**.
  - No verdict until every session has all 3 seeds in both arms.
- **Why this form.**
  - The ≥ 6 of 7 is WS2's restated threshold (83 %).
  - The Wilcoxon uses magnitudes, so one large negative session cannot hide behind six tiny positives. With 6 of 7 positive, p < 0.05 only if the negative session has the smallest or second-smallest |Δ| (tested both ways).
- **Deviation from PREREG §0.6, declared in the amendment.** §0.6 reserves Wilcoxon for ≥ 10 sessions. Here it runs over 7, exactly: all 2⁷ = 128 sign flips are enumerated, with no normal approximation. That is valid but coarse; the smallest p is 1/64. The exact sign test is reported alongside. The implementation is checked against `scipy.stats.wilcoxon(method="exact")` in the tests.

### 3.7 Secondary readouts

Each is reported with the same Δ, sign counts and tests, but none carries the decision.

1. Refined velocity Δ at K = 4.
2. Zero-shot velocity Δ (mean read-in vs shared read-in) at both K.
3. Position (re-standardized) versions of 1 and 2.
4. **The held-out bound under the frozen critic**, zero-shot and refined. Each arm is scored under **its own** critic, so this is descriptive: a higher number can mean better latents or a more confident critic.
5. **Within (ii), Gate 3 form:** `refine_pretrained` minus `zero_shot`, `refine_random`, `refine_fresh` and `refine_pretrained_shuffled`. Does the critic trained with untied read-ins still beat its controls the way WS2's did?
6. Selected source read-in minus mean read-in (zero-shot).
7. Few-shot curves on frozen mean-read-in latents.
8. **Diagnostics (neural-only):**
   - how far each read-in moved from the shared initialization, and how far it ended from the mean;
   - each source's test bound and in-distribution R² with its own read-in vs the mean;
   - the final training bound in both arms;
   - a check that each paired run took the same number of optimizer steps.

## 4. What each outcome would mean

| outcome (K = all, refined velocity) | reading | next |
|---|---|---|
| **Per-session better** (≥ 6/7, p < 0.05) | Untying the read-ins lets each absorb its day's electrode drift. The shared critic carries the cross-day dynamics, and through refinement it gets an unseen day further than a shared read-in does | Adopt per-session read-ins for multi-session pretraining. Check that the within-(ii) controls hold (it is the critic, not just the mean init). Try refining from the selected read-in |
| Per-session better, and the read-ins moved far from the mean | Real per-day differences that one W cannot represent | Same, and report the distances as evidence of drift |
| Per-session better refined, but zero-shot worse | The mean read-in is a poor zero-shot model, but a better *starting point*, because the critic is better | Report refinement as the product; zero-shot remains the shared read-in's strength |
| **No detectable difference** | A shared read-in already absorbs what per-session read-ins would. Day-to-day changes on this array are small enough that electrode correspondence plus per-session centering handles them | Keep the simpler shared read-in. The critic's value does not depend on how the read-in is tied |
| No difference, and read-ins barely moved from the init | The test had little room: with 10 epochs, each read-in stays near the shared DCA start | Say so. A longer schedule or a partial-pooling penalty is a follow-up, not a reinterpretation |
| **Shared better** | Untying costs more than it gains. Each read-in sees 1/K of the data, so it overfits its day, and the pooled decoder cannot use all sources' latents in one coordinate system | Keep the shared read-in. Partial pooling (read-ins penalized toward a shared mean) is the principled middle ground, as a new pre-registered follow-up |
| Selected read-in ≫ mean read-in | The mean blurs real per-day structure; day similarity matters | Use critic-based read-in selection as the zero-shot and refinement init |
| Within (ii), `refine_pretrained` no longer beats `refine_random` or `refine_fresh` | Untying moved the "transferable" content out of the critic and into the read-ins | Evidence against stitching for CPIC; report it |
| K = 4 and K = all disagree | The value of untying depends on how much data the critic sees | Report both; do not pool them |

## 5. Constraints, restated

- **No behavior** enters training, initialization, the held-out read-in, its selection or its refinement. Tests check the source code of the training and adaptation functions for behavioral names, and check end to end that only neural arrays reach training and refinement.
- **No availability bits.** Silent electrodes are exactly 0 after centering, as in WS2.
- **The lockbox is never loaded.** Only `ws2_split.json` sessions, all from the development pool, are used. The lockbox was opened once on Nov 21 and stays closed.
- **`CPIC.py` is unchanged.** All new logic is in `multisession.py` and the experiment script.
- **Nothing is tuned.** Every hyperparameter is WS2's.

## 6. Compute and launch

- **Per run**, from WS2's own timings under 4 runs per GPU:
  - training ≈ 4 min (K = 4) to 8 min (K = all);
  - 7 sessions × 4 refinement arms × ≈ 16 s ≈ 8 min;
  - few-shot, bounds and read-in selection ≈ 1 min.
  - That is about 12–17 min per run.
- **Job.** 12 commands packed 4 per GPU into 3 array tasks, with a 1 h 30 limit (≈ 5× margin). K = all comes first.
- **Restarts.** Records are never overwritten, and a saved model is reused if a run restarts before its record exists.

From the repo root on NERSC, after syncing this branch (the session cache is already filled by WS2):

```bash
sbatch scripts/nersc/ws2b_readins.sbatch
PYTHONPATH=src uv run --extra dca python experiments/nov23/ws2b_readins.py summarize results/nov23
```

The summary needs the WS2 records in `results/nov23/ws2_scaling/` (arm i) next to the new `results/nov23/ws2b_readins/` (arm ii). It writes `results/nov23/ws2b_readins_summary.json`.

## 7. Known limitations

- **Each per-session read-in trains only on its own day.** At K = all that is 1/21 of the steps the shared read-in gets. Equalizing per-read-in steps would change the critic's schedule, so it is not done. The read-in distances diagnostic shows how far they actually moved.
- **Arm (i) is read from records produced by WS2's code at its commit.** WS2b reuses the same functions unchanged, and the K = 1 identity test guards the training path. But numerical details such as library versions on the cluster are whatever WS2 ran with.
- **The bounds of the two arms are under different critics**, so they are not on a common scale.
- **The mean read-in is the only refined held-out init.** Selection is reported zero-shot only.
