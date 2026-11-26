# WS3 design: can the frozen critic *select* the right orientation?

Binding rules: `experiments/nov23/PREREG.md` §0 and §3, plus the dated WS3 amendment at the end of that file. Code:
- `src/cpic/identifiability.py` (WS3 section);
- `experiments/nov23/ws3_alignment.py`;
- `experiments/cross_session/basin_radius.py --side180`;
- tests in `tests/test_ws3_alignment.py`.

## 1. The question

In linear CPIC the read-in is z_t = W x_t. All temporal structure lives in the critic. A new population therefore needs its own W, and the frozen source critic is the only thing that can carry the source coordinate system over.

What Nov 9 showed:
- From a random start, a read-in trained against the frozen critic recovers the geometry (Procrustes R² 0.87) but not the orientation (direct R² −0.76). Gate 2 failed.
- The critic *is* orientation-sensitive: a Haar rotation costs about 2.08 nats, and a random critic about 0.
- Gradient ascent on the critic is a **local refiner**. Recovery was:
  - 100% from starts at 0–60° in every plane;
  - 67% from 90°;
  - 44% from Haar-random starts.

WS3 asks whether the critic can be made a *global* aligner. Instead of asking it to climb from anywhere, we use it to **pick a starting point** among many random orientations, then refine locally from there.

Closest prior art: NoMAD (Karpowicz et al. 2022) aligns a new day by maximizing likelihood under a frozen LFADS dynamics model. Ours replaces the generative model with a frozen *predictive-information critic*. The limits in §2.3 apply to NoMAD as well.

## 2. Why the critic can select but not globally optimize

### 2.1 Selection and refinement are different uses of the same score

The critic bound B(Q) is a function on the orthogonal group O(d). For d = 32 that space has 496 dimensions and two disconnected pieces (det +1 and det −1).

**Refinement** is gradient ascent on B, so it is first-order and local. It climbs whatever hill it starts on. The Nov 9 basin test measured how wide the correct hill is: about 60° in every plane, with partial recovery out to 90°.

**Selection** only *evaluates* B. That is cheap (forward passes on target training windows) and needs no gradient path, so it can compare orientations that are arbitrarily far apart.

Selection followed by refinement is ordinary multi-start optimization. It works if, among M random starts, the best-*scoring* one lies inside the correct basin. That is exactly what we test.

### 2.2 Gradient ascent cannot change the determinant

Every continuous path of rotations keeps det Q fixed. A Haar-random orthogonal matrix has det −1 with probability ½, and from such a start no rotation-only refinement can ever reach the right answer, whatever the critic.

The Nov 9 Haar starts are seeded, so we recomputed them: **3 of the 9 had det −1.** The 44% Haar recovery (4/9) is therefore 4 of the 6 starts that *could* recover. This is part of the reason the side test (§6) includes a pure reflection start and splits Haar starts by determinant.

### 2.3 What no dynamics-based score can see

Every candidate read-in gives latents with *exactly* the source latent mean and covariance on training data (§3.1). So the critic can prefer one Q over another **only through temporal structure**.

Orientations related by a symmetry of the latent dynamics are therefore indistinguishable, to our critic and to NoMAD alike:
- **Linear-Gaussian dynamics are symmetric under point reflection through the mean** (z ↦ 2μ − z). Only nonlinear or non-Gaussian structure breaks this. We report `direct_r2_point_reflected`: if it is high, the method found the mirror image.
- **The Lorenz equations are invariant under (x, y, z) ↦ (−x, −y, z)**, which is a 180° rotation in one plane. In the synthetic setting even a perfect critic cannot choose between the true orientation and this copy. We report `direct_r2_lorenz_symmetric` next to `direct_r2`.

### 2.4 A toy showing the limits (`tests/test_ws3_alignment.py`)

The toy:
- the Rössler attractor, which has no such symmetry;
- observed through a random 10-unit mixing;
- a critic that scores the true one-step dynamics (the known optimum).

Over 8 trials with M = 128:

| rule | correct basin | random critic |
|---|---|---|
| select-then-refine (pre-registered) | 4/8 | 0/8 |
| refine the top 4 starts, keep the best refined bound | **8/8** | 0/8 |

Every select-then-refine failure picked a start with the **wrong determinant**:
- Near-reflections of Q* (Q* with one axis flipped) form a whole family in the wrong component.
- So a random draw is far more likely to land near *some* reflection than near the single point Q*.
- A near-reflection can score as well as a right-component start 40° away.
- Refining first and *then* comparing removes the problem. Each start is moved to the top of its own hill, and Q* beats every flipped version.

This is why the amendment adds the top-k arm as a **secondary** arm. The primary arm stays exactly as pre-registered.

## 3. The method, decision by decision

### 3.1 Canonicalized initialization: W_B = R · PCA_B, made exact

The read-in family is

    z = C · Q · S⁻¹ P (g ⊙ (x − m)) + μ

| symbol | what it is | where it comes from |
|---|---|---|
| P, S, m | top-d principal axes of the target, their standard deviations, the feature means | target's unlabeled training data |
| S⁻¹P(x − m) | whitened PC scores (identity covariance) | — |
| C, μ | symmetric square root of the source latent covariance, and the source latent mean | source latents on source training data (neural-only) |
| Q | orthogonal d × d: **the only thing selection and refinement search over** | Haar draws, then refinement |
| g | per-feature gain, equal to 1 unless the gain stage runs | gain stage |

PREREG writes this as "R · PCA_B". Two choices make it exact.

**Whitening.** If the target's top-d PCs and the source latents span the same latent subspace, their whitened versions differ by an orthogonal matrix, and only an orthogonal matrix. That is what makes "find a rotation" the right problem.
- Without whitening, the variance spectra differ, and a rotation can never fix that.
- The ceiling of this family is measured directly (the `oracle` row, §4.3). It is below 1 when the target's top PCs do not span the source's predictive subspace.

**Coloring to the source moments (C, μ).** Every candidate then matches the source latents' mean and covariance exactly. This means:
- the critic cannot reward a candidate for having the right scale or offset, so selection ranks orientation only;
- refinement cannot collapse or inflate the latents.

The family has no source-specific tuning. C and μ are fixed statistics of the frozen source model, computed before any target data is seen.

### 3.2 Selection

1. Draw 128 Haar-random Q from O(d) once per run. M = 8 and M = 32 use the first 8 and the first 32 of these draws, so the M values are nested and paired.
2. Score each Q by the frozen critic's InfoNCE bound on the target's **training** windows. Every candidate is scored on the same 8 × 512 windows.
3. Pick the argmax. M = 1 is "random selection": the first draw, with no choice made.

### 3.3 Rotation-only refinement, then optional gain

**Rotation.** Q ← expm(A − Aᵀ)·Q₀ with A starting at 0: 600 Adam steps, learning rate 1e-2, batch 512. These are the same parametrization and settings as the Nov 9 basin test, so its measured basin radius applies directly. (This is torch's orthogonal parametrization with trivialization, written out explicitly.)

Why rotation-only:
1. Nov 9 showed it directly: unconstrained linear maps drifted to about 0.70 direct R² while rotations recovered. Extra degrees of freedom let the critic trade correctness for bound, through shear, rescaling and dropping directions.
2. Rotation keeps the exact moment match of §3.1 throughout. The critic cannot cheat on scale.
3. It has 496 parameters, against about 32 × n_units for a full read-in.

**Gain (secondary).** With Q fixed, learn g = exp(γ) per input unit (300 steps). This allows for units whose gain the PCs misweight, at the cost of breaking the exact moment match. It is reported as a separate stage, and the decision rule uses the rotation stage.

### 3.4 Controls

- **Random critic.** `random_critic_like(source critic)` with the same architecture, a fixed seed, and the same M draws, the same selection and the same refinement. If this reaches high R², the alignment comes from the canonicalization, not from what the critic learned. For example, at overlap 1 PCA_B equals PCA_A, so the problem is much easier.
- **M = 1.** Random selection followed by pretrained-critic refinement. This is the Nov 9 Haar-start result transplanted into the new family.

## 4. Readouts (behavior only here)

### 4.1 Alignment

- **Direct latent R²** against simultaneous source latents (pseudo-populations and synthetic only). This is the primary endpoint.
- Procrustes R² and CKA. These are rotation-invariant and say how much *geometry* is shared, regardless of orientation.
- `direct_r2_point_reflected` and `direct_r2_lorenz_symmetric` (§2.3).

### 4.2 Selection accuracy

| readout | meaning |
|---|---|
| `within` (pre-registered) | chosen start lies within 60° of Q* in every plane |
| `det_match` | chosen start is in Q*'s component, the necessary condition for rotation refinement |
| basin accuracy (`rotation` stage `within`) | the *refined* solution is within 60° of Q*, i.e. the start was in Q*'s basin. This is the operational meaning of "the right basin" |
| mean angle to Q* | continuous version |
| Q* percentile among the 128 candidate scores, per critic | does the critic single out the true orientation? (pretrained should be 100%; a random critic should not) |

The pre-registered `within` is about 0 by construction at d = 32. In 20,000 Haar draws in d = 32, *no* draw was within 60° of a fixed target in every plane: the smallest worst-plane angle was 160°. So no start among 128 can satisfy it, whatever the critic does. It is still reported. Basin accuracy is what tells us whether selection worked. In the synthetic setting (d = 3) the pre-registered criterion is meaningful.

### 4.3 References (use source latents, so they are ceilings and never methods)

- `oracle`: Procrustes Q* in whitened coordinates (the best this family can do), and Q* refined under the pretrained critic. If the refined Q* drifts away, the critic's optimum is not the source orientation.
- `nearest_candidate`: the drawn candidate closest to Q* in the right component, refined. This is what perfect selection among the pool would give.

### 4.4 Behavior and bounds

- **Frozen-decoder velocity R²** is the primary behavioral readout (PREREG §0.5). Decoders are fit on source latents and applied to target latents: offsets 5/10/15, window 3. Position R² is also reported.
- **Target PCA refit probe.** A refit decoder is invariant to Q, so this is the ceiling for frozen-decoder R² within the family.
- **Bounds** under the pretrained and the random critic on the target test split, and the source's own test bound.

## 5. What each outcome means (pseudo-populations, overlap 0, M = 128)

Check the `oracle` row first. If the family's own ceiling is below 0.8, Gate B cannot pass whatever the critic does.

| what we see | reading | next step |
|---|---|---|
| Primary arm ≥ 0.8 in ≥ 2/3 partitions, random selector < 0.5 everywhere | **Gate B passes.** The critic is a global aligner via selection, a CPIC-native NoMAD | Sorted-unit sessions, then cross-animal |
| Primary fails, top-k passes | The critic ranks *basins* but not raw starts; near-reflections fool start scores (§2.4) | Use refine-then-select (k× the refinement cost) |
| Oracle ceiling < 0.8 | The target's top-32 PCs do not span the source's predictive subspace. A family limit, not a critic failure | Full read-in refinement from the selected start; more PCs |
| Ceiling high, nearest candidate recovers, selected start does not (low `det_match`, low basin accuracy) | The critic can refine but cannot rank raw starts: **selection failure**. If Q*'s own percentile is also below 100%, the critic does not even prefer the truth | Anchors or the set encoder (PLAN B-fail) |
| Refined oracle drifts away from Q* | The critic's optimum is not the source orientation: an **identifiability limit** of the critic itself | Same |
| `direct_r2_point_reflected` high where direct R² is low | The method found the mirror image; the dynamics are too symmetric to break | Report as a limit of any dynamics-based aligner |
| Random-critic selector ≥ 0.5 | The canonicalization aligns by itself; the critic adds nothing | Credit PCA, not CPIC |
| Overlap 0.5 / 1 easier than overlap 0 | Expected: shared units make the target PCs closer to the source's subspace | — |

**Sorted-unit dev sessions** (no ground truth). Look for pretrained M = 128 above both pretrained M = 1 and random M = 128 in frozen-decoder velocity R², in most sessions. Sessions are the unit, seeds are averaged, and a two-sided sign test is used (PREREG §0.6). If so, selection recovers behaviorally relevant orientation without any correspondence. Compare against the PCA refit ceiling.

**Synthetic Lorenz.** Read `direct_r2_lorenz_symmetric` next to `direct_r2`. Landing on the symmetric copy counts as "right up to an unresolvable symmetry", not as a failure of selection.

## 6. Side test: the 180° hypothesis

The hypothesis: Haar failures in the Nov 9 basin test come from planes near 180°.

It is tested at the latent level on the source's own units, with the orthogonal map and the pretrained critic against a matched random critic. 10 starts per condition × 3 source seeds = 30 runs per cell.

| start | why |
|---|---|
| one plane at 150°, 165°, 180°, the rest at 0 | **the pre-registered test.** Supported if recovery < 50% at 165–180° and ≥ 90% at 150° |
| all planes at 120°, 150°, 180° | all at 180° is exactly −I (det +1 in even d). Does the run converge to −z instead (`negated_r2`)? |
| one reflection (det −1) | the determinant explanation. Expected to never recover (§2.2) |
| Haar, split by det | does the det −1 half explain the Nov 9 failures? |

Every Haar start in d = 32 has a plane at 160° or more; all 9 Nov 9 Haar starts had one at 175° or more. Yet 4 of them recovered. So we expect one-plane 180° starts to recover more often than the hypothesis predicts. If so, the side test will point to the determinant instead.

## 7. Running it (NERSC)

```bash
# once, on a login node: fill the unit-representation cache so array tasks only read it
PYTHONPATH=src uv run python experiments/nov23/ws3_alignment.py prepare
mkdir -p logs && sbatch scripts/nersc/ws3_alignment.sbatch
# after it finishes
PYTHONPATH=src uv run python experiments/nov23/ws3_alignment.py summarize results/nov23 --json results/nov23/ws3_summary.json
```

- `experiments/nov23/ws3/commands.txt` holds 57 runs: 3 side-test, 27 pseudo-population, 3 synthetic and 24 session runs (8 Nov 9 targets × 3 seeds).
- `scripts/nersc/ws3_alignment.sbatch` packs them 4 per A100 into 15 array tasks, with 4 h each.
- Results go to `results/nov23/ws3_alignment/` and `results/nov23/ws3_basin180/`. Existing results are never overwritten.
- Compute for one pseudo run:
  - one source fit;
  - 2 × 128 candidate scores;
  - about 20–30 rotation refinements of 600 steps (primary and top-k arms, oracle, nearest candidate);
  - one 300-step gain stage per arm.
- A side-test run does 8 starts × 10 inits × 2 critics × 600 steps and is the longest job.

## 8. Result (Thu Nov 26, 2026)

All 57 runs finished (job 61873767, 15 array tasks, every one exit 0). Summary: `results/nov23/ws3_summary.json`. All numbers are medians over runs unless marked.

### 8.1 Gate B: NOT SUPPORTED

Overlap 0, M = 128, rotation stage, direct latent R² (seed medians per partition):

| partition | method (`pretrained_M128`) | random-critic selector |
|---|---|---|
| 0 | −1.62 | −1.61 |
| 1 | −1.47 | −1.30 |
| 2 | −1.35 | −1.36 |

- 0/3 partitions reach 0.8. The random-critic selector is below 0.5 everywhere.
- Secondary top-k (`pretrained_M128_top4`): −0.35, −0.46, −0.46 vs its random control −0.63, −1.29, −1.05. Not supported.
- Secondary gain stage: not supported.

### 8.2 The oracle check (§5): the 0.8 threshold was out of the family's reach

The best rotation, computed from the true source latents (Q*), gives:

| setting | oracle direct R² |
|---|---|
| synthetic Lorenz | 0.805 |
| pseudo, overlap 0 | −0.198 |
| pseudo, overlap 0.5 | 0.407 |
| pseudo, overlap 1 | 0.699 |

- At overlap 0, no rotation of the target's whitened top-32 PCs reproduces the source latents. Even at overlap 1, with the same units, the ceiling is 0.70.
- §5's row "Oracle ceiling < 0.8" applies: the target's PCs do not span the source's predictive subspace. This is a limit of the read-in family, not a measurement of the critic.
- Gate B as written could not pass whatever the critic did. The verdict stands as pre-registered. This is its reason, recorded; it is not a rescue.

### 8.3 What the critic does, measured against the ceiling (secondary)

- **It recognizes the truth.** Q* scores above 100% of the 128 draws under the pretrained critic in every setting. Under the random critic: 24% (synthetic), 90%, 3% and 98% (overlaps 0, 0.5, 1).
- **It cannot rank raw starts.** At d = 32 no draw lies within 60° per plane of Q*: the base rate is 0 in the pseudo-populations and 0.02 in the synthetic setting. The best-scoring start is no closer to Q* than a random one (mean angle about 90°). At overlap 0, the primary arm equals the random-critic selector.
- **Refine-then-select (top-4) gets near the ceiling where units are shared:**
  - overlap 0.5: direct R² 0.32–0.36 vs oracle 0.39; frozen velocity R² 0.06–0.08 vs oracle 0.085;
  - overlap 1: M = 8 and M = 32 top-4 reach 0.69 vs oracle 0.70, but M = 128 top-4 gets −0.11 and the primary M = 128 arm −0.39, so more candidates is not reliably better;
  - overlap 0: −0.25 to −0.46 vs oracle −0.21, with mean angle 63–83° to Q* vs 34° for the refined oracle.
- **An identifiability limit at overlap 0.** Refined top-4 arms reach about the oracle's refined bound (0.93 vs 0.96 nats) at 63–83° from Q*. The critic's bound has near-equal optima far apart, so it cannot tell them apart.
- **Synthetic Lorenz** (3 runs, ceiling 0.805): random selection (M = 1) reached the ceiling (median 0.80). The critic-selected M = 128 got 0.70. The top-4 arms landed on the Lorenz-symmetric copy (symmetric R² 0.79), which §5 counts as "right up to an unresolvable symmetry". Selection did not help even where the ceiling is reachable.

### 8.4 Sorted-unit sessions (8 Nov 9 targets; frozen velocity R², rotation stage, seed means)

- Every arm is at most +0.008 in every session. The target PCA refit ceiling is +0.03 to +0.14.
- `pretrained_M128` vs `pretrained_M1`: 2/8 positive (p 0.29). vs `random_M128`: 1/8 (p 0.07).
- `pretrained_M128_top4` vs `pretrained_M1`: 8/8 (p 0.008). vs `random_M128_top4`: 7/8 (p 0.07).
- Refine-then-select is consistently less bad, but no arm gives a usable zero-shot decoder without correspondence.

### 8.5 Side test (180° hypothesis): NOT SUPPORTED

| start | pretrained critic recovers | random critic recovers |
|---|---|---|
| one plane at 150°, 165°, 180° | 100%, 100%, 100% | 0% |
| all planes at 120°, 150°, 180° | 0% (none converge to −z) | 0% |
| one reflection | 100% | 0% |
| Haar, det +1 / det −1 | 62% / 36% | — |

- A single near-180° plane does not cause failure. Failures come from starts that are far away in many planes, and the determinant matters (62% vs 36%).
- Caveat: the pre-registered "recovered" criterion (direct R² ≥ 0.9) tolerates one plane left wrong. The reflection and one-plane-180° runs end with a plane at 169–180° and still count as recovered. So "recovered" means "behaviorally recovered up to one plane".

### 8.6 Notes and consequence

- The random-critic **gain** stage diverges (direct R² −30 to −70). Its rotation stage is the fair control, and it is the one Gate B uses.
- §5's next step for "oracle ceiling < 0.8" is full read-in refinement from the selected start, or more PCs. Neither is in the method freeze. **WS3 contributes no alignment method to the lockbox evaluation.**
- With WS8 also negative, the project has no working aligner without electrode correspondence. The critic's demonstrated value stays within one array with correspondence: WS1 refinement and the WS5a predictor.
