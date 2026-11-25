# WS2c design: does WS2's K-gain need the CPIC objective?

- **Binding rules:** PREREG.md, "Amendment, Wed Nov 25, 2026: WS2c pooled linear controls" (committed `380fc45`, before any WS2c code).
- **Code:** `experiments/nov23/ws2c_linear_pooled.py`.
- **Tests:** `tests/test_ws2c_linear_pooled.py`.
- **NERSC:** `scripts/nersc/ws2c_linear_pooled.sbatch` and `ws2c_linear_pooled_commands.txt`.

## What question does this answer?

WS2 found that zero-shot transfer to unseen sessions rises with the number K of pooled source sessions:
- velocity R² goes from 0.010 to 0.116;
- the blocked ρ is +0.88;
- the gain comes from diversity, not training length.

WS1 had found that from *one* source, CPIC ≈ PCA ≈ DCA ≈ raw electrodes. So the question the group will ask is: **is WS2's gain the CPIC objective, or would any pooled linear map gain as much?** WS2 cannot answer it, because it has no pooled linear arm.

## What did we choose?

Three arms. Each replaces only the representation; everything else is imported from `ws2_scaling.py`:
- the same `ws2_split.json` subsets and seeds;
- the same 7 never-source evaluation sessions;
- the same registry preprocessing;
- the same frozen decoder, `fit_pooled_decoders`, fit on the pooled source train latents;
- the same cell averaging (`cell_means`) and blocked Spearman.

| arm | what it isolates |
|---|---|
| `pca_pooled` (d 32) | any pooled 32-d linear summary, with no notion of time |
| `dca_pooled` | **CPIC before training.** The exact projection WS2's `fit_pooled` computes as CPIC's initialization (`seed_everything(seed)`, then `DCA_init` on the list of source arrays). A test checks it is bit-identical to what `fit_pooled` computes. Any CPIC − DCA gap is what CPIC *training* added. |
| `raw_pooled` | no representation: does a decoder fit on more days explain the gain by itself? |

The CPIC numbers are WS2's existing zero-shot records. WS2 is not rerun, so CPIC and the baselines are paired on identical sessions, subsets and seeds.

## What else could we have done, and why not?

- **Rerun WS2 with extra arms inside each run.** That costs GPU hours in a queue that is blocked until about Nov 29, and gives the same numbers. The baselines need no GPU at all.
- **Pooled FA or a pooled FA stabilizer.** The stabilizer is a per-target alignment, not a zero-shot representation. Pooled FA ≈ pooled PCA for this question.
- **Pooled CEBRA.** CEBRA did not run correctly in WS1 (negative R² everywhere), so it would not be a fair control until that is fixed.
- **Wilcoxon with 7 sessions.** §0.6 requires ≥ 10 sessions. The rule mirrors WS2's ≥ 6/7 gap rule instead, and the exact sign test is reported.

## What would each outcome mean?

| result at K = all (≥ 6/7 sessions) | reading |
|---|---|
| CPIC ≤ all three | WS2's gain is a pooling effect any linear map gets. Say so; the CPIC objective's value is the critic (WS1 refinement, WS5a predictor), not the pooled representation. |
| CPIC > PCA and raw, ≤ DCA | The gain lives in DCA's predictive subspace. CPIC training adds nothing beyond its initialization at scale. |
| CPIC > raw only | A 32-d bottleneck helps, but the objective does not. |
| CPIC > all three | CPIC training adds to multi-session transfer beyond pooled linear statistics and its own initialization: the strongest form of the WS2 claim. |

S2 (does CPIC's advantage over a baseline grow with K?) says whether the objective matters *more* as data grows.

## Result (Wed Nov 25, 2026)

Zero-shot velocity R² at K = all, mean of the 7 evaluation sessions:

| arm | R² |
|---|---|
| CPIC | 0.116 |
| pooled PCA | 0.109 |
| pooled DCA (CPIC's initialization) | 0.114 |
| pooled raw electrodes | 0.120 |

P1, CPIC − b at K = all:

| b | sessions positive | mean gap | sign p | verdict |
|---|---|---|---|---|
| PCA | 7/7 | +0.007 | 0.016 | **supported** |
| DCA | 5/7 | +0.002 | — | not supported |
| raw | 2/7 | −0.004 | — | not supported |

Reading: the row "CPIC > PCA, ≤ DCA, ≤ raw" is not in the outcome table above. It combines two of its rows:
- the gain lives in the predictive (DCA) subspace, so CPIC training adds nothing beyond its initialization;
- a decoder on raw electrodes fit on more days gains as much.

WS2's K-gain is a pooling effect available to any linear readout. Position R² (secondary) gives the same pattern. Full output: `results/nov23/ws2c_linear_pooled_summary.json`.
