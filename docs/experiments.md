# Experiment log

> **Note (2026-10-15).** This log records the whole history of the project. The project was cleaned twice on 2026-10-15:
> superseded runs, the old staged approaches (conditional flow matching, SEDL / physics constraints, PhysCo attention,
> the step-1 radial ViT, joint fine-tuning, interventions on the staged reader) and exploratory scripts were removed, and
> `src/flow/train_step2.py` now trains only the U-Net used to initialise the end-to-end model. Files mentioned below may
> therefore no longer exist; they remain in the git history of the working copy. The results of the paper are produced
> by the runs in `scripts/queues/paper_runs.txt` and by `scripts/run_analysis.sh`.

> **2026-10-15 cleanup.** The project now keeps only what the current model and the manuscript use.
> Superseded runs (e2e_v1–v9, the pre-v10 ablations and session controls, the staged step-1/2/3
> variants) are in `results/archive/cv5_superseded/` with their metrics and logs but without
> checkpoints; exploratory crystal studies are in `results/archive/exploratory/`. Scripts and
> modules named below that no longer exist were removed after commit `13926a3` and can be
> recovered from git history. `legacy_2026_03/` was deleted.

Append one dated entry per batch of runs. Numbers from before 2026-10-08
(EXPERIMENT_STATUS.md, EXPERIMENT_SUMMARY.md, legacy_2026_03/) were produced
with a misaligned augmentation pipeline and a wrong element order and must not
be cited.

## 2026-10-08 — pipeline rebuilt

- Found and fixed four defects (see README "Bug fixes"). The augmentation bug
  explains why every Step 2 model in March plateaued at mIoU ≈ 0.12 and why the
  ViT Step 2 reached Pearson r ≈ 0.002: SEM and EDS were spatially misaligned
  in ~70% of training samples. The element-order bug relabels the March Step 3
  per-element results; read under the true order, the hardest elements were S
  and Mg (MgSO4), not Na and O.
- New protocol: recipe-grouped 5-fold CV (`data/splits/cv5_seed2026.json`).
- New Step 2: conditional flow matching with physics constraints on x̂₁;
  Step 3: concept bottleneck with K-sample intervals; interventions; agent.
- 24 unit tests pass (`tests/`). Smoke runs of every stage on fold 0 recorded in
  `/root/autodl-tmp/smoke/`.

## 2026-10-08 — Step 1 under the fixed pipeline (folds 0,1,3,4 done)

test mean Pearson r of the radial prior: 0.584 / 0.558 / 0.590 / 0.545
(March Exp C on the old split and misaligned augmentation: 0.518). Per element
Mg and O ≈ 0.75–0.83, C ≈ 0.15–0.22 (carbon EDS is nearly uninformative).

## 2026-10-08 — U-Net baseline under the fixed pipeline (5 folds)

test mIoU 0.178 / 0.182 / 0.203 / 0.175 / 0.142 (mean 0.176), F1 ≈ 0.28,
mean Pearson r ≈ 0.35. March (misaligned augmentation): mIoU 0.123, F1 0.21,
r ≈ 0. O is the best element (IoU ≈ 0.4), C is ≈ 0.

## 2026-10-08 — CFM diagnosis: velocity parameterisation does not learn

First CFM runs (velocity prediction, EDS in [0,1], EMA 0.999 without warm-up)
sat at FM loss ≈ 1.0 and validation r ≈ 0.000 for 30 epochs. A synthetic
sanity check (deterministic SEM→map task, 400 steps) reproduced it: the
v-parameterisation reached r = 0.12, the endpoint (x1) parameterisation
r = 0.63 with loss 1.07 → 0.04. On real data the x1 variant reaches val
r = 0.15 after 16 epochs (U-Net ≈ 0.30 at convergence). Changes adopted:
`--param x1` (network predicts the clean endpoint, velocity derived as
(x̂₁ − z_t)/(1 − t)), `--scale pm1` (maps to [−1, 1] in flow space), EMA
warm-up, and an extra deterministic metric `t0_*` (one forward pass at t = 0,
which for the x1 parameterisation is E[x₁ | SEM] and nests the regression
baseline). Matrix relaunched 19:33 from the CFM stage.

## 2026-10-08 — CFM objective diagnostics on fold 0 (short runs, val-selected, test numbers)

| run | setting | epochs | test mIoU | test r | unc-err ρ |
|---|---|---|---|---|---|
| base | x1, physics abs 0.1 | 115 | 0.095 (val) | 0.13 (val) | – |
| v1 | + t-weight (1−t) | 40 | 0.118 | 0.180 | 0.55 |
| v2 | no physics | 40 | 0.065 | 0.284 | 0.25 |
| v3 | + aux Focal+Dice | 40 | 0.112 | 0.178 | 0.32 |
| v4 | aux + (1−t), no physics | 40 | 0.124 | 0.251 | 0.25 |
| w0 | v4 config | 80 | 0.116 | 0.201 | 0.23 |
| w1/w2/w3 | physics rel(fm+aux) 0.1 / 0.3 / 1.0 | 80 | 0.121 / 0.112 / 0.113 | 0.189 / 0.171 / 0.152 | 0.47 / 0.47 / 0.59 |
| u0 | **init from trained U-Net**, no physics | 60 | **0.136** | **0.278** | **0.74** |
| u1/u2/u3 | U-Net init, physics rel(fm) 1 / 3 / 10 | 60 | 0.124 / 0.126 / 0.107 | 0.196 / 0.201 / 0.147 | 0.49 / 0.78 / −0.01 |
| U-Net baseline (fold 0, reference) | regression, Focal+Dice | 139 | 0.178 | 0.335 | – |

Findings: (1) the physics terms, as a whole, cost correlation monotonically
with their weight; (2) the auxiliary Focal+Dice term is what gives usable
mIoU (contrast at threshold 0.1); (3) initialising the CFM U-Net from the
trained regression U-Net (first conv expanded with zeros for the noise /
prior / time slots, PhysCo as a zero-init residual) is the single largest
improvement; (4) λ = 10 destabilises training. Next: per-term ablation
(poisson+ecc only, +radial, +chem, all at 0.3) to find which constraint hurts.

### Per-term physics ablation (U-Net init, aux, (1−t), λ = 1 rel, 60 epochs, fold 0)

| run | terms | test mIoU | test r | unc-err ρ |
|---|---|---|---|---|
| p4 | poisson + ECC | 0.155 | 0.319 | 0.11 |
| p5 | poisson + ECC + radial | **0.156** | **0.326** | 0.46 |
| p6 | poisson + ECC + chem (+PhysCo/PCR) | 0.127 | 0.199 | 0.32 |
| p7 | all terms, λ = 0.3 | 0.133 | 0.227 | 0.39 |
| u0 | none | 0.136 | 0.278 | 0.74 |

The hand-crafted chemistry co-occurrence constraint (P_chem on the sampled
maps + PhysCo attention bias + PCR) is the harmful term; Poisson + ECC +
radial together *improve* on no-physics and reach the regression U-Net's
level (0.178 / 0.335) within 60 epochs. **Main CFM configuration:**
`--init_unet --aux_w 1 --t_weight 1mt --phys_mode rel --lam_phys 1 --no-chem`.
Ablation rows: cfm_nophys, cfm_noecc, cfm_noradial, cfm_chem (adds the
chemistry prior back), cfm_noinit (ImageNet init only), cfm_noaux.
`unet_phys` uses ECC + radial (no chem) for consistency. Matrix relaunched.

## 2026-10-09 — CV5 results so far (test, recipe-grouped folds)

Step 2 (mean of 5 folds): U-Net mIoU 0.176 / r 0.347; CFM (main config)
mIoU 0.160 / r 0.308, uncertainty–error Spearman 0.43–0.71 (fold 2 r = 0.235
and fold 4 r = 0.266 pull the mean down; folds 0/1/3 match U-Net).

Step 3 mean R² over 5 folds: SEM-only 0.600 · U-Net maps + SEM 0.608 ·
**oracle (GT maps + SEM) 0.828**. Per element the oracle lifts Ca/Cl/Mg/O/S
from 0.3–0.6 to 0.65–0.9, while C and Na (= NaHCO₃) are ≈ 0.85–0.93 for every
model. Reading: the concept channel carries most of the missing information,
and predicted-map quality (mIoU ≈ 0.17) is the bottleneck of the whole
pipeline — the headline gap to report. Hardness accuracy is now a real number
(0.67–0.82); the March "100%" was an artefact of the element-order bug.

## 2026-10-09 — Step 3 with predicted maps, interventions, and a sampler collapse

Step 3 mean R²: CFM maps + SEM 0.566 (fold 2 collapses to 0.325), strict
bottleneck (CFM maps only) 0.422. Interventions on step3_cfm: off-diagonal
sensitivity ≥ diagonal on 4/5 folds (concepts are used — permuting the
channels doubles the MAE — but not element-faithfully), K-sweep R² identical
for K = 1…8 and coverage90 = 0.

**Root cause:** the K cached samples are identical (per-pixel std across K ≈
0.0004). With the endpoint parameterisation, the Euler ODE ends exactly at
x̂₁ whenever x̂₁ does not depend on z_t, and the auxiliary Focal+Dice loss
applied at *every* t trained x̂₁ to equal the ground truth irrespective of
z_t — the "generative" model had collapsed onto the conditional mean, which is
also why its mean-map metrics looked good. The uncertainty–error
correlations reported above were computed on these negligible std maps and
are not meaningful. Fix under test: auxiliary loss restricted to t ≤ 0.3
(`--aux_tmax`), uniform vs (1−t) weighting, and no auxiliary loss; the
validation log now prints the sample std and the uncertainty correlation.
Interventions will also be run on step3_oracle and step3_unet.

### Diversity diagnostics (fold 0, 60 epochs, U-Net init, test numbers)

| run | aux | t-weight | mIoU | r | sample std |
|---|---|---|---|---|---|
| d1 | t ≤ 0.3 | uniform | 0.124 | 0.232 | 0.0001 |
| d2 | t ≤ 0.3 | (1−t) | 0.138 | 0.248 | 0.0002 |
| d3 | none | uniform | 0.089 | 0.242 | 0.0001 |
| d4 | all t | (1−t) | 0.148 | 0.295 | 0.0003 |

The auxiliary loss is **not** the cause: even the pure flow-matching objective
(d3) yields identical samples. The collapse is intrinsic to the data: every
SEM image has exactly one EDS target, so the empirical conditional p(EDS | SEM)
is a delta and a well-fit conditional generative model is deterministic. The
only sources of sample diversity left are (a) an unconditional component
(classifier-free guidance with condition dropout — under test as g1–g4), or
(b) explicitly modelled uncertainty: Poisson aleatoric std from the predicted
rate map and MC-dropout / ensembles for the epistemic part.

### Classifier-free guidance does not help either (g1–g4, fold 0, 60 epochs)

cond-drop 0.15 / guidance 1.0: std 0.0001, r 0.272 · guidance 2.0: std 0.0003,
r 0.244 · cond-drop 0.3 / guidance 1.5: std 0.0005, r 0.203 · without U-Net
init: std 0.0028 but r 0.097. Diversity only appears when the model is bad.

## 2026-10-09 — Decision: explicit uncertainty on the physics U-Net (user approved the plan)

Main Step-2 model becomes **unet_phys**: the regression U-Net trained with
SEDL (Poisson NLL + sliced Wasserstein) + ECC + radial consistency (relative
weight 1, no chemistry prior), **MC dropout 0.2** on the decoder output
(epistemic, K = 8 passes) and a **Poisson aleatoric term** Var = c·μ with c
calibrated on the validation split. The K maps feed Step 3 exactly like the
generative samples did. `unet_mc` (same machinery, no physics) isolates the
physics contribution; CFM rows stay as the generative comparison that collapses
to regression. Flow matching is therefore demoted from "the method" to an
appendix result: on one-EDS-per-SEM data the conditional generative
formulation has nothing stochastic to learn. Matrix relaunched with this plan.

## 2026-10-09 — Inter-replicate agreement of the EDS maps (reference for Step 2)

`scripts/eds_replicate_agreement.py`, 1250 replicate pairs within the same
recipe, scored exactly like a model (threshold 0.1): **mIoU 0.104, F1 0.180,
Pearson r 0.171** (per element IoU: O 0.27, Na 0.14, S 0.11, Mg 0.08, Cl 0.07,
Ca 0.05, C 0.01). Two droplets of the *same recipe* therefore agree far less
than any model's prediction agrees with its own droplet's EDS (U-Net 0.176 /
0.347; physics U-Net 0.153 / 0.315): the pixel-level structure of an EDS map
is mostly droplet-specific, and the models recover droplet-specific structure
from the SEM image well beyond recipe-level information. This is the right
reference row for the Step 2 table; absolute mIoU values in the 0.15–0.2 range
are not a sign of a failing model but of the noise level of the targets.

## 2026-10-09 — Step 2 with explicit uncertainty (5 folds, test)

unet_phys (Focal+Dice + Poisson/ECC/radial at 10 % relative weight, MC dropout
0.2, K = 8, calibrated Poisson scale c ≈ 0.14–0.17): mIoU 0.153, r 0.315,
sample std ≈ 0.085, uncertainty–error ρ 0.89–0.94. unet_mc (same without
physics): mIoU 0.161, r 0.301. Physics terms are neutral on the mean map at
this weight.

Step 3 fed with single noisy samples collapsed (fold 0 stopped at epoch 4,
mean R² 0.50); the regressor is now trained and point-evaluated on the
K-sample mean map (+ std map) and the K per-sample passes are used only for
intervals (`--train_concept mean`, default). Reruns in progress.

### Re-cached without Poisson noise injection (2026-10-09 22:30)

Injecting Poisson noise into the cached samples biased the mean of sparse maps
upward (clipping at 0) and hurt Step 3. Caches now hold the K = 8 MC-dropout
passes only, plus an analytic total-std map sqrt(Var_MC + c·μ). Re-evaluated
test metrics on the mean map: unet_phys mIoU 0.153/0.167/0.178/0.158/0.151
(mean 0.161), r 0.331/0.329/0.345/0.326/0.312 (mean 0.329); unet_mc mIoU
0.171/0.180/0.187/0.162/0.154 (mean 0.171), r mean 0.325; c ≈ 0.13–0.19;
uncertainty–error ρ 0.87–0.93 (partly structural: Poisson std grows with μ).
Step 3 (unet_phys / unet_mc / maps_only) and interventions relaunched.

## Training regime decision (user, 2026-10-08)

Sequential (concept-bottleneck) training stays the main model. A **joint
fine-tuning** variant (`cbm/joint_finetune.py`, results dir `step3_joint`)
back-propagates the concentration loss into the velocity network through the
one-step estimate x̂₁ and is reported as an ablation row together with its
intervention matrix, following Koh et al. (ICML 2020): joint training is
expected to gain R² and lose concept faithfulness.

## Planned matrix

Step 1 ×5 → Step 2 {unet, segformer, fcn, mask2former, pix2pix, cfm, cfm_nophys,
cfm_noecc, cfm_nochem, cfm_noradial, unet_phys} ×5 → Step 3 {sem_only, cfm,
unet, oracle, maps_only} ×5 → interventions ×5 → `scripts/collect_results.py`.

## Element-map quality first (user, 2026-10-09/10)

The user asked to get Step 2 (SEM → element maps) right before anything else:
predicted and true maps must look visibly related side by side, and iterate
until they do.

### Diagnosis
* Raw EDS maps are low-count photon images; most pixel variation is shot
  noise. Same-recipe replicate agreement: raw r 0.17; Gaussian σ = 1/2/4/8 px
  → 0.44/0.58/0.68/0.74; crystal-instance averaging (watershed on SEM,
  ~266 instances/image) → 0.49, i.e. no better than plain smoothing at σ≈1–2.
  The crystal-instance pipeline was dropped. (`results/crystal_controls.json`)
* New headline metric: **img_r** = per-image, per-element Pearson r between
  Gaussian-smoothed maps (σ = 0/2/4 px at 224²), `src/common/smooth.py`.
* Old U-Net (Focal+Dice): img_r(σ4) 0.691/0.704/0.709/0.729/0.759 (mean 0.72);
  weak elements Mg ≈ 0.45, C ≈ 0.55. Visually it draws a sharp ring for every
  element, also for elements spread over the whole deposit (Mg, Na): the
  segmentation-style loss rewards "above threshold", not "how much".

### Fixes tried on fold 0 (test img_r σ4, min element)
| run | loss | img_r σ4 | min el |
|---|---|---|---|
| unet (old) | Focal+Dice | 0.691 | 0.42 |
| s1_mse | MSE ×10 | 0.737 | 0.45 |
| unet_insttarget | Focal+Dice on crystal-averaged target | 0.514 | 0.34 |
| **s1_poisson_corr** | Poisson NLL + (1 − per-image r at σ2) | **0.828** | **0.63** |

Poisson NLL treats the prediction as the photon rate of the noisy raw map;
the correlation term directly rewards the right spatial pattern. Model
selection on validation img_r(σ4). Side-by-side figure:
`results/figs/s1_poisson_corr_fold0.png` (shapes, ring vs diffuse, Cl/Na hot
spots match; faint horizontal stripe texture remains). Five-fold
confirmation `results/cv5/unet_pc/` and upgrades (ResNet-50 encoder,
corr_w 2, elastic augmentation, 448² input) running.

Other cheap checks (2026-10-09): 8-fold dihedral TTA on the old U-Net changes
r by < 0.01 (not worth it); 5-drop recipe averaging raises Step 3 R² by
≈ 0.06–0.07 for every model; averaging sem_only + unet Step 3 predictions
gives droplet R² 0.640 (vs 0.600/0.608 alone).

### Round 2 (2026-10-10) and the final Step 2 configuration

Five-fold confirmation of Poisson + correlation at 224² (`results/cv5/unet_pc`):
img_r(σ4) 0.828/0.864/0.846/0.868/0.864, mean 0.854 (old U-Net 0.718);
per element old → new: C 0.56→0.83, Ca 0.78→0.89, Cl 0.79→0.91, Mg 0.45→0.69,
Na 0.69→0.79, O 0.94→0.95, S 0.83→0.91.

Fold-0 upgrades (test img_r σ4 / weakest element):
| run | change | σ4 | min |
|---|---|---|---|
| pc_w2 | corr_w 2 | 0.858 | 0.68 |
| pc_w4 | corr_w 4 | 0.853 | 0.67 |
| pc_w2_s4 | corr_w 2, corr at σ4 | 0.856 | 0.67 |
| pc_elastic | + elastic/any-angle aug | 0.847 | 0.64 |
| pc_w2_el | corr_w 2 + elastic | 0.848 | 0.63 |
| pc_448 | 448² input | 0.868 | 0.68 |
| **pc448_w2** | 448² + corr_w 2 | **0.868** | **0.68** |
| pc448_w2_el | + elastic | 0.862 | 0.67 |
| pc448_w2_ds7 | + vertical median destripe (7 px) | 0.863 | 0.67 |
| pc448_w2_streak | + synthetic charging-streak aug (p 0.7) | 0.869 | 0.68 |
| pc_r50 | ResNet-50 encoder | crashed (OOM at test), not rerun |

The worst fold-0 droplets (T5_S14, T3_S8, T4_S18) have strong SEM charging
streaks; at 224² the model read the streaks as composition changes. At 448²
those recipes already score 0.90 (vs 0.87 overall), so destriping and
streak augmentation add nothing and are not used.

**Final Step 2 configuration** (`results/cv5/unet_pc448`):
`--model unet --loss poisson --corr_w 2 --corr_sigma 2 --image_size 448
--eval_down 224 --batch 8 --select img_r --eval_sigma 4 --epochs 150
--patience 25`. Five-fold test img_r σ0/σ2/σ4:
0.390/0.787/0.868, 0.389/0.790/0.873, 0.379/0.771/0.855, 0.394/0.796/0.881,
0.397/0.794/0.874 → mean σ4 0.870, weakest element per fold 0.68–0.73.
Raw-pixel r also rises from 0.31 (old) to 0.39.

The old full matrix (Step 3 on old maps) was paused with SIGSTOP during this
round (`/root/autodl-tmp/resume_matrix.sh` resumes it); Step 3 will be rerun
on the new maps.

## 2026-10-10: Step 3 on the new maps, resolution, EDS registration, crystals

**Step 3 (concept-bottleneck regressor) on unet_pc448 maps** (five-fold mean R², recipe-grouped):
SEM-only 0.600; SEM + old U-Net maps 0.608; **SEM + new maps 0.695**
(0.638/0.696/0.669/0.780/0.690); **new maps only, no SEM 0.671**
(0.620/0.669/0.616/0.764/0.686; old maps-only 0.422); oracle true maps + SEM 0.828.
The concept channel alone now beats SEM-only.

**Resolution (fold 0, Poisson + corr_w 2)**: 448 → 0.390/0.787/0.868 (σ0/σ2/σ4);
672 → 0.415/0.798/0.876; 896 (batch 2, lr 5e-5) → 0.415/0.786/0.863.
Diminishing returns beyond 448; EDS native width is ~1010 px.

**SEM–EDS registration** (`scripts/register_eds.py`, `data/derived/eds_registration.json`):
EDS exports vary by a few rows (19 droplets have mixed sizes, 2% another scale), so maps are
resampled to one 758×1010 grid. Per-droplet scale + shift by NCC search between an SEM
polarity-free crystal-contrast map and the EDS total map; NCC 0.44 → 0.56 (median gain 0.11).
Typical transform x_sem = 1.008·x_eds + (−3, +4) px; 119/625 droplets with ambiguous fits
(all scale > 1.03 fits had best-vs-second NCC margin < 0.02) use the typical transform.
Visual check: EDS rim beads move onto the SEM rim crystals.
Fair comparison on fold 0 (`scripts/compare_aligned.py`):
| model | raw r vs raw truth | raw r vs aligned truth | σ4 vs aligned |
|---|---|---|---|
| trained on raw EDS | 0.386 | 0.371 | 0.858 |
| trained on registered EDS | 0.349 | **0.423** | **0.872** |
`--eds_align data/derived/eds_registration.json` enables it.

**Crystal segmentation, zero-shot**: Cellpose-SAM finds small round particles (~8 px) but also
substrate grains outside the droplet and misses large dark rim crystals; cyto3 (d=30) segments
bright faceted crystals well but tiles textured deposits into cell-like polygons. Merge
(contrast-filtered cyto3 + black-hat dark blobs + contrast-filtered cpsam, inside the droplet)
and a crystal-unit test (`scripts/crystal_unit_test.py`: between-crystal variance share and
in-crystal enrichment of registered EDS vs the same masks shifted 15–30 px) are running.

### Crystal route results (2026-10-10)

Segmentation for all 625 droplets: Cellpose-SAM (`coffee_cache/crystals_cpsam`) and cyto3
(`coffee_cache/crystals_cyto3`), merged inside the droplet (contrast-filtered cyto3 + black-hat
dark blobs + contrast-filtered cpsam). Median 259 crystals per droplet covering 1.7% of the
droplet area (cyto3 40, dark blobs 52, cpsam 183).

Crystal unit test (`results/crystal_unit_test.json`), median over 624 droplets, mean EDS inside
crystals / droplet mean: registered Cl 1.64, S 1.61, Ca 1.55, O 1.37, Na 1.23, C 1.08, Mg 0.97;
same masks shifted 15–30 px: 1.00–1.10; unregistered EDS: Cl 1.35, S 1.28, Ca 1.30, O 1.13.
Crystals are real carriers of Cl/S/Ca/O, registration matters, Mg/C sit in the film. The
between-crystal variance share is not informative (no difference to shifted masks).

Phases (`scripts/crystal_phases.py`, KMeans k=5 on log enrichment of 294k crystals ≥6 EDS px):
Ca+S (gypsum-like), Ca+S+C+O (mixed carbonate/sulfate), Na+S (sodium sulfate-like),
Na-only, and a depleted class (probably voids / non-crystals).
Do phase statistics carry concentration information? Recipe-grouped 5-fold, features from TRUE
registered EDS:
| features | ridge R² | gradient boosting R² |
|---|---|---|
| droplet mean EDS | 0.341 | 0.401 |
| + film mean | 0.355 | 0.431 |
| + phase area/position/count | 0.362 | **0.518** (gain in all 5 folds) |
| phases only | 0.147 | 0.343 |
Phase statistics add information nonlinearly (+0.09), but a summary of true EDS reaches only
0.52, below the CNN on true maps + SEM (0.828) and on predicted maps only (0.671). Crystal
statistics are complementary, not a replacement for maps.

### Crystal phases as an extra concept (2026-10-10)

Phase labels of small crystals were mostly noise: with the 5-phase KMeans, crystals of 6–15 EDS px
had near-uniform labels and large crystals were almost all one phase. Re-clustering only reliably
measured crystals (≥ 40 EDS px, 51k) gives three chemically clean phases (k=3,
`results/crystal_phases_v2.json`): **gypsum** Ca 3.1×, S 3.1×, O 1.9×; **halite** Cl 3.9×, Na 2.8×;
**other** (nothing enriched).

SEM-only crystal dataset (`scripts/crystal_dataset.py`, CRYSTAL_DS=crystal_ds3, MIN_LABEL_AREA=20):
the droplet mask comes from the out-of-fold predicted element maps, so no EDS is needed at test time;
EDS only provides labels. Phase classifier (`scripts/crystal_phase_clf.py`, ResNet-18 on a 64×64 SEM
patch + crystal outline + 5 shape/position features, recipe-grouped 5-fold, `results/crystal_phase_clf_v2.json`):
| | balanced acc | macro-F1 |
|---|---|---|
| chance | 0.33 | |
| features only (GBM) | 0.579 | 0.563 |
| CNN patch + features | **0.701** | **0.690** |
By crystal size (EDS px): 20–40 0.64, 40–100 0.70, >100 0.78. Recall gypsum 0.69, halite 0.69, other 0.74.
Figure `results/figs/crystal_phase_maps.png`: gypsum lines the rim, halite sits inside the droplet,
consistent with coffee-ring precipitation order (CaSO4 low solubility first at the rim, NaCl last).
Phase maps (`scripts/phase_maps.py`) rasterise out-of-fold phase probabilities (pred) or EDS labels
(oracle) into 3 channels at 224², appended to the Step 3 concept (`train_step3 --phase_maps`).

**Crystal information in Step 3 (registered maps, 3 seeds each, `scripts/summ_seeds.py`)**
| configuration | R² (mean ± sd over seeds) | paired Δ vs base | folds better |
|---|---|---|---|
| SEM + element maps (base) | 0.676 ± 0.006 | | |
| + phase maps, predicted (3 image channels) | 0.669 ± 0.008 | −0.007 | 7/15 |
| + phase maps, TRUE labels (1 seed) | 0.656 | −0.012 | 3/5 |
| + phase statistics, predicted (14 numbers, numeric branch) | 0.687 ± 0.011 | +0.011 | 10/15 |
| + phase statistics, TRUE labels | 0.684 ± 0.008 | +0.008 | 11/15 |
| + crystal geometry only (count, area, size, radius; no phase) | 0.689 ± 0.008 | +0.013 | 10/15 |
| element maps only (base) | 0.672 ± 0.006 | | |
| + phase maps, predicted | 0.661 ± 0.010 | −0.011 | 8/15 |
| + phase statistics, predicted | 0.677 ± 0.007 | +0.005 | 10/15 |
| SEM + phase maps, no element maps | 0.592 (SEM only 0.600) | | |
Conclusion: phase identity adds no concentration accuracy beyond the element maps (even with true
labels: gypsum ≈ co-located Ca+S, already in the maps). A small, fairly consistent gain (+0.01)
comes from crystal geometry statistics. The crystal-phase layer is an interpretable,
physically consistent intermediate (SEM-only phase classification 0.70 balanced accuracy; gypsum
at the rim, halite inside), not an accuracy lever. Note single-seed Step 3 differences of ±0.03
are noise (seed sd ≈ 0.006–0.011 of the five-fold mean).

### Crystal method, round 2: many attempts to make it raise performance (2026-10-10 evening)

Leak note: phase probabilities / U-Net context used as features must come from the SAME fold's models
(trained on that fold's training recipes only). Per-fold "save all" outputs are now used everywhere
(`crystal_ds3_predfold{f}`, `crystal_ds3_mt{TAG}_fold{f}`, U-Net fold caches maps_{train,val,test}).

1. Test-time pooling of predicted maps (`scripts/crystal_pooling.py`, OOF, registered truth):
   none 0.429/0.801/0.875 (σ0/σ2/σ4); crystal mean 0.424/0.800/0.875; grown regions (crystal seeds +
   watershed) 0.393/0.781/0.867; SLIC control 0.384/0.780/0.870; Gaussian σ1 0.425/0.800/0.875. No gain.
2. Crystal-aware U-Net, fold 0 (`--crystal_dir/--crystal_extra/--crystal_w/--crystal_corr_w`, new
   crystal_r metric = per-image correlation of crystal-mean composition):
   | variant | σ0 | σ4 | crystal_r |
   |---|---|---|---|
   | base | 0.429 | 0.873 | 0.406 |
   | + mask/boundary input | 0.430 | 0.873 | 0.409 |
   | + crystal loss | 0.428 | 0.864 | 0.430 |
   | + input + loss | 0.425 | 0.857 | 0.419 |
   | + input + phase probs + loss | 0.421 | 0.857 | 0.423 |
   Crystal-level up, image-level down: trade-off, not a gain.
3. Per-crystal composition model fused into maps (`crystal_comp_reg.py`, `crystal_fusion_eval.py`):
   crystal_r 0.536 → 0.548 at 50 % blend, image-level unchanged (crystal model alone 0.532 < U-Net 0.536).
4. Crystal multi-task model (phase + composition, `crystal_multitask.py`, TTA, label smoothing):
   | model | phase bal. acc | macro-F1 | composition r |
   |---|---|---|---|
   | earlier classifier / regressor | 0.698 | 0.688 | 0.469 |
   | ResNet-18, no context | 0.707 | 0.687 | 0.482 |
   | ResNet-18 + same-fold U-Net context | **0.718** | **0.710** | **0.522** |
   | ResNet-50 + context | 0.718 | 0.711 | 0.516 |
   | ResNet-18 + context + 256-px context patch | 0.717 | 0.708 | 0.519 |
5. Crystal-set (attention MIL) concentration model (`crystal_mil.py`), leak-free per-fold features:
   | model | R² alone | + map model (25 %) | nested per-element ensemble |
   |---|---|---|---|
   | crystals (15 features), h64, 3 seeds | 0.554 | 0.690 | |
   | crystals, h128, 5 seeds | 0.590 | 0.696 | 0.692 |
   | crystals + film descriptor | **0.643** | 0.694 | 0.692 |
   (map model = SEM + registered maps, 3-seed average, 0.689). The crystal route on its own went
   0.34 (phase stats, GBM) → 0.643; per element it is below the map model everywhere
   (e.g. C 0.861 vs 0.891, S 0.472 vs 0.512), so ensembles gain only ≈ +0.003–0.006.
6. Running: crystal-set model on 256-d learned crystal embeddings (+ film).
   Result of 6 (256-d learned crystal embeddings in the MIL): overfits (625 droplets) —
   crystals only 0.468, crystals + film 0.528 (fold 2 collapses to −0.03 / 0.12). Not used.
   Best crystal route: crystals (15 features) + film descriptor, R² 0.643.

## 2026-10-11 End-to-end model (`src/e2e/`)

The user asked for one end-to-end network. Every step keeps its own output head and loss, and the losses are summed. Both the final concentrations and each intermediate output have to be good. This supersedes the earlier decision to report end-to-end only as an ablation.

Order of steps:

- SEM (448) → U-Net ResNet-34, initialised from the same-fold `unet_pc448_reg`.
- **1** Droplet probability, then a soft centroid and equivalent radius, giving the radial coordinate.
- **2** The 7 element maps (Poisson + 2·(1 − r σ2)).
- **3a** Learned salt-crystal seed probability, supervised by the EDS salt hot-spot map (`scripts/e2e_targets.py`). Seeds are the 5×5 local maxima.
- **3b** Differentiable soft region competition. Every pixel within R = 10 px is assigned to a seed or to the film. The logit combines distance, predicted log-enrichment against the region mean, the learned embedding, the seed logit, and a phase-prototype term. There are 2 rounds. Growth is supervised by the EDS hot-spot instance matched to each seed.
- **3c** Phases from prototype distance, a radial prior, and a residual MLP on region features. Labels are the nearest EDS phase centroid of the matched EDS instance; this is `--phase_label ref`.
- **4** Concentration from a concept CNN on [maps, droplet, radial, phase maps], gated attention over crystal tokens, a global SEM feature, an optional ResNet-50 branch, and optional map statistics.

Tools: queue `scripts/e2e_queue.sh <queue file>` (starts a job only when a GPU has free memory; more than 10 concurrent jobs run out of memory when the backbone unfreezes), `scripts/e2e_summary.py`, `scripts/e2e_ensemble.py`, `scripts/viz_e2e.py`. The droplet label is the convex hull of the EDS droplet mask (`scripts/e2e_drop_hull.py`), because the Otsu mask fragments on 154 of 625 salt-poor droplets.

**3a reference check** (`scripts/crystal_3a_eval.py`, EDS salt hot spots with z > 4 and ≥ 3 px at 448):

| detector | recall | random recall | precision | random precision |
|---|---|---|---|---|
| Cellpose-SAM | 0.25 | 0.34 | 0.44 | 0.46 |
| black-hat | 0.26 | 0.13 | 0.73 | 0.52 |
| merged (old seeds) | 0.43 | 0.38 | 0.52 | 0.48 |
| learned seeds (e2e v5) | 0.41 | | 0.76 | |

The old merged seeds were barely above random. The learned seeds are far more precise.

**Five-fold test results** (recipe-grouped, mean over folds):

| run | change | drop IoU | map r σ0/σ4 | seed P | 3b comp r grown/disk | area r | phase bacc (nearest-proto) | R² |
|---|---|---|---|---|---|---|---|---|
| v1 | given Cellpose seeds | 0.743 | 0.430/0.865 | - | - | - | 0.709 (old labels) | 0.694 |
| v2 | learned seeds, online labels | 0.743 | 0.430/0.866 | 0.84 | 0.422/0.425 | 0.02 | 0.617 | 0.715 |
| v3 | + supervised growth, EMA, R50 branch, TTA | 0.745 | 0.440/0.874 | 0.79 | 0.448/0.431 | 0.56 | 0.607 | 0.708 |
| v4a | + convex-hull droplet label, no R50 | 0.835 | 0.440/0.874 | 0.76 | 0.442/0.424 | 0.53 | 0.606 (0.654) | 0.713 |
| v4b | + convex-hull droplet label, R50 | 0.840 | 0.440/0.874 | 0.76 | 0.447/0.428 | 0.56 | 0.608 | 0.717 |
| v5 | v4b + map statistics + region decoder features + phase weights 1,1,10 | 0.841 | 0.440/0.874 | 0.76 | 0.439/0.419 | 0.55 | **0.718 (0.652)** | **0.722** |

Notes on the table:

- 3b grown-region IoU against the EDS instance equals the best fixed disk (0.29 vs 0.29). Composition read from the grown regions beats a fixed disk with r = 2.5 in every fold, and grown area correlates 0.55 with EDS instance area.
- The v4 phase head never predicted "other" (about 3 % of labels with class weights 1,3,1), so it fell below the nearest-prototype baseline. Phase weights 1,1,10 fixed this in v5.
- Step 2 maps are not hurt by joint training: σ4 is 0.874 vs 0.876 for the standalone model, and σ0 is 0.440 vs 0.435.
- Ensemble of v2 + v3 + v4a + v4b test predictions: R² 0.730.
- Sequential baseline for comparison: 0.676–0.695.

Seed replicates and final configuration (v5 = hull droplet + R50 + map statistics + region decoder features + phase weights 1,1,10):

| run | R² | phase bacc | seed P | 3b comp r grown/disk |
|---|---|---|---|---|
| v5 seed 0 / 1 / 2 | 0.722 / 0.720 / 0.712 | 0.718 / 0.713 / 0.712 | 0.76 | 0.44/0.42 |
| v6tv (v5 trained on train+val, 40 epochs, last EMA weights) | 0.726 | 0.726 | 0.77 | 0.44/0.42 |
| ensemble v5 x3 | 0.732 | | | |
| ensemble v5 x3 + v6tv | **0.738** | | | |
| sequential pipeline (step3_unet_pc448_reg), 3 seeds: single mean / ensemble | 0.676 / 0.689 | | | |

Per element, sequential ensemble → e2e ensemble: C 0.89→0.92, Ca 0.68→0.73, Cl 0.68→0.73, Mg 0.53→0.60, Na 0.89→0.92, O 0.64→0.67, S 0.51→0.60.
Report: Desktop/Files/Research/CoffeeRing_Thesis4/端到端模型阶段报告_2026-10-11.html

## 2026-10-11: Trying to improve the full model beyond v5 (v7 to v9)

All runs use the v5 configuration plus one change, and the same 5-fold recipe-grouped CV. The bar for keeping a change is a gain of more than 0.01 in mean R² over v5 (0.722); seed-to-seed spread on a single fold is about 0.05.

| run | change | R² (5 folds) | per fold | within-droplet map r σ4 |
|---|---|---|---|---|
| v5 | reference | 0.722 | 0.696 0.686 0.698 0.801 0.730 | 0.668 (v6tv) |
| v7a | head predicts the 3 varied salts, elements by stoichiometry (`--conc_mode salt`) | 0.717 | 0.720 0.673 0.683 0.798 0.711 | 0.690 |
| v7b | salts in log space (`--conc_mode log`) | stopped after folds 0–1 | 0.693 0.637 | 0.685 |
| v7c | softmax over the 5 design levels + level CE (`--conc_mode cls`) | stopped after folds 0–1 | 0.688 0.649 | 0.684 |
| v7d | v7a + map correlation loss inside the true droplet (`--map_corr_in 1`) | stopped after folds 0–2 | 0.692 0.673 0.682 | 0.684 |
| v8a | v5 + frozen maps-only EDS reader loss (`--reader`, w 0.5) | 0.725 | 0.689 0.710 0.675 0.833 0.716 | 0.684 |
| v9a | v5 + SEM branch on the 448 px SEM (`--sem_full 1`) | 0.711 | 0.662 0.717 0.657 0.798 0.721 | 0.688 |

Ensembles: v5 x3 + v6tv 0.738; + v7a 0.738; + v8a 0.739; + v7a + v8a 0.739; v6tv + v7a alone 0.737. Adding members no longer helps, so the remaining error is shared by all models rather than variance.

**Where the gap is.** A maps-only reader trained on the TRUE EDS maps (`train_step3 --mode oracle_maps`, no SEM; results/cv5/step3_oracle_maps) reaches R² 0.833 (0.844 0.823 0.777 0.874 0.848), slightly above SEM + true maps (0.828). Per salt it gives NaHCO3 0.87–0.88, CaCl2 0.77–0.78, MgSO4 0.85, against the e2e ensembles 0.92, 0.73 and 0.60 and SEM-onlys 0.86, 0.55 and 0.44. NaHCO3 is at its ceiling and CaCl2 is close; almost all of the remaining gap is MgSO4, which the EDS maps contain but the SEM image does not give the model.

Two diagnostics (scripts/diag_amp.py, v6tv folds 0–1) show the information sits in where the elements are, not how much there is. A ridge on the in-droplet mean of each true EDS map plus droplet area gives only R² 0.51 and 0.41. The predicted in-droplet means already track the EDS means (r 0.66–0.78 for O and S). The same reader applied to the v8a predicted maps gives R² 0.598, so the predicted maps still lack the concentration-relevant structure even when trained to be readable.

Conclusion: changing the head, the map loss, or the SEM resolution does not move MgSO4. The final model stays the ensemble (v5 x3 + v6tv, R² 0.738; optionally + v8a, 0.739). A second train+val seed (e2e_v6tv_s1) is running as a candidate ensemble member.

### 2026-10-11 late: final ensemble

Two more trainval seeds: e2e_v6tv_s2 0.751 (best single model), e2e_v6tv_s3 0.735. Trainval singles: 0.726 / 0.734 / 0.751 / 0.735 (mean 0.737, vs v5 train-only 0.712-0.722).

| Ensemble | R2 | per fold |
|---|---|---|
| v5 x3 + v6tv x2 | 0.743 | 0.738 0.718 0.695 0.819 0.743 |
| v5 x3 + v6tv x3 | 0.747 | 0.750 0.723 0.699 0.821 0.743 |
| v5 x3 + v6tv x4 (**final**) | **0.748** | 0.747 0.726 0.700 0.823 0.744 |
| v6tv x4 | 0.746 | 0.751 0.733 0.688 0.811 0.746 |

Final model = 7-member ensemble (e2e_v5, _s1, _s2, e2e_v6tv, _s1, _s2, _s3); per element C/Na 0.93, Ca/Cl 0.73, O 0.68, Mg/S 0.61. Ensembling has saturated (+4th trainval seed adds 0.001). Ablations (scripts/q12_ablation.txt) running from 22:22.

### 2026-10-12: ablations, seed 0 (scripts/q12_ablation.txt), 5 folds each, vs v5 seeds 0.722 / 0.720 / 0.712

| Ablation | R2 | drop IoU | map r s4 | seed R/P | IoU grown | comp r grown | area r | phase bacc |
|---|---|---|---|---|---|---|---|---|
| v5 (3 seeds) | 0.712-0.722 | 0.84 | 0.874 | 0.42/0.76 | 0.286 | 0.439 | 0.55 | 0.71-0.72 |
| no crystal branch | 0.712 | 0.834 | 0.877 | 0.36/0.82 | - | - | - | - |
| conc loss only | 0.683 | 0.321 | -0.006 | 0.41/0.36 | 0.143 | -0.007 | -0.03 | 0.306 |
| no map loss | 0.681 | 0.824 | -0.541 | 0.39/0.73 | 0.272 | 0.206 | 0.50 | 0.721 |
| no radial in phase | 0.705 | 0.841 | 0.873 | 0.41/0.76 | 0.291 | 0.439 | 0.56 | 0.707 |
| fixed disk r2.5 | 0.711 | 0.838 | 0.876 | 0.37/0.82 | 0.286 | 0.430 | -0.02 | 0.663 |
| Cellpose seeds | 0.720 | 0.845 | 0.871 | 0.43/0.46 | 0.257 | 0.392 | 0.54 | 0.767* |

*phase bacc with Cellpose seeds is over a different seed set. Removing intermediate supervision costs ~0.04 R2 and destroys every intermediate output. Crystal-part ablations are within ~0.01 of v5 on R2; seeds 1-2 queued for those four (scripts/q13_abl_seeds.txt).

### 2026-10-12: ablations pooled over 3 seeds (scripts/abl_pool.py -> results/cv5/ablation_pooled.json)

Mean of per-seed 5-fold means; per-seed R2 in brackets. conconly / nomap have 1 seed (gap far outside seed spread).

| Setting | R2 (per seed) | MgSO4 R2 | seed R/P | IoU grown | comp r | area r | phase bacc |
|---|---|---|---|---|---|---|---|
| v5 full | 0.718 (0.722 0.720 0.712) | 0.575 | 0.42/0.76 | 0.286 | 0.438 | 0.555 | 0.714 |
| no crystal branch | 0.722 (0.712 0.725 0.729) | 0.584 | 0.36/0.82 | - | - | - | - |
| no radial in phase | 0.708 (0.705 0.710 0.709) | 0.550 | 0.41/0.76 | 0.288 | 0.441 | 0.562 | 0.704 |
| fixed disk r2.5 | 0.725 (0.711 0.732 0.731) | 0.595 | 0.36/0.83 | 0.289 | 0.428 | -0.031 | 0.654 |
| Cellpose seeds | 0.720 (0.721 0.719 0.720) | 0.577 | 0.43/0.46 | 0.259 | 0.391 | 0.544 | 0.770* |
| conc loss only | 0.683 | 0.501 | 0.41/0.36 | 0.143 | -0.007 | -0.031 | 0.306 |
| no map loss | 0.681 | 0.520 | 0.39/0.73 | 0.272 | 0.206 | 0.500 | 0.721 |

Conclusions. (1) Per-step supervision is necessary: without it R2 drops ~0.035 and all intermediate outputs become meaningless (maps r <= 0, drop IoU 0.32, phase 0.31). (2) The crystal branch does not change concentration R2 (all crystal ablations within or above the v5 seed range except no-radial, which is ~0.01 lower in all 3 seeds, via MgSO4). (3) On their own metrics the crystal modules do matter: growth recovers crystal size (area r 0.56 vs -0.03 with fixed disks) and raises phase bacc (0.71 vs 0.65); predicted seeds are far more precise than Cellpose (0.76 vs 0.46) with equal recall. *Cellpose phase bacc is over a different seed set, not comparable.

### 2026-10-12 night: 5-seed ablations, SEM-only baselines, session-held-out evaluation

Ablations, 5 seeds each (nomap 4 of 5 so far; s2 fold4 crashed on an empty-list edge case of a 0-weighted term, fixed in train.py and rerunning). ΔR² vs v5 (5 seeds, 0.718), paired recipe bootstrap 95% CI:
conc-only −0.034 [−0.067, −0.006]; no map loss −0.037 [−0.066, −0.014]; no crystal branch +0.000 [−0.014, +0.012]; no radial prior −0.006 [−0.020, +0.003] (not significant with 5 seeds); fixed disks +0.002; Cellpose seeds −0.002.
Per-step: conc-only drop IoU 0.30, map r 0.02, phase 0.33; fixed disks area r −0.03, phase 0.66; Cellpose seed P 0.46.

SEM-only baselines (src/baselines/cv5_sem_regress.py; same split, 448 px, aug, Huber, EMA, val selection), 3 seeds, fold-mean R²:
ResNet-50 0.614, ViT-S 0.645, Swin-T 0.710, EfficientNetV2-S 0.718, ConvNeXt-T 0.725; full model single 0.718 (n.s. vs ConvNeXt/EffNet/Swin); staged pipeline 0.676.

Session-held-out split (data/splits/session5.json, scripts/make_session_split.py: whole imaging days held out, recipes of test droplets removed from training; fold 4 = BEC days with Table 3 only SEI in training). Pooled R² (per-fold NaHCO3 undefined):
full model 0.636 (NaHCO3 0.75, CaCl2 0.73, MgSO4 0.50); ConvNeXt-T 0.541; EfficientNetV2-S 0.528; ResNet-50 0.439.
Full minus ConvNeXt +0.095 [0.012, 0.180]; minus EffNetV2 +0.108 [0.044, 0.180]; minus ResNet-50 +0.198 [0.120, 0.278].
Reading: under recipe CV strong SEM-only CNNs match the model; across imaging sessions the concept-supervised model is clearly more robust. NaHCO3 drops 0.90→0.75 when sessions are held out (part of its CV score is session shortcut). Queued: session-held-out conc-only and no-crystal ablations (scripts/q19_sess_abl.txt) to test whether the robustness comes from the intermediate supervision.

### 2026-10-13: all runs complete (final numbers)

Ablations now 5 seeds each (ΔR² vs v5 0.718, recipe bootstrap 95% CI): conc-only −0.034 [−0.067, −0.006]; no map loss −0.042 [−0.070, −0.020]; no crystal +0.000; no radial −0.006 [−0.020, +0.003] (n.s.); fixed disks +0.002; Cellpose −0.002. results/cv5/ablation_pooled.json.

Session-held-out ablations (3 seeds, pooled R²): conc-only 0.438 (NaHCO3 0.58, CaCl2 0.64, MgSO4 0.23); no crystal branch 0.624 (0.75 / 0.75 / 0.46); full 0.636. Full − conc-only +0.198 [0.119, 0.279]; full − no-crystal +0.012 [−0.007, +0.035]. So the cross-session robustness comes from the concept (map) supervision, not from the crystal branch; without intermediate supervision the model is no better than SEM-only ResNet-50 (0.439) across sessions. results/analysis/compare.json.

Figures regenerated (manuscript/e2e/figures/fig_*.png). Two reruns (OOM on weste, instance since shut down) finished on westd. From now on only westd is used.

### 2026-10-14: second round — 11 baselines, train+val baselines, 7 more ablations, pretraining controls

**Pretraining vs. step supervision (key correction).** Concentration loss only BUT with the EDS-pretrained U-Net init: CV 0.713 (ΔR² −0.004 [−0.022, +0.025], n.s.); session-held-out 0.627 vs full 0.636 (Δ +0.009 [−0.018, +0.035], n.s.). No EDS-pretrained init (with all step losses): CV 0.673 (−0.045 [−0.083, −0.019]); session 0.425 (Δ −0.211 [−0.279, −0.145]). No map loss with init: CV −0.020 [−0.033, −0.007].
=> The accuracy and the cross-session robustness come from EDS supervision via SEM→EDS pretraining of the U-Net; the step-wise losses during end-to-end training add the inspectable intermediate outputs (conc-only+init: droplet IoU 0.27, seed P 0.40, area r 0.06, phase bacc 0.48 vs 0.84/0.77/0.56/0.71) at no accuracy cost. The earlier conc-only / no-map ablations removed the init as well, so their drop was mostly the init.

**Other ablations (3 seeds, ΔR² vs 0.718):** no SEM branch −0.021 [−0.050, −0.002] (session: −0.016 n.s.); no ring stats −0.016 [−0.035, −0.001]; phase w/o decoder feature −0.013 n.s.; mean pooling −0.008 n.s.; 1 growth round −0.004 n.s.; no concept CNN −0.004 n.s.

**Baselines, recipe CV (3 seeds):** ConvNeXt-T 0.725, EffNetV2-S 0.718, Swin-T 0.710, ConvNeXt-S 0.701, DenseNet-121 0.682, RegNetY-3.2GF 0.658, ViT-S 0.645, ResNet-101 0.629, EfficientNet-B4 0.617, ResNet-50 0.614, DINOv2 ViT-S/14 0.354 (overfits at lr 2e-4; rerunning ViTs at lr 3e-5). Train+val: EffNetV2-S 0.738 (3-seed ensemble 0.748 = our 7-run ensemble), ConvNeXt-T 0.733 (0.740).
**Session-held-out (pooled, 2–3 seeds):** full 0.636; best baselines ConvNeXt-T 0.541, ConvNeXt-S 0.533, EffNetV2-S 0.528, Swin-T 0.524; full minus each is significant for all 11 baselines (e.g. ConvNeXt-S +0.103 [0.021, 0.187], Swin-T +0.113 [0.031, 0.194]).

### 2026-10-14 (later): ViT baselines at lr 3e-5, final second-round numbers, manuscript rewritten

**ViT learning rate.** Both ViT baselines rerun at lr 3e-5 (CNNs keep 2e-4; base_lr3e5_* and base_sess_lr3e5_*). Recipe CV: DINOv2 ViT-S/14 0.354 -> 0.705 (n.s. vs ours), ViT-S/16 0.645 -> 0.668 (still significantly worse). Session-held-out: ViT-S/16 0.496, DINOv2 0.463 (2 seeds). These replace the lr 2e-4 rows everywhere (make_tables.py, compare_runs.py, make_figures_v2.py).
**Recipe CV, 11 baselines:** n.s. vs our single model (0.718): ConvNeXt-T, EffNetV2-S, Swin-T, DINOv2, ConvNeXt-S; significantly worse: ViT-S/16, DenseNet-121, RegNetY, ResNet-101, EffNet-B4, ResNet-50.
**Session-held-out, final:** full 0.636; all 11 baselines significantly worse, by 0.095 (ConvNeXt-T 0.541) to 0.256 (EffNet-B4 0.380). Controls: init kept, step losses off 0.627 (+0.009 n.s.); no SEM branch 0.626 (n.s.); no crystal 0.624 (n.s.); no EDS init (step losses kept, now 3 seeds) 0.437 (-0.200 [-0.269, -0.134]); neither 0.438.
**Claim in the paper (rewritten main.tex):** accuracy and cross-session robustness come from EDS supervision via SEM->EDS pretraining; step losses make every intermediate output meaningful at no accuracy cost; single model ties the best 5 of 11 baselines under recipe CV; 7-run ensemble 0.748 is reported only as the deployed system and ties the equally built EffNetV2-S train+val ensemble (0.748).
**New scripts:** make_paper_tables.py (tab_main/tab_session/tab_ablation.tex and numbers_auto.tex from the result JSONs), baseline_cost.py (params/latency of all 11 baselines). Showcase droplets in make_figures.py are now the roundest example per kind (droplet_shape.json). make_anim.py merges index.json and always renders droplets named on the command line.

### 2026-10-14 (evening): third round — model without the per-region decoder feature f_k (e2e_v10), all experiments rerun

**Change.** `--phase_feat 0`: the 16-d mean U-Net decoder feature f_k of each region is no longer fed to the phase residual net (33 -> 17 inputs) or the crystal tokens (35 -> 19). (Earlier notes called this "phase features"; it never meant the phase area fractions, which stay.) New run names: e2e_v10* (= abl_nophasefeat* for seeds 0-2, plus s3, s4), sess_v10_*, e2e_v10tv*, abl10_*, sess10_*; abl10_nocrystal* / sess10_nocrystal_* reuse the no-crystal runs (no f_k there). 300 jobs (scripts/q28_*.txt, run via q29_* on 8 GPUs), no failures. Post-processing: scripts/post_v10.sh.
**Recipe CV.** Single model 0.709 (5 seeds, 0.700-0.726; v5 was 0.718). n.s. vs ConvNeXt-T 0.725 (-0.016 [-0.056, 0.016]), EffNetV2-S, Swin-T, DINOv2, ConvNeXt-S, DenseNet-121, ViT-S/16; significantly better than RegNetY, ResNet-101, EffNet-B4, ResNet-50 and the staged pipeline (+0.033 [0.011, 0.056]). 7-run ensemble 0.743 (v5 0.748); EffNetV2-S train+val ensemble 0.748.
**Session-held-out.** Full 0.637 (v5 0.636); all 11 baselines significantly worse (+0.096 vs ConvNeXt-T to +0.257 vs EffNet-B4). Controls: no init 0.497 (full - X +0.140 [0.078, 0.204]); step losses off, init kept 0.605 (+0.032 [0.003, 0.061], now significant; v5 +0.009 n.s.); neither 0.481 (+0.156); no SEM branch 0.619 (n.s.); no crystal 0.624 (n.s.). => robustness mainly from EDS pretraining, smaller part from the step losses.
**Ablations (3 seeds, vs 5-seed full 0.709).** no init -0.035 [-0.078, -0.004]; conc only -0.045; no map loss -0.047; step losses off (init kept) -0.000; no map loss (init kept) -0.001 (n.s.; v5 had -0.020 sig.); head: no SEM branch +0.005, no ring stats +0.004, no concept CNN +0.004, mean pool +0.008 (all n.s.; SEM branch and ring stats were significant under v5, so seed noise); crystal: no crystal +0.013 n.s., fixed disks +0.012 [0.002, 0.026] (significant), 1 round +0.010, Cellpose +0.003, no radial +0.005. Step metrics unchanged: IoU 0.84, map r 0.873, seed P 0.77, area r 0.54, phase bacc 0.71.
**22 Aug MgSO4 (scripts/diag_aug22.py -> results/analysis/diag_aug22.txt, manuscript/e2e/numbers_aug22.tex).** Negative per-fold R2 (-0.9 ours, -1.8 ConvNeXt-T) = narrow range (true SD 0.19 vs 0.52-0.60 on other folds; MAE 0.21 vs 0.34) + acquisition-order confound (tables imaged in sample order = MgSO4 order, so Table 4 low levels on 22 Aug, high on 23 Aug). Over-prediction at 0.5/0.75 mM: +0.24 with the day held out vs -0.12 on other held-out days, +0.11 under recipe CV; similar at 40/43/45/50x; SEM settings and EDS S-slope normal. Manuscript text corrected (no "day-level offset").
**Pipeline fixes.** compare_runs.py session bootstrap still pointed at the old sess_* controls (fixed to sess10_*); e2e_infer_all left stale example npz from v5 (pipeline now moves old examples away first); model_cost now runs before make_tables. New scripts/make_numbers.py writes manuscript/e2e/numbers.tex from the result JSONs (no hand-edited numbers left). Robustness figure: off-scale labels no longer overlap their bars. Architecture figure dims updated (17->32->3, 19->64, K x 19, 13 ms).

## 2026-10-14 (late): two more seeds for the session-split step-loss control

The claim that step losses add a small part of the cross-session robustness rested on a 3-seed vs 3-seed difference (+0.032 [0.003, 0.061]). Added seeds 3 and 4 to both `sess_v10` and `sess10_conconly_init` (20 jobs, `scripts/q30_*`, 41917 + 16535, no crashes). With 5 seeds each: full 0.639, step losses off with init kept 0.609, difference +0.030 [0.003, 0.055], still significant; no-init +0.142 [0.080, 0.206]. Baseline gaps barely move (ConvNeXt-T +0.098 [0.018, 0.177]). 22 Aug fold R2 for MgSO4 is now -1.2 (5-seed mean), MAE 0.22 vs 0.33 elsewhere, held-out residual +0.26. Manuscript wording unchanged apart from the seed counts in the session-split paragraph. Figures were regenerated on 41917 after copying Arial into the env's matplotlib font folder (without it they fall back to DejaVu Sans).
