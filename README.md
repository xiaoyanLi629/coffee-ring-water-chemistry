# Reading water chemistry from a dried droplet

When a drop of water dries, the dissolved salts leave a residue whose ring, film and crystals depend on the
water's composition. This repository contains an end-to-end model that estimates the composition of a water
sample from **one scanning electron microscopy (SEM) image** of that residue. On the way to the concentrations
the model predicts a chain of physically meaningful, checkable intermediate outputs: the droplet outline,
seven elemental maps, crystal seeds, grown crystal regions and crystal phases. Energy-dispersive X-ray
spectroscopy (EDS) maps supervise these steps during training only, so a test sample needs nothing but the
SEM image.

<p align="center"><img src="docs/assets/pipeline.gif" width="900" alt="The model on a test droplet, step by step"></p>
<p align="center"><sub>One test droplet (not seen in training) going through the model: droplet and radial coordinate,
predicted versus measured element maps, crystal seeds, grown regions, phases, and the predicted versus true salt concentrations.</sub></p>

## How it works

```
SEM (3×448×448)
  └─ U-Net ResNet-34, initialised from the SEM→EDS map model of the same fold (results/cv5/unet_pc448_reg)
       Step 1  droplet mask        → soft centroid, radius, radial coordinate
       Step 2  7 element maps      C, Ca, Cl, Mg, Na, O, S   (EDS: Poisson NLL + per-image correlation)
       Step 3a crystal seeds       (EDS salt hot spots)
       Step 3b crystal regions     differentiable soft region growth from each seed
       Step 3c crystal phase       gypsum / halite / other: prototypes + radial prior + residual net
       Step 4  concentrations      concept CNN + gated attention over crystal tokens + ring statistics + SEM features
```

![Architecture](docs/assets/architecture.png)

Every step has its own loss during training and its own metric at test time, so each intermediate output can be
compared with EDS. The concentration head reads the predicted maps, the crystal tokens and ring statistics, and a
separate SEM branch.

## Data

625 droplets: 125 recipes of a full 5×5×5 factorial of NaHCO₃, CaCl₂ and MgSO₄ (MgCl₂ fixed at 0.25 mM), five
replicate droplets each. Every droplet has an SEM image of the whole residue and EDS maps of seven elements.
The data are on figshare: [doi:10.6084/m9.figshare.34516434](https://doi.org/10.6084/m9.figshare.34516434)
(CC BY 4.0). The seven element concentrations are linear in the three varied salts, so results are reported both
as the mean R² over the seven elements and per salt.

## Results

Two protocols are used. **Recipe-grouped 5-fold CV** keeps the five replicates of a recipe in the same split
(425 training, 75 validation and 125 test droplets per fold). **Imaging days held out** tests on droplets imaged on
SEM sessions not seen in training; it matters because the NaHCO₃ level is confounded with the imaging session in
this dataset. R² is computed per element over the test droplets of a fold and averaged over elements and folds;
intervals are 95% bootstrap intervals over recipes.

### Concentration accuracy

| Model (recipe-grouped CV) | R² (7 elements) | NaHCO₃ | CaCl₂ | MgSO₄ |
|---|---|---|---|---|
| **Ours, single model** (5 seeds, range 0.703–0.734) | **0.720** | 0.90 | 0.71 | 0.58 |
| **Ours, deployed 7-run ensemble** | **0.748** | 0.93 | 0.73 | 0.62 |
| ConvNeXt-T, SEM only (best of 11 baselines) | 0.725 | 0.91 | 0.69 | 0.61 |
| EfficientNetV2-S, SEM only | 0.718 | 0.89 | 0.73 | 0.58 |
| Swin-T, SEM only | 0.710 | 0.91 | 0.69 | 0.57 |
| Staged pipeline (frozen predicted maps → regressor) | 0.676 | 0.88 | 0.67 | 0.50 |
| ResNet-50, SEM only | 0.614 | 0.86 | 0.59 | 0.45 |
| Reader on the true EDS maps (reference, needs EDS) | 0.833 | 0.87 | 0.78 | 0.85 |

Under recipe-grouped CV the model is level with the strongest SEM-only regressors (five of eleven are statistically
indistinguishable from it) and clearly better than the staged pipeline (+0.044 [0.023, 0.068]), so training the steps
jointly helps. Averaging the replicate droplets of a recipe raises the ensemble to 0.79, and hardness class
accuracy is 80%. The remaining gap to the EDS reader lies almost entirely in MgSO₄.

| Imaging days held out | R² (7 elements) | NaHCO₃ | CaCl₂ | MgSO₄ |
|---|---|---|---|---|
| **Ours, full model** (5 seeds) | **0.639** | 0.76 | 0.73 | 0.49 |
| Ours without the crystal branch | 0.616 | 0.73 | 0.74 | 0.46 |
| Ours with step losses off (EDS initialisation kept) | 0.609 | 0.71 | 0.71 | 0.48 |
| Ours without the EDS-pretrained initialisation | 0.497 | 0.66 | 0.66 | 0.29 |
| ConvNeXt-T, SEM only (best baseline) | 0.541 | 0.63 | 0.65 | 0.43 |
| EfficientNetV2-S, SEM only | 0.528 | 0.67 | 0.68 | 0.34 |
| ResNet-50, SEM only | 0.439 | 0.62 | 0.45 | 0.33 |

With whole imaging days held out the model is significantly more robust than **all eleven** SEM-only baselines, by
about 0.10 in R² over the best one (+0.098 [0.018, 0.177]) and up to 0.26. The controls attribute this mainly to
initialising the network from an SEM→EDS map model (+0.14 [0.08, 0.21]); the step losses add a smaller part
(+0.030 [0.003, 0.055]) and so does the crystal branch (+0.023 [0.006, 0.042]).

![Model comparison](docs/assets/fig_models.png)
<sub>(a) Recipe-grouped CV: R² with bootstrap intervals and individual seeds. (b) Change from recipe-grouped CV to
imaging days held out: the full model loses least. (c) Per-salt R² under both protocols.</sub>

![Predictions](docs/assets/fig_predictions.png)
<sub>The deployed seven-run ensemble on all 625 out-of-fold droplets: predicted against true concentration per salt
(violins per design level), and bias and MAE per level. Errors grow at the top of the design range, most for MgSO₄.</sub>

### Intermediate outputs

| Step | Metric (test droplets) | Value |
|---|---|---|
| 1 Droplet | IoU with the EDS droplet mask | 0.84 |
| 2 Element maps | per-image Pearson r with EDS (Gaussian σ = 4) | 0.873 (0.69 inside the droplet) |
| 2 Radial profiles | median r of predicted vs EDS radial profile | Ca 0.97, S 0.98, Cl 0.91, O 0.88, Na 0.84, Mg 0.78, C 0.64 |
| 3a Seeds | precision / recall against EDS salt hot spots | 0.77 / 0.42 (recall 84% for hot spots of ≥ 10 px) |
| 3b Regions | correlation of grown area with crystal size | 0.54 (fixed disks: −0.03) |
| 3c Phases | balanced accuracy against EDS-derived phase labels | 0.71 (nearest prototype: 0.65) |

![Intermediate outputs](docs/assets/fig_gallery_steps.png)
<sub>Intermediate outputs for a good, a typical and a poor test droplet: SEM, droplet and radial coordinate, predicted and
measured element maps, seeds, grown regions, phases and the predicted concentrations.</sub>

![Radar summaries](docs/assets/fig_radar.png)
<sub>Radar summaries of the single models; each axis is scaled to the range of the models in that panel. (a, b) The full model
against the SEM-only baselines and the staged pipeline under both protocols. (c) The ablations on the metric of every step.</sub>

### What the ablations show

| Change (recipe-grouped CV) | ΔR² [95% CI] | Effect on the intermediate outputs |
|---|---|---|
| No EDS-pretrained initialisation | **−0.045** [−0.091, −0.016] | maps r 0.873 → 0.82 |
| No step losses (initialisation kept) | −0.011 [−0.030, 0.018] | droplet IoU 0.84 → 0.30, phase accuracy 0.71 → 0.47, area r 0.54 → 0.08 |
| No step losses, no initialisation | **−0.056** [−0.102, −0.029] | maps no longer resemble EDS (r −0.04) |
| No crystal branch | −0.010 [−0.030, 0.001] | no per-crystal outputs |
| Fixed disks instead of region growth | +0.002 [−0.011, 0.015] | area r 0.54 → −0.03, phase accuracy 0.71 → 0.66 |
| Cellpose seeds instead of learned seeds | −0.007 [−0.023, 0.004] | seed precision 0.77 → 0.46 |

The accuracy that EDS supervision adds comes through the initialisation; the step losses cost no accuracy and are
what make each intermediate output meaningful. The crystal branch is mainly for interpretation: it reports
per-crystal sizes, compositions and phases, and adds a small but significant amount only when imaging days are
held out. Replacing the predicted maps by those of another droplet lowers CaCl₂ R² from 0.68 to 0.57 and MgSO₄ from
0.59 to 0.49 but leaves NaHCO₃ almost unchanged (0.90 → 0.88): the head reads CaCl₂ and MgSO₄ from the maps and
NaHCO₃ largely from other features.

![Ablations](docs/assets/fig_ablation.png)
<sub>(a) ΔR² against the full model with bootstrap intervals and seeds. (b) Step metrics per seed. (c) ΔR² per salt.</sub>

![Zoom-in analyses](docs/assets/fig_zoom.png)
<sub>Zoom-in analyses: where predicted gypsum and halite sit, which hot spots the seeds miss (mostly those of ≤ 5 px,
near the EDS resolution), where the attention goes, why MgSO₄ is under-estimated, and how phases follow the salts.</sub>

## Repository layout

```
data/
  Table_1 … Table_5/        raw SEM images and EDS exports (not in git; from figshare)
  derived/                  eds_registration.json; e2e_targets/ and crystal_ds3/ (training caches, not in git;
                            copy both to /root/autodl-tmp/coffee_cache/ before training)
  splits/                   cv5_seed2026.json (recipe-grouped CV), session5.json (imaging days held out)
  recipe.csv, organized_recipes_detailed.csv, element_concentrations.csv   recipes and element concentrations
src/
  e2e/                      the model (model.py), its data (data.py) and training (train.py)
  flow/train_step2.py       SEM→EDS map model (unet_pc448_reg), the initialisation of the end-to-end U-Net
  cbm/                      concentration reader of the staged pipeline and of the true-EDS reference (train_step3.py)
  baselines/                SEM-only regressors (cv5_sem_regress.py) and the U-Net used by train_step2.py
  data/, common/, utils/    dataset, splits, smoothing, metrics and training utilities
scripts/
  run_e2e.sh, e2e_queue.sh  launch end-to-end and baseline training (one run, or a queue of TAG FOLD ARGS lines)
  run_cv.py                 launch the staged models (SEM→EDS map model, staged pipeline, true-EDS reader)
  queues/paper_runs.txt     the exact command line of every run used in the paper (735 fold runs)
  run_analysis.sh           everything after training: analyses, tables, the paper's numbers and all figures
  data preparation          register_eds.py, crystal_seg.py, crystal_unit_test.py, crystal_phases.py,
                            crystal_dataset.py, crystal_ref.py, e2e_targets.py, e2e_drop_hull.py,
                            make_session_split.py, precache.py
  make_figures*.py, figures/  figures;  baseline_cost.py, model_cost.py  parameters and inference time
results/
  cv5/<run>/fold*/          checkpoints, metrics.json, pred_test.npz and logs (checkpoints not in git)
  cv5/ablation_pooled.json  pooled ablation results;  analysis/  derived analyses and tables
manuscript/e2e/             figures, tables and numbers written by run_analysis.sh (paper sources added on publication)
docs/experiments.md         the experiment log (history; some files it mentions were removed when the project was cleaned)
tests/                      unit tests (pytest)
```

## Reproducing

```bash
PY=/root/autodl-tmp/coffee-env/bin/python      # environment: scripts/setup_env.sh, requirements.txt (PyTorch 2.14)
# 1. data preparation (once): registration, crystal references and training targets
$PY scripts/register_eds.py && $PY scripts/make_session_split.py && $PY scripts/precache.py 448
#    crystal_seg.py (Cellpose cyto3 / cpsam) -> crystal_unit_test.py -> crystal_phases.py -> crystal_dataset.py
#    -> crystal_ref.py -> e2e_targets.py -> e2e_drop_hull.py   (or copy data/derived/* into the cache)
# 2. SEM->EDS map model, staged pipeline and true-EDS reader
$PY scripts/run_cv.py --stage step2 --gpus 0 1
$PY scripts/run_cv.py --stage step3 --model unet_pc448_reg --gpus 0 1
$PY scripts/run_cv.py --stage step3 --model oracle_maps --gpus 0 1
# 3. end-to-end model, ablations and baselines: every fold run of the paper (filter the file for a subset)
GPUS="0 1" MIN_FREE=11000 nohup bash scripts/e2e_queue.sh scripts/queues/paper_runs.txt > queue.log 2>&1 &
#    or one run of the full model, folds 0-4 on GPUs 0 0 0 1 1:
BASE="--seeds pred --phase_label ref --ema 0.99 --sem_branch 1 --drop_key drop_hull --map_stats 1 --phase_feat 0 --phase_weights 1,1,10"
bash scripts/run_e2e.sh e2e_v10 "0 1 2 3 4" "0 0 0 1 1" $BASE
# 4. analyses, tables, numbers and figures (written to results/analysis and manuscript/e2e)
bash scripts/run_analysis.sh
#    the two architecture figures need macOS fonts: build them on a Mac (see the end of run_analysis.sh)
```

One fold of the full model trains in about 25 minutes on one RTX 5090 (60 epochs). The model has 49 M parameters and
predicts one image in under 20 ms. Training on a GPU is not bit-for-bit deterministic, so a retrained run differs
slightly from the reported one (by about ±0.01 in R² per seed).

## Revision

Code and result files of the revised version of the study are in [`revision/`](revision/); start with
[`revision/README.md`](revision/README.md). The written protocol of the revision experiments and its amendment log are
not public during peer review; `revision/PROTOCOL.sha256` lists the SHA-256 values of the file, so that it can be
checked if it is released. The text above describes the first version, whose files are unchanged. Its numbers and those
of the revision should not be mixed.

**Sample composition.** “Data” above leaves out a constant background. Besides the four salts, the preparation workbook
assigns to each sample a background solution at one tenth of the sample volume, with five minor components: Na₂SO₄
(0.35 mM), NaH₂PO₄ (0.033 mM), KF (0.04 mM), Fe(NO₃)₃ (0.005 mM) and CuSO₄ (0.00024 mM). An earlier stock sheet of the
same laboratory treats these figures as the intended levels in a sample and makes the stock tenfold stronger, so they
are used here as nominal levels in a sample. Nothing documents how the stock for this sample set was made; were it not a
concentrate, the background would be ten times weaker. Stock strengths and any chemical analysis are undocumented too.
The workbook's recipe tables put MgCl₂ at 0.25 mM. `data/element_concentrations.csv` and all targets hold only what the
four design salts contribute. The nominal background would add 0.733 mM Na, 0.350 mM S and 1.578 mM O to each sample
(plus K, P, F, Fe, N and Cu); targets, per-salt and per-element R² and absolute errors, and hardness values stay as
they are. More in [`revision/README.md`](revision/README.md#sample-composition).

## License

Code: MIT (see `LICENSE`). Data: CC BY 4.0 (figshare record above). The accompanying paper is under review; its
sources will be added to this repository on publication.
