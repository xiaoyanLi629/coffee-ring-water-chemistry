# 宏清点（第一次投稿稿件的每个数据宏）

共 311 个宏：有新来源 280 个，删除 30 个，排版宏 1 个，尚无来源 0 个。

## numbers.tex（204 个）

| 宏 | 旧值 | 处理 | 新值 | 新来源或删除理由 |
|---|---|---|---|---|
| `\pend` | \textcolor{red}{[#1]} | 保留（排版） |  | layout macro, not a number; written unchanged into numbers_rev.tex and already defined in main.tex |
| `\RensAll` | 0.748 | 新来源 | 0.780 | 7-element mean R2, 7-run ensemble (mean prediction), fold mean |
| `\RensNa` | 0.93 | 新来源 | 0.94 | R2 of NaHCO3, 7-run ensemble (mean prediction), fold mean |
| `\RensCa` | 0.73 | 新来源 | 0.74 | R2 of CaCl2, 7-run ensemble (mean prediction), fold mean |
| `\RensMg` | 0.62 | 新来源 | 0.69 | R2 of MgSO4, 7-run ensemble (mean prediction), fold mean |
| `\RensO` | 0.69 | 新来源 | 0.74 | R2 of the element O, 7-run ensemble (mean prediction), fold mean |
| `\RfoldA` | 0.741 | 新来源 | 0.786 | 7-element mean R2 of the 7-run ensemble on fold 0 |
| `\RfoldB` | 0.722 | 新来源 | 0.739 | 7-element mean R2 of the 7-run ensemble on fold 1 |
| `\RfoldC` | 0.690 | 新来源 | 0.754 | 7-element mean R2 of the 7-run ensemble on fold 2 |
| `\RfoldD` | 0.830 | 新来源 | 0.855 | 7-element mean R2 of the 7-run ensemble on fold 3 |
| `\RfoldE` | 0.755 | 新来源 | 0.767 | 7-element mean R2 of the 7-run ensemble on fold 4 |
| `\RensRecipe` | 0.79 | 新来源 | 0.82 | 7-element mean R2 at recipe level (predictions of the replicate droplets of a recipe averaged), 7-run ensemble |
| `\RrecipeOne` | 0.747 | 新来源 | 0.779 | 7-element mean recipe-level R2 with 1 random droplets per recipe (20 repetitions, seed 0), 7-run ensemble |
| `\RrecipeTwo` | 0.776 | 新来源 | 0.802 | 7-element mean recipe-level R2 with 2 random droplets per recipe (20 repetitions, seed 0), 7-run ensemble |
| `\RrecipeThree` | 0.782 | 新来源 | 0.810 | 7-element mean recipe-level R2 with 3 random droplets per recipe (20 repetitions, seed 0), 7-run ensemble |
| `\RrecipeFive` | 0.789 | 新来源 | 0.816 | 7-element mean recipe-level R2 with 5 random droplets per recipe (20 repetitions, seed 0), 7-run ensemble |
| `\HardAcc` | 80\% | 新来源 | 81\% | hardness-class accuracy of the 7-run ensemble (USGS classes, definition A7) |
| `\HardWithinOne` | 100\% | 新来源 | 100\% | 7-run ensemble: share of droplets within one hardness class |
| `\HardMAE` | 37 | 新来源 | 35 | 7-run ensemble: MAE of the hardness value, mg/L as CaCO3 |
| `\BiasMgTop` | 0.53 | 新来源 | 0.48 | 7-run ensemble, MgSO4: mean under-estimation (true minus predicted) at 2 mM |
| `\BiasCaTop` | 0.27 | 新来源 | 0.26 | 7-run ensemble, CaCl2: mean under-estimation (true minus predicted) at 2 mM |
| `\BiasMgLow` | 0.23 | 新来源 | 0.22 | 7-run ensemble, MgSO4: mean over-estimation (predicted minus true) at 0.25 mM |
| `\NsingleSeeds` | 5 | 新来源 | 5 | number of seed runs of the main model |
| `\RsingleLo` | 0.703 | 新来源 | 0.742 | lowest seed run (7-element mean R2, fold mean) |
| `\RsingleHi` | 0.734 | 新来源 | 0.768 | highest seed run (7-element mean R2, fold mean) |
| `\RsingleMean` | 0.720 | 新来源 | 0.756 | 7-element mean R2, mean over folds, then over seeds |
| `\RsingleNa` | 0.90 | 新来源 | 0.91 | R2 of NaHCO3, single model (fold mean, mean over seeds) |
| `\RsingleCa` | 0.71 | 新来源 | 0.73 | R2 of CaCl2, single model (fold mean, mean over seeds) |
| `\RsingleMg` | 0.58 | 新来源 | 0.65 | R2 of MgSO4, single model (fold mean, mean over seeds) |
| `\RsinglePooled` | 0.727 | 新来源 | 0.763 | 7-element mean R2 pooled over all out-of-fold droplets, mean over seeds |
| `\RsinglePooledNa` | 0.90 | 新来源 | 0.91 | R2 of NaHCO3, single model pooled over all out-of-fold droplets |
| `\RsinglePooledCa` | 0.73 | 新来源 | 0.75 | R2 of CaCl2, single model pooled over all out-of-fold droplets |
| `\RsinglePooledMg` | 0.58 | 新来源 | 0.65 | R2 of MgSO4, single model pooled over all out-of-fold droplets |
| `\RtvLo` | 0.726 | 新来源 | 0.765 | train+val single models, 4 seeds: lowest 7-element mean R2 |
| `\RtvHi` | 0.740 | 新来源 | 0.776 | train+val single models: highest 7-element mean R2 |
| `\RtvMean` | 0.735 | 新来源 | 0.768 | train+val single models: mean 7-element mean R2 |
| `\Rreader` | 0.833 | 新来源 | 0.837 | 7-element mean R2, fold mean: EDS reader (reads true EDS maps), with 8-fold augmentation |
| `\RreaderNa` | 0.87 | 新来源 | 0.88 | R2 of NaHCO3: EDS reader (reads true EDS maps), with 8-fold augmentation |
| `\RreaderCa` | 0.78 | 新来源 | 0.78 | R2 of CaCl2: EDS reader (reads true EDS maps), with 8-fold augmentation |
| `\RreaderMg` | 0.85 | 新来源 | 0.85 | R2 of MgSO4: EDS reader (reads true EDS maps), with 8-fold augmentation |
| `\RseqSingle` | 0.676 | 新来源 | 0.686 | 7-element mean R2, fold mean: staged pipeline, mean over 3 seeds, with 8-fold augmentation |
| `\RseqSingleNa` | 0.88 | 新来源 | 0.89 | R2 of NaHCO3: staged pipeline, mean over 3 seeds, with 8-fold augmentation |
| `\RseqSingleCa` | 0.67 | 新来源 | 0.69 | R2 of CaCl2: staged pipeline, mean over 3 seeds, with 8-fold augmentation |
| `\RseqSingleMg` | 0.50 | 新来源 | 0.51 | R2 of MgSO4: staged pipeline, mean over 3 seeds, with 8-fold augmentation |
| `\RseqEns` | 0.689 | 新来源 | 0.696 | staged pipeline, mean prediction of its 3 seeds with 8-fold augmentation: 7-element mean R2 |
| `\DSeq` | $+0.044$ [0.023, 0.068] | 新来源 | $+0.069$ [0.047, 0.104] | 7-element mean R2: ours single model minus the staged pipeline (8-fold augmentation), recipe bootstrap |
| `\RbResNet` | 0.614 | 新来源 | 0.638 | ResNet-50: 7-element mean R2, fold mean, mean over seeds |
| `\RbResNetNa` | 0.86 | 新来源 | 0.87 | R2 of NaHCO3, ResNet-50 single models |
| `\RbResNetCa` | 0.59 | 新来源 | 0.63 | R2 of CaCl2, ResNet-50 single models |
| `\RbResNetMg` | 0.45 | 新来源 | 0.47 | R2 of MgSO4, ResNet-50 single models |
| `\DResNet` | $+0.106$ [0.070, 0.162] | 新来源 | $+0.117$ [0.080, 0.175] | 7-element mean R2: ours single minus ResNet-50, recipe bootstrap |
| `\RbConvNeXt` | 0.725 | 新来源 | 0.715 | ConvNeXt-T: 7-element mean R2, fold mean, mean over seeds |
| `\RbConvNeXtNa` | 0.91 | 新来源 | 0.91 | R2 of NaHCO3, ConvNeXt-T single models |
| `\RbConvNeXtCa` | 0.69 | 新来源 | 0.70 | R2 of CaCl2, ConvNeXt-T single models |
| `\RbConvNeXtMg` | 0.61 | 新来源 | 0.58 | R2 of MgSO4, ConvNeXt-T single models |
| `\DConvNeXt` | $-0.005$ [$-$0.043, 0.026] | 新来源 | $+0.041$ [0.004, 0.077] | 7-element mean R2: ours single minus ConvNeXt-T, recipe bootstrap |
| `\RbEffNet` | 0.718 | 新来源 | 0.718 | EfficientNetV2-S: 7-element mean R2, fold mean, mean over seeds |
| `\RbEffNetNa` | 0.89 | 新来源 | 0.90 | R2 of NaHCO3, EfficientNetV2-S single models |
| `\RbEffNetCa` | 0.73 | 新来源 | 0.72 | R2 of CaCl2, EfficientNetV2-S single models |
| `\RbEffNetMg` | 0.58 | 新来源 | 0.58 | R2 of MgSO4, EfficientNetV2-S single models |
| `\DEffNet` | $+0.002$ [$-$0.030, 0.025] | 新来源 | $+0.038$ [0.011, 0.067] | 7-element mean R2: ours single minus EfficientNetV2-S, recipe bootstrap |
| `\RbViT` | 0.668 | 新来源 | 0.665 | ViT-S/16: 7-element mean R2, fold mean, mean over seeds (learning rate 2e-4 in the revision, 3e-5 in the first submission) |
| `\RbViTNa` | 0.88 | 新来源 | 0.90 | R2 of NaHCO3, ViT-S/16 single models (learning rate 2e-4 in the revision, 3e-5 in the first submission) |
| `\RbViTCa` | 0.65 | 新来源 | 0.65 | R2 of CaCl2, ViT-S/16 single models (learning rate 2e-4 in the revision, 3e-5 in the first submission) |
| `\RbViTMg` | 0.52 | 新来源 | 0.50 | R2 of MgSO4, ViT-S/16 single models (learning rate 2e-4 in the revision, 3e-5 in the first submission) |
| `\DViT` | $+0.052$ [0.009, 0.088] | 新来源 | $+0.090$ [0.049, 0.136] | 7-element mean R2: ours single minus ViT-S/16, recipe bootstrap |
| `\RbSwin` | 0.710 | 新来源 | 0.722 | Swin-T: 7-element mean R2, fold mean, mean over seeds |
| `\RbSwinNa` | 0.91 | 新来源 | 0.91 | R2 of NaHCO3, Swin-T single models |
| `\RbSwinCa` | 0.69 | 新来源 | 0.70 | R2 of CaCl2, Swin-T single models |
| `\RbSwinMg` | 0.57 | 新来源 | 0.60 | R2 of MgSO4, Swin-T single models |
| `\DSwin` | $+0.010$ [$-$0.027, 0.039] | 新来源 | $+0.034$ [0.002, 0.069] | 7-element mean R2: ours single minus Swin-T, recipe bootstrap |
| `\SessN` | 379 | 新来源 | 379 | held-out droplets of the session split (all five folds) |
| `\SessFull` | 0.639 | 新来源 | 0.571 | full model: 7-element mean R2, pooled over the held-out droplets, mean over seeds |
| `\SessFullNa` | 0.76 | 新来源 | 0.73 | R2 of NaHCO3, full model, days held out (pooled) |
| `\SessFullCa` | 0.73 | 新来源 | 0.68 | R2 of CaCl2, full model, days held out (pooled) |
| `\SessFullMg` | 0.49 | 新来源 | 0.40 | R2 of MgSO4, full model, days held out (pooled) |
| `\SessConc` | 0.481 | 新来源 | 0.455 | concentration loss only (no step losses, no init): 7-element mean R2, pooled over the held-out droplets, mean over seeds |
| `\SessConcNa` | 0.63 | 新来源 | 0.59 | R2 of NaHCO3, concentration loss only (no step losses, no init), days held out (pooled) |
| `\SessConcCa` | 0.68 | 新来源 | 0.73 | R2 of CaCl2, concentration loss only (no step losses, no init), days held out (pooled) |
| `\SessConcMg` | 0.25 | 新来源 | 0.20 | R2 of MgSO4, concentration loss only (no step losses, no init), days held out (pooled) |
| `\SessNoCry` | 0.616 | 新来源 | 0.581 | no crystal branch: 7-element mean R2, pooled over the held-out droplets, mean over seeds |
| `\SessNoCryNa` | 0.73 | 新来源 | 0.73 | R2 of NaHCO3, no crystal branch, days held out (pooled) |
| `\SessNoCryCa` | 0.74 | 新来源 | 0.69 | R2 of CaCl2, no crystal branch, days held out (pooled) |
| `\SessNoCryMg` | 0.46 | 新来源 | 0.40 | R2 of MgSO4, no crystal branch, days held out (pooled) |
| `\SessConvNeXt` | 0.541 | 新来源 | 0.537 | ConvNeXt-T: 7-element mean R2, pooled over the held-out droplets, mean over seeds |
| `\SessConvNeXtNa` | 0.63 | 新来源 | 0.62 | R2 of NaHCO3, ConvNeXt-T, days held out (pooled) |
| `\SessConvNeXtCa` | 0.65 | 新来源 | 0.66 | R2 of CaCl2, ConvNeXt-T, days held out (pooled) |
| `\SessConvNeXtMg` | 0.43 | 新来源 | 0.42 | R2 of MgSO4, ConvNeXt-T, days held out (pooled) |
| `\SessEffNet` | 0.528 | 新来源 | 0.538 | EfficientNetV2-S: 7-element mean R2, pooled over the held-out droplets, mean over seeds |
| `\SessEffNetNa` | 0.67 | 新来源 | 0.67 | R2 of NaHCO3, EfficientNetV2-S, days held out (pooled) |
| `\SessEffNetCa` | 0.68 | 新来源 | 0.71 | R2 of CaCl2, EfficientNetV2-S, days held out (pooled) |
| `\SessEffNetMg` | 0.34 | 新来源 | 0.35 | R2 of MgSO4, EfficientNetV2-S, days held out (pooled) |
| `\SessResNet` | 0.439 | 新来源 | 0.454 | ResNet-50: 7-element mean R2, pooled over the held-out droplets, mean over seeds |
| `\SessResNetNa` | 0.62 | 新来源 | 0.61 | R2 of NaHCO3, ResNet-50, days held out (pooled) |
| `\SessResNetCa` | 0.45 | 新来源 | 0.49 | R2 of CaCl2, ResNet-50, days held out (pooled) |
| `\SessResNetMg` | 0.33 | 新来源 | 0.36 | R2 of MgSO4, ResNet-50, days held out (pooled) |
| `\SessDConvNeXt` | $+0.098$ [0.018, 0.177] | 新来源 | $+0.034$ [$-$0.013, 0.081] | 7-element mean R2, days held out: full model minus ConvNeXt-T, recipe bootstrap |
| `\SessDEffNet` | $+0.111$ [0.051, 0.179] | 新来源 | $+0.034$ [$-$0.008, 0.076] | 7-element mean R2, days held out: full model minus EfficientNetV2-S, recipe bootstrap |
| `\SessDResNet` | $+0.200$ [0.126, 0.277] | 新来源 | $+0.117$ [0.068, 0.170] | 7-element mean R2, days held out: full model minus ResNet-50, recipe bootstrap |
| `\SessDConc` | $+0.158$ [0.094, 0.224] | 新来源 | $+0.116$ [0.064, 0.174] | 7-element mean R2, days held out: full model minus No step losses, no init (abl_conconly), recipe bootstrap |
| `\SessDNoCry` | $+0.023$ [0.006, 0.042] | 新来源 | $-0.010$ [$-$0.030, 0.013] | 7-element mean R2, days held out: full model minus No crystal branch (abl_nocrystal), recipe bootstrap |
| `\SessGainBest` | 0.10 | 新来源 | 0.03 | gain in 7-element mean R2, days held out, over the baseline with the highest 7-element mean R2 (EfficientNetV2-S); rounded to two decimals |
| `\SessGainConc` | 0.16 | 新来源 | 0.12 | gain in 7-element mean R2, days held out, over the concentration-loss-only model; rounded to two decimals |
| `\SessGainInit` | 0.14 | 新来源 | 0.08 | gain in 7-element mean R2, days held out, of the EDS-pretrained initialisation (full minus no init); rounded to two decimals |
| `\SessGainSteps` | 0.03 | 新来源 | 0.04 | gain in 7-element mean R2, days held out, of the step losses with the initialisation kept; rounded to two decimals |
| `\SpearAugSixteen` | 0.61 | 新来源 | 0.62 | Spearman correlation of predicted and true NaHCO3 within 2021-08-16, 7-run ensemble, recipe split |
| `\SpearAugNineteen` | 0.84 | 新来源 | 0.84 | Spearman correlation of predicted and true NaHCO3 within 2021-08-19, 7-run ensemble, recipe split |
| `\SpearAugTwentythree` | 0.34 | 新来源 | 0.25 | Spearman correlation of predicted and true NaHCO3 within 2021-08-23, 7-run ensemble, recipe split |
| `\ModeSEIna` | 0.87 | 新来源 | 0.89 | R2 of NaHCO3 on the 310 droplets imaged in SEI mode, 7-run ensemble, pooled |
| `\ModeSEIca` | 0.82 | 新来源 | 0.83 | R2 of CaCl2 on the 310 droplets imaged in SEI mode, 7-run ensemble, pooled |
| `\ModeSEImg` | 0.52 | 新来源 | 0.66 | R2 of MgSO4 on the 310 droplets imaged in SEI mode, 7-run ensemble, pooled |
| `\ModeBECna` | 0.70 | 新来源 | 0.67 | R2 of NaHCO3 on the 315 droplets imaged in BEC mode, 7-run ensemble, pooled |
| `\ModeBECca` | 0.68 | 新来源 | 0.69 | R2 of CaCl2 on the 315 droplets imaged in BEC mode, 7-run ensemble, pooled |
| `\ModeBECmg` | 0.68 | 新来源 | 0.70 | R2 of MgSO4 on the 315 droplets imaged in BEC mode, 7-run ensemble, pooled |
| `\DropIoU` | 0.84 | 新来源 | 0.99 | droplet IoU of the main model against the training mask; metrics.json of the test folds, mean over folds, then over seeds |
| `\MapRwhole` | 0.873 | 新来源 | 0.879 | per-image Pearson r of the predicted maps, sigma 4, whole image (own 896 reference pooled to 224); metrics.json of the test folds, mean over folds, then over seeds |
| `\MapRin` | 0.69 | 新来源 | 0.76 | per-image Pearson r inside the reference droplet, sigma 4, mean over elements; metrics.json of the test folds, mean over folds, then over seeds |
| `\MapRraw` | 0.440 | 新来源 | 0.451 | per-image Pearson r without smoothing, whole image; metrics.json of the test folds, mean over folds, then over seeds |
| `\MapRstand` | 0.876 | 新来源 | 0.882 | per-image Pearson r, sigma 4, mean over elements, against the common 448-px reference pooled to 224 (protocol 3.3); map-only pretraining model (896), whole image |
| `\SeedP` | 0.77 | 新来源 | 0.87 | seed precision of the main model; metrics.json of the test folds, mean over folds, then over seeds |
| `\SeedR` | 0.42 | 新来源 | 0.41 | seed recall of the main model; metrics.json of the test folds, mean over folds, then over seeds |
| `\CellP` | 0.46 | 新来源 | 0.60 | seed precision with Cellpose seeds; metrics.json of the test folds, mean over folds, then over seeds |
| `\CellR` | 0.43 | 新来源 | 0.38 | seed recall with Cellpose seeds; metrics.json of the test folds, mean over folds, then over seeds |
| `\AreaR` | 0.54 | 新来源 | 0.58 | correlation of grown area with reference instance area; metrics.json of the test folds, mean over folds, then over seeds |
| `\IoUgrown` | 0.29 | 新来源 | 0.26 | IoU of grown regions with the matched reference instance; metrics.json of the test folds, mean over folds, then over seeds |
| `\IoUdisk` | 0.29 | 新来源 | 0.31 | IoU of a disk of the same area as each grown region (same model; the first submission took the fixed-disk ablation here, now IoUfixed); metrics.json of the test folds, mean over folds, then over seeds |
| `\CompRgrown` | 0.44 | 新来源 | 0.51 | composition correlation of the grown regions; metrics.json of the test folds, mean over folds, then over seeds |
| `\CompRdisk` | 0.43 | 新来源 | 0.49 | composition correlation read from a disk of radius 2.5 (same model; the first submission took the fixed-disk ablation here, now CompRfixed); metrics.json of the test folds, mean over folds, then over seeds |
| `\PhaseBacc` | 0.71 | 新来源 | 0.80 | phase balanced accuracy of the main model; metrics.json of the test folds, mean over folds, then over seeds |
| `\PhaseProto` | 0.65 | 新来源 | 0.74 | balanced accuracy of the nearest-prototype rule on the same regions; metrics.json of the test folds, mean over folds, then over seeds |
| `\AblFull` | 0.720 | 新来源 | 0.756 | 7-element mean R2 of the full model (ablation reference) |
| `\AblFullMg` | 0.577 | 新来源 | 0.645 | R2 of MgSO4 of the full model |
| `\AblConc` | 0.664 | 新来源 | 0.713 | ablation 'No step losses, no init (abl_conconly)': 7-element mean R2 |
| `\AblConcMg` | 0.487 | 新来源 | 0.556 | ablation 'No step losses, no init (abl_conconly)': R2 of MgSO4 |
| `\AblConcIoU` | 0.27 | 新来源 | 0.29 | droplet IoU of the ablation 'No step losses, no init (abl_conconly)'; metrics.json of the test folds, mean over folds, then over seeds |
| `\AblConcMapR` | $-$0.04 | 新来源 | $-$0.01 | map correlation (sigma 4, whole image) of the ablation 'No step losses, no init (abl_conconly)'; metrics.json of the test folds, mean over folds, then over seeds |
| `\AblConcSeedP` | 0.32 | 新来源 | 0.50 | seed precision of the ablation 'No step losses, no init (abl_conconly)'; metrics.json of the test folds, mean over folds, then over seeds |
| `\AblConcArea` | $-$0.00 | 新来源 | $-$0.02 | area correlation of the ablation 'No step losses, no init (abl_conconly)'; metrics.json of the test folds, mean over folds, then over seeds |
| `\AblConcPhase` | 0.34 | 新来源 | 0.32 | phase balanced accuracy of the ablation 'No step losses, no init (abl_conconly)'; metrics.json of the test folds, mean over folds, then over seeds |
| `\AblConcD` | $-0.056$ [$-$0.102, $-$0.029] | 新来源 | $-0.043$ [$-$0.079, $-$0.016] | 7-element mean R2: 'No step losses, no init (abl_conconly)' minus the full model, recipe bootstrap |
| `\AblNoMap` | 0.662 | 新来源 | 0.673 | ablation 'No map loss, no init (abl_nomap)': 7-element mean R2 |
| `\AblNoMapMg` | 0.475 | 新来源 | 0.502 | ablation 'No map loss, no init (abl_nomap)': R2 of MgSO4 |
| `\AblNoMapIoU` | 0.82 | 新来源 | 0.98 | droplet IoU of the ablation 'No map loss, no init (abl_nomap)'; metrics.json of the test folds, mean over folds, then over seeds |
| `\AblNoMapSeedP` | 0.74 | 新来源 | 0.84 | seed precision of the ablation 'No map loss, no init (abl_nomap)'; metrics.json of the test folds, mean over folds, then over seeds |
| `\AblNoMapArea` | 0.49 | 新来源 | 0.54 | area correlation of the ablation 'No map loss, no init (abl_nomap)'; metrics.json of the test folds, mean over folds, then over seeds |
| `\AblNoMapPhase` | 0.67 | 新来源 | 0.78 | phase balanced accuracy of the ablation 'No map loss, no init (abl_nomap)'; metrics.json of the test folds, mean over folds, then over seeds |
| `\AblNoMapD` | $-0.058$ [$-$0.104, $-$0.032] | 新来源 | $-0.082$ [$-$0.125, $-$0.062] | 7-element mean R2: 'No map loss, no init (abl_nomap)' minus the full model, recipe bootstrap |
| `\AblNoCry` | 0.710 | 新来源 | 0.753 | ablation 'No crystal branch (abl_nocrystal)': 7-element mean R2 |
| `\AblNoCryMg` | 0.558 | 新来源 | 0.648 | ablation 'No crystal branch (abl_nocrystal)': R2 of MgSO4 |
| `\AblNoCryMapR` | 0.877 | 新来源 | 0.882 | map correlation (sigma 4, whole image) of the ablation 'No crystal branch (abl_nocrystal)'; metrics.json of the test folds, mean over folds, then over seeds |
| `\AblNoCrySeedP` | 0.83 | 新来源 | 0.90 | seed precision of the ablation 'No crystal branch (abl_nocrystal)'; metrics.json of the test folds, mean over folds, then over seeds |
| `\AblNoCryD` | $-0.010$ [$-$0.030, 0.001] | 新来源 | $-0.002$ [$-$0.016, 0.008] | 7-element mean R2: 'No crystal branch (abl_nocrystal)' minus the full model, recipe bootstrap |
| `\AblDisk` | 0.721 | 新来源 | 0.750 | ablation 'Fixed disks (abl_fixeddisk)': 7-element mean R2 |
| `\AblDiskMg` | 0.593 | 新来源 | 0.650 | ablation 'Fixed disks (abl_fixeddisk)': R2 of MgSO4 |
| `\AblDiskMapR` | 0.877 | 新来源 | 0.880 | map correlation (sigma 4, whole image) of the ablation 'Fixed disks (abl_fixeddisk)'; metrics.json of the test folds, mean over folds, then over seeds |
| `\AblDiskSeedP` | 0.83 | 新来源 | 0.90 | seed precision of the ablation 'Fixed disks (abl_fixeddisk)'; metrics.json of the test folds, mean over folds, then over seeds |
| `\AblDiskArea` | $-$0.03 | 新来源 | $-$0.06 | area correlation of the ablation 'Fixed disks (abl_fixeddisk)'; metrics.json of the test folds, mean over folds, then over seeds |
| `\AblDiskPhase` | 0.66 | 新来源 | 0.76 | phase balanced accuracy of the ablation 'Fixed disks (abl_fixeddisk)'; metrics.json of the test folds, mean over folds, then over seeds |
| `\AblDiskD` | $+0.002$ [$-$0.011, 0.015] | 新来源 | $-0.005$ [$-$0.024, 0.004] | 7-element mean R2: 'Fixed disks (abl_fixeddisk)' minus the full model, recipe bootstrap |
| `\AblCell` | 0.712 | 新来源 | 0.749 | ablation 'Cellpose seeds (abl_cellpose)': 7-element mean R2 |
| `\AblCellMg` | 0.577 | 新来源 | 0.641 | ablation 'Cellpose seeds (abl_cellpose)': R2 of MgSO4 |
| `\AblCellMapR` | 0.869 | 新来源 | 0.875 | map correlation (sigma 4, whole image) of the ablation 'Cellpose seeds (abl_cellpose)'; metrics.json of the test folds, mean over folds, then over seeds |
| `\AblCellSeedP` | 0.46 | 新来源 | 0.60 | seed precision of the ablation 'Cellpose seeds (abl_cellpose)'; metrics.json of the test folds, mean over folds, then over seeds |
| `\AblCellArea` | 0.54 | 新来源 | 0.64 | area correlation of the ablation 'Cellpose seeds (abl_cellpose)'; metrics.json of the test folds, mean over folds, then over seeds |
| `\AblCellD` | $-0.007$ [$-$0.023, 0.004] | 新来源 | $-0.007$ [$-$0.024, 0.002] | 7-element mean R2: 'Cellpose seeds (abl_cellpose)' minus the full model, recipe bootstrap |
| `\AblNoRad` | 0.715 | 新来源 | 0.744 | ablation 'No radial prior (abl_noradial)': 7-element mean R2 |
| `\AblNoRadMg` | 0.570 | 新来源 | 0.634 | ablation 'No radial prior (abl_noradial)': R2 of MgSO4 |
| `\AblNoRadMapR` | 0.873 | 新来源 | 0.879 | map correlation (sigma 4, whole image) of the ablation 'No radial prior (abl_noradial)'; metrics.json of the test folds, mean over folds, then over seeds |
| `\AblNoRadArea` | 0.55 | 新来源 | 0.58 | area correlation of the ablation 'No radial prior (abl_noradial)'; metrics.json of the test folds, mean over folds, then over seeds |
| `\AblNoRadPhase` | 0.72 | 新来源 | 0.79 | phase balanced accuracy of the ablation 'No radial prior (abl_noradial)'; metrics.json of the test folds, mean over folds, then over seeds |
| `\AblNoRadD` | $-0.005$ [$-$0.016, 0.003] | 新来源 | $-0.012$ [$-$0.025, $-$0.004] | 7-element mean R2: 'No radial prior (abl_noradial)' minus the full model, recipe bootstrap |
| `\AblNoMapR` | $-$0.46 | 新来源 | $-$0.47 | map correlation (sigma 4, whole image) of the ablation 'No map loss, no init (abl_nomap)'; metrics.json of the test folds, mean over folds, then over seeds |
| `\AblNoMapInitMapR` | 0.73 | 新来源 | 0.79 | map correlation (sigma 4, whole image) of the ablation 'No map loss (abl_nomap_init)'; metrics.json of the test folds, mean over folds, then over seeds |
| `\AblDropConc` | 0.056 | 新来源 | 0.043 | full model minus the concentration-loss-only model without initialisation, 7-element mean R2 |
| `\IntNa` | 0.90 | 删除 |  | The attribution of the first-submission map-swap experiment is withdrawn (D10, protocol 1.6); the text must not quote it. New results: node interventions and X-M in interventions.json (add them with --extra_macros); old and new side by side in old_new.md. |
| `\IntCa` | 0.68 | 删除 |  | The attribution of the first-submission map-swap experiment is withdrawn (D10, protocol 1.6); the text must not quote it. New results: node interventions and X-M in interventions.json (add them with --extra_macros); old and new side by side in old_new.md. |
| `\IntMg` | 0.59 | 删除 |  | The attribution of the first-submission map-swap experiment is withdrawn (D10, protocol 1.6); the text must not quote it. New results: node interventions and X-M in interventions.json (add them with --extra_macros); old and new side by side in old_new.md. |
| `\IntSwapNa` | 0.88 | 删除 |  | The attribution of the first-submission map-swap experiment is withdrawn (D10, protocol 1.6); the text must not quote it. New results: node interventions and X-M in interventions.json (add them with --extra_macros); old and new side by side in old_new.md. |
| `\IntSwapCa` | 0.57 | 删除 |  | The attribution of the first-submission map-swap experiment is withdrawn (D10, protocol 1.6); the text must not quote it. New results: node interventions and X-M in interventions.json (add them with --extra_macros); old and new side by side in old_new.md. |
| `\IntSwapMg` | 0.49 | 删除 |  | The attribution of the first-submission map-swap experiment is withdrawn (D10, protocol 1.6); the text must not quote it. New results: node interventions and X-M in interventions.json (add them with --extra_macros); old and new side by side in old_new.md. |
| `\IntTrueNa` | 0.82 | 删除 |  | The attribution of the first-submission map-swap experiment is withdrawn (D10, protocol 1.6); the text must not quote it. New results: node interventions and X-M in interventions.json (add them with --extra_macros); old and new side by side in old_new.md. |
| `\IntTrueCa` | 0.58 | 删除 |  | The attribution of the first-submission map-swap experiment is withdrawn (D10, protocol 1.6); the text must not quote it. New results: node interventions and X-M in interventions.json (add them with --extra_macros); old and new side by side in old_new.md. |
| `\IntTrueMg` | 0.23 | 删除 |  | The attribution of the first-submission map-swap experiment is withdrawn (D10, protocol 1.6); the text must not quote it. New results: node interventions and X-M in interventions.json (add them with --extra_macros); old and new side by side in old_new.md. |
| `\IntTrueMgSMg` | 0.31 | 删除 |  | The attribution of the first-submission map-swap experiment is withdrawn (D10, protocol 1.6); the text must not quote it. New results: node interventions and X-M in interventions.json (add them with --extra_macros); old and new side by side in old_new.md. |
| `\RadCa` | 0.97 | 新来源 | 0.98 | median over droplets of the Pearson r of the radial profiles (10 bins, predicted droplet) of predicted and EDS Ca maps (EDS smoothed sigma 2 at 448); 625 test droplets, identity forward pass, per seed, then mean over seeds |
| `\RadS` | 0.98 | 新来源 | 0.98 | median over droplets of the Pearson r of the radial profiles (10 bins, predicted droplet) of predicted and EDS S maps (EDS smoothed sigma 2 at 448); 625 test droplets, identity forward pass, per seed, then mean over seeds |
| `\RadCl` | 0.91 | 新来源 | 0.92 | median over droplets of the Pearson r of the radial profiles (10 bins, predicted droplet) of predicted and EDS Cl maps (EDS smoothed sigma 2 at 448); 625 test droplets, identity forward pass, per seed, then mean over seeds |
| `\RadO` | 0.88 | 新来源 | 0.90 | median over droplets of the Pearson r of the radial profiles (10 bins, predicted droplet) of predicted and EDS O maps (EDS smoothed sigma 2 at 448); 625 test droplets, identity forward pass, per seed, then mean over seeds |
| `\RadNa` | 0.84 | 新来源 | 0.87 | median over droplets of the Pearson r of the radial profiles (10 bins, predicted droplet) of predicted and EDS Na maps (EDS smoothed sigma 2 at 448); 625 test droplets, identity forward pass, per seed, then mean over seeds |
| `\RadMg` | 0.78 | 新来源 | 0.78 | median over droplets of the Pearson r of the radial profiles (10 bins, predicted droplet) of predicted and EDS Mg maps (EDS smoothed sigma 2 at 448); 625 test droplets, identity forward pass, per seed, then mean over seeds |
| `\RadC` | 0.64 | 新来源 | 0.59 | median over droplets of the Pearson r of the radial profiles (10 bins, predicted droplet) of predicted and EDS C maps (EDS smoothed sigma 2 at 448); 625 test droplets, identity forward pass, per seed, then mean over seeds |
| `\PhaseGypCa` | 0.62 | 新来源 | 0.69 | Spearman correlation of the predicted gypsum area share (sum of area x probability over the soft droplet area, the head input) with the CaCl2 level; 625 test droplets, identity forward pass, per seed, then mean over seeds |
| `\PhaseHalNa` | 0.54 | 新来源 | 0.48 | Spearman correlation of the predicted halite area share (sum of area x probability over the soft droplet area, the head input) with the NaHCO3 level; 625 test droplets, identity forward pass, per seed, then mean over seeds |
| `\PhaseGypNa` | $-$0.57 | 新来源 | $-$0.50 | Spearman correlation of the predicted gypsum area share (sum of area x probability over the soft droplet area, the head input) with the NaHCO3 level; 625 test droplets, identity forward pass, per seed, then mean over seeds |
| `\AttGyp` | 68\% | 新来源 | 65\% | attention mass on gypsum (sum of attention x phase probability), mean over droplets with crystals; 625 test droplets, identity forward pass, per seed, then mean over seeds |
| `\AttHal` | 25\% | 新来源 | 24\% | attention mass on halite (sum of attention x phase probability), mean over droplets with crystals; 625 test droplets, identity forward pass, per seed, then mean over seeds |
| `\AttOther` | 8\% | 新来源 | 11\% | attention mass on other (sum of attention x phase probability), mean over droplets with crystals; 625 test droplets, identity forward pass, per seed, then mean over seeds |
| `\ParamsM` | 49.0 | 新来源 | 49.0 | parameters of one main model (millions) |
| `\ParamsUnet` | 24.4 | 新来源 | 24.4 | parameters of its U-Net (millions) |
| `\ParamsSem` | 23.5 | 新来源 | 23.5 | parameters of the SEM-branch backbone (millions) |
| `\InferMs` | 16 | 新来源 | 16 | median ms per image, one model, one forward pass at 896, batch 1, NVIDIA RTX PRO 6000 Blackwell Server Edition |
| `\InferEnsS` | 0.11 | 新来源 | 0.12 | median s per image, 7-run ensemble run one member after another, without augmentation |
| `\TrainMin` | 25 | 新来源 | 78 | median minutes per fold of the main model from train.log; median 4.0 jobs shared the card |
| `\EpochSec` | 24 | 新来源 | 80 | median seconds per epoch of the main model; median 4.0 jobs shared the card |

## numbers_auto.tex（53 个）

| 宏 | 旧值 | 处理 | 新值 | 新来源或删除理由 |
|---|---|---|---|---|
| `\AblNoInit` | 0.674 | 新来源 | 0.686 | ablation 'No EDS init (abl_noinit)': 7-element mean R2 |
| `\AblNoInitD` | $-$0.045 [$-$0.091, $-$0.016] | 新来源 | $-$0.069 [$-$0.108, $-$0.050] | 7-element mean R2: 'No EDS init (abl_noinit)' minus the full model, recipe bootstrap |
| `\AblConcInit` | 0.709 | 新来源 | 0.737 | ablation 'No step losses (abl_conconly_init)': 7-element mean R2 |
| `\AblConcInitD` | $-$0.011 [$-$0.030, 0.018] | 新来源 | $-$0.019 [$-$0.045, 0.010] | 7-element mean R2: 'No step losses (abl_conconly_init)' minus the full model, recipe bootstrap |
| `\AblNoMapInit` | 0.709 | 新来源 | 0.749 | ablation 'No map loss (abl_nomap_init)': 7-element mean R2 |
| `\AblNoMapInitD` | $-$0.011 [$-$0.026, $-$0.000] | 新来源 | $-$0.006 [$-$0.023, 0.010] | 7-element mean R2: 'No map loss (abl_nomap_init)' minus the full model, recipe bootstrap |
| `\AblNoSem` | 0.715 | 新来源 | 0.753 | ablation 'No SEM branch (abl_nosem)': 7-element mean R2 |
| `\AblNoSemD` | $-$0.005 [$-$0.018, 0.013] | 新来源 | $-$0.002 [$-$0.020, 0.013] | 7-element mean R2: 'No SEM branch (abl_nosem)' minus the full model, recipe bootstrap |
| `\AblNoStats` | 0.714 | 新来源 | 0.748 | ablation 'No ring statistics (abl_nostats)': 7-element mean R2 |
| `\AblNoStatsD` | $-$0.006 [$-$0.024, 0.003] | 新来源 | $-$0.007 [$-$0.038, 0.005] | 7-element mean R2: 'No ring statistics (abl_nostats)' minus the full model, recipe bootstrap |
| `\AblNoConcept` | 0.713 | 新来源 | 0.751 | ablation 'No concept CNN (abl_noconcept)': 7-element mean R2 |
| `\AblNoConceptD` | $-$0.007 [$-$0.027, 0.020] | 新来源 | $-$0.005 [$-$0.028, 0.020] | 7-element mean R2: 'No concept CNN (abl_noconcept)' minus the full model, recipe bootstrap |
| `\AblMeanPool` | 0.717 | 新来源 | 0.750 | ablation 'Mean pooling (abl_meanpool)': 7-element mean R2 |
| `\AblMeanPoolD` | $-$0.003 [$-$0.013, 0.006] | 新来源 | $-$0.006 [$-$0.019, 0.004] | 7-element mean R2: 'Mean pooling (abl_meanpool)' minus the full model, recipe bootstrap |
| `\AblIters` | 0.720 | 新来源 | 0.752 | ablation 'One growth round (abl_iters1)': 7-element mean R2 |
| `\AblItersD` | $-$0.000 [$-$0.011, 0.007] | 新来源 | $-$0.004 [$-$0.017, 0.006] | 7-element mean R2: 'One growth round (abl_iters1)' minus the full model, recipe bootstrap |
| `\AblConcInitIoU` | 0.30 | 新来源 | 0.33 | droplet IoU of the ablation 'No step losses (abl_conconly_init)'; metrics.json of the test folds, mean over folds, then over seeds |
| `\AblConcInitPhase` | 0.47 | 新来源 | 0.51 | phase balanced accuracy of the ablation 'No step losses (abl_conconly_init)'; metrics.json of the test folds, mean over folds, then over seeds |
| `\AblConcInitSeedP` | 0.38 | 新来源 | 0.58 | seed precision of the ablation 'No step losses (abl_conconly_init)'; metrics.json of the test folds, mean over folds, then over seeds |
| `\AblConcInitArea` | 0.08 | 新来源 | 0.04 | area correlation of the ablation 'No step losses (abl_conconly_init)'; metrics.json of the test folds, mean over folds, then over seeds |
| `\AblConcInitMapR` | 0.82 | 新来源 | 0.79 | map correlation (sigma 4, whole image) of the ablation 'No step losses (abl_conconly_init)'; metrics.json of the test folds, mean over folds, then over seeds |
| `\AblNoInitMapR` | 0.82 | 新来源 | 0.84 | map correlation (sigma 4, whole image) of the ablation 'No EDS init (abl_noinit)'; metrics.json of the test folds, mean over folds, then over seeds |
| `\AblNoInitMapRin` | 0.54 | 新来源 | 0.66 | map correlation inside the droplet of the ablation 'No EDS init (abl_noinit)'; metrics.json of the test folds, mean over folds, then over seeds |
| `\RbDino` | 0.705 | 新来源 | 0.694 | DINOv2 ViT-S/14: 7-element mean R2 |
| `\RbConvNeXtS` | 0.701 | 新来源 | 0.699 | ConvNeXt-S: 7-element mean R2 |
| `\RbViTlr` | 0.668 | 新来源 | 0.665 | ViT-S/16: 7-element mean R2 (learning rate 2e-4; the macro name is historical) |
| `\RsingleEns` | 0.733 | 新来源 | 0.768 | 7-element mean R2 of the mean prediction of the 5 single-model seeds |
| `\RtvEffNet` | 0.738 | 新来源 | 0.739 | EfficientNetV2-S train+val single runs (5 seeds): 7-element mean R2 |
| `\RtvEnsEffNet` | 0.748 | 新来源 | 0.747 | EfficientNetV2-S: mean prediction of its 5 train+val runs, 7-element mean R2 |
| `\RtvConvNeXt` | 0.733 | 新来源 | 0.731 | ConvNeXt-T train+val single runs (5 seeds): 7-element mean R2 |
| `\RtvEnsConvNeXt` | 0.740 | 新来源 | 0.737 | ConvNeXt-T: mean prediction of its 5 train+val runs, 7-element mean R2 |
| `\BaseParams` | 20--28 | 新来源 | 7--49 | range of the parameters (millions) of the 11 SEM-only baselines |
| `\BaseMs` | 3--9 | 新来源 | 3--10 | range of the median ms per image (one forward pass) of the 11 baselines |
| `\SessBaseLo` | 0.380 | 新来源 | $-$0.986 | lowest 7-element mean R2 of the baselines, days held out |
| `\SessBaseHi` | 0.533 | 新来源 | 0.537 | second-highest 7-element mean R2 of the baselines, days held out (ConvNeXt-T; the highest is SessBest) |
| `\SessDRange` | 0.10 to 0.26 | 新来源 | 0.03 to 1.56 | range over the baselines of (full model minus baseline), 7-element mean R2, days held out |
| `\SessDWorst` | +0.259 [0.189, 0.345] | 新来源 | +1.557 [0.225, 4.130] | full model minus the baseline with the largest difference (EfficientNet-B4) |
| `\SessNsig` | 11 | 新来源 | 8 | baselines whose interval of (full model minus baseline) lies above 0 |
| `\SessConcInit` | 0.609 | 新来源 | 0.532 | No step losses (abl_conconly_init), days held out: 7-element mean R2, pooled |
| `\SessDConcInit` | +0.030 [0.003, 0.055] | 新来源 | +0.040 [0.013, 0.070] | 7-element mean R2, days held out: full model minus No step losses (abl_conconly_init) |
| `\SessConcInitSeeds` | 5 | 新来源 | 5 | seed runs of No step losses (abl_conconly_init) on the session split |
| `\SessNoInit` | 0.497 | 新来源 | 0.494 | No EDS init (abl_noinit), days held out: 7-element mean R2, pooled |
| `\SessDNoInit` | +0.142 [0.080, 0.206] | 新来源 | +0.077 [0.028, 0.131] | 7-element mean R2, days held out: full model minus No EDS init (abl_noinit) |
| `\SessNoInitSeeds` | 3 | 新来源 | 3 | seed runs of No EDS init (abl_noinit) on the session split |
| `\SessNoSem` | 0.619 | 新来源 | 0.545 | No SEM branch (abl_nosem), days held out: 7-element mean R2, pooled |
| `\SessDNoSem` | +0.020 [$-$0.009, 0.049] | 新来源 | +0.026 [0.006, 0.051] | 7-element mean R2, days held out: full model minus No SEM branch (abl_nosem) |
| `\SessNoSemSeeds` | 3 | 新来源 | 3 | seed runs of No SEM branch (abl_nosem) on the session split |
| `\ConfNa` | 0.25 | 新来源 | 0.22 | half width (mM) of the 90% cross-fold split-conformal interval of NaHCO3, single droplets, 7-run ensemble (protocol 3.2) |
| `\ConfCa` | 0.45 | 新来源 | 0.42 | half width (mM) of the 90% cross-fold split-conformal interval of CaCl2, single droplets, 7-run ensemble (protocol 3.2) |
| `\ConfMg` | 0.60 | 新来源 | 0.53 | half width (mM) of the 90% cross-fold split-conformal interval of MgSO4, single droplets, 7-run ensemble (protocol 3.2) |
| `\ConfCov` | 0.89--0.90 | 新来源 | 0.89--0.90 | range over the salts of the empirical coverage of the 90% intervals, 7-run ensemble |
| `\NRound` | 120 | 新来源 | 135 | droplets of the 625 with circularity >= 0.85 and aspect >= 0.92 of the training droplet mask (definition of scripts/droplet_shape.py, revision masks) |
| `\RbDinoHighLR` | 0.354 | 删除 |  | DINOv2 ViT-S/14 at learning rate 2e-4 was not run on the revision data; the first-submission number is not reused. |

## numbers_aug22.tex（13 个）

| 宏 | 旧值 | 处理 | 新值 | 新来源或删除理由 |
|---|---|---|---|---|
| `\AugFullMAE` | 0.22 | 新来源 | 0.27 | MAE of MgSO4 on the fold holding out 22 August, ours (single model), mean over seeds |
| `\AugFullMAEother` | 0.33 | 新来源 | 0.36 | mean MAE of MgSO4 on the four other session folds, ours (single model) |
| `\AugFullSpear` | 0.86 | 新来源 | 0.59 | Spearman correlation for MgSO4 on the 22 August fold, ours (single model) |
| `\AugFullRsq` | $-$1.2 | 新来源 | $-$1.9 | R2 of MgSO4 on the 22 August fold, ours (single model) |
| `\AugSd` | 0.19 | 新来源 | 0.19 | SD of the true MgSO4 on the 22 August fold (mM) |
| `\AugSdOther` | 0.52--0.60 | 新来源 | 0.52--0.60 | range of the SD of the true MgSO4 on the other session folds (mM) |
| `\AugConvNeXtMAE` | 0.26 | 新来源 | 0.26 | MAE of MgSO4 on the fold holding out 22 August, ConvNeXt-T, mean over seeds |
| `\AugConvNeXtMAEother` | 0.33 | 新来源 | 0.33 | mean MAE of MgSO4 on the four other session folds, ConvNeXt-T |
| `\AugConvNeXtSpear` | 0.74 | 新来源 | 0.74 | Spearman correlation for MgSO4 on the 22 August fold, ConvNeXt-T |
| `\AugConvNeXtRsq` | $-$1.8 | 新来源 | $-$1.7 | R2 of MgSO4 on the 22 August fold, ConvNeXt-T |
| `\AugResidHeld` | +0.26 | 新来源 | +0.21 | mean over the 0.5 and 0.75 mM levels of the mean MgSO4 residual on 22 August with the day held out (seed-mean prediction) |
| `\AugResidCV` | +0.11 | 新来源 | +0.09 | the same for the droplets of 22 August under the recipe split (seed-mean prediction of all main_recipe seeds) |
| `\AugResidOther` | $-$0.10 | 新来源 | $-$0.02 | droplet mean of the residual of the other held-out days at 0.5 and 0.75 mM (129 droplets), session split |

## main.tex (inline)（41 个）

| 宏 | 旧值 | 处理 | 新值 | 新来源或删除理由 |
|---|---|---|---|---|
| `\ZoomGypS` | 5.6 | 删除 |  | Quantity of hand-picked example droplets of the first-submission figure; not recomputed. |
| `\ZoomHalCl` | 4.3 | 删除 |  | Quantity of hand-picked example droplets of the first-submission figure; not recomputed. |
| `\ZoomNex` | 18 | 删除 |  | Quantity of hand-picked example droplets of the first-submission figure; not recomputed. |
| `\ZoomRecallBig` | 84\% | 删除 |  | Seed recall by hot-spot size: not produced by this script; the source on all 625 droplets is protocol 4.1 (eval_crystal_strata.py), to be added with --extra_macros if the revised text quotes it. |
| `\ZoomRecallAll` | 40\% | 删除 |  | Seed recall by hot-spot size: not produced by this script; the source on all 625 droplets is protocol 4.1 (eval_crystal_strata.py), to be added with --extra_macros if the revised text quotes it. |
| `\ZoomHitPx` | 20 | 删除 |  | Seed recall by hot-spot size: not produced by this script; the source on all 625 droplets is protocol 4.1 (eval_crystal_strata.py), to be added with --extra_macros if the revised text quotes it. |
| `\ZoomMissPx` | 4 | 删除 |  | Seed recall by hot-spot size: not produced by this script; the source on all 625 droplets is protocol 4.1 (eval_crystal_strata.py), to be added with --extra_macros if the revised text quotes it. |
| `\ZoomMissSmall` | 70\% | 删除 |  | Seed recall by hot-spot size: not produced by this script; the source on all 625 droplets is protocol 4.1 (eval_crystal_strata.py), to be added with --extra_macros if the revised text quotes it. |
| `\ZoomAttRim` | 99\% | 删除 |  | Quantity of hand-picked example droplets of the first-submission figure; not recomputed. |
| `\ZoomSeds` | 2.5 | 删除 |  | Compares EDS grey levels across droplets; not generated any more (protocol 4.5). |
| `\ZoomSpred` | 1.6 | 删除 |  | Compares EDS grey levels across droplets; not generated any more (protocol 4.5). |
| `\ZoomMgPred` | a factor of 2.9 | 新来源 | a factor of 3.0 | single model: mean predicted MgSO4 at the 2 mM level over that at the 0.25 mM level, computed per seed, then the mean over seeds (pooled over the folds) |
| `\ZoomMgTop` | 74\% | 新来源 | 75\% | single model: mean predicted MgSO4 at the 2 mM level as a share of 2 mM, mean over seeds |
| `\ZoomAttCaLo` | 0.45 | 新来源 | 0.30 | mean attention mass on gypsum at CaCl2 = 0.5 mM; 625 test droplets, identity forward pass, per seed, then mean over seeds |
| `\ZoomAttCaHi` | 0.87 | 新来源 | 0.92 | mean attention mass on gypsum at CaCl2 = 2.0 mM; 625 test droplets, identity forward pass, per seed, then mean over seeds |
| `\ZoomAttMgLo` | 0.67 | 新来源 | 0.65 | mean attention mass on gypsum at MgSO4 = 0.25 mM; 625 test droplets, identity forward pass, per seed, then mean over seeds |
| `\ZoomAttMgHi` | 0.67 | 新来源 | 0.62 | mean attention mass on gypsum at MgSO4 = 2.0 mM; 625 test droplets, identity forward pass, per seed, then mean over seeds |
| `\ZoomNaBEC` | 0.084 | 删除 |  | Compares EDS grey levels across droplets; not generated any more (protocol 4.5). |
| `\ZoomNaSEI` | 0.062 | 删除 |  | Compares EDS grey levels across droplets; not generated any more (protocol 4.5). |
| `\ZoomRecSmall` | 9\% | 删除 |  | Seed recall by hot-spot size: not produced by this script; the source on all 625 droplets is protocol 4.1 (eval_crystal_strata.py), to be added with --extra_macros if the revised text quotes it. |
| `\ZoomRecMid` | 66\% | 删除 |  | Seed recall by hot-spot size: not produced by this script; the source on all 625 droplets is protocol 4.1 (eval_crystal_strata.py), to be added with --extra_macros if the revised text quotes it. |
| `\ZoomRecLarge` | 92\% | 删除 |  | Seed recall by hot-spot size: not produced by this script; the source on all 625 droplets is protocol 4.1 (eval_crystal_strata.py), to be added with --extra_macros if the revised text quotes it. |
| `\ZoomNspots` | 1{,}589 | 删除 |  | Seed recall by hot-spot size: not produced by this script; the source on all 625 droplets is protocol 4.1 (eval_crystal_strata.py), to be added with --extra_macros if the revised text quotes it. |
| `\ZoomRgyp` | 0.95 | 新来源 | 0.95 | median over droplets of the area-weighted radial position of predicted gypsum; 625 test droplets, identity forward pass, per seed, then mean over seeds |
| `\ZoomRgypIQR` | 0.91--0.99 | 新来源 | 0.91--0.97 | interquartile range of that position, gypsum; 625 test droplets, identity forward pass, per seed, then mean over seeds |
| `\ZoomRhal` | 0.74 | 新来源 | 0.73 | median over droplets of the area-weighted radial position of predicted halite; 625 test droplets, identity forward pass, per seed, then mean over seeds |
| `\ZoomRhalIQR` | 0.64--0.84 | 新来源 | 0.63--0.82 | interquartile range of that position, halite; 625 test droplets, identity forward pass, per seed, then mean over seeds |
| `\ZoomGypCaLo` | 0.6\% | 新来源 | 0.4\% | mean predicted gypsum area (% of the soft droplet area) at CaCl2 = 0.5 mM; 625 test droplets, identity forward pass, per seed, then mean over seeds |
| `\ZoomGypCaHi` | 3.8\% | 新来源 | 4.7\% | mean predicted gypsum area (% of the soft droplet area) at CaCl2 = 2.0 mM; 625 test droplets, identity forward pass, per seed, then mean over seeds |
| `\ZoomGypMgLo` | 1.8\% | 新来源 | 2.7\% | mean predicted gypsum area (% of the soft droplet area) at MgSO4 = 0.25 mM; 625 test droplets, identity forward pass, per seed, then mean over seeds |
| `\ZoomGypMgHi` | 2.5\% | 新来源 | 2.6\% | mean predicted gypsum area (% of the soft droplet area) at MgSO4 = 2.0 mM; 625 test droplets, identity forward pass, per seed, then mean over seeds |
| `\ZoomHalNaLo` | 0.8\% | 新来源 | 1.3\% | mean predicted halite area (% of the soft droplet area) at NaHCO3 = 0.25 mM; 625 test droplets, identity forward pass, per seed, then mean over seeds |
| `\ZoomHalNaHi` | 2.4\% | 新来源 | 3.1\% | mean predicted halite area (% of the soft droplet area) at NaHCO3 = 2.0 mM; 625 test droplets, identity forward pass, per seed, then mean over seeds |
| `\ZoomGypNaLo` | 3.6\% | 新来源 | 4.5\% | mean predicted gypsum area (% of the soft droplet area) at NaHCO3 = 0.25 mM; 625 test droplets, identity forward pass, per seed, then mean over seeds |
| `\ZoomGypNaHi` | 0.6\% | 新来源 | 0.7\% | mean predicted gypsum area (% of the soft droplet area) at NaHCO3 = 2.0 mM; 625 test droplets, identity forward pass, per seed, then mean over seeds |
| `\ZoomSeedCaLo` | 89 | 新来源 | 131 | mean seeds per droplet at CaCl2 = 0.5 mM; 625 test droplets, identity forward pass, per seed, then mean over seeds |
| `\ZoomSeedCaHi` | 178 | 新来源 | 259 | mean seeds per droplet at CaCl2 = 2.0 mM; 625 test droplets, identity forward pass, per seed, then mean over seeds |
| `\ZoomSeedMgLo` | 132 | 新来源 | 174 | smallest of the seed-averaged mean seed counts over the five MgSO4 levels; 625 test droplets, identity forward pass, per seed, then mean over seeds |
| `\ZoomSeedMgHi` | 140 | 新来源 | 222 | largest of the seed-averaged mean seed counts over the five MgSO4 levels; 625 test droplets, identity forward pass, per seed, then mean over seeds |
| `\ZoomCaRimLo` | 0.040 | 删除 |  | Compares EDS grey levels across droplets; not generated any more (protocol 4.5). |
| `\ZoomCaRimHi` | 0.054 | 删除 |  | Compares EDS grey levels across droplets; not generated any more (protocol 4.5). |

