# Where the Mg / S information sits (protocol amendment 14, section 3.4)

## Ridge probes of the three salts (625 droplets, recipe 5-fold, fold-mean R2)

| features | source | R2 NaHCO3 | R2 CaCl2 | R2 MgSO4 |
|---|---|---|---|---|
| inside means (log) + log area | reference EDS, reference mask | 0.669 | 0.550 | 0.537 |
| inside means (log) + log area | predicted maps, predicted mask (mean of seeds) | 0.682 | 0.366 | 0.389 |
| inside / outside log ratios + log area | reference EDS, reference mask | 0.735 | 0.788 | 0.784 |
| inside / outside log ratios + log area | predicted maps, predicted mask (mean of seeds) | 0.648 | -0.032 | 0.297 |
| outside means (log) only | reference EDS, reference mask | 0.319 | 0.141 | 0.209 |
| outside means (log) only | predicted maps, predicted mask (mean of seeds) | -1.547 | -0.232 | -0.295 |

## Predicted against reference inside / outside log ratio: Pearson r within test folds (mean over folds and seeds)

| C | Ca | Cl | Mg | Na | O | S |
|---|---|---|---|---|---|---|
| 0.178 | 0.177 | 0.334 | 0.704 | 0.885 | 0.789 | 0.797 |

## Perturbed input of the reader of the true EDS maps (625 droplets, 8-fold augmentation, fold-mean MgSO4 R2)

| input | R2 MgSO4 | difference from original [95% CI] |
|---|---|---|
| original maps | 0.851 | -- |
| Mg and S blurred, sigma 1 | 0.842 | -0.009 [-0.031, +0.001] |
| Mg and S blurred, sigma 2 | 0.835 | -0.016 [-0.034, -0.005] |
| Mg and S blurred, sigma 4 | 0.826 | -0.025 [-0.050, -0.011] |
| Mg and S blurred, sigma 8 | 0.807 | -0.043 [-0.075, -0.023] |
| Mg replaced by inside / outside means | 0.844 | -0.007 [-0.020, +0.001] |
| S replaced by inside / outside means | 0.820 | -0.031 [-0.093, -0.011] |
| Mg and S replaced by inside / outside means | 0.818 | -0.032 [-0.090, -0.011] |

结论限定：
- 读出器没有重训，模糊和压平后的输入偏离其训练分布，指标变化同时包含分布偏移。
- 液滴内外比值特征假设逐图灰度拉伸只是乘性缩放，该前提未核实，核实前不写成机制解释。
