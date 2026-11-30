# Crystal localisation on all droplets: strata and threshold / radius sensitivity (protocol 4.1)

Part: test, folds [0, 1, 2, 3, 4], 625 droplets. Areas in 448-px units. References are EDS-derived hot spots (salt > 0.5 inside drop_hull), not ground truth. Concentration results of these runs are in results/rev_eval/secondary.md and are not recomputed here.
Check against metrics.json: 100 run-folds compared, 0 outside 0.002 (crystal_strata_check.json).

## Reference instances (all droplets)

| reference | instances | area 3-4 | area 5-9 | area 10-19 | area 20-49 | area >=50 | gypsum | halite | other | unlabelled | droplets without instance |
|---|---|---|---|---|---|---|---|---|---|---|---|
| z3_min3 | 300522 | 108984 | 107860 | 47283 | 22715 | 13680 | 42738 | 50260 | 98540 | 108984 | 0 |
| z3_min12 | 66797 | 0 | 0 | 30402 | 22715 | 13680 | 22530 | 23256 | 21011 | 0 | 0 |
| z3_min50 | 13680 | 0 | 0 | 0 | 0 | 13680 | 8037 | 5279 | 364 | 0 | 30 |
| z4_min3 | 136067 | 47450 | 43223 | 20538 | 14921 | 9935 | 31798 | 29215 | 27604 | 47450 | 0 |
| z4_min12 | 38253 | 0 | 0 | 13397 | 14921 | 9935 | 18773 | 14897 | 4583 | 0 | 9 |
| z4_min50 | 9935 | 0 | 0 | 0 | 0 | 9935 | 6549 | 3336 | 50 | 0 | 63 |
| z5_min3 | 80199 | 22790 | 23021 | 13736 | 13288 | 7364 | 25756 | 21209 | 10444 | 22790 | 1 |
| z5_min12 | 30078 | 0 | 0 | 9426 | 13288 | 7364 | 17243 | 11266 | 1569 | 0 | 40 |
| z5_min50 | 7364 | 0 | 0 | 0 | 0 | 7364 | 5057 | 2294 | 13 | 0 | 83 |

## All models on the common reference (z=4, area >= 3)

Droplet average (train.py convention, mean over folds):

| model | reference | seed recall | seed precision | seeds per droplet | region IoU (window) | region IoU (full) | phase bacc (window) |
|---|---|---|---|---|---|---|---|
| Main model (R=10, z=4), 5 seeds | z4 min3 | 0.412 | 0.867 | 192.3 | 0.257 | 0.224 | 0.795 |
| Main model, seeds 0-2 | z4 min3 | 0.412 | 0.867 | 191.6 | 0.257 | 0.224 | 0.796 |
| Window radius 6 | z4 min3 | 0.543 | 0.748 | 366.6 | 0.305 | 0.223 | 0.804 |
| Window radius 15 | z4 min3 | 0.386 | 0.892 | 165.1 | 0.217 | 0.202 | 0.781 |
| Window radius 20 | z4 min3 | 0.377 | 0.900 | 158.3 | 0.191 | 0.181 | 0.780 |
| Hot-spot threshold z=3 | z4 min3 | 0.547 | 0.719 | 394.1 | 0.243 | 0.214 | 0.802 |
| Hot-spot threshold z=5 | z4 min3 | 0.366 | 0.912 | 151.2 | 0.250 | 0.217 | 0.775 |

Pooled over instances / pairs / seeds:

| model | reference | recall | precision | IoU window | IoU full | coverage A>=0.5 | coverage grown | beyond window (pairs) | beyond window (instances) | phase bacc (window label) | phase bacc (full label) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Main model (R=10, z=4), 5 seeds | z4 min3 | 0.405 | 0.889 | 0.276 | 0.242 | 0.188 | 0.240 | 0.355 | 0.126 | 0.798 | 0.795 |
| Main model, seeds 0-2 | z4 min3 | 0.403 | 0.889 | 0.276 | 0.241 | 0.187 | 0.239 | 0.356 | 0.126 | 0.797 | 0.795 |
| Window radius 6 | z4 min3 | 0.525 | 0.754 | 0.326 | 0.240 | 0.250 | 0.279 | 0.517 | 0.277 | 0.803 | 0.800 |
| Window radius 15 | z4 min3 | 0.377 | 0.918 | 0.231 | 0.215 | 0.150 | 0.220 | 0.232 | 0.050 | 0.784 | 0.783 |
| Window radius 20 | z4 min3 | 0.366 | 0.926 | 0.199 | 0.189 | 0.127 | 0.200 | 0.159 | 0.021 | 0.782 | 0.781 |
| Hot-spot threshold z=3 | z4 min3 | 0.528 | 0.718 | 0.262 | 0.231 | 0.237 | 0.309 | 0.309 | 0.098 | 0.800 | 0.796 |
| Hot-spot threshold z=5 | z4 min3 | 0.354 | 0.935 | 0.267 | 0.231 | 0.153 | 0.189 | 0.384 | 0.142 | 0.780 | 0.779 |

## Threshold models on their own reference (main model on the same reference for comparison)

Droplet average (train.py convention, mean over folds):

| model | reference | seed recall | seed precision | seeds per droplet | region IoU (window) | region IoU (full) | phase bacc (window) |
|---|---|---|---|---|---|---|---|
| Hot-spot threshold z=3 | z3 min3 | 0.356 | 0.929 | 394.1 | 0.215 | 0.187 | 0.748 |
| Main model, seeds 0-2 | z3 min3 | 0.209 | 0.969 | 191.6 | 0.227 | 0.193 | 0.769 |
| Main model (R=10, z=4), 5 seeds | z3 min3 | 0.210 | 0.969 | 192.3 | 0.228 | 0.193 | 0.768 |
| Hot-spot threshold z=5 | z5 min3 | 0.568 | 0.818 | 151.2 | 0.272 | 0.242 | 0.795 |
| Main model, seeds 0-2 | z5 min3 | 0.607 | 0.739 | 191.6 | 0.275 | 0.245 | 0.822 |
| Main model (R=10, z=4), 5 seeds | z5 min3 | 0.608 | 0.738 | 192.3 | 0.276 | 0.245 | 0.820 |

Pooled over instances / pairs / seeds:

| model | reference | recall | precision | IoU window | IoU full | coverage A>=0.5 | coverage grown | beyond window (pairs) | beyond window (instances) | phase bacc (window label) | phase bacc (full label) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Hot-spot threshold z=3 | z3 min3 | 0.359 | 0.929 | 0.226 | 0.198 | 0.123 | 0.151 | 0.309 | 0.097 | 0.747 | 0.743 |
| Main model, seeds 0-2 | z3 min3 | 0.215 | 0.976 | 0.242 | 0.207 | 0.081 | 0.100 | 0.408 | 0.152 | 0.771 | 0.768 |
| Main model (R=10, z=4), 5 seeds | z3 min3 | 0.216 | 0.976 | 0.243 | 0.207 | 0.081 | 0.100 | 0.406 | 0.151 | 0.772 | 0.770 |
| Hot-spot threshold z=5 | z5 min3 | 0.551 | 0.857 | 0.291 | 0.257 | 0.271 | 0.344 | 0.327 | 0.118 | 0.798 | 0.796 |
| Main model, seeds 0-2 | z5 min3 | 0.593 | 0.773 | 0.295 | 0.262 | 0.316 | 0.417 | 0.312 | 0.109 | 0.821 | 0.818 |
| Main model (R=10, z=4), 5 seeds | z5 min3 | 0.595 | 0.772 | 0.295 | 0.262 | 0.317 | 0.417 | 0.311 | 0.109 | 0.821 | 0.818 |

## Main model: reference threshold x minimum area

Droplet average (train.py convention, mean over folds):

| model | reference | seed recall | seed precision | seeds per droplet | region IoU (window) | region IoU (full) | phase bacc (window) |
|---|---|---|---|---|---|---|---|
| Main model (R=10, z=4), 5 seeds | z3 min3 | 0.210 | 0.969 | 192.3 | 0.228 | 0.193 | 0.768 |
| Main model (R=10, z=4), 5 seeds | z3 min12 | 0.610 | 0.969 | 192.3 | 0.219 | 0.180 | 0.790 |
| Main model (R=10, z=4), 5 seeds | z3 min50 | 0.980 | 0.969 | 192.3 | 0.181 | 0.125 | 0.794 |
| Main model (R=10, z=4), 5 seeds | z4 min3 | 0.412 | 0.867 | 192.3 | 0.257 | 0.224 | 0.795 |
| Main model (R=10, z=4), 5 seeds | z4 min12 | 0.852 | 0.867 | 192.3 | 0.256 | 0.218 | 0.823 |
| Main model (R=10, z=4), 5 seeds | z4 min50 | 0.995 | 0.867 | 192.3 | 0.209 | 0.151 | 0.822 |
| Main model (R=10, z=4), 5 seeds | z5 min3 | 0.608 | 0.738 | 192.3 | 0.276 | 0.245 | 0.820 |
| Main model (R=10, z=4), 5 seeds | z5 min12 | 0.935 | 0.738 | 192.3 | 0.280 | 0.244 | 0.849 |
| Main model (R=10, z=4), 5 seeds | z5 min50 | 0.998 | 0.738 | 192.3 | 0.224 | 0.168 | 0.843 |

Pooled over instances / pairs / seeds:

| model | reference | recall | precision | IoU window | IoU full | coverage A>=0.5 | coverage grown | beyond window (pairs) | beyond window (instances) | phase bacc (window label) | phase bacc (full label) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Main model (R=10, z=4), 5 seeds | z3 min3 | 0.216 | 0.976 | 0.243 | 0.207 | 0.081 | 0.100 | 0.406 | 0.151 | 0.772 | 0.770 |
| Main model (R=10, z=4), 5 seeds | z3 min12 | 0.615 | 0.976 | 0.231 | 0.188 | 0.234 | 0.310 | 0.513 | 0.224 | 0.793 | 0.791 |
| Main model (R=10, z=4), 5 seeds | z3 min50 | 0.985 | 0.976 | 0.189 | 0.122 | 0.414 | 0.643 | 0.846 | 0.622 | 0.793 | 0.781 |
| Main model (R=10, z=4), 5 seeds | z4 min3 | 0.405 | 0.889 | 0.276 | 0.242 | 0.188 | 0.240 | 0.355 | 0.126 | 0.798 | 0.795 |
| Main model (R=10, z=4), 5 seeds | z4 min12 | 0.857 | 0.889 | 0.266 | 0.222 | 0.408 | 0.562 | 0.472 | 0.201 | 0.823 | 0.822 |
| Main model (R=10, z=4), 5 seeds | z4 min50 | 0.996 | 0.889 | 0.209 | 0.138 | 0.487 | 0.772 | 0.836 | 0.610 | 0.819 | 0.818 |
| Main model (R=10, z=4), 5 seeds | z5 min3 | 0.595 | 0.772 | 0.295 | 0.262 | 0.317 | 0.417 | 0.311 | 0.109 | 0.821 | 0.818 |
| Main model (R=10, z=4), 5 seeds | z5 min12 | 0.935 | 0.772 | 0.286 | 0.245 | 0.510 | 0.712 | 0.423 | 0.177 | 0.846 | 0.845 |
| Main model (R=10, z=4), 5 seeds | z5 min50 | 0.998 | 0.772 | 0.218 | 0.148 | 0.525 | 0.836 | 0.830 | 0.608 | 0.812 | 0.795 |

## Main model (R=10, z=4), 5 seeds: by reference area (z=4, area >= 3, pooled)

| stratum | instances | recall | matched pairs | IoU window | IoU full | coverage | beyond window (pairs) | beyond window (instances) | phase bacc (window label) | recall gypsum | recall halite | recall other | phase recall of full label |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 3-4 | 47450 | 0.145 | 5796 | 0.244 | 0.240 | 0.065 | 0.000 | 0.000 | -- | -- | -- | -- | -- |
| 5-9 | 43223 | 0.275 | 11093 | 0.323 | 0.315 | 0.122 | 0.000 | 0.000 | 0.641 | 0.704 | 0.522 | 0.697 | -- |
| 10-19 | 20538 | 0.607 | 13214 | 0.340 | 0.330 | 0.263 | 0.001 | 0.000 | 0.728 | 0.804 | 0.677 | 0.703 | -- |
| 20-49 | 14921 | 0.934 | 19113 | 0.330 | 0.315 | 0.464 | 0.088 | 0.031 | 0.802 | 0.937 | 0.844 | 0.624 | -- |
| >=50 | 9935 | 0.996 | 32833 | 0.210 | 0.139 | 0.487 | 0.835 | 0.610 | 0.819 | 0.972 | 0.932 | 0.553 | -- |

"recall gypsum / halite / other" are phase-classification recalls by the window label among the matched pairs of the stratum.

## Main model (R=10, z=4), 5 seeds: by reference phase (z=4, area >= 3, pooled)

| stratum | instances | recall | matched pairs | IoU window | IoU full | coverage | beyond window (pairs) | beyond window (instances) | phase bacc (window label) | recall gypsum | recall halite | recall other | phase recall of full label |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| gypsum | 31798 | 0.723 | 41622 | 0.296 | 0.245 | 0.383 | 0.459 | 0.195 | 0.583 | 0.919 | 0.543 | 0.288 | 0.914 |
| halite | 29215 | 0.698 | 30055 | 0.256 | 0.234 | 0.297 | 0.328 | 0.108 | 0.663 | 0.713 | 0.794 | 0.481 | 0.786 |
| other | 27604 | 0.173 | 4576 | 0.271 | 0.265 | 0.057 | 0.028 | 0.011 | 0.358 | 0.033 | 0.353 | 0.689 | 0.686 |
| unlabelled | 47450 | 0.145 | 5796 | 0.244 | 0.240 | 0.065 | 0.000 | 0.000 | -- | -- | -- | -- | -- |

"recall gypsum / halite / other" are phase-classification recalls by the window label among the matched pairs of the stratum.

## Main model (R=10, z=4), 5 seeds: seed precision by the predicted region (z=4)

Precision has no reference stratum (a false seed has no reference instance), so it is stratified by the area of the predicted region (A >= 0.5) and by the predicted phase.

| predicted stratum | seeds | precision |
|---|---|---|
| predicted_area <3 | 1793 | 0.968 |
| predicted_area 3-4 | 14810 | 0.929 |
| predicted_area 5-9 | 74076 | 0.838 |
| predicted_area 10-19 | 11740 | 0.985 |
| predicted_area 20-49 | 15689 | 0.995 |
| predicted_area >=50 | 2049 | 0.994 |
| predicted_phase gypsum | 51277 | 0.943 |
| predicted_phase halite | 39317 | 0.910 |
| predicted_phase other | 29563 | 0.767 |

## Main model (R=10, z=4), 5 seeds: phase confusion (z=4, area >= 3, counts averaged over seeds; rows = reference, columns = prediction)

window label (training definition):

| reference | gypsum | halite | other |
|---|---|---|---|
| gypsum | 37876.0 | 1857.8 | 1530.8 |
| halite | 1820.6 | 23593.2 | 4452.8 |
| other | 334.8 | 1091.2 | 3103.2 |

full-instance label:

| reference | gypsum | halite | other |
|---|---|---|---|
| gypsum | 38032.0 | 2028.4 | 1561.8 |
| halite | 1883.0 | 23615.4 | 4556.4 |
| other | 342.6 | 1096.2 | 3137.6 |

## Sensitivity model minus main model (seeds 0-2), recipe bootstrap 95 % interval

| comparison | convention | metric | model | main | difference [95 % CI] |
|---|---|---|---|---|---|
| r6 - main_s012 @ z4_min3 | droplet average | seed recall | 0.543 | 0.412 | +0.131 [+0.117, +0.143] |
| r6 - main_s012 @ z4_min3 | droplet average | seed precision | 0.748 | 0.867 | -0.118 [-0.128, -0.109] |
| r6 - main_s012 @ z4_min3 | droplet average | seeds per droplet | 366.600 | 191.647 | +174.953 [+160.255, +188.907] |
| r6 - main_s012 @ z4_min3 | droplet average | region IoU (window) | 0.305 | 0.257 | +0.049 [+0.040, +0.058] |
| r6 - main_s012 @ z4_min3 | droplet average | region IoU (full) | 0.223 | 0.224 | -0.001 [-0.005, +0.003] |
| r6 - main_s012 @ z4_min3 | droplet average | phase bacc (window) | 0.804 | 0.796 | +0.008 [+0.001, +0.018] |
| r6 - main_s012 @ z4_min3 | pooled | recall | 0.525 | 0.403 | +0.122 [+0.110, +0.133] |
| r6 - main_s012 @ z4_min3 | pooled | precision | 0.754 | 0.889 | -0.136 [-0.150, -0.123] |
| r6 - main_s012 @ z4_min3 | pooled | iou_window | 0.326 | 0.276 | +0.050 [+0.040, +0.061] |
| r6 - main_s012 @ z4_min3 | pooled | iou_full | 0.240 | 0.241 | -0.001 [-0.005, +0.003] |
| r6 - main_s012 @ z4_min3 | pooled | coverage | 0.250 | 0.187 | +0.062 [+0.058, +0.067] |
| r6 - main_s012 @ z4_min3 | pooled | phase_window_bacc | 0.803 | 0.797 | +0.006 [-0.003, +0.017] |
| r15 - main_s012 @ z4_min3 | droplet average | seed recall | 0.386 | 0.412 | -0.026 [-0.030, -0.023] |
| r15 - main_s012 @ z4_min3 | droplet average | seed precision | 0.892 | 0.867 | +0.025 [+0.022, +0.029] |
| r15 - main_s012 @ z4_min3 | droplet average | seeds per droplet | 165.099 | 191.647 | -26.549 [-30.181, -23.362] |
| r15 - main_s012 @ z4_min3 | droplet average | region IoU (window) | 0.217 | 0.257 | -0.040 [-0.045, -0.034] |
| r15 - main_s012 @ z4_min3 | droplet average | region IoU (full) | 0.202 | 0.224 | -0.022 [-0.025, -0.019] |
| r15 - main_s012 @ z4_min3 | droplet average | phase bacc (window) | 0.781 | 0.796 | -0.015 [-0.021, -0.010] |
| r15 - main_s012 @ z4_min3 | pooled | recall | 0.377 | 0.403 | -0.026 [-0.029, -0.023] |
| r15 - main_s012 @ z4_min3 | pooled | precision | 0.918 | 0.889 | +0.028 [+0.024, +0.032] |
| r15 - main_s012 @ z4_min3 | pooled | iou_window | 0.231 | 0.276 | -0.045 [-0.050, -0.040] |
| r15 - main_s012 @ z4_min3 | pooled | iou_full | 0.215 | 0.241 | -0.027 [-0.030, -0.024] |
| r15 - main_s012 @ z4_min3 | pooled | coverage | 0.150 | 0.187 | -0.037 [-0.042, -0.033] |
| r15 - main_s012 @ z4_min3 | pooled | phase_window_bacc | 0.784 | 0.797 | -0.013 [-0.020, -0.007] |
| r20 - main_s012 @ z4_min3 | droplet average | seed recall | 0.377 | 0.412 | -0.035 [-0.039, -0.030] |
| r20 - main_s012 @ z4_min3 | droplet average | seed precision | 0.900 | 0.867 | +0.033 [+0.027, +0.039] |
| r20 - main_s012 @ z4_min3 | droplet average | seeds per droplet | 158.268 | 191.647 | -33.379 [-37.653, -29.414] |
| r20 - main_s012 @ z4_min3 | droplet average | region IoU (window) | 0.191 | 0.257 | -0.065 [-0.073, -0.057] |
| r20 - main_s012 @ z4_min3 | droplet average | region IoU (full) | 0.181 | 0.224 | -0.043 [-0.048, -0.037] |
| r20 - main_s012 @ z4_min3 | droplet average | phase bacc (window) | 0.780 | 0.796 | -0.016 [-0.024, -0.008] |
| r20 - main_s012 @ z4_min3 | pooled | recall | 0.366 | 0.403 | -0.037 [-0.042, -0.033] |
| r20 - main_s012 @ z4_min3 | pooled | precision | 0.926 | 0.889 | +0.037 [+0.033, +0.042] |
| r20 - main_s012 @ z4_min3 | pooled | iou_window | 0.199 | 0.276 | -0.077 [-0.084, -0.069] |
| r20 - main_s012 @ z4_min3 | pooled | iou_full | 0.189 | 0.241 | -0.053 [-0.057, -0.049] |
| r20 - main_s012 @ z4_min3 | pooled | coverage | 0.127 | 0.187 | -0.061 [-0.068, -0.055] |
| r20 - main_s012 @ z4_min3 | pooled | phase_window_bacc | 0.782 | 0.797 | -0.015 [-0.024, -0.008] |
| z3 - main_s012 @ z4_min3 | droplet average | seed recall | 0.547 | 0.412 | +0.135 [+0.122, +0.148] |
| z3 - main_s012 @ z4_min3 | droplet average | seed precision | 0.719 | 0.867 | -0.147 [-0.158, -0.138] |
| z3 - main_s012 @ z4_min3 | droplet average | seeds per droplet | 394.102 | 191.647 | +202.454 [+185.831, +217.895] |
| z3 - main_s012 @ z4_min3 | droplet average | region IoU (window) | 0.243 | 0.257 | -0.014 [-0.017, -0.011] |
| z3 - main_s012 @ z4_min3 | droplet average | region IoU (full) | 0.214 | 0.224 | -0.010 [-0.013, -0.007] |
| z3 - main_s012 @ z4_min3 | droplet average | phase bacc (window) | 0.802 | 0.796 | +0.006 [-0.006, +0.023] |
| z3 - main_s012 @ z4_min3 | pooled | recall | 0.528 | 0.403 | +0.125 [+0.114, +0.136] |
| z3 - main_s012 @ z4_min3 | pooled | precision | 0.718 | 0.889 | -0.172 [-0.188, -0.157] |
| z3 - main_s012 @ z4_min3 | pooled | iou_window | 0.262 | 0.276 | -0.014 [-0.017, -0.012] |
| z3 - main_s012 @ z4_min3 | pooled | iou_full | 0.231 | 0.241 | -0.011 [-0.013, -0.008] |
| z3 - main_s012 @ z4_min3 | pooled | coverage | 0.237 | 0.187 | +0.050 [+0.046, +0.053] |
| z3 - main_s012 @ z4_min3 | pooled | phase_window_bacc | 0.800 | 0.797 | +0.003 [-0.011, +0.022] |
| z3 - main_s012 @ z3_min3 | droplet average | seed recall | 0.356 | 0.209 | +0.147 [+0.134, +0.159] |
| z3 - main_s012 @ z3_min3 | droplet average | seed precision | 0.929 | 0.969 | -0.040 [-0.044, -0.036] |
| z3 - main_s012 @ z3_min3 | droplet average | seeds per droplet | 394.102 | 191.647 | +202.454 [+185.831, +217.895] |
| z3 - main_s012 @ z3_min3 | droplet average | region IoU (window) | 0.215 | 0.227 | -0.012 [-0.015, -0.009] |
| z3 - main_s012 @ z3_min3 | droplet average | region IoU (full) | 0.187 | 0.193 | -0.006 [-0.009, -0.003] |
| z3 - main_s012 @ z3_min3 | droplet average | phase bacc (window) | 0.748 | 0.769 | -0.020 [-0.034, -0.004] |
| z3 - main_s012 @ z3_min3 | pooled | recall | 0.359 | 0.215 | +0.144 [+0.134, +0.154] |
| z3 - main_s012 @ z3_min3 | pooled | precision | 0.929 | 0.976 | -0.047 [-0.053, -0.042] |
| z3 - main_s012 @ z3_min3 | pooled | iou_window | 0.226 | 0.242 | -0.016 [-0.019, -0.013] |
| z3 - main_s012 @ z3_min3 | pooled | iou_full | 0.198 | 0.207 | -0.009 [-0.012, -0.006] |
| z3 - main_s012 @ z3_min3 | pooled | coverage | 0.123 | 0.081 | +0.042 [+0.039, +0.045] |
| z3 - main_s012 @ z3_min3 | pooled | phase_window_bacc | 0.747 | 0.771 | -0.024 [-0.040, -0.006] |
| z5 - main_s012 @ z4_min3 | droplet average | seed recall | 0.366 | 0.412 | -0.046 [-0.052, -0.040] |
| z5 - main_s012 @ z4_min3 | droplet average | seed precision | 0.912 | 0.867 | +0.045 [+0.040, +0.052] |
| z5 - main_s012 @ z4_min3 | droplet average | seeds per droplet | 151.225 | 191.647 | -40.422 [-45.371, -35.794] |
| z5 - main_s012 @ z4_min3 | droplet average | region IoU (window) | 0.250 | 0.257 | -0.007 [-0.009, -0.004] |
| z5 - main_s012 @ z4_min3 | droplet average | region IoU (full) | 0.217 | 0.224 | -0.007 [-0.009, -0.004] |
| z5 - main_s012 @ z4_min3 | droplet average | phase bacc (window) | 0.775 | 0.796 | -0.021 [-0.036, -0.011] |
| z5 - main_s012 @ z4_min3 | pooled | recall | 0.354 | 0.403 | -0.049 [-0.055, -0.043] |
| z5 - main_s012 @ z4_min3 | pooled | precision | 0.935 | 0.889 | +0.046 [+0.041, +0.051] |
| z5 - main_s012 @ z4_min3 | pooled | iou_window | 0.267 | 0.276 | -0.009 [-0.011, -0.007] |
| z5 - main_s012 @ z4_min3 | pooled | iou_full | 0.231 | 0.241 | -0.010 [-0.012, -0.008] |
| z5 - main_s012 @ z4_min3 | pooled | coverage | 0.153 | 0.187 | -0.034 [-0.038, -0.031] |
| z5 - main_s012 @ z4_min3 | pooled | phase_window_bacc | 0.780 | 0.797 | -0.017 [-0.028, -0.008] |
| z5 - main_s012 @ z5_min3 | droplet average | seed recall | 0.568 | 0.607 | -0.039 [-0.046, -0.032] |
| z5 - main_s012 @ z5_min3 | droplet average | seed precision | 0.818 | 0.739 | +0.079 [+0.070, +0.088] |
| z5 - main_s012 @ z5_min3 | droplet average | seeds per droplet | 151.225 | 191.647 | -40.422 [-45.371, -35.794] |
| z5 - main_s012 @ z5_min3 | droplet average | region IoU (window) | 0.272 | 0.275 | -0.004 [-0.006, -0.001] |
| z5 - main_s012 @ z5_min3 | droplet average | region IoU (full) | 0.242 | 0.245 | -0.003 [-0.006, -0.001] |
| z5 - main_s012 @ z5_min3 | droplet average | phase bacc (window) | 0.795 | 0.822 | -0.027 [-0.044, -0.014] |
| z5 - main_s012 @ z5_min3 | pooled | recall | 0.551 | 0.593 | -0.042 [-0.049, -0.035] |
| z5 - main_s012 @ z5_min3 | pooled | precision | 0.857 | 0.773 | +0.084 [+0.076, +0.093] |
| z5 - main_s012 @ z5_min3 | pooled | iou_window | 0.291 | 0.295 | -0.004 [-0.006, -0.002] |
| z5 - main_s012 @ z5_min3 | pooled | iou_full | 0.257 | 0.262 | -0.004 [-0.006, -0.002] |
| z5 - main_s012 @ z5_min3 | pooled | coverage | 0.271 | 0.316 | -0.045 [-0.049, -0.041] |
| z5 - main_s012 @ z5_min3 | pooled | phase_window_bacc | 0.798 | 0.821 | -0.023 [-0.036, -0.012] |

Differences by stratum, pooled seed recall:

| comparison | area 3-4 | area 5-9 | area 10-19 | area 20-49 | area >=50 | gypsum | halite | other | unlabelled |
|---|---|---|---|---|---|---|---|---|---|
| r6 - main_s012 @ z4_min3 | +0.131 [+0.119, +0.143] | +0.158 [+0.145, +0.173] | +0.142 [+0.124, +0.161] | +0.038 [+0.029, +0.047] | +0.003 [+0.002, +0.005] | +0.103 [+0.085, +0.126] | +0.120 [+0.105, +0.138] | +0.129 [+0.114, +0.146] | +0.131 [+0.119, +0.143] |
| r15 - main_s012 @ z4_min3 | -0.024 [-0.028, -0.021] | -0.033 [-0.038, -0.029] | -0.038 [-0.046, -0.032] | -0.011 [-0.014, -0.008] | -0.001 [-0.002, -0.000] | -0.023 [-0.027, -0.019] | -0.029 [-0.034, -0.026] | -0.029 [-0.038, -0.022] | -0.024 [-0.028, -0.021] |
| r20 - main_s012 @ z4_min3 | -0.034 [-0.038, -0.030] | -0.046 [-0.052, -0.041] | -0.059 [-0.068, -0.049] | -0.018 [-0.022, -0.013] | -0.001 [-0.002, -0.001] | -0.030 [-0.035, -0.025] | -0.044 [-0.048, -0.039] | -0.045 [-0.057, -0.035] | -0.034 [-0.038, -0.030] |
| z3 - main_s012 @ z4_min3 | +0.142 [+0.131, +0.154] | +0.162 [+0.149, +0.176] | +0.134 [+0.116, +0.152] | +0.033 [+0.024, +0.041] | +0.002 [+0.001, +0.004] | +0.101 [+0.081, +0.124] | +0.104 [+0.089, +0.121] | +0.146 [+0.131, +0.163] | +0.142 [+0.131, +0.154] |
| z3 - main_s012 @ z3_min3 | +0.121 [+0.112, +0.131] | +0.162 [+0.151, +0.175] | +0.201 [+0.186, +0.218] | +0.124 [+0.105, +0.143] | +0.011 [+0.007, +0.016] | +0.178 [+0.152, +0.206] | +0.173 [+0.154, +0.193] | +0.139 [+0.129, +0.150] | +0.121 [+0.112, +0.131] |
| z5 - main_s012 @ z4_min3 | -0.046 [-0.052, -0.040] | -0.063 [-0.071, -0.055] | -0.069 [-0.080, -0.057] | -0.022 [-0.028, -0.016] | -0.003 [-0.005, -0.002] | -0.046 [-0.055, -0.036] | -0.061 [-0.070, -0.053] | -0.045 [-0.056, -0.034] | -0.046 [-0.052, -0.040] |
| z5 - main_s012 @ z5_min3 | -0.056 [-0.065, -0.049] | -0.062 [-0.071, -0.053] | -0.041 [-0.052, -0.029] | -0.008 [-0.011, -0.005] | -0.001 [-0.002, -0.000] | -0.027 [-0.035, -0.019] | -0.039 [-0.046, -0.031] | -0.056 [-0.075, -0.036] | -0.056 [-0.065, -0.049] |

Differences by stratum, pooled region IoU (window):

| comparison | area 3-4 | area 5-9 | area 10-19 | area 20-49 | area >=50 | gypsum | halite | other | unlabelled |
|---|---|---|---|---|---|---|---|---|---|
| r6 - main_s012 @ z4_min3 | -0.034 [-0.039, -0.027] | -0.044 [-0.049, -0.038] | -0.020 [-0.025, -0.014] | +0.037 [+0.030, +0.044] | +0.150 [+0.143, +0.158] | +0.092 [+0.079, +0.106] | +0.041 [+0.032, +0.051] | -0.023 [-0.031, -0.017] | -0.034 [-0.039, -0.027] |
| r15 - main_s012 @ z4_min3 | +0.001 [-0.001, +0.004] | -0.000 [-0.003, +0.002] | -0.018 [-0.021, -0.014] | -0.048 [-0.053, -0.042] | -0.074 [-0.079, -0.069] | -0.067 [-0.074, -0.060] | -0.029 [-0.032, -0.026] | -0.006 [-0.011, -0.002] | +0.001 [-0.001, +0.004] |
| r20 - main_s012 @ z4_min3 | +0.002 [-0.001, +0.005] | -0.003 [-0.006, -0.000] | -0.037 [-0.042, -0.032] | -0.094 [-0.102, -0.086] | -0.111 [-0.117, -0.105] | -0.109 [-0.118, -0.099] | -0.052 [-0.056, -0.048] | -0.017 [-0.023, -0.011] | +0.002 [-0.001, +0.005] |
| z3 - main_s012 @ z4_min3 | -0.032 [-0.037, -0.026] | -0.041 [-0.045, -0.036] | -0.025 [-0.030, -0.021] | -0.009 [-0.013, -0.005] | -0.002 [-0.004, +0.000] | -0.012 [-0.015, -0.009] | -0.005 [-0.009, -0.002] | -0.022 [-0.031, -0.015] | -0.032 [-0.037, -0.026] |
| z3 - main_s012 @ z3_min3 | -0.033 [-0.039, -0.027] | -0.053 [-0.060, -0.047] | -0.046 [-0.051, -0.040] | -0.020 [-0.025, -0.014] | +0.001 [-0.001, +0.003] | -0.010 [-0.015, -0.006] | -0.004 [-0.008, -0.000] | -0.030 [-0.037, -0.023] | -0.033 [-0.039, -0.027] |
| z5 - main_s012 @ z4_min3 | +0.012 [+0.008, +0.017] | +0.013 [+0.009, +0.018] | -0.004 [-0.008, -0.000] | -0.016 [-0.020, -0.013] | -0.011 [-0.013, -0.008] | -0.010 [-0.013, -0.007] | -0.015 [-0.018, -0.012] | +0.000 [-0.005, +0.006] | +0.012 [+0.008, +0.017] |
| z5 - main_s012 @ z5_min3 | +0.013 [+0.009, +0.017] | +0.009 [+0.005, +0.013] | -0.004 [-0.008, -0.000] | -0.008 [-0.012, -0.005] | -0.007 [-0.010, -0.004] | -0.003 [-0.006, -0.001] | -0.010 [-0.013, -0.007] | -0.003 [-0.011, +0.005] | +0.013 [+0.009, +0.017] |

Intervals are not corrected for multiple comparisons. All of this is a secondary analysis.
