# D11 crystal localisation (protocol revision 13)

Reference: AI-assisted annotation reviewed by one author (not an independent manual annotation). Every outline of at least 20 px equivalent diameter anywhere in the window counts; precision is computed over the whole window.

First review of the AI pre-annotation (20 windows): 231 outlines preloaded, removed 0, added 17 (10 of at least 20 px), re-tagged 0.

Second review, after the second AI pass (20 windows): 730 outlines preloaded, removed 2, added 0 (0 of at least 20 px), re-tagged 0. 480 outlines added by the second AI pass were kept.

Windows opened in the second review: 20 of 20.

Certain large particles (>= 40 px) in the 16 main windows: 75 (protocol minimum 60).

## main windows, certain particles

Reference particles: all 415, large 75, medium 340, gypsum 202, halite 139, other 74

| metric | model (5 seeds) | EDS z=3 | EDS z=4 | EDS z=5 |
|---|---|---|---|---|
| detection, all | 0.614 [0.530, 0.814] | 0.549 [0.382, 0.906] | 0.405 [0.225, 0.835] | 0.313 [0.146, 0.722] |
| detection, large | 0.472 [0.297, 0.718] | 0.707 [0.506, 0.961] | 0.533 [0.324, 0.800] | 0.373 [0.221, 0.600] |
| detection, medium | 0.645 [0.566, 0.883] | 0.515 [0.358, 0.901] | 0.376 [0.198, 0.862] | 0.300 [0.127, 0.805] |
| detection, gypsum | 0.655 [0.533, 1.000] | 0.609 [0.442, 1.000] | 0.391 [0.183, 1.000] | 0.282 [0.076, 0.966] |
| detection, halite | 0.695 [0.552, 0.859] | 0.705 [0.478, 0.951] | 0.619 [0.409, 0.864] | 0.511 [0.326, 0.750] |
| detection, other | 0.349 [0.126, 0.436] | 0.095 [0.033, 0.350] | 0.041 [0.000, 0.250] | 0.027 [0.000, 0.125] |
| detection, large gypsum | 0.655 [0.218, 1.000] | 0.828 [0.545, 1.000] | 0.586 [0.182, 1.000] | 0.517 [0.167, 1.000] |
| detection, large halite | 0.448 [0.267, 0.737] | 0.879 [0.737, 0.976] | 0.697 [0.500, 0.826] | 0.394 [0.217, 0.640] |
| detection, large other | 0.123 [0.114, 0.133] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] |
| precision | 0.916 [0.823, 0.997] | 0.598 [0.474, 0.742] | 0.868 [0.768, 0.962] | 0.881 [0.778, 0.963] |
| matched at IoU 0.3, all | 0.425 [0.352, 0.628] | 0.342 [0.235, 0.594] | 0.229 [0.117, 0.491] | 0.188 [0.097, 0.414] |
| matched at IoU 0.3, large | 0.213 [0.128, 0.343] | 0.547 [0.349, 0.804] | 0.347 [0.219, 0.532] | 0.267 [0.146, 0.431] |
| mean IoU of matched pairs, all | 0.446 [0.410, 0.511] | 0.488 [0.448, 0.533] | 0.489 [0.457, 0.516] | 0.485 [0.460, 0.515] |
| mean IoU of matched pairs, large | 0.480 [0.425, 0.559] | 0.512 [0.446, 0.577] | 0.487 [0.423, 0.533] | 0.457 [0.404, 0.531] |

## main windows, including uncertain

Reference particles: all 578, large 82, medium 496, gypsum 216, halite 188, other 174

| metric | model (5 seeds) | EDS z=3 | EDS z=4 | EDS z=5 |
|---|---|---|---|---|
| detection, all | 0.488 [0.408, 0.554] | 0.450 [0.353, 0.614] | 0.330 [0.212, 0.523] | 0.258 [0.142, 0.442] |
| detection, large | 0.432 [0.274, 0.656] | 0.671 [0.479, 0.911] | 0.500 [0.303, 0.739] | 0.354 [0.215, 0.554] |
| detection, medium | 0.497 [0.397, 0.560] | 0.413 [0.323, 0.561] | 0.302 [0.189, 0.493] | 0.242 [0.125, 0.443] |
| detection, gypsum | 0.642 [0.525, 0.918] | 0.606 [0.444, 0.954] | 0.398 [0.182, 0.939] | 0.296 [0.083, 0.890] |
| detection, halite | 0.587 [0.451, 0.694] | 0.644 [0.462, 0.839] | 0.543 [0.374, 0.723] | 0.441 [0.292, 0.605] |
| detection, other | 0.190 [0.048, 0.327] | 0.046 [0.014, 0.079] | 0.017 [0.000, 0.046] | 0.011 [0.000, 0.026] |
| detection, large gypsum | 0.655 [0.218, 1.000] | 0.828 [0.545, 1.000] | 0.586 [0.182, 1.000] | 0.517 [0.182, 1.000] |
| detection, large halite | 0.389 [0.254, 0.609] | 0.816 [0.650, 0.927] | 0.632 [0.438, 0.743] | 0.368 [0.222, 0.556] |
| detection, large other | 0.107 [0.000, 0.131] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] |
| precision | 0.920 [0.833, 0.998] | 0.622 [0.505, 0.747] | 0.878 [0.783, 0.958] | 0.887 [0.780, 0.962] |
| matched at IoU 0.3, all | 0.341 [0.281, 0.411] | 0.279 [0.209, 0.412] | 0.187 [0.109, 0.318] | 0.152 [0.087, 0.261] |
| matched at IoU 0.3, large | 0.195 [0.123, 0.296] | 0.500 [0.325, 0.746] | 0.317 [0.200, 0.493] | 0.244 [0.136, 0.400] |
| mean IoU of matched pairs, all | 0.443 [0.409, 0.496] | 0.482 [0.445, 0.520] | 0.487 [0.456, 0.511] | 0.479 [0.456, 0.504] |
| mean IoU of matched pairs, large | 0.480 [0.424, 0.565] | 0.512 [0.447, 0.576] | 0.487 [0.425, 0.534] | 0.457 [0.403, 0.522] |

## supplementary windows, certain particles

Reference particles: all 73, large 16, medium 57, gypsum 32, halite 16, other 25

| metric | model (5 seeds) | EDS z=3 | EDS z=4 | EDS z=5 |
|---|---|---|---|---|
| detection, all | 0.674 [0.100, 0.797] | 0.630 [0.000, 0.789] | 0.548 [0.000, 0.671] | 0.384 [0.000, 0.474] |
| detection, large | 0.863 [0.000, 0.920] | 0.875 [0.000, 0.933] | 0.812 [0.000, 0.867] | 0.625 [0.000, 0.667] |
| detection, medium | 0.621 [0.120, 0.800] | 0.561 [0.000, 0.800] | 0.474 [0.000, 0.680] | 0.316 [0.000, 0.480] |
| detection, gypsum | 0.856 [0.856, 0.856] | 0.781 [0.781, 0.781] | 0.719 [0.719, 0.719] | 0.500 [0.500, 0.500] |
| detection, halite | 0.725 [0.000, 0.917] | 0.812 [0.000, 1.000] | 0.750 [0.000, 1.000] | 0.500 [0.000, 0.667] |
| detection, other | 0.408 [0.000, 0.711] | 0.320 [0.000, 0.632] | 0.200 [0.000, 0.395] | 0.160 [0.000, 0.316] |
| detection, large gypsum | 0.920 [0.920, 0.920] | 0.933 [0.933, 0.933] | 0.867 [0.867, 0.867] | 0.667 [0.667, 0.667] |
| detection, large halite | nan [nan, nan] | nan [nan, nan] | nan [nan, nan] | nan [nan, nan] |
| detection, large other | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] |
| precision | 0.994 [0.950, 1.000] | 0.574 [0.000, 0.945] | 0.862 [0.692, 1.000] | 0.947 [0.800, 1.000] |
| matched at IoU 0.3, all | 0.488 [0.000, 0.703] | 0.534 [0.000, 0.600] | 0.397 [0.000, 0.474] | 0.288 [0.000, 0.322] |
| matched at IoU 0.3, large | 0.375 [0.000, 0.400] | 0.750 [0.000, 0.800] | 0.625 [0.000, 0.667] | 0.438 [0.000, 0.467] |
| mean IoU of matched pairs, all | 0.416 [0.390, 0.443] | 0.520 [0.461, 0.557] | 0.483 [0.420, 0.528] | 0.420 [0.381, 0.444] |
| mean IoU of matched pairs, large | 0.433 [0.433, 0.433] | 0.618 [0.618, 0.618] | 0.523 [0.523, 0.523] | 0.458 [0.458, 0.458] |

Values are pooled over the windows (model: mean over the five seeds); brackets are 95 % intervals from a bootstrap of the windows (1000 resamples, seed 20261128). Windows are few and the intervals wide; no correction for multiple comparisons.
Precision includes regions cut by the window border (centroid inside the window): model, summed over seeds, 93 of 1179 regions; for 0 of them the verdict would differ if only the part inside the window were counted. EDS z=3: 29 of 330, 0 would differ. EDS z=4: 14 of 188, 1 would differ. EDS z=5: 12 of 155, 2 would differ.
