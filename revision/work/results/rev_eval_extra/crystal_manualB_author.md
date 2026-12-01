# Crystal detection on the reserve windows of the author's check, set "author"

Input file: b_author.json, sha256 e8e12c6c599cf6238836efe487d933cac7eb3024d7a58027d535de71999a7e0d.

Procedure recorded in the file: author-click-sam-outline. Content recorded in the file: the author's click exports merged; every window as exported, including its "done" flag.

Reference: particles identified by one author by clicking; outlines drawn by Segment Anything from these clicks (source "click") or drawn by the author in the click page (source "hand"), accepted by the author. Windows: B01, B02, B03, B05, B09, B10, B11, B12, B13. Only outlines of at least 40 px equivalent diameter are used. Precision is not defined (smaller particles were not outlined completely). So few windows allow no interval worth quoting; none is given.

Outlines below 40 px, not used: B01 8, B02 17, B03 0, B05 13, B09 6, B10 16, B11 3, B12 0, B13 3.

Windows NOT marked as finished: B03.

## certain particles

Reference particles: all 26, large 26, gypsum 12, halite 7, other 7

| window | particles | metric | model (5 seeds) | EDS z=3 | EDS z=4 | EDS z=5 |
|---|---|---|---|---|---|---|
| all windows | 26 | detection, large | 0.654 (17.0/26) | 0.731 (19/26) | 0.731 (19/26) | 0.577 (15/26) |
| all windows | 26 | detection, large gypsum | 0.983 (11.8/12) | 1.000 (12/12) | 1.000 (12/12) | 0.917 (11/12) |
| all windows | 26 | detection, large halite | 0.743 (5.2/7) | 1.000 (7/7) | 1.000 (7/7) | 0.571 (4/7) |
| all windows | 26 | detection, large other | 0.000 (0.0/7) | 0.000 (0/7) | 0.000 (0/7) | 0.000 (0/7) |
| all windows | 26 | matched at IoU 0.3, large | 0.300 (7.8/26) | 0.654 (17/26) | 0.538 (14/26) | 0.462 (12/26) |
| all windows | 26 | mean IoU of matched pairs, large | 0.518 | 0.551 | 0.547 | 0.542 |
| B01 | 4 | detection, large | 0.800 (3.2/4) | 1.000 (4/4) | 1.000 (4/4) | 0.500 (2/4) |
| B01 | 4 | detection, large gypsum | 1.000 (1.0/1) | 1.000 (1/1) | 1.000 (1/1) | 1.000 (1/1) |
| B01 | 4 | detection, large halite | 0.733 (2.2/3) | 1.000 (3/3) | 1.000 (3/3) | 0.333 (1/3) |
| B01 | 4 | detection, large other | n/a (0) | n/a (0) | n/a (0) | n/a (0) |
| B01 | 4 | matched at IoU 0.3, large | 0.050 (0.2/4) | 0.750 (3/4) | 0.750 (3/4) | 0.500 (2/4) |
| B01 | 4 | mean IoU of matched pairs, large | n/a | 0.573 | 0.468 | 0.497 |
| B02 | 4 | detection, large | 1.000 (4.0/4) | 1.000 (4/4) | 1.000 (4/4) | 1.000 (4/4) |
| B02 | 4 | detection, large gypsum | 1.000 (3.0/3) | 1.000 (3/3) | 1.000 (3/3) | 1.000 (3/3) |
| B02 | 4 | detection, large halite | 1.000 (1.0/1) | 1.000 (1/1) | 1.000 (1/1) | 1.000 (1/1) |
| B02 | 4 | detection, large other | n/a (0) | n/a (0) | n/a (0) | n/a (0) |
| B02 | 4 | matched at IoU 0.3, large | 0.900 (3.6/4) | 0.750 (3/4) | 1.000 (4/4) | 1.000 (4/4) |
| B02 | 4 | mean IoU of matched pairs, large | 0.498 | 0.570 | 0.605 | 0.552 |
| B03 | 0 | detection, large | n/a (0) | n/a (0) | n/a (0) | n/a (0) |
| B03 | 0 | detection, large gypsum | n/a (0) | n/a (0) | n/a (0) | n/a (0) |
| B03 | 0 | detection, large halite | n/a (0) | n/a (0) | n/a (0) | n/a (0) |
| B03 | 0 | detection, large other | n/a (0) | n/a (0) | n/a (0) | n/a (0) |
| B03 | 0 | matched at IoU 0.3, large | n/a (0) | n/a (0) | n/a (0) | n/a (0) |
| B03 | 0 | mean IoU of matched pairs, large | n/a (0) | n/a (0) | n/a (0) | n/a (0) |
| B05 | 1 | detection, large | 1.000 (1.0/1) | 1.000 (1/1) | 1.000 (1/1) | 1.000 (1/1) |
| B05 | 1 | detection, large gypsum | n/a (0) | n/a (0) | n/a (0) | n/a (0) |
| B05 | 1 | detection, large halite | 1.000 (1.0/1) | 1.000 (1/1) | 1.000 (1/1) | 1.000 (1/1) |
| B05 | 1 | detection, large other | n/a (0) | n/a (0) | n/a (0) | n/a (0) |
| B05 | 1 | matched at IoU 0.3, large | 0.800 (0.8/1) | 1.000 (1/1) | 1.000 (1/1) | 1.000 (1/1) |
| B05 | 1 | mean IoU of matched pairs, large | n/a | 0.774 | 0.729 | 0.728 |
| B09 | 1 | detection, large | 1.000 (1.0/1) | 1.000 (1/1) | 1.000 (1/1) | 1.000 (1/1) |
| B09 | 1 | detection, large gypsum | 1.000 (1.0/1) | 1.000 (1/1) | 1.000 (1/1) | 1.000 (1/1) |
| B09 | 1 | detection, large halite | n/a (0) | n/a (0) | n/a (0) | n/a (0) |
| B09 | 1 | detection, large other | n/a (0) | n/a (0) | n/a (0) | n/a (0) |
| B09 | 1 | matched at IoU 0.3, large | 0.000 (0.0/1) | 1.000 (1/1) | 1.000 (1/1) | 1.000 (1/1) |
| B09 | 1 | mean IoU of matched pairs, large | n/a (0) | 0.415 | 0.703 | 0.697 |
| B10 | 3 | detection, large | 0.000 (0.0/3) | 0.000 (0/3) | 0.000 (0/3) | 0.000 (0/3) |
| B10 | 3 | detection, large gypsum | n/a (0) | n/a (0) | n/a (0) | n/a (0) |
| B10 | 3 | detection, large halite | n/a (0) | n/a (0) | n/a (0) | n/a (0) |
| B10 | 3 | detection, large other | 0.000 (0.0/3) | 0.000 (0/3) | 0.000 (0/3) | 0.000 (0/3) |
| B10 | 3 | matched at IoU 0.3, large | 0.000 (0.0/3) | 0.000 (0/3) | 0.000 (0/3) | 0.000 (0/3) |
| B10 | 3 | mean IoU of matched pairs, large | n/a (0) | n/a (0) | n/a (0) | n/a (0) |
| B11 | 4 | detection, large | 1.000 (4.0/4) | 1.000 (4/4) | 1.000 (4/4) | 0.750 (3/4) |
| B11 | 4 | detection, large gypsum | 1.000 (3.0/3) | 1.000 (3/3) | 1.000 (3/3) | 0.667 (2/3) |
| B11 | 4 | detection, large halite | 1.000 (1.0/1) | 1.000 (1/1) | 1.000 (1/1) | 1.000 (1/1) |
| B11 | 4 | detection, large other | n/a (0) | n/a (0) | n/a (0) | n/a (0) |
| B11 | 4 | matched at IoU 0.3, large | 0.800 (3.2/4) | 1.000 (4/4) | 1.000 (4/4) | 0.750 (3/4) |
| B11 | 4 | mean IoU of matched pairs, large | 0.589 | 0.530 | 0.460 | 0.459 |
| B12 | 3 | detection, large | 0.000 (0.0/3) | 0.000 (0/3) | 0.000 (0/3) | 0.000 (0/3) |
| B12 | 3 | detection, large gypsum | n/a (0) | n/a (0) | n/a (0) | n/a (0) |
| B12 | 3 | detection, large halite | n/a (0) | n/a (0) | n/a (0) | n/a (0) |
| B12 | 3 | detection, large other | 0.000 (0.0/3) | 0.000 (0/3) | 0.000 (0/3) | 0.000 (0/3) |
| B12 | 3 | matched at IoU 0.3, large | 0.000 (0.0/3) | 0.000 (0/3) | 0.000 (0/3) | 0.000 (0/3) |
| B12 | 3 | mean IoU of matched pairs, large | n/a (0) | n/a (0) | n/a (0) | n/a (0) |
| B13 | 6 | detection, large | 0.633 (3.8/6) | 0.833 (5/6) | 0.833 (5/6) | 0.667 (4/6) |
| B13 | 6 | detection, large gypsum | 0.950 (3.8/4) | 1.000 (4/4) | 1.000 (4/4) | 1.000 (4/4) |
| B13 | 6 | detection, large halite | 0.000 (0.0/1) | 1.000 (1/1) | 1.000 (1/1) | 0.000 (0/1) |
| B13 | 6 | detection, large other | 0.000 (0.0/1) | 0.000 (0/1) | 0.000 (0/1) | 0.000 (0/1) |
| B13 | 6 | matched at IoU 0.3, large | 0.000 (0.0/6) | 0.833 (5/6) | 0.167 (1/6) | 0.167 (1/6) |
| B13 | 6 | mean IoU of matched pairs, large | n/a (0) | 0.525 | 0.568 | 0.501 |

## including uncertain

Reference particles: all 26, large 26, gypsum 12, halite 7, other 7

| window | particles | metric | model (5 seeds) | EDS z=3 | EDS z=4 | EDS z=5 |
|---|---|---|---|---|---|---|
| all windows | 26 | detection, large | 0.654 (17.0/26) | 0.731 (19/26) | 0.731 (19/26) | 0.577 (15/26) |
| all windows | 26 | detection, large gypsum | 0.983 (11.8/12) | 1.000 (12/12) | 1.000 (12/12) | 0.917 (11/12) |
| all windows | 26 | detection, large halite | 0.743 (5.2/7) | 1.000 (7/7) | 1.000 (7/7) | 0.571 (4/7) |
| all windows | 26 | detection, large other | 0.000 (0.0/7) | 0.000 (0/7) | 0.000 (0/7) | 0.000 (0/7) |
| all windows | 26 | matched at IoU 0.3, large | 0.300 (7.8/26) | 0.654 (17/26) | 0.538 (14/26) | 0.462 (12/26) |
| all windows | 26 | mean IoU of matched pairs, large | 0.518 | 0.551 | 0.547 | 0.542 |
| B01 | 4 | detection, large | 0.800 (3.2/4) | 1.000 (4/4) | 1.000 (4/4) | 0.500 (2/4) |
| B01 | 4 | detection, large gypsum | 1.000 (1.0/1) | 1.000 (1/1) | 1.000 (1/1) | 1.000 (1/1) |
| B01 | 4 | detection, large halite | 0.733 (2.2/3) | 1.000 (3/3) | 1.000 (3/3) | 0.333 (1/3) |
| B01 | 4 | detection, large other | n/a (0) | n/a (0) | n/a (0) | n/a (0) |
| B01 | 4 | matched at IoU 0.3, large | 0.050 (0.2/4) | 0.750 (3/4) | 0.750 (3/4) | 0.500 (2/4) |
| B01 | 4 | mean IoU of matched pairs, large | n/a | 0.573 | 0.468 | 0.497 |
| B02 | 4 | detection, large | 1.000 (4.0/4) | 1.000 (4/4) | 1.000 (4/4) | 1.000 (4/4) |
| B02 | 4 | detection, large gypsum | 1.000 (3.0/3) | 1.000 (3/3) | 1.000 (3/3) | 1.000 (3/3) |
| B02 | 4 | detection, large halite | 1.000 (1.0/1) | 1.000 (1/1) | 1.000 (1/1) | 1.000 (1/1) |
| B02 | 4 | detection, large other | n/a (0) | n/a (0) | n/a (0) | n/a (0) |
| B02 | 4 | matched at IoU 0.3, large | 0.900 (3.6/4) | 0.750 (3/4) | 1.000 (4/4) | 1.000 (4/4) |
| B02 | 4 | mean IoU of matched pairs, large | 0.498 | 0.570 | 0.605 | 0.552 |
| B03 | 0 | detection, large | n/a (0) | n/a (0) | n/a (0) | n/a (0) |
| B03 | 0 | detection, large gypsum | n/a (0) | n/a (0) | n/a (0) | n/a (0) |
| B03 | 0 | detection, large halite | n/a (0) | n/a (0) | n/a (0) | n/a (0) |
| B03 | 0 | detection, large other | n/a (0) | n/a (0) | n/a (0) | n/a (0) |
| B03 | 0 | matched at IoU 0.3, large | n/a (0) | n/a (0) | n/a (0) | n/a (0) |
| B03 | 0 | mean IoU of matched pairs, large | n/a (0) | n/a (0) | n/a (0) | n/a (0) |
| B05 | 1 | detection, large | 1.000 (1.0/1) | 1.000 (1/1) | 1.000 (1/1) | 1.000 (1/1) |
| B05 | 1 | detection, large gypsum | n/a (0) | n/a (0) | n/a (0) | n/a (0) |
| B05 | 1 | detection, large halite | 1.000 (1.0/1) | 1.000 (1/1) | 1.000 (1/1) | 1.000 (1/1) |
| B05 | 1 | detection, large other | n/a (0) | n/a (0) | n/a (0) | n/a (0) |
| B05 | 1 | matched at IoU 0.3, large | 0.800 (0.8/1) | 1.000 (1/1) | 1.000 (1/1) | 1.000 (1/1) |
| B05 | 1 | mean IoU of matched pairs, large | n/a | 0.774 | 0.729 | 0.728 |
| B09 | 1 | detection, large | 1.000 (1.0/1) | 1.000 (1/1) | 1.000 (1/1) | 1.000 (1/1) |
| B09 | 1 | detection, large gypsum | 1.000 (1.0/1) | 1.000 (1/1) | 1.000 (1/1) | 1.000 (1/1) |
| B09 | 1 | detection, large halite | n/a (0) | n/a (0) | n/a (0) | n/a (0) |
| B09 | 1 | detection, large other | n/a (0) | n/a (0) | n/a (0) | n/a (0) |
| B09 | 1 | matched at IoU 0.3, large | 0.000 (0.0/1) | 1.000 (1/1) | 1.000 (1/1) | 1.000 (1/1) |
| B09 | 1 | mean IoU of matched pairs, large | n/a (0) | 0.415 | 0.703 | 0.697 |
| B10 | 3 | detection, large | 0.000 (0.0/3) | 0.000 (0/3) | 0.000 (0/3) | 0.000 (0/3) |
| B10 | 3 | detection, large gypsum | n/a (0) | n/a (0) | n/a (0) | n/a (0) |
| B10 | 3 | detection, large halite | n/a (0) | n/a (0) | n/a (0) | n/a (0) |
| B10 | 3 | detection, large other | 0.000 (0.0/3) | 0.000 (0/3) | 0.000 (0/3) | 0.000 (0/3) |
| B10 | 3 | matched at IoU 0.3, large | 0.000 (0.0/3) | 0.000 (0/3) | 0.000 (0/3) | 0.000 (0/3) |
| B10 | 3 | mean IoU of matched pairs, large | n/a (0) | n/a (0) | n/a (0) | n/a (0) |
| B11 | 4 | detection, large | 1.000 (4.0/4) | 1.000 (4/4) | 1.000 (4/4) | 0.750 (3/4) |
| B11 | 4 | detection, large gypsum | 1.000 (3.0/3) | 1.000 (3/3) | 1.000 (3/3) | 0.667 (2/3) |
| B11 | 4 | detection, large halite | 1.000 (1.0/1) | 1.000 (1/1) | 1.000 (1/1) | 1.000 (1/1) |
| B11 | 4 | detection, large other | n/a (0) | n/a (0) | n/a (0) | n/a (0) |
| B11 | 4 | matched at IoU 0.3, large | 0.800 (3.2/4) | 1.000 (4/4) | 1.000 (4/4) | 0.750 (3/4) |
| B11 | 4 | mean IoU of matched pairs, large | 0.589 | 0.530 | 0.460 | 0.459 |
| B12 | 3 | detection, large | 0.000 (0.0/3) | 0.000 (0/3) | 0.000 (0/3) | 0.000 (0/3) |
| B12 | 3 | detection, large gypsum | n/a (0) | n/a (0) | n/a (0) | n/a (0) |
| B12 | 3 | detection, large halite | n/a (0) | n/a (0) | n/a (0) | n/a (0) |
| B12 | 3 | detection, large other | 0.000 (0.0/3) | 0.000 (0/3) | 0.000 (0/3) | 0.000 (0/3) |
| B12 | 3 | matched at IoU 0.3, large | 0.000 (0.0/3) | 0.000 (0/3) | 0.000 (0/3) | 0.000 (0/3) |
| B12 | 3 | mean IoU of matched pairs, large | n/a (0) | n/a (0) | n/a (0) | n/a (0) |
| B13 | 6 | detection, large | 0.633 (3.8/6) | 0.833 (5/6) | 0.833 (5/6) | 0.667 (4/6) |
| B13 | 6 | detection, large gypsum | 0.950 (3.8/4) | 1.000 (4/4) | 1.000 (4/4) | 1.000 (4/4) |
| B13 | 6 | detection, large halite | 0.000 (0.0/1) | 1.000 (1/1) | 1.000 (1/1) | 0.000 (0/1) |
| B13 | 6 | detection, large other | 0.000 (0.0/1) | 0.000 (0/1) | 0.000 (0/1) | 0.000 (0/1) |
| B13 | 6 | matched at IoU 0.3, large | 0.000 (0.0/6) | 0.833 (5/6) | 0.167 (1/6) | 0.167 (1/6) |
| B13 | 6 | mean IoU of matched pairs, large | n/a (0) | 0.525 | 0.568 | 0.501 |

## For orientation: AI-assisted reference, 16 main windows, certain particles (crystal.md; not compared statistically)

| metric | model (5 seeds) | EDS z=3 | EDS z=4 | EDS z=5 |
|---|---|---|---|---|
| detection, large | 0.472 | 0.707 | 0.533 | 0.373 |
| detection, large gypsum | 0.655 | 0.828 | 0.586 | 0.517 |
| detection, large halite | 0.448 | 0.879 | 0.697 | 0.394 |
| detection, large other | 0.123 | 0.000 | 0.000 | 0.000 |
| matched at IoU 0.3, large | 0.213 | 0.547 | 0.347 | 0.267 |
| mean IoU of matched pairs, large | 0.480 | 0.512 | 0.487 | 0.457 |

Model values are computed per seed and then averaged over the five seeds. In brackets: detected or matched particles (model: mean over the seeds) / reference particles. Checked before scoring: crystal.json reproduced on A01, A06, A07, A15.

In the rows of detection and of matching, "n/a (0)" means that the row has no reference particle. In the rows of the mean IoU the number in brackets would be the number of matched pairs: "n/a (0)" means that no particle of the row was matched, and "n/a" without brackets (model only) that at least one of the five runs matched none, so that the mean over the runs is not defined.
