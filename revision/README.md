# Revision: code and result files

This folder holds the code and the result files of the revised version of the study. The written protocol of the
revision experiments and its amendment log are **not public during peer review**; `PROTOCOL.sha256`, which is included,
allows the file to be checked if it is released (see “The protocol and how the results relate to it”). The files
elsewhere in the repository belong to the first version and are unchanged apart from a short section added to the
top-level `README.md`. Numbers in the two versions come from different droplet masks, data splits for fitting, input
sizes and run sets, so they should not be mixed.

## What is where

| Path | Contents |
|---|---|
| `PROTOCOL.sha256` | The SHA-256 of the protocol file after each change to it. The protocol itself (`PROTOCOL.md`, written in Chinese, with 31 dated amendments) is not in this folder; see below. |
| `work/src/` | Model, data loading, SEM-to-EDS pretraining, staged pipeline and SEM-only baselines. |
| `work/scripts/` | Data preparation (top level and `rev/prep_*.py`), job generation and scheduling (`rev/jobs.py`, `rev/run_queue.*`), primary and secondary evaluation (`rev/eval_*.py`), further test-time analyses (`rev_extra/`), figures (`rev_figs/`), and post hoc analyses with earlier versions of the number generators and table checks (`rev_ms/`). Several top-level scripts are the first version's scripts, carried along because the revision imports or re-reads them. |
| `work/results/cv5/` | Per run and fold: `metrics.json`; for the end-to-end models and SEM-only baselines also `pred_val.npz` and, where the test set was evaluated, `pred_test.npz` (sample ids, predicted and true element concentrations). |
| `work/results/cv5_tta/` | Test predictions of the two reference models with eight-fold test-time augmentation. |
| `work/results/rev_eval/` | Development selection, primary and secondary comparisons, imaging-day analysis, and the evaluations against the second droplet reference and the AI-assisted crystal reference. |
| `work/results/rev_eval_extra/` | The complete result files of the further analyses (JSON, CSV and Markdown): node interventions and donor swaps for every donor set with intervals, trade-off, reference models, resolution, calibration by level, map fidelity, probes, crystal strata (droplet averages and pooled), sensitivity runs, inference cost, comparison with the first version and data disclosure. |
| `work/results/rev_eval_old/` | The first version's runs re-scored with the revision's evaluation scripts. |
| `work/results/rev_extra/` | Smaller per-run files behind some of those analyses (donor tables, per-droplet metric arrays, cost timings and similar). |
| `first_submission/results/cv5/` | Test predictions of the first version's EDS reader and staged pipeline, which the revision re-reads. |
| `queue/lists/` | The job lists of the campaign (`prep`, `dev`, `final`): one JSON object per job with the exact command. |
| `*.sh` | The shell scripts that ran the analyses, kept as a record of order and arguments. |
| `cache/splits/session_dev5.json` | The development split that holds out imaging days. The two formal split files are in `../data/splits/`. |
| `preprocessing/` | The SEM enhancement script and the SEM-to-EDS registration table (see below). |
| `droplet_mask/`, `droplet_manual/`, `crystal_manual/` | Code and settings used to make the droplet masks and the two evaluation references. The masks and references themselves are not here, with one exception: the setting `droplet_mask/manual.json` (see below). `crystal_manual/make_windows_extra.py` draws the later windows of the check on particles chosen by one author. |
| `manuscript_rev/paper/` | Number generators and table checks (`numbers/`), post hoc analyses (`analysis/`), generated numbers (`numbers_rev.json`, `numbers/derived.json`, `numbers/extra_macros.json`) and two one-off figure label fixes (`figure_scripts/`). |
| `manuscript_rev/figures/img_data/` | Small records of plotted values read by `make_extra_macros.py`. |
| `release_changes.tsv` | The files whose bytes differ from the files as run (see “Paths and other edits”), with both SHA-256 values. |

`work/data` and `work/cache` are symbolic links to `../../data` and `../cache`; on a system without symbolic links,
create the two folders by hand.

`droplet_mask/manual.json` is an input of `droplet_mask/refine_masks.py`. It gives polygon outlines for 12 droplets (in
640×480 coordinates, five of them ellipses written as points), which replace the network outline, and the word
`network` for 5 further droplets, whose network outline is kept without the inward correction. The 12 outlines were
placed by the AI assistant and are not manual annotations, although the comments in `refine_masks.py` call them
hand-traced.

## Sample composition

The description of the samples given with the first version was incomplete. Three salts vary (NaHCO₃ 0.25–2 mM, CaCl₂
0.5–2 mM, MgSO₄ 0.25–2 mM), and MgCl₂ is 0.25 mM by the recipe tables of the preparation workbook. The workbook
also assigns to each sample a background solution at one tenth of the sample volume, with these components:

| Na₂SO₄ | NaH₂PO₄ | KF | Fe(NO₃)₃ | CuSO₄ |
|---|---|---|---|---|
| 0.35 mM | 0.033 mM | 0.04 mM | 0.005 mM | 0.00024 mM |

An earlier stock sheet of the same laboratory treats these figures as the intended levels in a sample and makes the
stock tenfold stronger; they are used here as nominal levels in a sample. Nothing documents how the stock for this
sample set was made: were it not a concentrate, the background would be ten times weaker. Stock strengths and any
chemical analysis of the solutions are undocumented as well.

- `../data/element_concentrations.csv`, the `target` arrays of the prediction files and every concentration target used
  in training and evaluation are the contributions of the four design salts only, with MgCl₂ at 0.25 mM (in mM:
  C = Na = NaHCO₃, Ca = CaCl₂, Cl = 2 CaCl₂ + 0.5, Mg = MgSO₄ + 0.25, S = MgSO₄, O = 3 NaHCO₃ + 4 MgSO₄).
- The nominal background contributes fixed amounts to each sample: 0.733 mM Na, 0.350 mM S and 1.578 mM O among the
  seven mapped elements, plus K, P, F, Fe, N and Cu, which have no map. None of this enters the targets.
- This changes no target, no R² or MAE per salt or per element and no hardness value: R² and MAE are the same whether or
  not a constant is added to the true and predicted values of an element, and the background contains no Ca or Mg.
- Stored values that do depend on such constants are the R² values computed over all seven elements at once
  (“flattened”, in `work/results/rev_eval_extra/thesis_metrics.*` and the numbers derived from it) and the relative
  errors per element (`*_mape`) in the first-submission result files under `first_submission/results/cv5/`
  (`step3_oracle_maps` and the three `step3_unet_pc448_reg*` directories, 20 `metrics.json` files), of which those for
  Na, S and O depend on the constants. Both use the targets as defined here. No relative error is reported in the paper.
- The tables of the data record on figshare (`metadata/samples.csv`, `metadata/recipes.csv`) list the four design salts
  only; their element concentrations and ionic strength do not include the background.

## The protocol and how the results relate to it

The revision experiments followed a written protocol (`PROTOCOL.md`, in Chinese) to which changes were appended as dated
amendments. **The written protocol and its amendment log are not public during peer review.** `PROTOCOL.sha256`, which
is included, allows the file to be checked if it is released:

- It lists 32 SHA-256 values in the order in which they were recorded: the protocol before its first amendment, the
  file after each of amendments 1 to 19, one value from a failed attempt to append (two line breaks were added and no
  text), the file after amendments 20 and 21, which were appended together, and the file after each of amendments 22
  to 31. The comment lines, in Chinese, give the date and time of each record and the number of the amendment; one of
  them explains the failed attempt.
- The protocol file as it stood when this folder was last updated has the last value, `02a6b485…2c1f`.
- Every value from the second on is the SHA-256 of an initial part of that final file, so those versions can be
  recovered by cutting the file off after the corresponding amendment: after its first amendment the file was only
  appended to. The first value belongs to the version before the first amendment, which is not an initial part of the
  final file and cannot be recovered in this way.

What follows is the authors' description of the withheld file. It opens by stating that it was written before any new
experimental result of the revision was produced. Its first amendment records that a speed test run the evening before
had logged the test metrics of one fold. Amendments 1 to 21 each state which results had been seen when they were
written. Several secondary analyses were specified after the primary results were known (amendment 14, before those
analyses were run), and amendment 19 records analyses added after the results had been seen. Amendments 20 to 22 were appended after the concentration, droplet and crystal results of the study had been seen:
amendment 20 fixes an additional crystal check before it is carried out, amendment 21 records the correction of the
sample description (see “Sample composition”), and amendment 22 corrects and qualifies amendment 21. Amendments 23
to 31, dated 30 November and 1 December 2026, belong to that check: clicking with a segmentation model instead of
drawing by hand, later windows taken from the same random sequence, the tools and their review, a later search of those
windows by an AI system (its results were not verified by a person), the evaluation inputs frozen before any score on those windows, and
the run. None of amendments 20 to 31 changes a model, a target, a training setting or an earlier result file.
The protocol was not deposited in a public registry, so its dates and hashes are the
authors' own records.

| Protocol part | Scripts | Results |
|---|---|---|
| Development stage and selection rule (section 2, amendments 3 and 4) | `rev/eval_select.py` | `rev_eval/selection.json`, `selection_dev.*` |
| Formal training (section 3) | `rev/jobs.py`, `rev/run_queue.py`, `queue/lists/final.jsonl` | `cv5/` |
| The two primary comparisons and the wording of the claim (section 4) | `rev/eval_primary.py` | `rev_eval/primary.*` |
| Secondary comparisons and the imaging-day analysis | `rev/eval_secondary.py`, `rev/eval_day.py` | `rev_eval/secondary*`, `day*` |
| Second droplet reference (amendments 7–10) | `rev/eval_d7.py` | `rev_eval/d7.*` |
| Crystal reference (amendments 5, 6, 11–13, 15) | `rev/eval_crystal.py`, `rev_extra/eval_crystal_sens.py` | `rev_eval/crystal.*`, `rev_eval_extra/crystal_sens.*` |
| Test-time analyses (amendments 14 and 16–18) | `rev_extra/` | `rev_eval_extra/` |
| Post hoc analyses (amendment 19) | `manuscript_rev/paper/analysis/*.py` | `manuscript_rev/paper/analysis/*.json` |
| Annotation by one author (amendments 20 and 23–31) | `rev_extra/eval_crystal_manual4.py`, `rev_extra/eval_crystal_manualB.py` (windows: `revision/crystal_manual/make_windows_extra.py`) | `rev_eval_extra/crystal_manual4_author.*`, `rev_eval_extra/crystal_manualB_*` |

Paths in the second and third columns are relative to `work/scripts/` and `work/results/` unless they start with
`queue/` or `manuscript_rev/`. Docstrings and comments in the code cite the protocol by section and amendment number.

Two kinds of hash record connect the files here with the withheld protocol. First, 19 result files (JSON files in
`work/results/rev_eval/`, `rev_eval_extra/` and `rev_eval_old/`, and `manuscript_rev/paper/numbers_rev.json`) contain a
field `protocol` with the SHA-256 that the protocol file had when the result was computed, and the three
`queue/lists/*.meta.json` files contain a field `protocol_sha256`; each of these values is one of the values in
`PROTOCOL.sha256`. Second, the protocol records SHA-256 values of scripts, shell scripts and result files, which can be
checked if the file is released. Of the recorded files, 50 are in this folder, and all 50 values match the files as run.
For 33 of them the file here is identical; the other 17 (`cost_rev.py`, `data_disclosure.py`, `eval_reference.py`,
`eval_resolution.py`, `infer_res448.py`, `iv_common.py`, `manuscript_numbers.py`, `old_new_table.py`,
`sem_only_check.py`, `thesis_metrics.py`, `tta_reference.py`, `gpu_chain2.sh`, `gpu_b8.sh`,
`crystal_manual/template.html`, `eval_crystal_manualB.py`, `crystal_manual4_author.json`,
`crystal_manualB_author.json`) differ
because of the edits listed under “Paths and other edits”, and `release_changes.tsv` gives the SHA-256 as run and the
SHA-256 here for each of them. One further recorded value is that of `../data/element_concentrations.csv` and matches
it. The remaining recorded values refer to files that are not in this repository.

## Annotation by one author

On 30 November 2026 one author annotated particles by clicking on nine image windows that are not part of the AI-assisted
crystal reference (earlier called the check on particles chosen by one author); a segmentation model (Segment Anything) drew the outlines from the clicks. The two scripts in the
last row of the table score the model and the EDS-derived hot spots against the outlines of 40 pixels or more. Windows,
clicks and outlines are in the second figshare record (see “Not included”), which keeps apart the outlines that an AI
system added afterwards and that no person verified.

Two wordings in the result files need care. The heading and first lines of `crystal_manual4_author.md` were written for
an earlier plan and speak of manual outlines drawn from blank; the outlines are in fact those drawn by the segmentation
model from the clicks. In `crystal_manualB_completed.md` and `crystal_manualB_added.md` the line saying that no window was
reviewed means that no export of a review page exists, not that the author never saw the additions.

## Reproducing the numbers

The runs used Python 3.10 with the packages of `../requirements.txt` (the cost record gives PyTorch 2.14). The commands
below need only the CPU, the files in this repository and the file `metadata/samples.csv` of the data record. They were
re-run from a copy of these files (Python 3.9, NumPy 1.26): every number in the compared JSON files agreed with the
shipped one (relative tolerance 1e-7). Because the protocol file is absent, the `protocol` field of a re-run output
reads `"found": false` where the shipped file records the path and the SHA-256 values.

```bash
export COFFEE_DATASET_ROOT=/path/to/extracted/record     # contains metadata/samples.csv (from tables.zip)
cd revision/work
OUT=/tmp/rerun                                           # always pass an output folder: the defaults overwrite shipped files
SEL=results/rev_eval/selection.json
FIRST=../first_submission/results/cv5

python scripts/rev/eval_select.py --out $OUT/select
python scripts/rev/eval_primary.py   --selection $SEL --out $OUT/eval
python scripts/rev/eval_secondary.py --selection $SEL --out $OUT/eval
python scripts/rev/eval_day.py       --selection $SEL --out $OUT/eval

python scripts/rev_extra/eval_reference.py  --old $FIRST --out $OUT/extra
python scripts/rev_extra/eval_levels.py     --old_results $FIRST --out $OUT/extra --rows $OUT/rows
python scripts/rev_extra/eval_resolution.py --out $OUT/extra
python scripts/rev_extra/thesis_metrics.py  --out $OUT/extra
python scripts/rev_extra/eval_tradeoff.py   --part test --interventions results/rev_eval_extra/interventions.json \
       --out results/rev_eval_extra/rerun               # test-set outputs must lie below the results folder

python scripts/rev_ms/dup_sensitivity.py     --out $OUT/dup_sensitivity.json
python scripts/rev_ms/ens_boot_check.py      --out $OUT/ens_boot_check.json
python scripts/rev_ms/within_day_hardness.py $OUT/within_day_hardness.json
python scripts/rev_ms/aug22_all_models.py    $OUT/aug22_all_models.json
python scripts/rev_ms/crystal_strata_posthoc.py results/rev_eval/crystal.json $OUT/crystal_posthoc.json
```

Redrawing `fig_models`, `fig_ablation` and `fig_predictions` with
`scripts/rev_figs/make_figures_rev_results_legib.py --out $OUT/figs --only models ablation predictions` gave the same
plotted values as those recorded when the manuscript figures were drawn (that record is not included). The `_legib`
scripts are the latest versions of the figure scripts; the versions without that suffix are kept as history.

### What cannot be re-run from these files alone

The scripts below need files that are not in the repository. Their result files are included.

| Scripts | Missing inputs |
|---|---|
| `rev_extra/eval_interventions.py`, `eval_crystal_strata.py`, `manuscript_numbers.py` | Per-droplet head inputs, intervention, swap and region outputs (large arrays); training logs. |
| `rev_extra/map_fidelity.py`, `mg_probes.py`, `old_new_table.py`, `sem_only_check.py`, `cost_rev.py`, `data_disclosure.py` | Checkpoints, exported maps, cached targets or the raw images. |
| `rev/eval_check_runs.py` | Training logs. |
| `rev/eval_d7.py`, `rev/eval_crystal.py`, `rev_extra/eval_crystal_sens.py`, `numbers/make_extra_macros.py` | The evaluation references and their review exports. |
| `rev_extra/eval_crystal_manual4.py`, `rev_extra/eval_crystal_manualB.py` | The outlines of the check (second figshare record), checkpoints, the EDS exports and cached targets. |
| `numbers/check_ms_tables.py`, `numbers/make_fix_numbers.py` | The LaTeX tables and LaTeX number files of the manuscript, which are not included (the check script also reads a note file that is not included). |
| `fig_analysis`, the image figures and the architecture figure | Region outputs, checkpoints, raw images and the exported tensors of one droplet; the architecture figure was built on macOS. |

## Typesetting the tables

Two scripts write the LaTeX tabulars of the manuscript and its supplement. `work/scripts/rev_ms/make_ms_tables.py` reads
only result files of this folder. From `work/`:

```bash
python scripts/rev_ms/make_ms_tables.py --rev_tabs results/rev_eval_extra --out /tmp/rerun/tables   # --out must be named tables
```

`manuscript_rev/paper/numbers/make_check_numbers.py` writes the two tables and the number macros of the annotation by one
author. It takes one folder as its argument and reads `analysis/author_check/` below it: the result files of the three
evaluation runs (`crystal_manualB_*.json`), the click logs and the provenance record. The logs and the record are not in
this folder.

## Data

The SEM images, EDS maps and recipes of all 625 droplets are on figshare,
[doi:10.6084/m9.figshare.34516434](https://doi.org/10.6084/m9.figshare.34516434) (CC BY 4.0). Extract the record into
one folder and point `COFFEE_DATASET_ROOT` at it. Without the variable the scripts look for a folder named
`CoffeeRing_Crystallization_Dataset` next to the repository. `sem_only_check.py` and `cost_rev.py` expect the raw
images in a `release/` subfolder of that default folder unless `--release` is given; `data_disclosure.py` takes `--raw`.
The recipes of the record give the four design salts; for the constant background see “Sample composition”.

The models do not read the released SEM images directly. `preprocessing/image_correction.py` (from the project's
history, comments in Chinese) holds `correct_sem_image`: contrast-limited adaptive histogram equalisation (clip limit
3.0, 8×8 tiles), histogram equalisation of that result, a 0.7/0.3 blend, a bilateral filter (9, 75, 75) and JPEG
storage. To build the input folder:

```bash
python revision/preprocessing/image_correction.py -i /path/to/extracted/record/raw -o data
mkdir -p data/derived && cp revision/preprocessing/eds_registration.json data/derived/
```

The script also writes an adjusted copy of each optical photograph, which the models do not use. The re-implementation
in `sem_only_check.py`, applied to the released images, differs from the images used in the runs by a mean absolute grey
difference of 0.0045 (largest single-pixel difference 10; 61 of 625 images identical, OpenCV 5.0.0; see
`work/results/rev_eval_extra/sem_only_check.md`).

## Training

Retraining from a fresh download has **not** been tested with this repository. The job lists show the exact commands,
and the preparation steps are `register_eds.py`, the crystal and target scripts in `work/scripts/`, `rev/prep_*.py` and
then the jobs of `rev/jobs.py`. Training also needs the revised droplet masks (turned into targets by
`droplet_mask/make_targets.py`). The mask-making scripts in `droplet_mask/` document how those masks were produced, but
they depend on files of the first version that are not in the repository, among them
`annotation/panel2/hull_bad_list.csv`, `results/analysis/infer_e2e_v10.npz` and the cached first-version targets.
`rev/jobs.py` writes the SHA-256 of the protocol file into the description of each job list; while the file is absent
it writes `null` and prints a note.

**Warning.** `work/scripts/rev/run_queue.sh` was written for rented machines: by default it **powers the machine off**
when it stops and first runs a provisioning script that is not included. Pass `--shutdown 0 --bootstrap 0`. The
`gpu_*.sh` scripts also power off at the end; they contain a host-name check, now with placeholder names, that stops
them before they do anything. The placeholder in `run_queue.*` also means that no machine is exempt from the power-off.
Read any of these scripts before running it.

## Paths and other edits

Absolute paths of the authors' machines were replaced in the code. Machine identifiers (in comments, messages, one
variable name and the host-name checks) and internal labels (in docstrings, comments, two browser storage keys, a cache
folder name and a manuscript folder name) were removed or replaced; `droplet_manual/build_review.py` now finds the old
storage key of its input page by pattern. The replaced folder name also appears, as one recorded path, in each of the
two `numbers_rev.json` files, and was replaced there. Because the protocol file is withheld, the 13 docstrings that
named it now point to this README, `rev/jobs.py` no longer stops when the file is missing, and one comment was added in
`rev/eval_common.py`. In the files added for the check, one docstring of `rev_extra/eval_crystal_manualB.py` that named
the protocol file points to this README, and a browser storage key was renamed in two result files
(`crystal_manual4_author.json`, `crystal_manualB_author.json`). `PROTOCOL.sha256` is byte for byte the authors' file.

| Variable | Meaning | Default |
|---|---|---|
| `COFFEE_ROOT` | Repository root, used where the code had an absolute path | found from the script's location |
| `COFFEE_DATASET_ROOT` | Folder of the data record | `<COFFEE_ROOT>/../CoffeeRing_Crystallization_Dataset` |
| `COFFEE_CACHE` | Derived training caches | `<COFFEE_ROOT>/cache` |
| `COFFEE_PRECACHE` | Resized-image cache | `<COFFEE_CACHE>/pre` |
| `COFFEE_PY` | Python interpreter in job generation and shell scripts | the current or `python` |
| `HF_HOME` | Hugging Face cache (jobs run offline) | `~/.cache/huggingface` |
| `COFFEE_ANNOT_DIR` | Output folder of `crystal_manual/build.py` | `crystal_manual/pages` |
| `COFFEE_ENV`, `COFFEE_BASE_ENV`, `COFFEE_BASE_PY` | Used only by the environment set-up and queue shell scripts | see the scripts |

In `queue/lists/` the machine paths appear as `${COFFEE_ROOT}`, `${COFFEE_PY}` and `${HF_HOME}`; fill them in (for
example with `envsubst`) before using a list, or generate new lists with `rev/jobs.py`. The hashes inside the
`.meta.json` files refer to the scripts as they were when each list was generated.

Apart from that one path in the two `numbers_rev.json` files and the storage key just named, result files and generated
number files are kept byte for byte, so some of them record absolute paths of the machines that produced them, among them the path of the protocol
file. Many reports and result labels are written in Chinese.

## Not included

- The protocol of the revision experiments and its amendment log (not public during peer review; see above).
- Model weights and checkpoints.
- Training and inference logs, caches, exported maps and the large per-droplet arrays.
- Raw data (see the figshare record above).
- The revised droplet masks, both evaluation references (droplets and crystals) and the clicks and outlines of the
  annotation by one author, each set with a note on its production. They form a separate figshare record,
  [doi:10.6084/m9.figshare.35166382](https://doi.org/10.6084/m9.figshare.35166382) (CC BY 4.0).
- The outline tool and candidate generator used while the AI-assisted crystal reference was being annotated, and the
  click page and the scripts of the later AI search used for the check.
- The manuscript, its figures, the LaTeX tables and number files that it is built from, and any correspondence. The
  scripts that typeset the tables are included (see "Typesetting the tables").

Included as result files are six files that the analysis scripts wrote into `work/results/rev_eval_extra/`:
`tab_main_rev.tex`, `tab_ablation_rev.tex`, `tab_session_rev.tex`, `tab_steps_rev.tex`, `numbers_rev.tex` and
`tables_rev.md`. They are machine-generated result tables (four in LaTeX and a Markdown file with the corresponding
tables) and a machine-generated LaTeX number file. The bodies of the first three are the same as those of supplementary
tables of the manuscript, apart from a few row labels and footnote marks, and the body of the fourth is nearly the same
as that of a table of the manuscript.

The code is under the MIT licence of the repository.
