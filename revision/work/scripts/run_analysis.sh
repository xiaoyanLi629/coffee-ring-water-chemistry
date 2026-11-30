#!/bin/bash
# Everything after training: pooled ablations, analyses, tables, the numbers quoted in the paper, and all paper figures.
# Inputs: results/cv5/<run>/fold*/ (see README); outputs: results/analysis/, manuscript/e2e/{numbers*.tex,tab_*.tex,figures/}.
# The paper that reads these outputs is built in its own folder, which is not part of this repository.
cd "$(dirname "$0")/.."
PY=${COFFEE_PY:-python}
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
step() { echo "=== $(date +%H:%M) $*"; "$@" || { echo "FAILED: $*"; exit 1; }; }
step $PY scripts/abl_pool.py                      # results/cv5/ablation_pooled.json
step $PY scripts/e2e_analysis.py                  # results/analysis/e2e_analysis.json, examples/
step $PY scripts/e2e_infer_all.py                 # results/analysis/infer_e2e_v10.npz
step $PY scripts/infer_summary.py                 # results/analysis/infer_summary.json (intervention, radial, phase, attention numbers)
step $PY scripts/conformal.py
step $PY scripts/compare_runs.py                  # results/analysis/compare.json (models, baselines, session split)
DEV=cuda step $PY scripts/model_cost.py
step $PY scripts/make_tables.py
step $PY scripts/make_paper_tables.py             # manuscript/e2e/tab_*.tex
step $PY scripts/make_numbers.py                  # manuscript/e2e/numbers.tex
$PY scripts/diag_aug22.py > results/analysis/diag_aug22.txt 2>&1 || { echo FAILED diag_aug22; exit 1; }   # numbers_aug22.tex
step $PY scripts/droplet_shape.py
WANT=T3_S21_2_rep step $PY scripts/e2e_examples_extra.py   # full outputs of the Fig. 1 droplet
# intermediate tensors of two droplets (results/analysis/flow; the architecture figure draws from T3_S14_5)
step $PY scripts/export_flow.py T1_S22_4_rep e2e_v10
step $PY scripts/export_flow.py T3_S14_5_rep e2e_v10
# figures (figure numbers of the first manuscript)
step $PY scripts/make_figures_extra.py --only data intro zoom      # Figs 1, 2, 10
step $PY scripts/make_figures_v2.py               # Figs 4, 5, 7, 8, 9
step $PY scripts/make_figures.py                  # Fig 6 (gallery)
# pipeline animation videos (results/analysis/anim)
step $PY scripts/make_anim.py                     # videos of the good/typical examples
echo ALL DONE
# The two architecture figures need macOS fonts and rsvg-convert; build them on a Mac from results/analysis/flow/T3_S14_5_rep.json:
#   cd scripts/figures && python3 make_fig_arch_paper_v4.py && cp fig_architecture_paper_v4.pdf ../../manuscript/e2e/figures/   (Fig 3)
#   python3 make_arch_readme.py   (README figure; copy architecture_readme.png to docs/assets/architecture.png)
