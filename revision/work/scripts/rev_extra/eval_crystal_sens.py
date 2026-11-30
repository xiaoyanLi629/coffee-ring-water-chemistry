#!/usr/bin/env python
"""Window-radius and hot-spot-threshold models on the reviewed crystal reference (protocol section 4.2, 14th amendment).
CPU only.

usage (cwd = revision/work), after scripts/rev/eval_crystal.py (revision 13) has been run on the same export:
  OMP_NUM_THREADS=16 python scripts/rev_extra/eval_crystal_sens.py ../crystal_manual/review/<second-review export>.json

Runs main_recipe and abl_r6, abl_r15, abl_r20, abl_z3, abl_z5, seeds 0-2, each on the fold whose recipe test set holds the
window's droplet. Reading of the export, reference scope, predicted regions, detection, precision, matching, strata, the
three window subsets (main certain, main including uncertain, supplementary certain; never merged) and the bootstrap of the
windows (1000 resamples, seed 20261128, same draws as the main evaluation) are the functions of eval_crystal.py; nothing of
that is defined here. Every metric is computed per seed, then averaged over the seeds. Differences are sensitivity model
minus main model (seeds 0-2) on the same resampled windows.
Before any summary: the references must equal those stored in crystal.json, and the three main-model seeds must reproduce
their per-window scores in crystal.json (detections and precision counts equal, matched IoU within 1e-6); otherwise the
program stops (rerun both programs on one machine with the same OMP_NUM_THREADS).
Output: results/rev_extra/crystal_sens/<run>.json (finished runs with the same signature are skipped) and
results/rev_eval_extra/crystal_sens.json, .md.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
HERE = Path(__file__).resolve()
WORK = HERE.parents[2]
sys.path.insert(0, str(WORK / 'scripts' / 'rev'))
import eval_crystal as E                              # noqa: E402  (sets COFFEE_PRECACHE and the source paths)
import numpy as np                                    # noqa: E402
import torch                                          # noqa: E402

SEEDS = (0, 1, 2)
# group -> (run family, window radius in 448-px units, label)
FAMILIES = dict(main=('main_recipe', 10, 'main (R=10, z=4)'), r6=('abl_r6', 6, 'R=6'), r15=('abl_r15', 15, 'R=15'),
                r20=('abl_r20', 20, 'R=20'), z3=('abl_z3', 10, 'z=3'), z5=('abl_z5', 10, 'z=5'))
GROUPS = {g: [f'{fam}_s{s}' for s in SEEDS] for g, (fam, _, _) in FAMILIES.items()}
SENS = [g for g in FAMILIES if g != 'main']
TOL_IOU = 1e-6


def run_rows(run, radius, by_fold, windows, results, parts, base_signature, log):
    """scores of one run on every window; read from the part file if it was finished with the same signature."""
    ck = {fold: Path(results) / run / f'fold{fold}' / 'best.pt' for fold in by_fold}
    stat = {str(fold): [p.stat().st_size, p.stat().st_mtime_ns] for fold, p in ck.items()}
    sig = dict(base_signature, run=run, checkpoints=stat)
    f = Path(parts) / f'{run}.json'
    if f.is_file():
        old = json.loads(f.read_text())
        if old['signature'] == json.loads(json.dumps(sig)):
            log(f'{run}: finished before, skipped')
            return old['rows']
        log(f'{run}: part file from another export, code, checkpoint or thread number, computed again')
    t0 = time.time()
    rows = {}
    for fold, wids in sorted(by_fold.items()):
        model = E.load_model(ck[fold].parent)
        assert model.R == radius * model.scale and model.seeds == 'pred', (run, fold, model.R, model.seeds)
        for wid in wids:
            w, refs, sem = windows[wid]
            rows[wid] = E.score_window(E.grown_labels(model, sem), w, refs)
        del model
    E.write_atomic(f, json.dumps(dict(signature=sig, rows=rows)))
    log(f'{run}: {len(rows)} windows in {time.time() - t0:.0f}s')
    return rows


def compare_with_main(rows, stored, run, seed):
    """-> list of differences between the rows of a main-model run computed here and those in crystal.json."""
    bad = []
    for wid, r in rows.items():
        s = stored[wid]['pred'][f'model_s{seed}']
        same_iou = len(r['iou']) == len(s['iou']) and all((a is None and b is None) or (a is not None and b is not None and abs(a - b) <= TOL_IOU)
                                                          for a, b in zip(r['iou'], s['iou']))
        if r['det'] != s['det'] or r['prec'] != s['prec'] or not same_iou:
            bad.append(f'{run} {wid}')
    return bad


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('export', help='export of the second review page, the file given to eval_crystal.py')
    ap.add_argument('--crystal', help='result of eval_crystal.py (default: results/rev_eval/crystal.json)')
    ap.add_argument('--results', default=str(E.RESULTS))
    ap.add_argument('--parts', default=str(WORK / 'results/rev_extra/crystal_sens'))
    ap.add_argument('--out', default=str(WORK / 'results/rev_eval_extra'))
    ap.add_argument('--allow_unseen', action='store_true', help='as in eval_crystal.py')
    args = ap.parse_args(argv)
    threads = min(int(os.environ.get('OMP_NUM_THREADS', '16')), 16)
    torch.set_num_threads(threads)
    log = lambda m: print(f'{time.strftime("%H:%M:%S")} {m}', flush=True)

    j, unseen = E.load_export(args.export, args.allow_unseen)
    export = j['windows']
    crystal_path = Path(args.crystal) if args.crystal else Path(E.OUT_DIR) / 'crystal.json'
    if not crystal_path.is_file():
        E.fail(f'{crystal_path} not found: run scripts/rev/eval_crystal.py on the second-review export first')
    crystal = json.loads(crystal_path.read_text())
    export_sha, eval_sha = E.sha256_file(args.export), E.sha256_file(E.HERE)
    if crystal.get('protocol_revision') != 13 or crystal['inputs']['export_sha256'] != export_sha or crystal['inputs']['code_sha256'] != eval_sha:
        E.fail(f'{crystal_path} was not made by this version of eval_crystal.py from this export; run eval_crystal.py again first')

    meta, folds = E.window_meta(), E.window_folds()
    ids = E.MAIN + E.EXTRA
    by_fold = {}
    for wid in ids:
        by_fold.setdefault(folds[(meta[wid]['table'], meta[wid]['sample'])], []).append(wid)
    windows, ref_info = {}, {}
    t0 = time.time()
    for fold, wids in sorted(by_fold.items()):
        for wid in wids:
            w = meta[wid]
            refs = E.references(w, fold, export[wid]['items'])
            windows[wid] = (w, refs, E.window_sem(w))
            ref_info[wid] = E.window_row(w, fold, refs, export[wid])
            stored = crystal['windows'][wid]
            if stored['fold'] != fold or stored['refs'] != ref_info[wid]['refs']:
                E.fail(f'window {wid}: fold or reference outlines differ from those in {crystal_path}')
    log(f'references and model inputs of {len(ids)} windows in {time.time() - t0:.0f}s')

    base_sig = dict(export_sha256=export_sha, eval_crystal_sha256=eval_sha, code_sha256=E.sha256_file(HERE),
                    folds={w: folds[(meta[w]['table'], meta[w]['sample'])] for w in ids}, threads=threads, torch=torch.__version__)
    rows, differences_from_main = {}, []
    for g, (fam, radius, _) in FAMILIES.items():           # the main model first, so that the check comes early
        for s, run in zip(SEEDS, GROUPS[g]):
            rows[run] = run_rows(run, radius, by_fold, windows, args.results, args.parts, base_sig, log)
            if g == 'main':
                differences_from_main += compare_with_main(rows[run], crystal['windows'], run, s)
        if g == 'main' and differences_from_main:
            E.fail(f'main-model scores differ from {crystal_path} in {differences_from_main[:10]} ({len(differences_from_main)} cases); '
                   f'crystal.json was made with {crystal["inputs"].get("threads")} threads, torch {crystal["inputs"].get("torch")}; '
                   f'this run uses {threads}, {torch.__version__}')

    per = {wid: dict(ref_info[wid], pred={run: rows[run][wid] for run in rows}) for wid in ids}
    tables = {}
    for sname, wids, unc, idx in E.subset_draws():
        tab = {}
        for mname, pick in E.METRICS:
            res = {g: E.point_and_boot(per, wids, runs, unc, pick, idx) for g, runs in GROUPS.items()}
            tab[mname] = {}
            for g, (value, boot) in res.items():
                e = dict(value=value, ci=E.interval(boot), per_seed=[E.point_and_boot(per, wids, [r], unc, pick, idx)[0] for r in GROUPS[g]])
                if g != 'main':
                    d = boot - res['main'][1]
                    e['difference_from_main'] = dict(value=value - res['main'][0], ci=E.interval(d),
                                                     resamples_without_value=int((~np.isfinite(d)).sum()))
                tab[mname][g] = e
        tables[sname] = dict(counts=E.reference_counts(per, wids, unc), metrics=tab)

    n_sources = {g: {c: sum(rows[r][w]['prec'][c] for r in runs for w in ids) for c in ('n_u', 'cut', 'cut_flip')} for g, runs in GROUPS.items()}
    out = dict(protocol='14th amendment, section 4.2', inputs=dict(base_sig, export=str(Path(args.export).resolve()), crystal=str(crystal_path.resolve()),
                                                                   crystal_sha256=E.sha256_file(crystal_path)),
               groups=GROUPS, unseen_windows=unseen, main_model_check=dict(runs=GROUPS['main'], windows=len(ids), differences=0, iou_tolerance=TOL_IOU),
               precision_regions_cut_by_window=n_sources, windows=per, tables=tables)
    labels = {g: v[2] for g, v in FAMILIES.items()}
    L = ['# Window-radius and hot-spot-threshold models on the crystal reference (protocol 4.2)', '',
         'Reference: AI-assisted annotation reviewed by one author (not an independent manual annotation). Definitions are those of the main '
         'crystal evaluation (crystal.md, protocol revision 13). Three seeds per model; values are computed per seed and averaged. Brackets: '
         '95 % intervals from a bootstrap of the windows (1000 resamples, seed 20261128). There are only 16 main and 4 supplementary windows, so '
         'the intervals are wide; no correction for multiple comparisons; all of this is a secondary analysis. All models are scored against '
         'the same reference outlines; the z=3 and z=5 models were trained on other hot-spot targets.']
    if unseen:
        L += ['', f'Windows NOT opened in the second review: {", ".join(unseen)}.']
    for sname, tab in tables.items():
        L += ['', f'## {sname}', '', 'Reference particles: ' + ', '.join(f'{k} {v}' for k, v in tab['counts'].items()), '',
              '| metric | ' + ' | '.join(labels[g] for g in GROUPS) + ' |', '|' + '---|' * (len(GROUPS) + 1)]
        L += [f'| {m} | ' + ' | '.join(E.fmt(tab['metrics'][m][g]) for g in GROUPS) + ' |' for m, _ in E.METRICS]
        L += ['', 'Difference from the main model (seeds 0-2), paired over windows:', '',
              '| metric | ' + ' | '.join(f'{labels[g]} - main' for g in SENS) + ' |', '|' + '---|' * (len(SENS) + 1)]
        for m, _ in E.METRICS:
            d = [tab['metrics'][m][g]['difference_from_main'] for g in SENS]
            L.append(f'| {m} | ' + ' | '.join(f"{x['value']:+.3f} [{x['ci'][0]:+.3f}, {x['ci'][1]:+.3f}]" for x in d) + ' |')
    L += ['', 'Predicted regions in precision that are cut by the window border (all windows, summed over seeds): '
          + '; '.join(f"{labels[g]} {v['cut']} of {v['n_u']}, verdict would differ for {v['cut_flip']}" for g, v in n_sources.items()) + '.']
    o = Path(args.out)
    E.write_atomic(o / 'crystal_sens.md', '\n'.join(L) + '\n')
    E.write_atomic(o / 'crystal_sens.json', json.dumps(out))
    log(f'wrote {o}/crystal_sens.json and crystal_sens.md ({time.time() - t0:.0f}s)')


if __name__ == '__main__':
    main()
