#!/usr/bin/env python
"""Crystal detection on the author's independent outlines of the reserve windows B01, B02, B03, B05 (protocol amendment 20).

usage (cwd = revision/work):
  python scripts/rev_extra/eval_crystal_manual4.py --selftest <any export of the page>     # format and arithmetic only
  OMP_NUM_THREADS=16 python scripts/rev_extra/eval_crystal_manual4.py <any export> --check_only   # reproduction check only
  OMP_NUM_THREADS=16 python scripts/rev_extra/eval_crystal_manual4.py <the author's export>

All reference, prediction, detection and matching definitions are the functions of scripts/rev/eval_crystal.py (imported,
not changed). Differences, all forced by the annotation rule: only outlines of at least 40 px equivalent diameter exist
as references; precision is not reported; no interval is computed from four windows; windows are listed one by one.
Before the four windows are scored, one already evaluated AI-reference window per fold is scored again with the same
loaded models and must reproduce crystal.json; otherwise the program stops and nothing is written.
--check_only runs the reproduction check alone: nothing of the four windows is read from EDS, targets or models, nothing is written.
--selftest reads the export and exercises the scoring functions on made-up outlines and made-up regions: it opens no model,
no EDS map, no droplet target and no window source, and it prints no score of any real window.
Output: results/rev_eval_extra/crystal_manual4.json and .md (never overwritten).
"""
import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
sys.path.insert(0, str(Path.cwd() / 'scripts' / 'rev'))
import eval_crystal as E                              # noqa: E402  (sets COFFEE_PRECACHE and the source paths)
import numpy as np                                    # noqa: E402
import torch                                          # noqa: E402

EVAL_SHA = '8eebe2dd4e81d8e065b9f593a6f37b3c13553c8b8728c42d5508cc012abbe7b2'       # fixed by the 15th amendment
WINDOWS = ['B01', 'B02', 'B03', 'B05']
PNG_SHA = dict(B01='8b05a3bc5906e7d7d65ffe24e83001bf8c4e98c23ffdd8077a91c5c152dd0af6',
               B02='8793c65749b9256fdc03b51e74e2a9057b4cf430fc27712457a38d32ca110891',
               B03='86f3d974931e0522b724d459b4be4cd31c2aa7822ae5c3f356db47a5621ea9a2',
               B05='e15dc3399496e00af932592120f6b1a9fe7410fcc232de529a0b26f81429e61f')
AI_EXPORT_SHA = '1ac7ada2c5b9e0b0027f225593aec53d22061eb1ad5c67731d66077dd20d446c'  # second review, 15th amendment
LARGE_METRICS = ['detection, large'] + [f'detection, large {p}' for p in E.PHASES] \
    + ['matched at IoU 0.3, large', 'mean IoU of matched pairs, large']
PICK = dict(E.METRICS)
TOL_IOU = 1e-6


def load_manual(path, allow_not_done=False):
    """the export of the blank page, checked; -> (export, per window: in-scope items, number below 40 px, done)."""
    j = json.loads(Path(path).read_text(encoding='utf-8'))
    head = {k: j.get(k) for k in ('tool', 'mode', 'version', 'large_px', 'native_size')}
    want = dict(tool='crystal-manual', mode='manual-independent', version=1, large_px=E.LARGE, native_size=[E.WW, E.WH])
    if head != want:
        E.fail(f'{path}: not an export of the blank page (found {head}, expected {want})')
    if sorted(j['windows']) != WINDOWS:
        E.fail(f'{path}: windows {sorted(j["windows"])}, expected {WINDOWS}')
    out = {}
    for wid in WINDOWS:
        e = j['windows'][wid]
        if e.get('image_sha256') != PNG_SHA[wid]:
            E.fail(f'{path}: window {wid} was outlined on another image')
        if not isinstance(e.get('done'), bool) or not isinstance(e.get('items'), list):
            E.fail(f'{path}: window {wid} lacks the flag done or the list of outlines')
        for it in e['items']:
            p = np.asarray(it['poly'], float)
            if p.ndim != 2 or p.shape[0] < 3 or p.shape[1] != 2 or not np.isfinite(p).all() or p.min() < -0.5 \
                    or p[:, 0].max() > E.WW + 0.5 or p[:, 1].max() > E.WH + 0.5 or not isinstance(it.get('uncertain'), bool):
                E.fail(f'{path}: window {wid} has a malformed outline')
        large = [it for it in e['items'] if E.tier(it['poly']) == 'L']
        out[wid] = dict(items=large, below_40=len(e['items']) - len(large), done=e['done'])
    open_ = [w for w in WINDOWS if not out[w]['done']]
    if open_ and not allow_not_done:
        E.fail(f'{path}: not marked as finished: {", ".join(open_)}. Nothing was computed.')
    return j, out


def pooled(per, ids, srcs, unc):
    """metric -> dict(value (mean over sources of the pooled ratio), per_source, numerator, denominator)."""
    res = {}
    for m in LARGE_METRICS:
        n, d = E.counts_of(per, ids, srcs, unc, PICK[m])
        num, den = n.sum(0), d.sum(0)
        res[m] = dict(value=float(E.ratio(n, d)), per_source=[float(a / b) if b else float('nan') for a, b in zip(num, den)],
                      numerator=num.tolist(), denominator=den.tolist())
    return res


def tables_of(per):
    out = {}
    for name, unc in (('certain particles', False), ('including uncertain', True)):
        out[name] = dict(
            counts=E.reference_counts(per, WINDOWS, unc),
            pooled={g: pooled(per, WINDOWS, srcs, unc) for g, srcs in E.SOURCE_GROUPS.items()},
            windows={w: dict(counts=E.reference_counts(per, [w], unc),
                             **{g: pooled(per, [w], srcs, unc) for g, srcs in E.SOURCE_GROUPS.items()}) for w in WINDOWS})
    return out


def num(v):
    return 'n/a' if not math.isfinite(v) else f'{v:.3f}'


def selftest(path):
    """format reading on the given file; scoring arithmetic on made-up outlines and regions only."""
    try:
        E.load_export(path)
        raise AssertionError('the old reader accepted the new format')
    except SystemExit as e:
        print('eval_crystal.load_export on this file ->', str(e)[:200])
    j, got = load_manual(path, allow_not_done=True)
    print('adapter reads the file: windows', list(got), '; outlines of 40 px or more',
          sum(len(v['items']) for v in got.values()), '; below 40 px', sum(v['below_40'] for v in got.values()))
    square = lambda x, y, s: [[x, y], [x + s, y], [x + s, y + s], [x, y + s]]
    made = [dict(poly=square(100, 100, 80), uncertain=False), dict(poly=square(400, 300, 60), uncertain=False),
            dict(poly=square(600, 80, 50), uncertain=True)]
    assert all(E.tier(m['poly']) == 'L' for m in made) and E.tier(square(0, 0, 30)) != 'L'
    refs = [dict(mask=E.fill(m['poly']), all_mask=E.fill(m['poly']), tier=E.tier(m['poly']), uncertain=m['uncertain'],
                 phase=p) for m, p in zip(made, ('gypsum', 'halite', 'other'))]
    w = dict(x0=300, y0=200, table=0, sample=0, rep=0, kind='made-up')          # not a real window
    lab = np.zeros((896, 896), np.int32)
    to = lambda x, y: (int((w['x0'] + x) * 896 / E.W), int((w['y0'] + y) * 896 / E.H))
    for i, (x, y, s) in enumerate(((100, 100, 80), (600, 80, 50)), 1):           # regions on the 1st and 3rd outline only
        (a, b), (c, d) = to(x, y), to(x + s, y + s)
        lab[b:d + 1, a:c + 1] = i
    row = E.score_window(lab, w, refs)
    assert row['det'] == [True, False, True], row['det']
    assert row['iou'][1] is None and row['iou'][0] > 0.7 and row['iou'][2] > 0.6, row['iou']
    per = {}
    for wid in WINDOWS:
        per[wid] = E.window_row(w, 0, refs if wid != 'B05' else [])               # one window without any particle
        r = row if wid != 'B05' else E.score_window(lab, w, [])
        r = {k: v for k, v in r.items() if k != 'prec'}
        per[wid]['pred'] = {s: r for g in E.SOURCE_GROUPS.values() for s in g}
    t = tables_of(per)
    c = t['certain particles']['pooled']['model']
    assert c['detection, large']['value'] == 0.5 and c['detection, large']['denominator'] == [6] * 5, c['detection, large']
    assert abs(t['including uncertain']['pooled']['eds_z4']['detection, large']['value'] - 2 / 3) < 1e-12
    assert math.isnan(t['certain particles']['windows']['B05']['model']['detection, large']['value'])
    print('scoring and pooling on made-up outlines and regions: as expected (E.references, the models and EDS were not called)')
    print('SELFTEST PASSED')


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('export')
    ap.add_argument('--selftest', action='store_true')
    ap.add_argument('--check_only', action='store_true')
    ap.add_argument('--allow_not_done', action='store_true', help='compute although a window was not marked finished (reported)')
    ap.add_argument('--ai_export', default='../crystal_manual/review/review2_2026-11-29.json')
    args = ap.parse_args(argv)
    if E.sha256_file(E.HERE) != EVAL_SHA:
        E.fail('scripts/rev/eval_crystal.py is not the version fixed by the 15th amendment')
    if args.selftest:
        return selftest(args.export)
    threads = min(int(os.environ.get('OMP_NUM_THREADS', '16')), 16)
    torch.set_num_threads(threads)
    o = Path(E.OUT_DIR).parent / 'rev_eval_extra'
    if not args.check_only and ((o / 'crystal_manual4.json').exists() or (o / 'crystal_manual4.md').exists()):
        E.fail(f'{o}/crystal_manual4.* exists; results are not overwritten')
    j, got = load_manual(args.export, args.allow_not_done)
    crystal = json.loads((Path(E.OUT_DIR) / 'crystal.json').read_text())
    if E.sha256_file(args.ai_export) != AI_EXPORT_SHA or crystal['inputs']['export_sha256'] != AI_EXPORT_SHA \
            or crystal['inputs']['code_sha256'] != EVAL_SHA:
        E.fail('crystal.json or the AI-reference export is not the one of the 15th amendment')
    ai = E.load_export(args.ai_export)[0]['windows']
    for wid in WINDOWS:
        if E.sha256_file(E.REV / f'crystal_manual/windows/png/{wid}.png') != PNG_SHA[wid]:
            E.fail(f'window image {wid} differs from the one outlined')

    meta, folds = E.window_meta(), E.window_folds()
    fold_of = lambda wid: folds[(meta[wid]['table'], meta[wid]['sample'])]
    by_fold = {}
    for wid in WINDOWS:
        by_fold.setdefault(fold_of(wid), []).append(wid)
    check = {k: next(w for w in E.MAIN if crystal['windows'][w]['fold'] == k) for k in by_fold}
    if args.check_only:
        by_fold = {k: [] for k in by_fold}
    prepared = {}
    for k, wids in sorted(by_fold.items()):
        for wid in wids + [check[k]]:
            w = meta[wid]
            refs = E.references(w, k, got[wid]['items'] if wid in got else ai[wid]['items'])
            prepared[wid] = w, refs, E.window_sem(w)
    rows = {wid: {} for wid in prepared}
    for k, wids in sorted(by_fold.items()):
        for wid in wids + [check[k]]:
            for z in (3, 4, 5):
                rows[wid][f'eds_z{z}'] = E.score_window(E.eds_labels(prepared[wid][0], z), prepared[wid][0], prepared[wid][1])
        for s in range(E.SEEDS):
            model = E.load_model(Path(E.RESULTS) / f'main_recipe_s{s}/fold{k}')
            for wid in [check[k]] + wids:
                w, refs, sem = prepared[wid]
                rows[wid][f'model_s{s}'] = E.score_window(E.grown_labels(model, sem), w, refs)
                if wid == check[k]:
                    a, b = rows[wid][f'model_s{s}'], crystal['windows'][wid]['pred'][f'model_s{s}']
                    same = a['det'] == b['det'] and a['prec'] == b['prec'] and len(a['iou']) == len(b['iou']) and all(
                        (x is None and y is None) or (x is not None and y is not None and abs(x - y) <= TOL_IOU)
                        for x, y in zip(a['iou'], b['iou']))
                    if not same:
                        E.fail(f'check window {wid}, seed {s}: crystal.json is not reproduced (threads {threads}, torch '
                               f'{torch.__version__}; crystal.json: {crystal["inputs"]["threads"]}, {crystal["inputs"]["torch"]})')
            del model
        for z in (3, 4, 5):
            if rows[check[k]][f'eds_z{z}'] != crystal['windows'][check[k]]['pred'][f'eds_z{z}']:
                E.fail(f'check window {check[k]}, EDS z={z}: crystal.json is not reproduced')
        print(f'{time.strftime("%H:%M:%S")} fold {k} done', flush=True)
    if args.check_only:
        print(f'CHECK PASSED: crystal.json reproduced on {", ".join(sorted(check.values()))} (5 seeds, EDS z=3,4,5; threads {threads}, '
              f'torch {torch.__version__}); nothing written')
        return

    per = {}
    for wid in WINDOWS:
        w, refs, _ = prepared[wid]
        per[wid] = E.window_row(w, fold_of(wid), refs, dict(done=got[wid]['done']))
        per[wid]['pred'] = {s: {k: v for k, v in r.items() if k != 'prec'} for s, r in rows[wid].items()}
        per[wid]['outlines_below_40px'] = got[wid]['below_40']
    tables = tables_of(per)
    ai_main = crystal['tables']['main windows, certain particles']['metrics']
    out = dict(protocol='20th amendment', inputs=dict(export=str(Path(args.export).resolve()), export_sha256=E.sha256_file(args.export),
               exported=j.get('exported'), started_at=j.get('started_at'), eval_crystal_sha256=EVAL_SHA,
               code_sha256=E.sha256_file(__file__), threads=threads, torch=torch.__version__),
               old_blank_page=j.get('old_blank_page'), reproduced_check_windows=check,
               not_done=[w for w in WINDOWS if not got[w]['done']], windows=per, tables=tables)
    labels = dict(model='model (5 seeds)', eds_z3='EDS z=3', eds_z4='EDS z=4', eds_z5='EDS z=5')

    def cell(metric, e):
        """pooled ratio; for the shares also the counts (model: mean over the seeds of the numerator)."""
        n, d = float(np.mean(e['numerator'])), float(np.mean(e['denominator']))
        if not d:
            return 'n/a (0)'
        if metric.startswith('mean IoU'):
            return num(e['value'])
        return f"{num(e['value'])} ({n:.1f}/{d:.0f})" if len(e['numerator']) > 1 else f"{num(e['value'])} ({n:.0f}/{d:.0f})"

    L = ['# Crystal detection on an independent manual outline of four reserve windows (protocol amendment 20)', '',
         'Reference: outlines drawn from blank by one author on B01, B02, B03 and B05, particles of at least 40 px equivalent diameter. '
         'Precision is not defined (smaller particles were not outlined). Four windows allow no interval worth quoting; none is given.',
         '', 'Outlines below 40 px, not used: ' + ', '.join(f'{w} {per[w]["outlines_below_40px"]}' for w in WINDOWS) + '.']
    if out['not_done']:
        L += ['', 'Windows NOT marked as finished: ' + ', '.join(out['not_done']) + '.']
    for name, tab in tables.items():
        L += ['', f'## {name}', '', 'Reference particles: ' + ', '.join(f'{k} {v}' for k, v in tab['counts'].items() if k != 'medium'), '',
              '| window | particles | metric | ' + ' | '.join(labels.values()) + ' |', '|' + '---|' * (3 + len(labels))]
        for w in ['all four'] + WINDOWS:
            src = tab['pooled'] if w == 'all four' else tab['windows'][w]
            n = tab['counts']['all'] if w == 'all four' else tab['windows'][w]['counts']['all']
            for m in LARGE_METRICS:
                cells = [cell(m, src[g][m]) for g in labels]
                L.append(f'| {w} | {n} | {m} | ' + ' | '.join(cells) + ' |')
    L += ['', '## For orientation: AI-assisted reference, 16 main windows, certain particles (crystal.md; not compared statistically)', '',
          '| metric | ' + ' | '.join(labels.values()) + ' |', '|' + '---|' * (1 + len(labels))]
    L += [f'| {m} | ' + ' | '.join(num(ai_main[m][g]['value']) for g in labels) + ' |' for m in LARGE_METRICS]
    L += ['', 'Model values are computed per seed and then averaged over the five seeds. In brackets: detected or matched particles '
          '(model: mean over the seeds) / reference particles. Checked before scoring: crystal.json reproduced on '
          + ', '.join(sorted(check.values())) + '.']
    E.write_atomic(o / 'crystal_manual4.json', json.dumps(out))
    E.write_atomic(o / 'crystal_manual4.md', '\n'.join(L) + '\n')
    print(f'wrote {o}/crystal_manual4.json and .md')


if __name__ == '__main__':
    main()
