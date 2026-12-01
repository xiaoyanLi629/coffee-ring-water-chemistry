#!/usr/bin/env python
"""Crystal detection on the outlines of the nine reserve windows of the author's check.

Windows: B01, B02, B03, B05 and the further windows B09 to B13 drawn on 30 November (see revision/README.md).
Derived from eval_crystal_manual4.py (sha256 0a40c272...) by exact substitutions: the windows are those of the export
(each must be registered with the sha256 of its image), the further windows take their position and droplet from
crystal_manual/windows_extra/windows_extra.json, and the output files carry a tag. Scoring, pooling and the reproduction
check are unchanged.

usage (cwd = revision/work):
  python scripts/rev_extra/eval_crystal_manualB.py --selftest <a file in the click format>     # format and arithmetic only
  OMP_NUM_THREADS=16 python scripts/rev_extra/eval_crystal_manualB.py <a file> --check_only   # reproduction check only
  OMP_NUM_THREADS=16 python scripts/rev_extra/eval_crystal_manualB.py <a file> --tag author|completed|added

All reference, prediction, detection and matching definitions are the functions of scripts/rev/eval_crystal.py (imported,
not changed). Differences, all forced by the annotation rule: only outlines of at least 40 px equivalent diameter exist
as references; precision is not reported; no interval is computed from so few windows; windows are listed one by one.
Before the windows of the input file are scored, one already evaluated AI-reference window per fold is scored again with the same
loaded models and must reproduce crystal.json; otherwise the program stops and nothing is written.
--check_only runs the reproduction check alone: nothing of the windows of the input file is read from EDS, targets or models, nothing is written.
--selftest reads the export and exercises the scoring functions on made-up outlines and made-up regions: it opens no model,
no EDS map and no droplet target (the two window lists are read for the registered ids and hashes only), and it prints no
score of any real window. It needs a file with at least two windows (use a merged file).
The file must be the set that --tag names and must hold all nine windows; --subset lifts the second condition and marks the output name.
Output: results/rev_eval_extra/crystal_manualB_<tag>.json and .md (never overwritten).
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
FIRST = ['B01', 'B02', 'B03', 'B05']
WINDOWS = list(FIRST)                                 # replaced by the windows of the export when it is read
EXTRA_JSON = E.REV / 'crystal_manual/windows_extra/windows_extra.json'
EXTRA_SHA = '04575bd2dd93a0d425c95d0e3395672c26ea5ad6b163f4dbd5748478fa494d0d'     # draw of 30 November (amendment 25)
WINDOWS_SHA = '8852e13953868f88a42f7a6087521f29101dfcdbcd9cf04ba184ecb2f481ab33'   # windows.json of 26 November
EXPECTED = FIRST + ['B09', 'B10', 'B11', 'B12', 'B13']   # the nine windows given to the author (amendments 20, 25, 27)
CONTENT = dict(completed='all outlines of the completed set',
               added='the completed set without the unchanged outlines of the author click exports')
PNG_SHA = dict(B01='8b05a3bc5906e7d7d65ffe24e83001bf8c4e98c23ffdd8077a91c5c152dd0af6',
               B02='8793c65749b9256fdc03b51e74e2a9057b4cf430fc27712457a38d32ca110891',
               B03='86f3d974931e0522b724d459b4be4cd31c2aa7822ae5c3f356db47a5621ea9a2',
               B05='e15dc3399496e00af932592120f6b1a9fe7410fcc232de529a0b26f81429e61f')
AI_EXPORT_SHA = '1ac7ada2c5b9e0b0027f225593aec53d22061eb1ad5c67731d66077dd20d446c'  # second review, 15th amendment


def registry():
    """id -> (sha256 of the window image, image file, entry of the window list) for every window that may be evaluated here."""
    if E.sha256_file(EXTRA_JSON) != EXTRA_SHA:
        E.fail('windows_extra.json is not the file of the draw of 30 November')
    if E.sha256_file(E.WINDOWS_JSON) != WINDOWS_SHA:
        E.fail('windows.json is not the file of the draw of 26 November')
    meta = E.window_meta()
    reg = {w: (PNG_SHA[w], E.REV / f'crystal_manual/windows/png/{w}.png', meta[w]) for w in FIRST}
    for e in json.loads(Path(EXTRA_JSON).read_text())['reserve']:
        if e['id'] in reg:
            E.fail(f'window id {e["id"]} is registered twice')
        reg[e['id']] = (e['png_sha256'], E.REV / f'crystal_manual/windows_extra/png/{e["id"]}.png', e)
    return reg


def check_set(path, j, tag, subset):
    """the file must be the set that the tag names, and hold the nine windows unless --subset is given."""
    src = {it.get('source') for e in j['windows'].values() for it in e['items']}
    if tag == 'author':
        ok = j.get('procedure') == 'author-click-sam-outline' and src <= {'click', 'hand'}
    elif tag == 'completed':
        ok = j.get('content') == CONTENT['completed'] and src <= {'author-click', 'ai-added', 'author-review'}
    else:
        ok = j.get('content') == CONTENT['added'] and src <= {'ai-added', 'author-review'}
    if not ok:
        E.fail(f'{path}: this file is not the set "{tag}" (procedure {j.get("procedure")!r}, content {j.get("content")!r}, sources {sorted(map(str, src))})')
    if sorted(j['windows']) != EXPECTED and not subset:
        E.fail(f'{path}: windows {sorted(j["windows"])}, expected the nine windows {EXPECTED}; give --subset to score a part of them')
    if sorted(j['windows']) == EXPECTED and subset:
        E.fail(f'{path}: holds all nine windows; do not give --subset')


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
    global WINDOWS
    reg = registry()
    WINDOWS = sorted(j['windows'])
    if not WINDOWS or any(w not in reg for w in WINDOWS):
        E.fail(f'{path}: windows {WINDOWS}, registered are {sorted(reg)}')
    out = {}
    for wid in WINDOWS:
        e = j['windows'][wid]
        if e.get('image_sha256') != reg[wid][0]:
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
        per[wid] = E.window_row(w, 0, refs if wid != WINDOWS[-1] else [])        # one window without any particle
        r = row if wid != WINDOWS[-1] else E.score_window(lab, w, [])
        r = {k: v for k, v in r.items() if k != 'prec'}
        per[wid]['pred'] = {s: r for g in E.SOURCE_GROUPS.values() for s in g}
    t = tables_of(per)
    c = t['certain particles']['pooled']['model']
    assert len(WINDOWS) > 1, 'the self-test needs at least two windows'
    assert c['detection, large']['value'] == 0.5 and c['detection, large']['denominator'] == [2 * (len(WINDOWS) - 1)] * 5, c['detection, large']
    assert abs(t['including uncertain']['pooled']['eds_z4']['detection, large']['value'] - 2 / 3) < 1e-12
    assert math.isnan(t['certain particles']['windows'][WINDOWS[-1]]['model']['detection, large']['value'])
    print('scoring and pooling on made-up outlines and regions: as expected (E.references, the models and EDS were not called)')
    print('SELFTEST PASSED')


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('export')
    ap.add_argument('--selftest', action='store_true')
    ap.add_argument('--check_only', action='store_true')
    ap.add_argument('--allow_not_done', action='store_true', help='compute although a window was not marked finished (reported)')
    ap.add_argument('--ai_export', default='../crystal_manual/review/review2_2026-11-29.json')
    ap.add_argument('--tag', choices=['author', 'completed', 'added'], help='which set the file holds; part of the output file names')
    ap.add_argument('--subset', action='store_true', help='the file holds only a part of the nine windows (marked in the output names)')
    args = ap.parse_args(argv)
    if E.sha256_file(E.HERE) != EVAL_SHA:
        E.fail('scripts/rev/eval_crystal.py is not the version fixed by the 15th amendment')
    if args.selftest:
        return selftest(args.export)
    threads = min(int(os.environ.get('OMP_NUM_THREADS', '16')), 16)
    torch.set_num_threads(threads)
    o = Path(E.OUT_DIR).parent / 'rev_eval_extra'
    if not args.check_only and not args.tag:
        E.fail('give --tag author, completed or added')
    stem = f'crystal_manualB_{args.tag}' + ('_subset' if args.subset else '')
    if not args.check_only and ((o / f'{stem}.json').exists() or (o / f'{stem}.md').exists()):
        E.fail(f'{o}/{stem}.* exists; results are not overwritten')
    j, got = load_manual(args.export, args.allow_not_done)
    if not args.check_only:
        check_set(args.export, j, args.tag, args.subset)
    elif sorted(j['windows']) != EXPECTED:
        print('note: the file does not hold the nine windows:', sorted(j['windows']))
    crystal = json.loads((Path(E.OUT_DIR) / 'crystal.json').read_text())
    if E.sha256_file(args.ai_export) != AI_EXPORT_SHA or crystal['inputs']['export_sha256'] != AI_EXPORT_SHA \
            or crystal['inputs']['code_sha256'] != EVAL_SHA:
        E.fail('crystal.json or the AI-reference export is not the one of the 15th amendment')
    ai = E.load_export(args.ai_export)[0]['windows']
    reg = registry()
    for wid in WINDOWS:
        if E.sha256_file(reg[wid][1]) != reg[wid][0]:
            E.fail(f'window image {wid} differs from the one outlined')

    meta, folds = {**E.window_meta(), **{w: reg[w][2] for w in WINDOWS}}, E.window_folds()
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
    out = dict(protocol='PROTOCOL.md, amendments on the author check of the reserve windows (20 and 23 to 28, and the entry made before this run)',
               set=args.tag, subset=bool(args.subset), matching_metrics_reported=(args.tag != 'added'),
               windows_evaluated=list(WINDOWS), procedure=j.get('procedure'), content=j.get('content'), inputs=dict(export=str(Path(args.export).resolve()), export_sha256=E.sha256_file(args.export),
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

    what = dict(author='particles identified by one author by clicking; outlines drawn by Segment Anything from these clicks (source "click") or drawn '
                       'by the author in the click page (source "hand"), accepted by the author',
                completed='the completed set as frozen: the click outlines of the author that remain, the outlines added by the AI-assisted completion '
                          'that remain, and the outlines drawn in the author\'s review (see the procedure line for which windows the author reviewed)',
                added='the completed set without the unchanged click outlines of the author')[args.tag]
    L = [f'# Crystal detection on the reserve windows of the author\'s check, set "{args.tag}"' + (' (SUBSET of the windows)' if args.subset else ''), '',
         f'Input file: {Path(args.export).name}, sha256 {out["inputs"]["export_sha256"]}.', '',
         f'Procedure recorded in the file: {j.get("procedure")}.' + (f' Content recorded in the file: {j.get("content")}.' if j.get('content') else ''), '',
         f'Reference: {what}. Windows: ' + ', '.join(WINDOWS) + '. Only outlines of at least 40 px equivalent diameter are used. '
         'Precision is not defined (smaller particles were not outlined completely). So few windows allow no interval worth quoting; none is given.',
         '', 'Outlines below 40 px, not used: ' + ', '.join(f'{w} {per[w]["outlines_below_40px"]}' for w in WINDOWS) + '.']
    if out['not_done']:
        L += ['', 'Windows NOT marked as finished: ' + ', '.join(out['not_done']) + '.']
    for name, tab in tables.items():
        L += ['', f'## {name}', '', 'Reference particles: ' + ', '.join(f'{k} {v}' for k, v in tab['counts'].items() if k != 'medium'), '',
              '| window | particles | metric | ' + ' | '.join(labels.values()) + ' |', '|' + '---|' * (3 + len(labels))]
        for w in ['all windows'] + WINDOWS:
            src = tab['pooled'] if w == 'all windows' else tab['windows'][w]
            n = tab['counts']['all'] if w == 'all windows' else tab['windows'][w]['counts']['all']
            for m in (LARGE_METRICS if args.tag != 'added' else [x for x in LARGE_METRICS if x.startswith('detection')]):
                cells = [cell(m, src[g][m]) for g in labels]
                L.append(f'| {w} | {n} | {m} | ' + ' | '.join(cells) + ' |')
    L += ['', '## For orientation: AI-assisted reference, 16 main windows, certain particles (crystal.md; not compared statistically)', '',
          '| metric | ' + ' | '.join(labels.values()) + ' |', '|' + '---|' * (1 + len(labels))]
    L += [f'| {m} | ' + ' | '.join(num(ai_main[m][g]['value']) for g in labels) + ' |' for m in LARGE_METRICS]
    L += ['', 'Model values are computed per seed and then averaged over the five seeds. In brackets: detected or matched particles '
          '(model: mean over the seeds) / reference particles. Checked before scoring: crystal.json reproduced on '
          + ', '.join(sorted(check.values())) + '.']
    L += ['', 'In the rows of detection and of matching, "n/a (0)" means that the row has no reference particle. In the rows of the mean IoU the number '
          'in brackets would be the number of matched pairs: "n/a (0)" means that no particle of the row was matched, and "n/a" without brackets '
          '(model only) that at least one of the five runs matched none, so that the mean over the runs is not defined.']
    if args.tag == 'added':
        L += ['', 'The two matching rows are not listed for this set: matching is one to one among the outlines of one file, and this file lacks the '
              'author\'s click outlines, so that a predicted region could be matched to an added outline although it belongs to an outline of the author.']
    E.write_atomic(o / f'{stem}.json', json.dumps(out))
    E.write_atomic(o / f'{stem}.md', '\n'.join(L) + '\n')
    print(f'wrote {o}/{stem}.json and .md')


if __name__ == '__main__':
    main()
