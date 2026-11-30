#!/usr/bin/env python
"""Protocol section 2: choose the main model (and the configuration of the three strongest baselines) on development data only.

usage: python scripts/rev/eval_select.py [--config x.json] [--allow_incomplete] [--force]

Reads, and by an audit-hook guard can only read:
    recipe split dev runs      <results>/<run>/fold{0..4}/pred_val.npz      (data/splits/cv5_seed2026.json validation sets)
    session dev split runs     <results>/<run>/fold{0..4}/pred_test.npz     (cache/splits/session_dev5.json evaluation days)
pred_test.npz of recipe or session runs, every metrics.json, log and checkpoint are refused (PermissionError).

    R     = recipe dev:  R^2 per salt on each fold's validation set, mean over 3 salts, 5 folds, 5 seeds
    S     = session dev: R^2 per salt on the pooled droplets of the 5 evaluation days, mean over 3 salts, 5 seeds
    P     = (R + S) / 2
Eligible: P(c) - P(C0) >= 0.012 and R(c) - R(C0) >= -0.01 and S(c) - S(C0) >= -0.01. Several eligible: their combination
is trained and used if its P is not below the best single eligible candidate, else that single. None eligible: C0.
Nested per-fold sensitivity (recipe split): the same rule per outer fold k with the validation score of fold k alone.

Writes <out>/selection.json (read by eval_primary.py), selection_dev.md / .csv (supplement table).
Exit code 0: selection locked; 2: a combination has to be trained first; 3: provisional (--allow_incomplete); 1: error.
"""
import argparse
import datetime
import json
import os
import sys
from itertools import combinations

import numpy as np

from eval_common import (COLS, N_FOLDS, ROOT, SALTS, EvalError, Meta, Split, check_dev_split, discover, fail, fmt, install_read_guard,
                         load_group, md_table, pred_file, protocol_info, r2_runs, mae_runs, run_entry, sha256, write_csv, write_json)
from eval_config import add_args, from_args

THRESH, NODEG, EPS, REF = 0.012, 0.01, 1e-9, 'C0'
FNAME = {'recipe': ('recipe', 'val'), 'sessiondev': ('sessiondev', 'test')}       # tag -> (split, part) read for selection


def combo_name(members):
    return ''.join(sorted(members))


def decide(scores, singles, ref=REF, thr=THRESH, nodeg=NODEG):
    """Rules 2-4. scores: {candidate: {'R': recipe dev, 'S': session dev}} for every evaluated candidate (singles and
    combinations); singles: candidates changing one thing (incl. ref), in protocol order."""
    P = {c: (v['R'] + v['S']) / 2 for c, v in scores.items()}
    table = {}
    for c, v in scores.items():
        d = dict(P=P[c], dP=P[c] - P[ref], dR=v['R'] - scores[ref]['R'], dS=v['S'] - scores[ref]['S'])
        d['passes_rule2'] = bool(c != ref and d['dP'] >= thr - EPS and d['dR'] >= -nodeg - EPS and d['dS'] >= -nodeg - EPS)
        table[c] = d
    eligible = [c for c in singles if c != ref and c in scores and table[c]['passes_rule2']]
    out = dict(table=table, eligible=eligible, combo=None, best_single=None)
    if not eligible:
        return dict(out, final=ref, status='final', reason=f'no candidate eligible: keep {ref}')
    best = max(eligible, key=lambda c: (P[c], -singles.index(c)))
    out['best_single'] = best
    if len(eligible) == 1:
        return dict(out, final=best, status='final', reason='one eligible candidate')
    name = combo_name(eligible)
    out['combo'] = dict(name=name, members=eligible, evaluated=name in scores)
    if name not in scores:
        return dict(out, final=None, status='combo_required', reason=f'{len(eligible)} eligible: train and evaluate the combination {name} on both dev sets')
    use = P[name] >= P[best] - EPS
    out['combo'].update(P=P[name], used=bool(use), combo_passes_rule2=table[name]['passes_rule2'])
    return dict(out, final=name if use else best, status='final',
                reason=f"combination P {P[name]:.4f} {'>=' if use else '<'} best single {best} P {P[best]:.4f}")


def decide_fold(v, singles, ref=REF, thr=THRESH):
    """The same rule on one outer fold: v = {candidate: validation score of that fold (mean over seeds)}. With one dev set the
    no-degradation condition is implied by the threshold. A combination is considered only when it was trained for exactly
    the fold's eligible set; otherwise the best single eligible candidate is taken and the missing combination is listed."""
    eligible = [c for c in singles if c != ref and c in v and v[c] - v[ref] >= thr - EPS]
    out = dict(eligible=eligible, combo_missing=None)
    if not eligible:
        return dict(out, choice=ref)
    best = max(eligible, key=lambda c: (v[c], -singles.index(c)))
    if len(eligible) > 1:
        name = combo_name(eligible)
        if name in v:
            return dict(out, choice=name if v[name] >= v[best] - EPS else best)
        out['combo_missing'] = name
    return dict(out, choice=best)


def lock_changes(old, new):
    """differences of a new final selection from the locked one; a nested change is explained only if the locked file
    listed the combination of that fold as not trained."""
    out = dict(finals={}, nested={}, nested_not_explained={})
    for fam in sorted(set(old['families']) | set(new['families'])):
        a, b = old['families'].get(fam), new['families'].get(fam)
        if a is None or b is None or a['final'] != b['final']:
            out['finals'][fam] = (a and a['final'], b and b['final']); continue
        for k, (x, y) in enumerate(zip(a['nested']['per_fold'], b['nested']['per_fold'])):
            if x != y:
                missing = {int(f) for f in a['nested']['combos_missing']}
                out['nested' if k in missing else 'nested_not_explained'][f'{fam} fold {k}'] = (x, y)
    return out


def recipe_fold_scores(g):
    """-> r2, mae arrays (F, S, 10) of every fold of a group."""
    return np.stack([r2_runs(p, y) for p, y in zip(g.P, g.Y)]), np.stack([mae_runs(p, y) for p, y in zip(g.P, g.Y)])


def dev_metrics(rec, ses):
    r, m = recipe_fold_scores(rec)
    if not np.isfinite(r[..., :3]).all(): fail(f'{rec.name}: a salt R^2 is undefined on a recipe validation set')
    _, P, Y = ses.pooled()
    sr, sm = r2_runs(P, Y), mae_runs(P, Y)
    if not np.isfinite(sr[:, :3]).all(): fail(f'{ses.name}: a salt R^2 is undefined on the pooled session dev set')
    R_seed, S_seed = r[..., :3].mean((0, 2)), sr[:, :3].mean(1)
    return dict(R=float(R_seed.mean()), S=float(S_seed.mean()), R_seed=R_seed.tolist(), S_seed=S_seed.tolist(),
                recipe=dict(R2={c: float(r[..., j].mean()) for j, c in enumerate(COLS)}, MAE={c: float(m[..., j].mean()) for j, c in enumerate(COLS)}),
                sessiondev=dict(R2={c: float(sr[:, j].mean()) for j, c in enumerate(COLS)}, MAE={c: float(sm[:, j].mean()) for j, c in enumerate(COLS)}))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0]); add_args(ap)
    ap.add_argument('--seeds', type=int, help='required seed runs per candidate (default from the configuration: 5)')
    ap.add_argument('--allow_incomplete', action='store_true', help='report what exists; the selection is marked provisional and cannot be used by eval_primary.py')
    ap.add_argument('--force', action='store_true', help='overwrite a locked selection.json that records a different decision')
    args = ap.parse_args(argv)
    cfg, results, out = from_args(args, ROOT)
    if out.resolve() == results or results in out.resolve().parents: fail('the output directory must not lie inside the results directory')
    n_seed = args.seeds or cfg['dev']['seeds']
    meta = Meta(cfg['meta'])
    splits = {t: Split(t, cfg['splits'][t], meta) for t in ('recipe', 'session', 'sessiondev')}
    notes = check_dev_split(splits['sessiondev'], splits['session'], meta)
    families = cfg['dev']['families']

    # ---- discovery (directory listing and file existence only)
    def entry(fam, cand, tag):
        return cfg['dev'].get('overrides', {}).get(f'{fam}/{cand}/{tag}') or cfg['dev']['run'].format(family=fam, cand=cand, tag=tag)

    found, allowed, used, computed_test = {}, [], {'recipe': set(), 'sessiondev': set()}, []
    for fam, singles in families.items():
        if REF not in singles: fail(f'family {fam} has no reference candidate {REF}')
        others = [c for c in singles if c != REF]
        cands = list(singles) + [combo_name(c) for n in range(2, len(others) + 1) for c in combinations(others, n)]
        for cand in cands:
            for tag, (_, part) in FNAME.items():
                fname = f'pred_{part}.npz'
                complete, incomplete = discover(results, entry(fam, cand, tag), fname)
                per_fold = {f: discover(results, entry(fam, cand, tag), fname, folds=[f])[0] for f in range(N_FOLDS)}
                if tag == 'recipe':                                     # existence test only: dev runs must use --skip_test 1
                    names = ['pred_test.npz'] + ([] if (out / 'selection.json').exists() else ['pred_test_eval.npz'])
                    computed_test += [f'{n}/fold{f}/{x}' for f, runs in per_fold.items() for _, n in runs for x in names if pred_file(results, n, f, x).exists()]
                found[fam, cand, tag] = dict(complete=complete, incomplete=incomplete, per_fold=per_fold)
                for f, runs in per_fold.items():
                    for _, name in runs:
                        used[tag].add(name); allowed.append(pred_file(results, name, f, fname))
    shared = used['recipe'] & used['sessiondev']
    formal = [cfg['formal']['ours'][s] for s in ('recipe', 'session')] + [v[s] for v in cfg['formal']['baselines'].values() for s in v]
    formal_dirs = {n for e in formal for res_, spec in [run_entry(e, results)[:2]] if res_ == results for _, n in discover(res_, spec, 'pred_test.npz', folds=[], marker=None)[0]}
    if shared: fail(f'runs listed both as recipe and as session dev runs (their pred_test.npz would be a formal test file): {sorted(shared)}')
    if used['sessiondev'] & formal_dirs: fail(f'session dev runs that are also formal test runs: {sorted(used["sessiondev"] & formal_dirs)}')
    opened = set()
    install_read_guard(allowed, [results], opened)

    # ---- metrics
    fams, problems, warnings = {}, [], list(notes)
    if computed_test:
        warnings.append(f'protocol section 2: {len(computed_test)} test prediction files exist in recipe dev runs (not read here); development runs must be trained with --skip_test 1, e.g. {computed_test[:3]}')
    for fam, singles in families.items():
        res, groups = {}, {}
        ref_seeds = [s for s, _ in found[fam, REF, 'recipe']['complete']]
        for cand in sorted({c for f_, c, _ in found if f_ == fam}, key=lambda c: (c not in singles, len(c), c)):
            fr, fs = found[fam, cand, 'recipe'], found[fam, cand, 'sessiondev']
            exists = any(v for x in (fr, fs) for v in x['per_fold'].values()) or fr['incomplete'] or fs['incomplete']
            if cand not in singles and not exists: continue
            issue = []
            for tag, x in (('recipe', fr), ('sessiondev', fs)):
                seeds = [s for s, _ in x['complete']]
                if len(seeds) != n_seed: issue.append(f'{tag}: {len(seeds)} complete seed runs, {n_seed} required ({entry(fam, cand, tag)})')
                elif seeds != ref_seeds: issue.append(f'{tag}: seeds {seeds} differ from those of {REF} {ref_seeds}')
                if x['incomplete']: issue.append(f'{tag}: incomplete runs {x["incomplete"]}')
            if issue:
                (problems if cand in singles else warnings).extend(f'{fam}/{cand} {i}' for i in issue)
            complete = fr['complete'] and fs['complete'] and (not issue or (args.allow_incomplete and cand in singles))
            if not complete: continue
            g = {tag: load_group(f'{fam}/{cand}/{tag}', results, [n for _, n in found[fam, cand, tag]['complete']], splits[sp], part, meta)
                 for tag, (sp, part) in FNAME.items()}
            groups[cand] = g
            res[cand] = dict(dev_metrics(g['recipe'], g['sessiondev']), runs={tag: g[tag].runs for tag in FNAME})
        # sanity: identical predictions point to a flag that was not applied
        names = list(res)
        for a, b in combinations(names, 2):
            if all(len(x) == len(y) and all(p.shape == q.shape and np.array_equal(p, q) for p, q in zip(x, y))
                   for x, y in [(groups[a][t].P, groups[b][t].P) for t in FNAME]):
                warnings.append(f'{fam}: {a} and {b} have identical predictions - check the run arguments')
        for c in names:
            for t in FNAME:
                P = groups[c][t].P
                if any(all(np.array_equal(p[i], p[j]) for p in P) for i, j in combinations(range(P[0].shape[0]), 2)):
                    warnings.append(f'{fam}/{c} {t}: two seed runs have identical predictions')
        if REF not in res:
            problems.append(f'{fam}: reference {REF} has no complete development runs'); continue
        scores = {c: dict(R=v['R'], S=v['S']) for c, v in res.items()}
        d = decide(scores, [c for c in singles if c in res])
        for c, v in res.items():
            v.update(d['table'][c])
            dP = (np.add(v['R_seed'], v['S_seed']) / 2 - np.add(res[REF]['R_seed'], res[REF]['S_seed']) / 2) if len(v['R_seed']) == len(res[REF]['R_seed']) == len(v['S_seed']) == len(res[REF]['S_seed']) else None
            v['dP_seed_se'] = float(dP.std(ddof=1) / np.sqrt(len(dP))) if dP is not None and len(dP) > 1 and c != REF else None
        # nested per-fold choice: only validation data of the outer fold
        nested = []
        for f in range(N_FOLDS):
            v = {}
            for cand in sorted({c for f_, c, _ in found if f_ == fam}):
                runs = found[fam, cand, 'recipe']['per_fold'][f]
                if len(runs) != n_seed and not (args.allow_incomplete and cand in singles and runs): continue
                if [s for s, _ in runs] != [s for s, _ in found[fam, REF, 'recipe']['per_fold'][f]]: continue
                g = load_group(f'{fam}/{cand}/fold{f}', results, [n for _, n in runs], splits['recipe'], 'val', meta, folds=[f])
                v[cand] = float(recipe_fold_scores(g)[0][0, :, :3].mean())
            nd = decide_fold(v, [c for c in singles if c in v])
            nested.append(dict(fold=f, scores=v, **nd))
        fams[fam] = dict(final=d['final'], status=d['status'], reason=d['reason'], eligible=d['eligible'], combo=d['combo'], best_single=d['best_single'],
                         candidates=res, nested=dict(per_fold=[n['choice'] for n in nested], detail=nested,
                                                     folds_differing_from_global=[n['fold'] for n in nested if n['choice'] != d['final']],
                                                     combos_missing={n['fold']: n['combo_missing'] for n in nested if n['combo_missing']}))

    if problems and not args.allow_incomplete:
        fail('development runs incomplete:\n  ' + '\n  '.join(problems) + '\n(use --allow_incomplete for a provisional report)')
    status = 'provisional' if problems else 'combo_required' if any(v['status'] == 'combo_required' for v in fams.values()) else 'final'
    ours = fams.get('ours')
    needed = {}
    if ours and ours['final']:
        for f, c in enumerate(ours['nested']['per_fold']):
            if c != ours['final']: needed.setdefault(c, []).append(f)
    inputs = {str(p): sha256(p) for p in sorted(opened) if p.endswith('.npz')}
    sel = dict(created=datetime.datetime.now().astimezone().isoformat(timespec='seconds'), status=status, protocol=protocol_info(),
               rule=dict(threshold=THRESH, no_degradation=NODEG, tolerance=EPS, reference=REF, seeds=n_seed), results=str(results),
               splits={t: dict(path=str(s.path), sha256=sha256(s.path)) for t, s in splits.items()}, run_template=cfg['dev']['run'],
               problems=problems, warnings=warnings, families=fams, nested_formal_needed=needed, inputs=inputs)

    # ---- lock: a final selection is not silently replaced
    lock = out / 'selection.json'
    target = lock if status == 'final' else out / f'selection_{status}.json'
    if lock.exists():
        old = json.loads(lock.read_text())
        if status != 'final':
            warnings.append(f'a locked selection exists at {lock}; it was left unchanged')
        elif args.force:
            os.replace(lock, out / f"selection_replaced_{datetime.datetime.now():%Y%m%d_%H%M%S}.json")
            warnings.append('--force: the earlier locked selection was replaced (a copy is kept); record this in the protocol revision log')
        else:
            changed = lock_changes(old, sel)
            if changed['finals'] or changed['nested_not_explained']:
                fail(f'{lock} is locked with a different decision: {changed}. Use --force only with a protocol revision note.')
            if changed['nested']:    # only folds whose combination was missing before and has been trained since
                os.replace(lock, out / 'selection_before_nested_update.json')
                warnings.append(f"nested choices updated after missing combinations were trained: {changed['nested']}")
            else:
                target = out / 'selection_rerun.json'
                warnings.append(f"same decision as the locked selection, which is kept ({'same' if old['inputs'] == sel['inputs'] else 'DIFFERENT'} input files)")
    write_json(target, sel)

    # ---- supplement table (all development results, protocol rule 6)
    head = ['family', 'candidate', 'seeds'] + [f'recipe R2 {s}' for s in SALTS] + ['R (recipe)'] + [f'recipe MAE {s}' for s in SALTS] + \
           [f'session-dev R2 {s}' for s in SALTS] + ['S (session dev)'] + [f'session-dev MAE {s}' for s in SALTS] + \
           ['P', 'dP', 'dR', 'dS', 'SE(dP) seeds', 'eligible', 'selected']
    rows = []
    for fam, v in fams.items():
        for c, m in v['candidates'].items():
            rows.append([fam, c, len(m['R_seed'])] + [fmt(m['recipe']['R2'][s], 4) for s in SALTS] + [fmt(m['R'], 4)] +
                        [fmt(m['recipe']['MAE'][s], 4) for s in SALTS] + [fmt(m['sessiondev']['R2'][s], 4) for s in SALTS] + [fmt(m['S'], 4)] +
                        [fmt(m['sessiondev']['MAE'][s], 4) for s in SALTS] + [fmt(m['P'], 4)] +
                        ([fmt(m[k], 4, True) for k in ('dP', 'dR', 'dS')] if c != REF else ['--'] * 3) + [fmt(m['dP_seed_se'], 4),
                        'yes' if c in v['eligible'] else '', 'SELECTED' if c == v['final'] else ''])
    write_csv(out / 'selection_dev.csv', head, rows)
    md = [f'# Development results and selection ({status})', '', f"Threshold on dP: {THRESH}; maximal degradation per dev set: {NODEG}; seeds: {n_seed}.", '', md_table(head, rows)]
    for fam, v in fams.items():
        md += [f'## {fam}', '', f"Selected: **{v['final']}** ({v['reason']}).", '', 'Nested per-fold choice (validation score of the outer fold only):', '']
        cs = sorted({c for n in v['nested']['detail'] for c in n['scores']}, key=lambda c: (len(c), c))
        md.append(md_table(['fold'] + cs + ['choice', 'combination not trained'], [[n['fold']] + [fmt(n['scores'].get(c), 4) for c in cs] + [n['choice'], n['combo_missing'] or ''] for n in v['nested']['detail']]))
    if problems or warnings: md += ['## Problems and warnings', ''] + [f'- {x}' for x in problems + warnings]
    (out / 'selection_dev.md').write_text('\n'.join(md) + '\n')

    for fam, v in fams.items():
        print(f"{fam:30s} selected {v['final']}  eligible {v['eligible']}  nested {v['nested']['per_fold']}  | " +
              ' '.join(f"{c}:P={m['P']:.4f}" for c, m in v['candidates'].items()))
        if v['status'] == 'combo_required': print(f"  -> {v['reason']}")
        if v['nested']['combos_missing']: print(f"  nested: combinations not trained for the fold's eligible set {v['nested']['combos_missing']}")
    if needed: print(f'formal stage: recipe test predictions are also needed for the nested choices {needed} (runs {cfg["formal"]["nested"]})')
    for w in warnings: print('WARNING', w)
    for p in problems: print('PROBLEM', p)
    print(f'status {status}; wrote {target}; read {len(inputs)} prediction files')
    return {'final': 0, 'combo_required': 2, 'provisional': 3}[status]


if __name__ == '__main__':
    try:
        sys.exit(main())
    except EvalError as e:
        print(f'ERROR: {e}', file=sys.stderr); sys.exit(1)
