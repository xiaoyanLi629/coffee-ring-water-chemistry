#!/usr/bin/env python
"""Protocol section 4: the two pre-specified primary comparisons on the formal test sets (run only after the selection is locked).

usage: python scripts/rev/eval_primary.py [--config x.json] [--selection results/rev_eval/selection.json]

For the recipe split and for the session (day held out) split: our single model (mean over its seed runs) against the strongest
single SEM-only baseline, metric = R^2 per salt averaged over the 3 salts; recipe split fold-mean, session split pooled.
Strongest baseline = highest value of that metric on that test set among all baselines (the choice least favourable to us);
the baseline that is strongest on the validation sets is reported as well. 95% interval: paired recipe bootstrap, 1000 draws.
    interval above 0      -> superior          interval contains 0 -> comparable          interval below 0 -> inferior
Nested per-fold sensitivity (recipe split, protocol 2.5): fold k takes the candidate chosen with fold k's validation set only
(selection.json); if this leads to a different claim than the global choice, the nested result is the primary one.
Writes <out>/primary.json and primary.md.
"""
import argparse
import datetime
import json
import sys
from pathlib import Path

from eval_common import (CLAIM_ZH, N_BOOT, N_FOLDS, PRIMARY_MODE, ROOT, SALTS, EvalError, Group, Meta, Split, boot_values, check_same_droplets, claim_of,
                         difference, discover, evaluate, fail, fmt, fmt_ci, load_group, md_table, pred_file, protocol_info, recipe_resamples, run_entry, sha256, write_json)
from eval_config import LABEL, add_args, from_args

MAIN = 'R2_mean3'
SECONDARY = [f'R2_{s}' for s in SALTS] + ['MAE_mean3'] + [f'MAE_{s}' for s in SALTS] + ['R2_el7']


def load_formal(label, results, spec, split, meta, problems, part='test', fname=None, folds=range(N_FOLDS), strict=True):
    """-> (group, seed numbers) of the complete seed runs of `spec`, or (None, None) with the reason appended to problems."""
    results, spec, default_file, marker = run_entry(spec, results, part)
    fname = fname or default_file
    complete, incomplete = discover(results, spec, fname, folds=folds, marker=marker)
    if incomplete: problems.append(f'{label} ({split.tag} {part}): incomplete runs {incomplete}')
    if not complete or (strict and incomplete):
        if not complete: problems.append(f'{label} ({split.tag} {part}): no complete run for {spec}')
        return None, None
    return load_group(label, results, [n for _, n in complete], split, part, meta, fname=fname, folds=folds), [s for s, _ in complete]


def composite(label, groups):
    """one group from one single-fold group per outer fold (nested choice); seed run i of every fold forms run i."""
    return Group(label, [g.ids[0] for g in groups], [g.P[0] for g in groups], [g.Y[0] for g in groups], ['|'.join(g.runs) for g in groups])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0]); add_args(ap)
    ap.add_argument('--selection', help='selection.json of eval_select.py (default <out>/selection.json)')
    ap.add_argument('--allow_provisional', action='store_true', help='run without a locked selection or with missing runs; every result is marked provisional')
    ap.add_argument('--n_boot', type=int, default=N_BOOT)
    args = ap.parse_args(argv)
    cfg, results, out = from_args(args, ROOT)
    sel_path = Path(args.selection) if args.selection else out / 'selection.json'
    if not sel_path.is_absolute() and args.selection: sel_path = ROOT / sel_path
    sel = json.loads(sel_path.read_text()) if sel_path.is_file() else None
    provisional = []
    if sel is None or sel.get('status') != 'final':
        if not args.allow_provisional:
            fail(f'no locked selection at {sel_path} (status {None if sel is None else sel.get("status")}); formal test results are computed only after eval_select.py has locked the model')
        provisional.append('no locked selection')
    ours_sel = (sel or {}).get('families', {}).get('ours') or {}
    final, nested_choice = ours_sel.get('final'), (ours_sel.get('nested') or {}).get('per_fold')
    meta = Meta(cfg['meta'])
    splits = {t: Split(t, cfg['splits'][t], meta) for t in ('recipe', 'session')}
    if sel:
        for t, s in splits.items():
            if sel['splits'][t]['sha256'] != sha256(s.path): provisional.append(f'split file {s.path} differs from the one recorded in the selection')

    res = dict(created=datetime.datetime.now().astimezone().isoformat(timespec='seconds'), protocol=protocol_info(), results=str(results),
               selection=dict(path=str(sel_path), sha256=sha256(sel_path) if sel else None, final=final, nested=nested_choice),
               n_boot=args.n_boot, splits={})
    md = ['# 主要比较（协议第四节）', '']
    for tag, split in splits.items():
        mode, problems = PRIMARY_MODE[tag], []
        ours, ours_seeds = load_formal('Ours (single model)', results, cfg['formal']['ours'][tag], split, meta, problems, strict=not args.allow_provisional)
        bases = {}
        for net, spec in cfg['formal']['baselines'].items():
            g, _ = load_formal(LABEL.get(net, net), results, spec[tag], split, meta, problems, strict=not args.allow_provisional)
            if g is not None: bases[net] = g
        if problems and not args.allow_provisional: fail(f'{tag}: formal runs missing:\n  ' + '\n  '.join(problems))
        provisional += problems
        if ours is None or not bases:
            res['splits'][tag] = dict(skipped=problems); md += [f'## {tag}', '', '本划分缺少运行结果，未计算。', '']; continue
        check_same_droplets([ours] + list(bases.values()))
        R = recipe_resamples(ours.ids, args.n_boot)
        ev = {'ours': evaluate(ours, mode)}; bt = {'ours': boot_values(ours, mode, R)}
        for n, g in bases.items(): ev[n], bt[n] = evaluate(g, mode), boot_values(g, mode, R)
        strongest = max(bases, key=lambda n: ev[n]['mean'][MAIN])
        d = difference(ev['ours'], bt['ours'], ev[strongest], bt[strongest], MAIN)
        entry = dict(mode=mode, n_droplets=int(sum(map(len, ours.ids))), ours=ev['ours'], strongest=strongest, strongest_label=LABEL.get(strongest, strongest),
                     baselines={n: ev[n] for n in bases}, primary=dict(d, metric=MAIN, claim=claim_of(d['ci95']), claim_zh=CLAIM_ZH[claim_of(d['ci95'])]),
                     secondary_vs_strongest={m: difference(ev['ours'], bt['ours'], ev[strongest], bt[strongest], m) for m in SECONDARY},
                     vs_every_baseline={n: difference(ev['ours'], bt['ours'], ev[n], bt[n], MAIN) for n in bases})
        # diagnostic: the baseline that is strongest on the validation sets (same metric)
        val = {}
        for n, g in bases.items():
            where = run_entry(cfg['formal']['baselines'][n][tag], results, 'val')[0]
            if all(pred_file(where, r, f, 'pred_val.npz').exists() for r in g.runs for f in range(N_FOLDS)):
                val[n] = evaluate(load_group(n, where, g.runs, split, 'val', meta), mode)['mean'][MAIN]
        if len(val) == len(bases):
            v = max(val, key=val.get)
            entry['val_strongest'] = dict(baseline=v, label=LABEL.get(v, v), val_metric=val, same_as_primary=v == strongest,
                                          difference=difference(ev['ours'], bt['ours'], ev[v], bt[v], MAIN))
        if tag == 'recipe':   # sensitivity only: pooled instead of fold-mean
            po, pb = evaluate(ours, 'pooled'), evaluate(bases[strongest], 'pooled')
            entry['pooled_sensitivity'] = difference(po, boot_values(ours, 'pooled', R), pb, boot_values(bases[strongest], 'pooled', R), MAIN)
            # nested per-fold selection
            if not nested_choice:
                provisional.append('nested choice unavailable'); entry['nested'] = None
            else:
                parts, miss = [], []
                for f, c in enumerate(nested_choice):
                    if c == final:
                        parts.append((Group(f'fold{f}', [ours.ids[f]], [ours.P[f]], [ours.Y[f]], ours.runs), ours_seeds, c))
                    else:
                        g, s = load_formal(f'nested {c} fold {f}', results, cfg['formal']['nested'].format(cand=c), split, meta, miss, fname=cfg['formal']['nested_file'], folds=[f], strict=not args.allow_provisional)
                        parts.append((g, s, c))
                if any(p[0] is None for p in parts):
                    if not args.allow_provisional: fail('nested sensitivity: test predictions missing:\n  ' + '\n  '.join(miss))
                    provisional += miss; entry['nested'] = dict(missing=miss, choice=nested_choice)
                else:
                    seeds = [p[1] for p in parts]
                    if any(s != seeds[0] for s in seeds): fail(f'nested sensitivity: seed runs differ between folds {seeds}; every chosen candidate needs the same seeds as the main model')
                    ng = composite('Ours (nested per-fold selection)', [p[0] for p in parts]); check_same_droplets([ours, ng])
                    ne, nb = evaluate(ng, mode), boot_values(ng, mode, R)
                    nd = difference(ne, nb, ev[strongest], bt[strongest], MAIN)
                    entry['nested'] = dict(choice=nested_choice, identical_to_global=all(c == final for c in nested_choice), ours=ne, difference=nd,
                                           claim=claim_of(nd['ci95']), claim_differs=claim_of(nd['ci95']) != entry['primary']['claim'],
                                           nested_minus_global=difference(ne, nb, ev['ours'], bt['ours'], MAIN),
                                           secondary_vs_strongest={m: difference(ne, nb, ev[strongest], bt[strongest], m) for m in SECONDARY})
        nested = entry.get('nested') or {}
        use_nested = bool(nested.get('claim_differs'))
        entry['reported'] = dict(source='nested' if use_nested else 'global', claim=nested['claim'] if use_nested else entry['primary']['claim'])
        entry['reported']['claim_zh'] = CLAIM_ZH[entry['reported']['claim']]
        res['splits'][tag] = entry

        name = {'recipe': '按配方划分（逐折指标平均）', 'session': '按天留出划分（合并指标）'}[tag]
        head = ['model', 'seeds', 'R2 mean of 3 salts'] + [f'R2 {s}' for s in SALTS] + [f'MAE {s} (mM)' for s in SALTS] + ['ours - model [95% CI]']
        row = lambda lab, e, dd: [lab, e['n_seeds'], fmt(e['mean'][MAIN])] + [fmt(e['mean'][f'R2_{s}']) for s in SALTS] + [fmt(e['mean'][f'MAE_{s}']) for s in SALTS] + [fmt_ci(dd) if dd else '--']
        rows = [row('Ours (single model)', ev['ours'], None)]
        if nested.get('ours') and not nested.get('identical_to_global'): rows.append(row('Ours (nested selection)', nested['ours'], None))
        rows += [row(LABEL.get(n, n) + (' (strongest)' if n == strongest else ''), ev[n], entry['vs_every_baseline'][n]) for n in sorted(bases, key=lambda n: -ev[n]['mean'][MAIN])]
        md += [f'## {name}', '', md_table(head, rows),
               f"主要比较：本模型单个模型对测试集上最强的单个基线 {entry['strongest_label']}，三种盐 R² 平均之差为 {fmt_ci(d)}（按配方自助法 {args.n_boot} 次）。"]
        if 'val_strongest' in entry and not entry['val_strongest']['same_as_primary']:
            md.append(f"验证集上最强的基线是 {entry['val_strongest']['label']}，与它的差为 {fmt_ci(entry['val_strongest']['difference'])}（仅作参考）。")
        if tag == 'recipe':
            md.append(f"敏感性分析：改用合并指标时差值为 {fmt_ci(entry['pooled_sensitivity'])}。")
            missing = (ours_sel.get('nested') or {}).get('combos_missing')
            if missing:
                entry['nested_combos_missing'] = missing
                md.append(f"逐折嵌套选择中，第 {'、'.join(missing)} 折合格候选的组合配置没有训练，这些折按最好的单一候选处理。")
            if nested.get('difference'):
                md.append('逐折嵌套选择与全局选择完全相同。' if nested['identical_to_global'] else
                          f"逐折嵌套选择（各折为 {', '.join(nested['choice'])}）对同一基线的差为 {fmt_ci(nested['difference'])}，结论与全局选择{'不同，按协议以嵌套结果为主' if nested['claim_differs'] else '相同'}。")
        md += [f"结论（来源：{'嵌套选择' if use_nested else '全局选择'}）：{entry['reported']['claim_zh']}", '']

    res['provisional'] = provisional
    if provisional: md[1:1] = ['', '**本结果为临时结果，不能写入论文。原因如下。**', ''] + [f'- {p}' for p in provisional]
    stem = 'primary_provisional' if provisional else 'primary'
    write_json(out / f'{stem}.json', res); (out / f'{stem}.md').write_text('\n'.join(md) + '\n')
    for tag, e in res['splits'].items():
        if 'primary' not in e: print(tag, 'skipped'); continue
        print(f"{tag:8s} ours {e['ours']['mean'][MAIN]:.4f} vs {e['strongest_label']} {e['baselines'][e['strongest']]['mean'][MAIN]:.4f}: {fmt_ci(e['primary'], 4)} -> {e['reported']['claim']} ({e['reported']['source']})")
    for p in provisional: print('PROVISIONAL', p)
    print(f'wrote {out}/{stem}.json and .md')
    return res


if __name__ == '__main__':
    try:
        main()
    except EvalError as e:
        print(f'ERROR: {e}', file=sys.stderr); sys.exit(1)
