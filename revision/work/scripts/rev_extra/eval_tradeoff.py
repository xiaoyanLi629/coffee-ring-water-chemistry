#!/usr/bin/env python
"""Accuracy / inspectability trade-off table (protocol, 14th amendment, section 1.7). CPU only, reads existing results and
interventions.json.

usage (cwd = revision/work):
  python scripts/rev_extra/eval_tradeoff.py --part test          # formal: needs results/rev_eval/primary.json and
                                                                 # results/rev_eval_extra/interventions.json
  self-test (validation predictions in a copy of the results tree, see iv_selftest.py; every input has to lie below
  revision/cache/_selftest_extra, otherwise the script stops before reading it):
  python scripts/rev_extra/eval_tradeoff.py --part val --results <tree> --split recipe=<json> --split session=<json> \
      --primary <json> --interventions <json> --out ../cache/_selftest_extra/...

Rows: strongest single baseline of each split (primary.json), main model, no global bypass, no global bypass with the concept
gradient cut, step losses off (initialisation kept). Model rows and the three pre-specified paired differences use the
common seeds 0-2; the main model with all its seeds is listed separately. Salt R^2 / MAE: recipe split mean over folds,
session split pooled (eval_common). Intermediate metrics from metrics.json: recipe split mean over folds, session split mean
over folds weighted by their droplets, phase balanced accuracy of the session split from the summed confusion matrices;
every run first, then the mean over seeds. Writes tradeoff.json, tradeoff.md, tradeoff.csv.
"""
import argparse
import datetime
import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
from iv_common import OUT_EVAL, SELFTEST, WORK, check_out_dir, inside, save_csv, save_json, save_text, sha256_file   # noqa: E402
import numpy as np                                                                               # noqa: E402
from eval_common import (N_BOOT, N_FOLDS, PRIMARY_MODE, SALTS, Meta, Split, boot_values, check_same_droplets, difference, discover,   # noqa: E402
                         evaluate, fmt, fmt_ci, load_group, md_table, protocol_info, recipe_resamples, run_entry)
from eval_config import LABEL, apply_final_meta, load_config                                     # noqa: E402

COMMON_SEEDS = (0, 1, 2)
CONTROLS = {'noglobal': 'No global bypass', 'noglobal_detach': 'No global bypass, concept gradient cut', 'conconly_init': 'Step losses off, init kept'}
ROWS = [('baseline', '最强单个基线'), ('main', '主模型（种子 0–2）'), ('main_all', '主模型（全部种子，另列）'), ('noglobal', '无全局旁路版'),
        ('noglobal_detach', '无全局旁路且切断概念梯度版'), ('conconly_init', '分步损失关闭版（保留初始化）')]
DIFFS = [('去掉全局旁路的精度代价：主模型减无旁路版', 'main', 'noglobal'),
         ('浓度梯度改写概念带来的精度（软泄漏证据）：无旁路版减切断梯度版', 'noglobal', 'noglobal_detach'),
         ('分步损失：主模型减分步损失关闭版', 'main', 'conconly_init')]
METRICS = ['R2_mean3'] + [f'R2_{s}' for s in SALTS] + ['R2_CaMg', 'MAE_mean3'] + [f'MAE_{s}' for s in SALTS]
INTERMEDIATE = [('drop_iou', '液滴 IoU', lambda m: m['drop_iou']), ('map_r_in4', '液滴内图相关 σ=4', lambda m: m['img_r_in4_mean']),
                ('seed_recall', '种子召回', lambda m: m['seed_recall']), ('seed_precision', '种子精确率', lambda m: m['seed_precision']),
                ('region_iou', '区域 IoU', lambda m: (m.get('region_iou') or {}).get('grown')),
                ('region_comp_r', '区域组成相关', lambda m: (m.get('region_comp_r') or {}).get('grown')),
                ('phase_bacc', '物相均衡准确率', lambda m: m['phase_bacc'])]


def intermediate(where, names, split, part, mode, folds):
    """-> {key: mean over seeds}; metrics.json of a test evaluation (or the same fields of the self-test copy)."""
    per_run = []
    for run in names:
        ms = [json.loads((Path(where) / run / f'fold{f}' / 'metrics.json').read_text()) for f in folds]
        n = np.array([len(split.folds[f][part]) for f in folds], float)
        row = {}
        for key, _, get in INTERMEDIATE:
            v = [get(m) for m in ms]
            if any(x is None for x in v):
                row[key] = None; continue
            v = np.array(v, float)
            if mode == 'fold':
                row[key] = float(v.mean())
            elif key == 'phase_bacc':
                conf = [m['phase_confusion'] for m in ms if m.get('phase_confusion') is not None]   # None: a fold without a label
                c = np.sum(conf, 0) if conf else np.zeros((0, 0))
                rec = [c[k, k] / c[k].sum() for k in range(len(c)) if c[k].sum() > 0]
                row[key] = float(np.mean(rec)) if rec else None
            else:
                row[key] = float((v * n).sum() / n.sum())
        per_run.append(row)
    return {k: (None if any(r[k] is None for r in per_run) else float(np.mean([r[k] for r in per_run]))) for k, _, _ in INTERMEDIATE}


def intervention_cells(iv, group):
    """bypass share, hardening cost of H and REF-ALL minus CTL-ALL of one group of interventions.json."""
    out = {}
    sw = iv['swap'].get(group)
    if sw:
        if 'leakage' in sw:
            out['bypass_share'] = sw['leakage']['bypass_share']['CaMg']
            out['bypass_share_by_salt'] = {s: sw['leakage']['bypass_share'].get(s) for s in SALTS}
        else:
            out['bypass_share'] = dict(value=0.0, ci95=None, note='结构上为零')
    nd = iv['node'].get(group)
    if nd:
        for key, kind, a in (('H_cost', 'hardening_minus_orig', 'H'), ('ref_minus_ctl', 'contrast_reference_minus_control', 'REF_ALL')):
            r = [x for x in nd[kind] if x['a'] == a]
            if r:
                out[key] = r[0]['difference']
        out['intervention_seeds'] = len(nd['runs'])
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--part', required=True, choices=['test', 'val'])
    ap.add_argument('--config'); ap.add_argument('--final_meta'); ap.add_argument('--results'); ap.add_argument('--meta')
    ap.add_argument('--split', action='append', default=[], metavar='TAG=PATH')
    ap.add_argument('--primary', default='results/rev_eval/primary.json')
    ap.add_argument('--interventions', default=None, help='default <out>/interventions.json')
    ap.add_argument('--out', default=str(OUT_EVAL))
    ap.add_argument('--folds', type=int, nargs='+', default=list(range(N_FOLDS)))
    ap.add_argument('--n_boot', type=int, default=N_BOOT)
    args = ap.parse_args(argv)
    out = Path(args.out); check_out_dir(out, args.part)
    if args.part == 'test' and (args.folds != list(range(N_FOLDS)) or args.split or args.results):
        sys.exit('ABORT: the formal table uses the formal runs, splits and all folds')
    cfg = load_config(args.config)
    if args.final_meta: apply_final_meta(cfg, WORK / args.final_meta)
    for kv in args.split:
        k, v = kv.split('=', 1); cfg['splits'][k] = v
    results = (WORK / (args.results or cfg['results'])).resolve()
    iv_path = Path(args.interventions) if args.interventions else out / 'interventions.json'
    iv_path = iv_path if iv_path.is_absolute() else WORK / iv_path

    def selftest_only(what, path):
        """--part val reads files named pred_test.npz: they must be the validation copies below the self-test directory."""
        if args.part == 'val' and not inside(WORK / path, SELFTEST):
            sys.exit(f'ABORT: --part val is a self-test and may only read inputs below {SELFTEST} ({what}: {path})')
    for what, path in (('--results', results), ('--split recipe', cfg['splits']['recipe']), ('--split session', cfg['splits']['session']),
                       ('--primary', args.primary), ('--interventions', iv_path)):
        selftest_only(what, path)
    meta = Meta(args.meta or cfg['meta'])
    prim = json.loads((WORK / args.primary).read_text())
    iv = json.loads(iv_path.read_text())
    provisional = []
    if args.part != 'test': provisional.append('验证集自检（这里的“测试”文件是验证预测的副本）')
    if args.n_boot != N_BOOT: provisional.append(f'自助次数 {args.n_boot}，规定为 {N_BOOT}')
    if iv['part'] != args.part: sys.exit(f'ABORT: {iv_path} was computed on part {iv["part"]}')
    if iv['provisional'] and args.part == 'test': sys.exit(f'ABORT: {iv_path} is provisional: {iv["provisional"]}')
    if prim.get('provisional') and args.part == 'test': sys.exit(f'ABORT: {args.primary} is provisional: {prim["provisional"]}')

    res = dict(created=datetime.datetime.now().astimezone().isoformat(timespec='seconds'), protocol=protocol_info(), part=args.part, results=str(results),
               primary=str(args.primary), interventions=str(iv_path), interventions_sha256=sha256_file(iv_path), n_boot=args.n_boot, common_seeds=list(COMMON_SEEDS),
               script_sha256=sha256_file(__file__), provisional=provisional, splits={})
    for tag in ('recipe', 'session'):
        split = Split(tag, cfg['splits'][tag], meta); mode = PRIMARY_MODE[tag]
        net = prim['splits'][tag]['strongest']
        specs = {'baseline': cfg['formal']['baselines'][net][tag], 'main': cfg['formal']['ours'][tag], 'main_all': cfg['formal']['ours'][tag],
                 **{k: cfg['formal']['controls'][lab][tag] for k, lab in CONTROLS.items()}}
        groups, rows = {}, {}
        for key, label in ROWS:
            where, spec, fname, marker = run_entry(specs[key], results, 'test')
            selftest_only(f'runs of row {key}', where)
            complete, incomplete = discover(where, spec, fname, folds=args.folds, marker=marker)
            if key not in ('baseline', 'main_all'):
                extra = [n for s, n in complete if s not in COMMON_SEEDS]
                complete = [(s, n) for s, n in complete if s in COMMON_SEEDS]
                if [s for s, _ in complete] != list(COMMON_SEEDS):
                    sys.exit(f'ABORT: {tag} {key}: seeds 0-2 of {spec} are not all complete (incomplete {incomplete})')
            else:
                extra = []
                if not complete or incomplete: sys.exit(f'ABORT: {tag} {key}: runs of {spec} missing or incomplete {incomplete}')
            names = [n for _, n in complete]
            groups[key] = load_group(label, where, names, split, 'test', meta, fname=fname, folds=args.folds)
            rows[key] = dict(label=label + (f'：{LABEL.get(net, net)}' if key == 'baseline' else ''), runs=names, seeds_not_used=extra, n_seeds=len(names),
                             intermediate=None if key == 'baseline' else intermediate(where, names, split, 'test', mode, args.folds))
        check_same_droplets(list(groups.values()))
        R = recipe_resamples(groups['main'].ids, args.n_boot)
        E = {k: evaluate(g, mode) for k, g in groups.items()}
        B = {k: boot_values(g, mode, R) for k, g in groups.items()}
        for k in rows:
            rows[k]['accuracy'] = {m: E[k]['mean'][m] for m in METRICS}
        if tag == 'recipe':
            rows['main_all']['interventions'] = intervention_cells(iv, 'main_recipe')
            for k in ('noglobal', 'noglobal_detach'):
                rows[k]['interventions'] = intervention_cells(iv, k)
        diffs = []
        for label, a, b in DIFFS:
            ia, ib = rows[a]['intermediate'], rows[b]['intermediate']
            diffs.append(dict(label=label, a=a, b=b, seeds=list(COMMON_SEEDS), accuracy={m: difference(E[a], B[a], E[b], B[b], m) for m in METRICS},
                              intermediate={k: (None if ia[k] is None or ib[k] is None else ia[k] - ib[k]) for k, _, _ in INTERMEDIATE}))
        res['splits'][tag] = dict(mode=mode, strongest=net, n_droplets=int(sum(map(len, groups['main'].ids))), rows=rows, differences=diffs)

    # ------------------------------------------------------------ report
    md = ['# 取舍表（协议第 14 次修订第 1.7 节）', '']
    if provisional: md += ['**临时结果或自检结果，不能写入论文：' + '；'.join(provisional) + '**', '']
    csv_rows = []
    for tag, e in res['splits'].items():
        name = {'recipe': '按配方划分（逐折指标平均）', 'session': '按天留出划分（合并计算）'}[tag]
        md += [f'## {name}', '', '### 浓度精度', '',
               md_table(['模型', '种子数'] + [f'R2 {s}' for s in SALTS] + ['R2 三盐', 'R2 CaMg'] + [f'MAE {s}' for s in SALTS],
                        [[r['label'], r['n_seeds']] + [fmt(r['accuracy'][m]) for m in [f'R2_{s}' for s in SALTS] + ['R2_mean3', 'R2_CaMg'] + [f'MAE_{s}' for s in SALTS]] for r in e['rows'].values()]),
               '### 中间步骤指标', '', md_table(['模型', '种子数'] + [h for _, h, _ in INTERMEDIATE],
                        [[r['label'], r['n_seeds']] + [fmt((r['intermediate'] or {}).get(k)) if r['intermediate'] else '' for k, _, _ in INTERMEDIATE] for r in e['rows'].values()])]
        if tag == 'recipe':
            table = []
            for k, r in e['rows'].items():
                x = r.get('interventions') or {}
                share = x.get('bypass_share')

                def share_txt(d):
                    if share is None: return ''
                    if share.get('ci95') is None: return '0（结构上为零）'
                    return '--' if d is None else f"{fmt(d['value'])} [{fmt(d['ci95'][0])}, {fmt(d['ci95'][1])}]"
                cell = lambda q, m: fmt_ci(x[q][m]) if q in x else ''
                table.append([r['label'], x.get('intervention_seeds', ''), share_txt(share), share_txt((x.get('bypass_share_by_salt') or {}).get('NaHCO3'))] +
                             [cell(q, m) for q in ('H_cost', 'ref_minus_ctl') for m in ('R2_mean3', 'R2_CaMg', 'R2_NaHCO3')])
            md += ['### 干预指标（按配方划分）', '', md_table(['模型', '干预所用种子数', '旁路份额（CaCl2 与 MgSO4）', '旁路份额（NaHCO3）'] +
                   [f'{q} ΔR2 {m}' for q in ('H 的硬化代价', 'REF-ALL 减 CTL-ALL') for m in ('三盐', 'CaMg', 'NaHCO3')], table)]
        md += ['### 事先指定的成对差（种子 0–2，按配方自助 ' + str(args.n_boot) + ' 次）', '',
               md_table(['对比'] + [f'ΔR2 {s} [95% CI]' for s in SALTS] + ['ΔR2 三盐 [95% CI]', 'ΔR2 CaMg [95% CI]'] + [f'ΔMAE {s} [95% CI]' for s in SALTS],
                        [[d['label']] + [fmt_ci(d['accuracy'][m]) for m in [f'R2_{s}' for s in SALTS] + ['R2_mean3', 'R2_CaMg'] + [f'MAE_{s}' for s in SALTS]] for d in e['differences']]),
               md_table(['对比（中间步骤指标之差）'] + [h for _, h, _ in INTERMEDIATE], [[d['label']] + [fmt(d['intermediate'][k], 3, True) for k, _, _ in INTERMEDIATE] for d in e['differences']])]
        for k, r in e['rows'].items():
            for m in METRICS: csv_rows.append([tag, 'row', k, r['label'], r['n_seeds'], m, r['accuracy'][m], '', ''])
            for m, _, _ in INTERMEDIATE:
                if r['intermediate'] and r['intermediate'][m] is not None: csv_rows.append([tag, 'row', k, r['label'], r['n_seeds'], m, r['intermediate'][m], '', ''])
            x = r.get('interventions') or {}
            if 'bypass_share' in x:
                s = x['bypass_share']; csv_rows.append([tag, 'row', k, r['label'], x.get('intervention_seeds', ''), 'bypass_share_CaMg', s['value']] + (s['ci95'] or ['', '']))
                s = (x.get('bypass_share_by_salt') or {}).get('NaHCO3')
                if s:
                    csv_rows.append([tag, 'row', k, r['label'], x.get('intervention_seeds', ''), 'bypass_share_NaHCO3', s['value']] + s['ci95'])
            for q in ('H_cost', 'ref_minus_ctl'):
                for m in ([] if q not in x else METRICS):
                    d = x[q][m]; csv_rows.append([tag, 'row', k, r['label'], x.get('intervention_seeds', ''), f'{q}_{m}', d['delta']] + d['ci95'])
        for d in e['differences']:
            for m in METRICS:
                v = d['accuracy'][m]; csv_rows.append([tag, 'difference', f"{d['a']}-{d['b']}", d['label'], len(COMMON_SEEDS), m, v['delta']] + v['ci95'])
    md += ['注：切断梯度版仍按验证集浓度 R² 选轮次。无旁路两版的旁路份额按结构记为零。旁路份额、H 的硬化代价和 REF-ALL 减 CTL-ALL 来自干预实验：主模型用全部 5 个种子（只填在“全部种子”一行），无旁路两版用 3 个种子。'
           'NaHCO3 的旁路份额只由异表供体决定（同表供体与受体的 NaHCO3 相同），异表供体同时改变拍摄批次外观。基线没有中间输出，未计算的格子留空。区间没有做多重比较校正。', '']
    save_json(out / 'tradeoff.json', res)
    save_text(out / 'tradeoff.md', '\n'.join(md) + '\n')
    save_csv(out / 'tradeoff.csv', ['split', 'kind', 'key', 'label', 'n_seeds', 'metric', 'value', 'ci_low', 'ci_high'], csv_rows)
    print(f'wrote {out}/tradeoff.json, .md, .csv' + (' (provisional)' if provisional else ''))
    return res


if __name__ == '__main__':
    main()
