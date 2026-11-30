#!/usr/bin/env python
"""Resolution and spatial-statistics comparison on the recipe-split test folds (the protocol described in revision/README.md, 14th revision, section
3.1). CPU only; reads prediction files and the per-droplet map metrics of map_fidelity.py.

Groups (5 seeds each): main model main_recipe (896 px), C0 dev_ours_C0_recipe (448 px reference), C2 dev_ours_C2_recipe
(C0 plus substrate statistics). Pre-specified paired differences: main - C0 and C2 - C0.
  concentrations  per-salt R^2 and MAE (metric per fold, mean over folds, per seed, then mean over seeds) and the bias
                  (mean prediction - truth) on the droplets with 2 mM MgSO4, pooled over the folds as in section 3.2
  Mg and S maps   per-droplet correlations of section 3.3 (inside the reference droplet and whole image; cumulative sigma
                  0-16 and bands) and the in-droplet amplitude ratio, averaged over droplets, folds and seeds; the ratio
                  predicted / reference mean inside the droplet by MgSO4 and CaCl2 design level (median and quartiles over
                  the droplets of a level per seed, then mean over seeds, as map_fidelity.py; pairs: difference of medians)
  intervals       paired recipe bootstrap, 1000 draws, seed 0; no multiple-comparison correction
Verdict on the MgSO4 R^2 difference d with interval [lo, hi]:  lo > 0 and d >= 0.07 "有实质改善";  lo > 0 and d < 0.07
"可检出但幅度小";  interval contains 0 "未见改善";  hi < 0 "变差".
The validation results of the three candidates (results/rev_eval/selection_dev.csv) are listed next to the test results.
Writes <out>/resolution.json, resolution.md, resolution_maps.csv (default results/rev_eval_extra).

The map metrics come from map_fidelity.py (same code for every group); before this script run, from revision/work:
  python scripts/rev_extra/map_fidelity.py analyse                       (main and C0; part of section 3.3)
  python scripts/rev_extra/map_fidelity.py analyse --stage metrics --groups C0 --runs_override \
         C0=dev_ours_C2_recipe_s0,dev_ours_C2_recipe_s1,dev_ours_C2_recipe_s2,dev_ours_C2_recipe_s3,dev_ours_C2_recipe_s4

usage (cwd = revision/work):  python scripts/rev_extra/eval_resolution.py
self-test (validation fold, one seed per group): see --selftest, --folds, --runs, --c_results, --map_rows.
"""
import argparse
import csv
import datetime
import io
import json
import os
import sys
import warnings
from pathlib import Path

sys.dont_write_bytecode = True
os.environ['COFFEE_PRECACHE'] = '/nonexistent/coffee_ring_precache'     # protocol 0.3 item 1 (this script reads no image)

import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
SELFTEST = (ROOT.parent / 'cache/_selftest_extra').resolve()
sys.path.insert(0, str(ROOT / 'scripts/rev'))
from eval_common import (ELEMENTS, N_BOOT, SALTS, EvalError, Meta, Split, boot_values, check_same_droplets, ci_of, difference,  # noqa: E402
                         evaluate, fail, fmt, fmt_ci, load_group, md_table, protocol_info, recipe_resamples, require_lock, sha256, write_json)

SEEDS = range(5)
RUNS = {'main': [f'main_recipe_s{s}' for s in SEEDS], 'C0': [f'dev_ours_C0_recipe_s{s}' for s in SEEDS], 'C2': [f'dev_ours_C2_recipe_s{s}' for s in SEEDS]}
LABEL = {'main': '主模型（896）', 'C0': 'C0（448）', 'C2': 'C2（448，加基底归一化统计量）'}
PAIRS = [('main', 'C0', '主模型减 C0'), ('C2', 'C0', 'C2 减 C0')]
BIAS = 'bias_MgSO4_2mM'
METRICS = [f'R2_{s}' for s in SALTS] + ['R2_CaMg', 'R2_mean3'] + [f'MAE_{s}' for s in SALTS] + ['MAE_mean3', BIAS]
MG = SALTS.index('MgSO4')                                               # column of Group.P / Group.Y
MAP_ELEMENTS = ['Mg', 'S']
RATIO_SALTS = ['MgSO4', 'CaCl2']                                        # design levels that group the ratio of the means
REL_MIN, CONST_SD = 0.2, 1e-6                                           # as map_fidelity.py (protocol 3.3)
MIN_GAIN = 0.07
CAVEATS = ['896 输入相对原图仍缩小约 2.1 至 2.9 倍。', '分辨率对照同时改变了预训练和晶体种子缓存，不能只归因于输入像素。', '输入的 SEM 图经过增强滤波。',
           'C0 与 C2 这两组检查点在主模型锁定之后才完整计算测试指标，结果不用于改选模型。', '开发阶段的验证液滴与部分测试配方重叠（第 4 次修订第 6 点）。',
           '按天留出划分没有可用的 448 或 C2 模型，本项只在按配方划分上做。']


def inside(p, d):
    return Path(p).resolve().is_relative_to(Path(d).resolve())


def verdict(d):
    lo, hi = d['ci95']
    if not (np.isfinite(lo) and np.isfinite(hi)): fail('confidence interval is not finite')
    if hi < 0: return '变差'
    if lo > 0: return '有实质改善' if d['delta'] >= MIN_GAIN else '可检出但幅度小'
    return '未见改善'


# ---------------------------------------------------------------- concentrations
def bias_2mM(g, idx=None):
    """per-run mean(prediction - truth) of MgSO4 over the droplets whose true level is 2 mM, pooled over folds -> (S,)."""
    tot, n = 0.0, 0
    for f in range(len(g.ids)):
        p = g.P[f] if idx is None else g.P[f][:, idx[f]]
        y = g.Y[f] if idx is None else g.Y[f][idx[f]]
        k = np.isclose(y[:, MG], 2.0)
        tot = tot + (p[:, k, MG] - y[k, MG][None]).sum(1); n += int(k.sum())
    return tot / n if n else np.full(g.n_seeds, np.nan)


def conc_metrics(g, R):
    ev, bt = evaluate(g, 'fold'), boot_values(g, 'fold', R)
    b = bias_2mM(g)
    ev['mean'][BIAS], ev['seeds'][BIAS] = float(b.mean()), [float(x) for x in b]
    bt[BIAS] = np.array([bias_2mM(g, idx).mean() for idx in R])
    ids, P, Y = g.pooled()
    k = np.isclose(Y[:, MG], 2.0)
    ev['n_2mM'], ev['mean_prediction_2mM'] = int(k.sum()), float(P[:, k, MG].mean())
    ev['ci95'] = {m: ci_of(bt[m])[0] for m in METRICS}
    return ev, bt


# ---------------------------------------------------------------- maps
def load_map_metrics(rows, run, fold, part, ids):
    """per-droplet metrics of map_fidelity.compute_fold, reordered to `ids` -> (reference dict, run dict)."""
    out = []
    for f in (rows / 'ref' / f'{part}_fold{fold}.npz', rows / 'metrics' / run / f'{part}_fold{fold}.npz'):
        if not f.is_file():
            fail(f'missing {f}: run map_fidelity.py analyse for this run first (see the top of this script)')
        with np.load(f) as z:
            zid = [str(s) for s in z['sample_ids']]
            if sorted(zid) != sorted(ids): fail(f'{f}: droplets differ from fold {fold} {part}')
            pos = {s: i for i, s in enumerate(zid)}
            o = [pos[s] for s in ids]
            d = {k: z[k][o] for k in ('rhalf4_in', 'sd_ref_in', 'r_in', 'r_full', 'sd_pred_in', 'mean_ref_in', 'mean_pred_in') if k in z.files}
            d['levels'] = [str(x) for x in z['levels']]
            d['signature'] = str(z['signature'])
            if 'maps_file' in z.files: d['maps_file'] = str(z['maps_file'])
        if 'maps_file' in d:                                            # the metrics must belong to the maps that are there now
            m = Path(d['maps_file'])
            if m.is_file() and not d['signature'].endswith(f':{m.stat().st_size}:{m.stat().st_mtime_ns}'):
                fail(f'{f} is older than {m}: run map_fidelity.py analyse again')
        out.append(d)
    return out


def amplitude(ref, run):
    """sd(prediction) / (sd(reference) * sqrt(reliability)) inside the droplet; undefined where reliability < 0.2."""
    r = np.asarray(ref['rhalf4_in'], float)
    with np.errstate(invalid='ignore', divide='ignore'):
        rel = np.where(1 + r > 1e-12, 2 * r / (1 + r), 0.0)
        rel = np.where(np.isnan(r), np.nan, np.maximum(rel, 0.0))
        sd = ref['sd_ref_in']
        ok = (rel >= REL_MIN) & (sd > CONST_SD)
        return np.where(ok, run['sd_pred_in'] / np.where(ok, sd * np.sqrt(np.where(ok, rel, 1.0)), 1.0), np.nan)


def hierarchical_mean(values, counts=None):
    """values[seed][fold] (N_f, M) with NaN -> mean over droplets of a fold, then folds, then seeds: (M,) or (B, M)."""
    per_seed = []
    for seed in values:
        per_fold = []
        for f, v in enumerate(seed):
            fin = np.isfinite(v); x = np.where(fin, v, 0.0)
            num = x.sum(0) if counts is None else counts[f] @ x
            den = fin.sum(0) if counts is None else counts[f] @ fin.astype(float)
            per_fold.append(np.where(den > 0, num / np.maximum(den, 1), np.nan))
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            per_seed.append(np.nanmean(np.stack(per_fold), 0))
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        return np.nanmean(np.stack(per_seed), 0)


def map_metrics(args, runs, folds, part, ids_by_fold, counts):
    """-> {quantity: (point (E, L), boot (B, E, L))}, level names, files used, mean ratios (seeds, N, E) in fold order."""
    cols = [ELEMENTS.index(e) for e in MAP_ELEMENTS]
    values = {q: [] for q in ('r_in', 'r_full', 'amplitude_ratio_in')}
    levels, files, ref_sig, ratios = None, [], {}, []
    for run in runs:
        per = {q: [] for q in values}
        ratio = []
        for i, k in enumerate(folds):
            ref, d = load_map_metrics(args.map_rows, run, k, part, list(ids_by_fold[i]))
            if levels is None: levels = d['levels']
            if d['levels'] != levels or ref['levels'] != levels: fail(f'{run} fold {k}: different smoothing levels')
            if ref_sig.setdefault(k, ref['signature']) != ref['signature']: fail(f'fold {k}: reference file changed while reading')
            files.append(d.get('maps_file'))
            n = len(ids_by_fold[i])
            for q, v in (('r_in', d['r_in']), ('r_full', d['r_full']), ('amplitude_ratio_in', amplitude(ref, d))):
                per[q].append(np.asarray(v, float)[:, cols].reshape(n, -1))
            den, num = np.asarray(ref['mean_ref_in'], float)[:, cols], np.asarray(d['mean_pred_in'], float)[:, cols]
            ratio.append(np.where(den > CONST_SD, num / np.where(den > CONST_SD, den, 1.0), np.nan))
        for q in values: values[q].append(per[q])
        ratios.append(np.concatenate(ratio))
    shape = (len(cols), len(levels))
    out = {q: (hierarchical_mean(v).reshape(shape), hierarchical_mean(v, counts).reshape((-1,) + shape)) for q, v in values.items()}
    return out, levels, files, np.stack(ratios)


def ratio_quartiles(ratio, k, q):
    """ratio (S, N, E), k droplets of a level (indices) -> quantiles over those droplets per seed, mean over seeds: (len(q), E)."""
    if not len(k): return np.full((len(q), ratio.shape[2]), np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        return np.nanpercentile(ratio[:, k], q, axis=1).mean(1)


def mean_ratio_by_level(ratios, salts, sizes, R):
    """ratios {group: (S, N, E)} and salts (N, 3) with the droplets in fold order, sizes of the folds, R recipe resamples
    (per-fold indices) -> {salt: {level: dict(n, groups, pairs)}}."""
    offset = np.cumsum([0] + list(sizes))[:-1]
    draws = [np.concatenate([o + f for o, f in zip(offset, r)]) for r in R]
    out = {}
    for salt in RATIO_SALTS:
        x = np.round(salts[:, SALTS.index(salt)], 4)
        out[salt] = {}
        for level in sorted(set(x)):
            k = np.flatnonzero(x == level)
            point = {g: ratio_quartiles(r, k, [25, 50, 75]) for g, r in ratios.items()}
            boot = {g: np.empty((len(draws), len(MAP_ELEMENTS))) for g in ratios}
            for b, idx in enumerate(draws):
                kb = idx[x[idx] == level]
                for g, r in ratios.items():
                    boot[g][b] = ratio_quartiles(r, kb, [50])[0]
            cell = dict(n=int(len(k)), groups={}, pairs={})
            for g in ratios:
                cell['groups'][g] = {e: dict(median=float(point[g][1, i]), q25=float(point[g][0, i]), q75=float(point[g][2, i]),
                                             median_ci95=ci_of(boot[g][:, i])[0]) for i, e in enumerate(MAP_ELEMENTS)}
            for a, b, _ in PAIRS:
                cell['pairs'][f'{a}_minus_{b}'] = {e: dict(delta=float(point[a][1, i] - point[b][1, i]), ci95=ci_of(boot[a][:, i] - boot[b][:, i])[0])
                                                   for i, e in enumerate(MAP_ELEMENTS)}
            out[salt][f'{level:g}'] = cell
    return out


def node(point, boot, levels):
    return {e: {l: dict(value=float(point[i, j]), ci95=ci_of(boot[:, i, j])[0]) for j, l in enumerate(levels)} for i, e in enumerate(MAP_ELEMENTS)}


def level_name(l):
    return f'σ={l[1:]}' if l.startswith('S') else f'频带 σ {l[1:].replace("-", "–")}'


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--results', default='results/cv5', help='main model runs')
    ap.add_argument('--c_results', default=None, help='C0 / C2 predictions of infer_res448.py (default results/rev_extra)')
    ap.add_argument('--map_rows', default=None, help='rows directory of map_fidelity.py (default results/rev_extra/map_fidelity)')
    ap.add_argument('--selection', default='results/rev_eval/selection_dev.csv'); ap.add_argument('--final_config', default='scripts/rev/final_config.json')
    ap.add_argument('--out', default=None); ap.add_argument('--meta'); ap.add_argument('--n_boot', type=int, default=N_BOOT)
    ap.add_argument('--selftest', action='store_true', help='validation folds, output below revision/cache/_selftest_extra')
    ap.add_argument('--folds', type=int, nargs='+', default=[0, 1, 2, 3, 4], help='self-test only')
    ap.add_argument('--runs', nargs='*', default=[], metavar='GROUP=run1,run2', help='self-test only')
    args = ap.parse_args()
    runs = {g: list(r) for g, r in RUNS.items()}
    if args.selftest:
        for kv in args.runs:
            g, r = kv.split('=', 1); runs[g] = r.split(',')
    elif args.runs or args.folds != [0, 1, 2, 3, 4] or args.n_boot != N_BOOT:
        ap.error('--runs, --folds and --n_boot are self-test options')
    part = 'val' if args.selftest else 'test'
    args.results = (ROOT / args.results).resolve()
    args.c_results = (ROOT / args.c_results).resolve() if args.c_results else (SELFTEST / 'res448' if args.selftest else ROOT / 'results/rev_extra')
    args.map_rows = (ROOT / args.map_rows).resolve() if args.map_rows else (SELFTEST / 'blockA_mf_rows' if args.selftest else ROOT / 'results/rev_extra/map_fidelity')
    out = (ROOT / args.out).resolve() if args.out else (SELFTEST / 'rev_eval_extra' if args.selftest else ROOT / 'results/rev_eval_extra')
    if args.selftest and not (inside(out, SELFTEST) and inside(args.c_results, SELFTEST) and inside(args.map_rows, SELFTEST)):
        ap.error(f'self-test inputs from infer_res448 / map_fidelity and all outputs must lie below {SELFTEST}')
    if not args.selftest:
        require_lock(ROOT / 'results/rev_eval', None, None, False)
    meta = Meta(args.meta)
    split = Split('recipe', 'data/splits/cv5_seed2026.json', meta)
    folds = args.folds

    groups = {}
    for g in ('main', 'C0', 'C2'):
        res_dir = args.results if g == 'main' else args.c_results
        if g != 'main':
            for r in runs[g]:
                for k in folds:
                    m = res_dir / r / f'fold{k}' / f'done_{part}.json'
                    if not m.is_file(): fail(f'{m} is missing: run infer_res448.py first')
                    j = json.loads(m.read_text())
                    rep = json.loads((res_dir / r / f'fold{k}' / 'repro.json').read_text())
                    if j['part'] != part or (j['limit'] and not args.selftest): fail(f'{m}: partial or wrong-part inference')
                    if not rep['pass'] and not args.selftest: fail(f'{r} fold {k}: the validation reproduction did not pass')
                    if rep['checkpoint_sha256'] != j['checkpoint_sha256']: fail(f'{r} fold {k}: checkpoint differs between reproduction and inference')
        elif not args.selftest:
            for r in runs[g]:
                for k in folds:
                    if not (res_dir / r / f'fold{k}' / 'metrics.json').is_file(): fail(f'{r} fold {k}: incomplete run')
        groups[g] = load_group(LABEL[g], res_dir, runs[g], split, part, meta, folds=folds)
    check_same_droplets(list(groups.values()))
    ids_by_fold = groups['main'].ids
    R = recipe_resamples(ids_by_fold, args.n_boot)
    counts = [np.stack([np.bincount(r[f], minlength=len(ids_by_fold[f])) for r in R]).astype(float) for f in range(len(ids_by_fold))]

    E, B = {}, {}
    for g, grp in groups.items():
        E[g], B[g] = conc_metrics(grp, R)
    pairs = {}
    for a, b, lab in PAIRS:
        d = {m: difference(E[a], B[a], E[b], B[b], m) for m in METRICS}
        pairs[f'{a}_minus_{b}'] = dict(label=lab, metrics=d, verdict_MgSO4=verdict(d['R2_MgSO4']))

    maps, levels, ratios = {}, None, {}
    for g in groups:
        M, lv, files, ratios[g] = map_metrics(args, runs[g], folds, part, ids_by_fold, counts)
        if levels is None: levels = lv
        if lv != levels: fail('groups use different smoothing levels')
        maps[g] = dict(data=M, files=files)
    map_res = {g: dict({q: node(*maps[g]['data'][q], levels) for q in maps[g]['data']}, maps_files=maps[g]['files']) for g in maps}
    for a, b, lab in PAIRS:
        diff = {}
        for q in maps[a]['data']:
            p = maps[a]['data'][q][0] - maps[b]['data'][q][0]; bt = maps[a]['data'][q][1] - maps[b]['data'][q][1]
            diff[q] = node(p, bt, levels)
        pairs[f'{a}_minus_{b}']['maps'] = diff
    mean_ratio = mean_ratio_by_level(ratios, meta.salts(np.concatenate(ids_by_fold)), [len(i) for i in ids_by_fold], R)

    main_cand = json.loads((ROOT / args.final_config).read_text())['main']
    sel_file = ROOT / args.selection
    with open(sel_file) as f:
        val_rows = {r['candidate']: r for r in csv.DictReader(f) if r['family'] == 'ours'}
    want = ['C0', 'C2', main_cand]
    if any(c not in val_rows for c in want): fail(f'{sel_file}: candidates {want} not all listed')
    validation = {c: val_rows[c] for c in want}

    res = dict(created=datetime.datetime.now().astimezone().isoformat(timespec='seconds'), protocol=protocol_info(), part=part, folds=folds,
               n_droplets=int(sum(map(len, ids_by_fold))), n_boot=args.n_boot, runs=runs, concentration={g: E[g] for g in groups}, pairs=pairs,
               levels=levels, maps=map_res, mean_ratio_in_droplet=mean_ratio,
               validation=dict(source=str(sel_file), sha256=sha256(sel_file), main_candidate=main_cand, rows=validation),
               rule=f'MgSO4 R2 difference: lo > 0 and delta >= {MIN_GAIN} substantive; lo > 0 and delta < {MIN_GAIN} detectable but small; interval contains 0 none; hi < 0 worse',
               caveats=CAVEATS, script_sha256=sha256(__file__))

    md = ['# 分辨率与空间统计量对照（第 14 次修订 3.1 节）', '']
    if args.selftest: md += ['**自检输出，使用验证折和每组一个种子，不是结果。**', '']
    md += ['## 结论', '']
    for key, p in pairs.items():
        d = p['metrics']
        md.append(f"{p['label']}：MgSO4 的 R2 差为 {fmt_ci(d['R2_MgSO4'])}，按事先规定的判读规则为“{p['verdict_MgSO4']}”；2 mM MgSO4 偏差之差为 {fmt_ci(d[BIAS])} mM。")
    md += ['', '## 浓度指标（按配方划分的测试折）', '',
           f"{res['n_droplets']} 滴；R2 与 MAE 逐折计算后取平均，先按种子计算再取平均；2 mM MgSO4 偏差是预测减真值在该水平全部液滴（{E['main']['n_2mM']} 滴）上的合并均值。", '',
           md_table(['组', 'seeds'] + [f'R2 {s}' for s in SALTS] + ['R2 CaCl2+MgSO4'] + [f'MAE {s} (mM)' for s in SALTS] + ['2 mM MgSO4 偏差 (mM)', '2 mM 处平均预测 (mM)'],
                    [[LABEL[g], E[g]['n_seeds']] + [fmt(E[g]['mean'][f'R2_{s}']) for s in SALTS] + [fmt(E[g]['mean']['R2_CaMg'])] +
                     [fmt(E[g]['mean'][f'MAE_{s}']) for s in SALTS] + [fmt(E[g]['mean'][BIAS], 3, True), fmt(E[g]['mean_prediction_2mM'])] for g in groups]),
           md_table(['指标'] + [p['label'] + ' [95% 区间]' for p in pairs.values()], [[m] + [fmt_ci(p['metrics'][m]) for p in pairs.values()] for m in METRICS]),
           '表中的差都是前者减后者：R2 为正表示前者更好，MAE 为负表示前者误差更小；偏差之差是两个有号偏差相减，当偏差为负时，正的差表示低估减轻。', '',
           '## Mg 与 S 元素图的保真度', '',
           '预测图为 8 倍增强平均后池化到 224 像素；参考与尺度定义同 3.3 节。表中是逐滴相关系数按液滴、折、种子依次平均。', '']
    for q, title in (('r_in', '参考液滴内的相关系数'), ('r_full', '全图相关系数'), ('amplitude_ratio_in', '液滴内幅度比（相对参考图的可解释部分）')):
        rows = []
        for e in MAP_ELEMENTS:
            for l in levels:
                rows.append([e, level_name(l)] + [fmt(map_res[g][q][e][l]['value']) for g in groups] +
                            [f"{fmt(p['maps'][q][e][l]['value'], 3, True)} [{fmt(p['maps'][q][e][l]['ci95'][0], 3, True)}, {fmt(p['maps'][q][e][l]['ci95'][1], 3, True)}]"
                             for p in pairs.values()])
        md += [f'### {title}', '', md_table(['元素', '尺度'] + [LABEL[g] for g in groups] + [p['label'] + ' [95% 区间]' for p in pairs.values()], rows)]
    md += ['### 液滴内均值之比（预测除以参考），按设计水平', '',
           '同一张图上预测均值与参考均值之比；每个设计水平先按种子取液滴的中位数与四分位数，再按种子平均。组内写作中位数 [下四分位数, 上四分位数]，成对差是中位数之差 [95% 区间]。', '']
    for salt, cells in mean_ratio.items():
        rows = []
        for e in MAP_ELEMENTS:
            for level, c in cells.items():
                rows.append([e, level, c['n']] + [f"{fmt(c['groups'][g][e]['median'])} [{fmt(c['groups'][g][e]['q25'])}, {fmt(c['groups'][g][e]['q75'])}]" for g in groups] +
                            [fmt_ci(c['pairs'][k][e]) for k in pairs])
        md += [f'按 {salt} 设计水平：', '', md_table(['元素', f'{salt} (mM)', '滴数'] + [LABEL[g] for g in groups] + [p['label'] + ' [95% 区间]' for p in pairs.values()], rows)]
    cols = [('R (recipe)', '按配方开发指标 R'), ('recipe R2 NaHCO3', '按配方 R2 NaHCO3'), ('recipe R2 CaCl2', '按配方 R2 CaCl2'), ('recipe R2 MgSO4', '按配方 R2 MgSO4'),
            ('recipe MAE MgSO4', '按配方 MAE MgSO4'), ('S (session dev)', '按天开发指标 S'), ('session-dev R2 MgSO4', '按天 R2 MgSO4'), ('P', '主指标 P')]
    md += ['## 并列的验证结果（selection_dev.md，只用验证数据）', '',
           md_table(['候选'] + [c[1] for c in cols], [[c + ('（主模型）' if c == main_cand else '')] + [validation[c][k] for k, _ in cols] for c in want]),
           '验证结果来自开发阶段的训练（含按天开发划分），与上面的测试结果不是同一批检查点（主模型的测试结果来自正式训练）。', '',
           '## 局限', ''] + [f'- {c}' for c in CAVEATS] + ['', f'区间为 {args.n_boot} 次按配方自助法（种子 0），未做多重比较校正。', '']
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / 'resolution.json', res)
    tmp = out / 'resolution.md.tmp'; tmp.write_text('\n'.join(md) + '\n'); tmp.replace(out / 'resolution.md')
    buf = io.StringIO(); w = csv.writer(buf)
    w.writerow(['group_or_pair', 'quantity', 'element', 'scale', 'value', 'ci_lo', 'ci_hi'])
    for name, src in [(g, map_res[g]) for g in groups] + [(k, p['maps']) for k, p in pairs.items()]:
        for q in ('r_in', 'r_full', 'amplitude_ratio_in'):
            for e in MAP_ELEMENTS:
                for l in levels:
                    v = src[q][e][l]; w.writerow([name, q, e, l, v['value'], v['ci95'][0], v['ci95'][1]])
    for salt, cells in mean_ratio.items():                              # scale column = design level (mM) of that salt
        for level, c in cells.items():
            for e in MAP_ELEMENTS:
                for g in groups:
                    v = c['groups'][g][e]
                    w.writerow([g, f'mean_ratio_median_by_{salt}', e, level, v['median'], v['median_ci95'][0], v['median_ci95'][1]])
                    w.writerow([g, f'mean_ratio_q25_by_{salt}', e, level, v['q25'], '', ''])
                    w.writerow([g, f'mean_ratio_q75_by_{salt}', e, level, v['q75'], '', ''])
                for k in pairs:
                    v = c['pairs'][k][e]
                    w.writerow([k, f'mean_ratio_median_by_{salt}', e, level, v['delta'], v['ci95'][0], v['ci95'][1]])
    tmp = out / 'resolution_maps.csv.tmp'; tmp.write_text(buf.getvalue()); tmp.replace(out / 'resolution_maps.csv')
    for g in groups:
        print(f"{g:5s} R2 salts " + ' '.join(f"{E[g]['mean'][f'R2_{s}']:.4f}" for s in SALTS) + f" bias2mM {E[g]['mean'][BIAS]:+.4f}" +
              f" Mg r_in sigma4 {map_res[g]['r_in']['Mg']['S4']['value']:.4f}" + (' [validation, self-test]' if args.selftest else ''))
    for p in pairs.values():
        print(f"{p['label']}: MgSO4 R2 {fmt_ci(p['metrics']['R2_MgSO4'], 4)} -> {p['verdict_MgSO4']}")
    print(f'wrote {out}/resolution.json, .md and resolution_maps.csv')


if __name__ == '__main__':
    try:
        main()
    except EvalError as e:
        print(f'ERROR: {e}', file=sys.stderr); sys.exit(1)
