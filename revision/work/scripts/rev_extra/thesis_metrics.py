#!/usr/bin/env python
"""One set of predictions under several metric definitions (the protocol described in revision/README.md, 14th amendment, section 4.6). CPU only,
reads prediction files only.

For the new main model on the recipe split, as single models (every seed, then the mean over seeds) and as the 7-run
ensemble, each definition computed per test fold and averaged over the folds, and pooled over all droplets:
  element mean        R2 of each of the 7 elements, mean over the elements
  flattened           one R2 over all droplets x 7 elements (a single grand mean in the denominator)
  recipe flattened    predictions of the replicate droplets of a recipe averaged, then flattened
  no-image predictor  every test droplet gets the element means of the training recipes of its fold: flattened R2 (droplet
                      and recipe level) and, for contrast, its element-mean R2
  hardness accuracy   USGS classes of 100.09 * (Ca + Mg), per droplet and after averaging the replicates of a recipe
  3-salt mean         the primary metric of this revision, for reference
The doctoral thesis does not state its algorithm; these numbers only show that values depend on the definition and are not
used to infer anything about the thesis results.

usage (cwd = revision/work):
  formal    : OMP_NUM_THREADS=16 python scripts/rev_extra/thesis_metrics.py
  --selftest: synthetic or validation inputs below revision/cache/_selftest_extra (scripts/rev_extra/st_numbers.py)
Writes <out>/thesis_metrics.{json,md} (default results/rev_eval_extra).
"""
import argparse
import datetime
import os
import sys
from pathlib import Path

sys.dont_write_bytecode = True
os.environ['COFFEE_PRECACHE'] = '/nonexistent/coffee_precache'

import numpy as np

ROOT = Path(__file__).resolve().parents[2]                       # revision/work
SELFTEST = (ROOT.parent / 'cache/_selftest_extra').resolve()
sys.path.insert(0, str(ROOT / 'scripts/rev'))
from eval_common import (ELEMENTS, N_FOLDS, EvalError, Meta, Split, discover, fail, fmt, load_group, md_table, protocol_info,  # noqa: E402
                         r2_runs, recipe_of, require_lock, sha256, to_salts, write_json)
from eval_config import load_config  # noqa: E402

ENS = 'Ours, 7-run ensemble'
CA, MG = ELEMENTS.index('Ca'), ELEMENTS.index('Mg')
SELFTEST_MODE = False                                            # set by --selftest (validation folds share droplets)
ROWS = [('r2_element_mean', '逐元素 R2 的平均（原稿口径）'), ('r2_flat', '七元素展平合算 R2'), ('r2_recipe_flat', '配方平均后展平合算 R2'),
        ('null_flat', '无图预测器（训练折各元素均值）展平 R2'), ('null_recipe_flat', '无图预测器，配方平均后展平 R2'), ('null_element_mean', '无图预测器，逐元素 R2 的平均'),
        ('r2_salt_mean3', '三种盐 R2 平均（本次主指标，供对照）'), ('hardness_droplet', '硬度分级准确率，逐滴'), ('hardness_recipe', '硬度分级准确率，配方平均')]
NOTE = '博士论文未写明算法，这些数值只用来说明数值对指标定义敏感，不据此推断论文结果。'


def r2_flat(p, y):
    """one R2 over every entry of (n, 7)."""
    y = y.ravel(); p = p.ravel()
    return float(1 - ((p - y) ** 2).sum() / ((y - y.mean()) ** 2).sum())


def r2_elements(p, y):
    return float((1 - ((p - y) ** 2).sum(0) / ((y - y.mean(0)) ** 2).sum(0)).mean())


def recipe_average(ids, p, y):
    """mean over the replicate droplets of every recipe -> (R, 7) predictions and truths."""
    rec = recipe_of(ids); u = np.unique(rec)
    yr = np.stack([y[rec == r][0] for r in u])
    if any(np.abs(y[rec == r] - y[rec == r][0]).max() > 1e-9 for r in u): fail('replicates of a recipe have different targets')
    return np.stack([p[rec == r].mean(0) for r in u]), yr


def hardness_hit(p, y):
    cls = lambda e: np.digitize(100.09 * (e[:, CA] + e[:, MG]), [60, 120, 180])
    return float((cls(p) == cls(y)).mean())


def definitions(ids, p, y, null):
    """all definitions on one set of droplets; p, y, null (n, 7)."""
    pr, yr = recipe_average(ids, p, y); nr, _ = recipe_average(ids, null, y)
    s, t = to_salts(p), to_salts(y)
    return dict(r2_element_mean=r2_elements(p, y), r2_flat=r2_flat(p, y), r2_recipe_flat=r2_flat(pr, yr), null_flat=r2_flat(null, y),
                null_recipe_flat=r2_flat(nr, yr), null_element_mean=r2_elements(null, y), r2_salt_mean3=float(r2_runs(s[None], t).mean()),
                hardness_droplet=hardness_hit(p, y), hardness_recipe=hardness_hit(pr, yr))


def evaluate_definitions(g, split, meta):
    """-> {'fold': per-run values (metric per fold, mean over folds), 'pooled': per-run values over all droplets}."""
    nulls = []
    for f in range(N_FOLDS):
        train = split.folds[f]['train']
        el = np.array([[float(meta.rows[i][f'{e}_mM']) for e in ELEMENTS] for i in train])
        nulls.append(np.tile(el.mean(0), (len(g.ids[f]), 1)))
        truth = np.array([[float(meta.rows[str(i)][f'{e}_mM']) for e in ELEMENTS] for i in g.ids[f]])
        if np.abs(truth - g.Y[f][:, 3:]).max() > 1e-4: fail(f'fold {f}: element concentrations of the metadata and of the targets differ')
    out = {'fold': [], 'pooled': []}
    for s in range(g.n_seeds):
        per = [definitions(g.ids[f], g.P[f][s, :, 3:], g.Y[f][:, 3:], nulls[f]) for f in range(N_FOLDS)]
        out['fold'].append({k: float(np.mean([x[k] for x in per])) for k in per[0]})
        ids = np.concatenate(g.ids)
        if len(set(ids)) != len(ids) and not SELFTEST_MODE: fail('a droplet is tested in more than one fold')
        # recipe averages are formed inside each fold, so pooled recipe values use one group per (fold, recipe)
        p = np.concatenate([g.P[f][s, :, 3:] for f in range(N_FOLDS)]); y = np.concatenate([g.Y[f][:, 3:] for f in range(N_FOLDS)])
        nl = np.concatenate(nulls)
        tagged = np.array([f'{t}_{sm}_f{f}' for f in range(N_FOLDS) for t, sm in (str(i).split('_')[:2] for i in g.ids[f])])
        rec = [np.stack([a[tagged == r].mean(0) for r in np.unique(tagged)]) for a in (p, y, nl)]
        d = definitions(ids, p, y, nl)
        d.update(r2_recipe_flat=r2_flat(rec[0], rec[1]), null_recipe_flat=r2_flat(rec[2], rec[1]), hardness_recipe=hardness_hit(rec[0], rec[1]))
        out['pooled'].append(d)
    return {agg: {k: dict(mean=float(np.mean([x[k] for x in v])), min=float(min(x[k] for x in v)), max=float(max(x[k] for x in v)), seeds=[x[k] for x in v]) for k in v[0]}
            for agg, v in out.items()}


def atomic_text(path, text):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f'.{path.name}.{os.getpid()}.tmp'
    tmp.write_text(text); os.replace(tmp, path)


def guard_selftest():
    roots = [str((ROOT / 'results').resolve()) + os.sep, str((ROOT / '../../results').resolve()) + os.sep]

    def hook(event, args):
        if event == 'open' and args and isinstance(args[0], (str, bytes, os.PathLike)):
            path = os.path.realpath(os.fsdecode(args[0]))
            if any(path.startswith(r) for r in roots):
                raise PermissionError(f'self-test: reading {path} is not allowed')
    sys.addaudithook(hook)


def main(argv=None):
    global SELFTEST_MODE
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--results', default='results/cv5'); ap.add_argument('--out', default='results/rev_eval_extra')
    ap.add_argument('--config'); ap.add_argument('--meta'); ap.add_argument('--split', action='append', default=[], metavar='TAG=PATH')
    ap.add_argument('--selftest', action='store_true')
    a = ap.parse_args(argv)
    results, out = (ROOT / a.results).resolve(), (ROOT / a.out).resolve()
    if a.selftest:
        if not (results.is_relative_to(SELFTEST) and out.is_relative_to(SELFTEST)): ap.error(f'--selftest reads results and writes only below {SELFTEST}')
        guard_selftest(); SELFTEST_MODE = True
    else:
        if a.split or a.config or a.results != 'results/cv5': ap.error('--split, --config and --results are self-test options')
        require_lock(ROOT / 'results/rev_eval', None, None, False)
    cfg = load_config(a.config)
    for kv in a.split:
        k, v = kv.split('=', 1); cfg['splits'][k] = v
    meta = Meta(a.meta or cfg['meta'])
    split = Split('recipe', cfg['splits']['recipe'], meta)
    prefix, members = cfg['formal']['ours']['recipe'], cfg['formal']['ensembles'][ENS]['recipe']
    complete, incomplete = discover(results, prefix, 'pred_test.npz')
    if incomplete or (len(complete) != 5 and not a.selftest): fail(f'main model: 5 complete seed runs expected, found {complete}, incomplete {incomplete}')
    single = load_group('Ours (single model)', results, [n for _, n in complete], split, 'test', meta)
    ens_members = load_group(ENS + ' members', results, members, split, 'test', meta)
    if ens_members.n_seeds != 7: fail(f'{ENS}: {ens_members.n_seeds} members')
    res = dict(created=datetime.datetime.now().astimezone().isoformat(timespec='seconds'), protocol=protocol_info(), script_sha256=sha256(__file__), selftest=a.selftest,
               n_droplets=int(sum(map(len, single.ids))), note=NOTE, definitions=dict(ROWS),
               single=dict(runs=single.runs, **evaluate_definitions(single, split, meta)),
               ensemble=dict(runs=ens_members.runs, **evaluate_definitions(ens_members.ensemble(ENS), split, meta)))
    md = ['# 同一批预测在不同指标口径下的数值（按配方划分）', '']
    if a.selftest: md += ['**自检输出（合成或验证数据），不是结果。**', '']
    md += [f"{res['n_droplets']} 滴。单个模型为 {len(single.runs)} 个种子逐个计算后取平均（括号内为种子间最小与最大值），集成为 7 次集成的平均预测。“逐折”表示每个测试折算一次再对 5 折平均，“合并”表示所有液滴放在一起算一次。", '',
           md_table(['指标口径', '单个模型，逐折', '单个模型，合并', '7 次集成，逐折', '7 次集成，合并'],
                    [[lab] + [f"{fmt(res['single'][g][k]['mean'])} ({fmt(res['single'][g][k]['min'])} – {fmt(res['single'][g][k]['max'])})" for g in ('fold', 'pooled')] +
                     [fmt(res['ensemble'][g][k]['mean']) for g in ('fold', 'pooled')] for k, lab in ROWS]),
           '展平合算时分母用全部元素共用的一个均值，各元素浓度水平的差别（例如 Cl 与 Mg）全部计入总变异，所以不看任何图像的预测器也能得到很高的展平 R2；这一行就是用来说明这一点的。', '', NOTE, '']
    write_json(out / 'thesis_metrics.json', res)
    atomic_text(out / 'thesis_metrics.md', '\n'.join(md) + '\n')
    for k, lab in ROWS:
        print(f"{k:20s} single fold {res['single']['fold'][k]['mean']:.4f} pooled {res['single']['pooled'][k]['mean']:.4f} | ensemble fold {res['ensemble']['fold'][k]['mean']:.4f} pooled {res['ensemble']['pooled'][k]['mean']:.4f}"
              + ('  [self-test]' if a.selftest else ''))
    print(f'wrote {out}/thesis_metrics.json and .md')
    return res


if __name__ == '__main__':
    try:
        main()
    except EvalError as e:
        print(f'ERROR: {e}', file=sys.stderr); sys.exit(1)
