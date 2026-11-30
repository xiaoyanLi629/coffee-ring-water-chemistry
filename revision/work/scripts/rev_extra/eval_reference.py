#!/usr/bin/env python
"""The two reference models of the first submission before and after 8-fold test-time augmentation, and our single model
minus each of them (the protocol described in revision/README.md, 14th revision, section 2). CPU only; reads prediction files only.

Per salt R^2 and MAE (recipe split, mean over the folds, protocol 0.3 item 4), their 3-salt and CaCl2 + MgSO4 means and the
hardness-class accuracy (USGS classes of 100.09 * (Ca + Mg) mg/L from the predicted elements, definition A7 of
scripts/e2e_analysis.py); metrics are computed per seed run and then averaged. Differences are ours (main_recipe single
model, mean of its 5 seed runs) minus the reference, with the 95% interval of the paired recipe bootstrap (1000 draws,
seed 0); the change by augmentation (after minus before) is listed the same way. No multiple-comparison correction.
Writes <out>/reference.json and reference.md (default results/rev_eval_extra).

usage (cwd = revision/work):
  formal   : OMP_NUM_THREADS=16 python scripts/rev_extra/eval_reference.py
  self-test: python scripts/rev_extra/eval_reference.py --selftest        (validation folds; needs the self-test of
             tta_reference.py for all 5 folds, or --folds matching the folds it was run on)
"""
import argparse
import datetime
import json
import os
import sys
from pathlib import Path

sys.dont_write_bytecode = True
os.environ['COFFEE_PRECACHE'] = '/nonexistent/coffee_ring_precache'     # protocol 0.3 item 1 (this script reads no image)

import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
SELFTEST = (ROOT.parent / 'cache/_selftest_extra').resolve()
sys.path.insert(0, str(ROOT / 'scripts/rev'))
from eval_common import (N_BOOT, SALTS, EvalError, Meta, Split, boot_values, ci_of, check_same_droplets, difference, discover,  # noqa: E402
                         evaluate, fail, fmt, fmt_ci, load_group, md_table, protocol_info, recipe_resamples, require_lock, sha256, write_json)
from eval_config import load_config  # noqa: E402

REFS = [('reader', '读真实 EDS 图的读出器', ['step3_oracle_maps']),
        ('staged', '分阶段流程', ['step3_unet_pc448_reg', 'step3_unet_pc448_reg_s1', 'step3_unet_pc448_reg_s2'])]
METRICS = [f'R2_{s}' for s in SALTS] + ['R2_CaMg', 'R2_mean3'] + [f'MAE_{s}' for s in SALTS] + ['MAE_mean3']
OURS = '本模型（单个）'
HARD = 'hardness_acc'


def inside(p, d):
    return Path(p).resolve().is_relative_to(Path(d).resolve())


def hard_hit(g, f, idx=None):
    """(S, N_f) booleans: predicted hardness class equals the true one (columns of eval_common.COLS: 3 salts, 7 elements)."""
    p = g.P[f] if idx is None else g.P[f][:, idx]
    y = g.Y[f] if idx is None else g.Y[f][idx]
    cls = lambda e: np.digitize(100.09 * (e[..., 3 + 1] + e[..., 3 + 3]), [60, 120, 180])
    return cls(p) == cls(y)[None]


def hardness(g, idx=None):
    """per-run accuracy, mean over folds -> (S,)."""
    return np.mean([hard_hit(g, f, None if idx is None else idx[f]).mean(1) for f in range(len(g.ids))], 0)


def all_metrics(g, R):
    ev, bt = evaluate(g, 'fold'), boot_values(g, 'fold', R)
    h = hardness(g)
    ev['mean'][HARD], ev['seeds'][HARD] = float(h.mean()), [float(x) for x in h]
    bt[HARD] = np.array([hardness(g, idx).mean() for idx in R])
    return ev, bt


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--results', default='results/cv5', help='runs of our main model')
    ap.add_argument('--old', default='../../results/cv5', help='first submission (predictions before augmentation)')
    ap.add_argument('--tta', default=None, help='output of tta_reference.py (default results/cv5_tta)')
    ap.add_argument('--out', default=None, help='default results/rev_eval_extra')
    ap.add_argument('--meta'); ap.add_argument('--n_boot', type=int, default=N_BOOT)
    ap.add_argument('--selftest', action='store_true', help='validation folds; reads the self-test output of tta_reference.py')
    ap.add_argument('--folds', type=int, nargs='+', default=[0, 1, 2, 3, 4], help='self-test only: folds to load')
    args = ap.parse_args()
    cfg = load_config()
    part = 'val' if args.selftest else 'test'
    if not args.selftest and (args.folds != [0, 1, 2, 3, 4] or args.n_boot != N_BOOT):
        ap.error('--folds / --n_boot other than the specified ones are self-test options')
    tta = (ROOT / args.tta).resolve() if args.tta else (SELFTEST / 'cv5_tta_val' if args.selftest else ROOT / 'results/cv5_tta')
    out = (ROOT / args.out).resolve() if args.out else (SELFTEST / 'rev_eval_extra' if args.selftest else ROOT / 'results/rev_eval_extra')
    if args.selftest and not (inside(out, SELFTEST) and inside(tta, SELFTEST)):
        ap.error(f'self-test input and output must lie below {SELFTEST}')
    results, old = (ROOT / args.results).resolve(), (ROOT / args.old).resolve()
    if not args.selftest:
        require_lock(ROOT / 'results/rev_eval', None, None, False)
    meta = Meta(args.meta)
    split = Split('recipe', cfg['splits']['recipe'], meta)
    folds = args.folds

    prefix = cfg['formal']['ours']['recipe']
    complete, incomplete = discover(results, prefix, f'pred_{part}.npz', folds=folds)
    if incomplete or [s for s, _ in complete] != [0, 1, 2, 3, 4]:
        fail(f'main model: expected the 5 complete seed runs of {prefix}, found {complete}, incomplete {incomplete}')
    ours = load_group(OURS, results, [n for _, n in complete], split, part, meta, folds=folds)

    groups, inputs = {OURS: ours}, {}
    for key, label, runs in REFS:
        if args.selftest:
            bdir, bfile = tta, 'pred_val.npz'
            afile, marker = 'pred_val_tta.npz', 'metrics_val_tta.json'
        else:
            bdir, bfile = old, 'pred_test.npz'
            afile, marker = 'pred_test_tta.npz', 'metrics_tta.json'
        for r in runs:
            for f in folds:
                m = tta / r / f'fold{f}' / marker
                if not m.is_file(): fail(f'{m} is missing: run tta_reference.py first')
                j = json.loads(m.read_text())
                if j['limit'] or j['part'] != part: fail(f'{m}: partial or wrong-part output (limit {j["limit"]}, part {j["part"]})')
                if not j['reproduction']['pass'] and not args.selftest: fail(f'{m}: the reproduction check did not pass')
        for lab, d, fn in ((f'{label}，无增强', bdir, bfile), (f'{label}，8 倍增强', tta, afile)):
            groups[lab] = load_group(lab, d, runs, split, part, meta, fname=fn, folds=folds)
        inputs[key] = dict(label=label, runs=runs, before=str(bdir), after=str(tta))
    check_same_droplets(list(groups.values()))

    R = recipe_resamples(ours.ids, args.n_boot)
    E, B = {}, {}
    for lab, g in groups.items():
        E[lab], B[lab] = all_metrics(g, R)
        E[lab]['ci95'] = {m: ci_of(B[lab][m])[0] for m in METRICS + [HARD]}
    diffs, change = {}, {}
    for key, label, _ in REFS:
        a, b = f'{label}，无增强', f'{label}，8 倍增强'
        for lab in (b, a):
            diffs[lab] = {m: difference(E[OURS], B[OURS], E[lab], B[lab], m) for m in METRICS + [HARD]}
        change[label] = {m: difference(E[b], B[b], E[a], B[a], m) for m in METRICS + [HARD]}

    res = dict(created=datetime.datetime.now().astimezone().isoformat(timespec='seconds'), protocol=protocol_info(), part=part, folds=folds,
               aggregation='fold mean (metric per fold, then mean over folds, per seed run, then mean over seed runs)', n_boot=args.n_boot,
               n_droplets=int(sum(map(len, ours.ids))), inputs=inputs, ours_runs=ours.runs, groups=E,
               ours_minus_reference=diffs, augmented_minus_plain=change, script_sha256=sha256(__file__))
    head = ['模型', '种子数'] + [f'R2 {s}' for s in SALTS] + ['R2 CaCl2+MgSO4', 'R2 三盐平均'] + [f'MAE {s} (mM)' for s in SALTS] + ['硬度分级准确率']
    row = lambda lab: [lab, E[lab]['n_seeds']] + [fmt(E[lab]['mean'][f'R2_{s}']) for s in SALTS] + [fmt(E[lab]['mean']['R2_CaMg']), fmt(E[lab]['mean']['R2_mean3'])] + \
        [fmt(E[lab]['mean'][f'MAE_{s}']) for s in SALTS] + [fmt(E[lab]['mean'][HARD])]
    dhead = ['对照'] + [f'R2 {s}' for s in SALTS] + ['R2 CaCl2+MgSO4', 'R2 三盐平均'] + [f'MAE {s} (mM)' for s in SALTS] + ['硬度分级准确率']
    drow = lambda lab, d: [lab] + [fmt_ci(d[m]) for m in [f'R2_{s}' for s in SALTS] + ['R2_CaMg', 'R2_mean3'] + [f'MAE_{s}' for s in SALTS] + [HARD]]
    md = ['# 两个参照模型的 8 倍测试增强（第 14 次修订第 2 节）', '']
    if args.selftest: md += ['**自检输出，使用验证折，不是结果。**', '']
    md += [f'按配方划分，{res["n_droplets"]} 滴，指标逐折计算后取平均，先按种子计算再取平均。', '', md_table(head, [row(l) for l in groups]), '本模型的预测按训练脚本的评价方式本来就带 8 倍增强。', '',
           '## 本模型单个模型减参照模型', '', 'R2 与准确率为正表示本模型更高，MAE 为负表示本模型误差更小；方括号内是按配方自助法的 95% 区间。', '',
           md_table(dhead, [drow(l, d) for l, d in diffs.items()]),
           '## 测试增强带来的变化（增强后减增强前）', '', md_table(dhead, [drow(l, d) for l, d in change.items()]),
           '表注：读真实 EDS 图的读出器在测试时需要真实 EDS 图（未配准、224 像素），不是只用 SEM 的模型；分阶段流程第二级有 3 个种子，读出器只有 1 个。'
           f'两个参照模型沿用第一次投稿的检查点，只有按配方划分。区间为 {args.n_boot} 次按配方自助法，未做多重比较校正。', '']
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / 'reference.json', res)
    tmp = out / 'reference.md.tmp'; tmp.write_text('\n'.join(md) + '\n'); tmp.replace(out / 'reference.md')
    for lab in groups:
        print(f"{lab} n={E[lab]['n_seeds']} R2 salts " + ' '.join(f"{E[lab]['mean'][f'R2_{s}']:.4f}" for s in SALTS) +
              f" mean3 {E[lab]['mean']['R2_mean3']:.4f} hardness {E[lab]['mean'][HARD]:.4f}" + (' [validation, self-test]' if args.selftest else ''))
    print(f'wrote {out}/reference.json and reference.md')


if __name__ == '__main__':
    try:
        main()
    except EvalError as e:
        print(f'ERROR: {e}', file=sys.stderr); sys.exit(1)
