#!/usr/bin/env python
"""First submission against this revision, side by side (the protocol described in revision/README.md, 14th amendment, section 4.6). CPU only.

1. Runs the frozen evaluation scripts on the runs of the first submission into results/rev_eval_old/
   (scripts/rev/eval_primary.py --preset old --allow_provisional, eval_secondary.py --preset old, eval_day.py --preset old);
   a script whose output exists is not run again (--rerun_old forces it). The first-submission results are only read.
2. Puts next to each other, first submission and revision: per-salt metrics of every model on both splits (single models
   and ensembles); the day-held-out per-day table; the same 379 droplets under both protocols; the day-held-out results on
   the two subsets "seen in training or validation by the old pretraining" and "never seen by it" (old and new predictions);
   droplet IoU; number of reference crystals; the old map-swap numbers and the new X-M results. Old baselines have no
   test-time augmentation and old day-held-out results of EDS-pretrained models are affected by the pretraining overlap;
   every row says so.

usage (cwd = revision/work):
  formal    : OMP_NUM_THREADS=16 python scripts/rev_extra/old_new_table.py
              (after eval_primary / eval_secondary / eval_day on the new runs and eval_interventions.py)
  --selftest: synthetic or validation inputs below revision/cache/_selftest_extra (scripts/rev_extra/st_numbers.py)
Writes <out>/old_new.{json,md,csv} (default results/rev_eval_extra); logs of the three scripts in results/rev_extra/old_new.
"""
import argparse
import csv
import datetime
import io
import json
import os
import subprocess
import sys
from pathlib import Path

sys.dont_write_bytecode = True
os.environ['COFFEE_PRECACHE'] = '/nonexistent/coffee_precache'

import numpy as np

ROOT = Path(__file__).resolve().parents[2]                       # revision/work
SELFTEST = (ROOT.parent / 'cache/_selftest_extra').resolve()
sys.path.insert(0, str(ROOT / 'scripts/rev'))
from eval_common import (N_BOOT, N_FOLDS, SALTS, EvalError, Meta, Split, clean, discover, evaluate, fail, fmt,  # noqa: E402
                         load_group, md_table, protocol_info, recipe_of, run_entry, sha256, write_json)
from eval_config import LABEL, load_config  # noqa: E402

OURS, ENS = 'Ours (single model)', 'Ours, 7-run ensemble'
METRICS = [f'R2_{s}' for s in SALTS] + [f'MAE_{s}' for s in SALTS] + ['R2_mean3', 'R2_el7']
OLD_PRETRAIN = 'unet_pc448_reg'                                  # recipe-split pretraining used by every old EDS-initialised run
SUBSETS = {'seen': '旧预训练训练或验证见过', 'never': '旧预训练从未见过'}
SWAP_CONDITIONS = [('conc', '预测元素图（原预测）'), ('conc_swap_maps', '换成另一滴的预测图'), ('conc_true_MgS', '只把 Mg、S 换成真实 EDS 图'), ('conc_true_maps', '七张都换成真实 EDS 图')]


class Missing(Exception):
    pass


def read(path):
    if not Path(path).is_file(): raise Missing(f'missing {path}')
    return json.loads(Path(path).read_text())


def atomic_text(path, text):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f'.{path.name}.{os.getpid()}.tmp'
    tmp.write_text(text); os.replace(tmp, path)


# ---------------------------------------------------------------- step 1: the first submission through the frozen scripts
def run_old_evaluation(a, old_results, old_eval, logs):
    jobs = [('eval_primary.py', ['--allow_provisional'], ['primary_provisional.json', 'primary.json']),
            ('eval_secondary.py', [], ['secondary.json']), ('eval_day.py', [], ['day.json'])]
    done = []
    for script, extra, outputs in jobs:
        have = [old_eval / f for f in outputs if (old_eval / f).is_file()]
        if have and not a.rerun_old:
            print(f'{script}: {have[0].name} exists, not run again', flush=True); continue
        cmd = [sys.executable, str(ROOT / 'scripts/rev' / script), '--preset', 'old', '--results', str(old_results), '--out', str(old_eval),
               '--n_boot', str(a.n_boot)] + extra
        for kv in a.split: cmd += ['--split', kv]
        if a.meta: cmd += ['--meta', a.meta]
        if a.old_config: cmd += ['--config', a.old_config]
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', COFFEE_PRECACHE='/nonexistent/coffee_precache')
        env.setdefault('OMP_NUM_THREADS', '16')
        logs.mkdir(parents=True, exist_ok=True)
        log = logs / f'{Path(script).stem}_old.log'
        print(f'running {script} --preset old (log {log})', flush=True)
        t = datetime.datetime.now()
        with open(log, 'w') as f:
            r = subprocess.run(cmd, cwd=ROOT, env=env, stdout=f, stderr=subprocess.STDOUT)
        if r.returncode: fail(f'{script} --preset old failed (exit {r.returncode}), see {log}')
        print(f'  done in {(datetime.datetime.now() - t).total_seconds():.0f}s', flush=True)
        done.append(dict(script=script, command=cmd, log=str(log)))
    return done


# ---------------------------------------------------------------- notes on the rows
def old_init(old_results, run_names):
    """-> init argument stored in the first fold-0 checkpoint of a first-submission run group (None: no argument record)."""
    import torch
    p = old_results / run_names[0] / 'fold0/best.pt'
    if not p.is_file(): raise Missing(f'missing {p} (needed to say whether the run used the old pretraining)')
    ck = torch.load(p, map_location='cpu', weights_only=False, mmap=True)
    a = ck.get('args')
    return None if a is None else a.get('init')


def old_note(kind, tag, label, init):
    notes = []
    if kind == 'baseline':
        notes.append('旧基线：没有测试增强')
        if label in (LABEL['vit_small_patch16_224'],): notes.append('学习率 3e-5（本次 2e-4）')
        if tag == 'session': notes.append('ImageNet 初始化，不受旧预训练重叠影响')
    elif kind == 'ensemble':
        notes.append('第一次投稿的 7 次集成')
    elif tag == 'session':
        if init and OLD_PRETRAIN in str(init): notes.append('旧按天结果受预训练重叠影响（初始化来自按配方划分的预训练）')
        elif init in (None, '', 'none'): notes.append('该旧模型不用预训练初始化，不受预训练重叠影响')
        else: notes.append(f'初始化 {init}')
    return '；'.join(notes)


def pair_value(e, k):
    return None if e is None else e['mean'].get(k)


def both(old, new, k):
    f = lambda v: '--' if v is None else fmt(v, 3)
    return f'{f(old)} / {f(new)}'


# ---------------------------------------------------------------- predictions on subsets of the day-held-out droplets
def session_groups(cfg, results, split, meta):
    """-> {label: (kind, group)} of every configured model with complete session runs."""
    f = cfg['formal']
    entries = [(OURS, 'ours', f['ours']['session'])]
    entries += [(lab, 'control', v['session']) for lab, v in f.get('controls', {}).items() if 'session' in v]
    entries += [(LABEL.get(n, n), 'baseline', v['session']) for n, v in f['baselines'].items()]
    out, skipped = {}, []
    for lab, kind, spec in entries:
        where, spec, fname, marker = run_entry(spec, results)
        complete, incomplete = discover(where, spec, fname, marker=marker)
        if incomplete or not complete:
            skipped.append(f'{lab}: runs {spec} incomplete {incomplete}'); continue
        out[lab] = (kind, load_group(lab, where, [n for _, n in complete], split, 'test', meta, fname=fname))
    return out, skipped


def subsets_by_old_pretraining(session, recipe):
    """session test droplets of fold k: seen if their recipe is in train or val of recipe-split fold k (the old pretraining
    of that fold), never if it is in its test part."""
    out = {'seen': [], 'never': []}
    per_fold = []
    for k, f in enumerate(session.folds):
        rf = recipe.folds[k]
        seen = set(rf['train']) | set(rf['val']); never = set(rf['test'])
        s = [i for i in f['test'] if i in seen]; n = [i for i in f['test'] if i in never]
        if len(s) + len(n) != len(f['test']): fail(f'session fold {k}: droplets outside recipe fold {k}')
        out['seen'] += s; out['never'] += n
        per_fold.append(dict(fold=k, test=len(f['test']), seen_train=sum(i in set(rf['train']) for i in s), seen_val=sum(i in set(rf['val']) for i in s), never=len(n)))
    return out, per_fold


def subset_eval(g, keep):
    s = g.subset(keep)
    with np.errstate(invalid='ignore', divide='ignore'):
        e = evaluate(s, 'pooled')
    ids = np.concatenate(s.ids)
    return dict(n=int(len(ids)), n_recipes=int(len(np.unique(recipe_of(ids)))), runs=g.runs, mean={k: e['mean'][k] for k in METRICS + ['R2_CaMg', 'MAE_mean3']})


# ---------------------------------------------------------------- droplet IoU and reference crystals
def droplet_iou(results, prefix, split, mode):
    complete, incomplete = discover(results, prefix, 'metrics.json', marker=None)
    if incomplete or not complete: raise Missing(f'{results}/{prefix}: metrics.json incomplete {incomplete}')
    per_seed = []
    for _, run in complete:
        v = np.array([json.loads((results / run / f'fold{k}/metrics.json').read_text())['drop_iou'] for k in range(N_FOLDS)])
        n = np.array([len(split.folds[k]['test']) for k in range(N_FOLDS)], float)
        per_seed.append(float(v.mean() if mode == 'fold' else (v * n).sum() / n.sum()))
    return dict(runs=[r for _, r in complete], per_seed=per_seed, mean=float(np.mean(per_seed)))


def count_crystals(directory):
    """reference crystal instances as in E2EDataset: connected components (4-neighbours) of salt > 0.5 inside drop_hull
    with at least 3 pixels (448)."""
    from scipy import ndimage as ndi
    files = sorted(Path(directory).glob('*.npz'))
    if len(files) != 625: raise Missing(f'{directory}: {len(files)} droplet targets, 625 expected')
    n = np.zeros(len(files), int); same = True
    for i, f in enumerate(files):
        with np.load(f) as z:
            salt, drop = z['salt'], z['drop_hull']
            same &= bool(np.array_equal(drop, z['drop']))
        lab, _ = ndi.label((salt.astype(np.float32) / 255.0 > 0.5) & (drop > 0))
        n[i] = int((np.bincount(lab.ravel())[1:] >= 3).sum())
    return dict(directory=str(directory), total=int(n.sum()), median_per_droplet=float(np.median(n)), droplets_without_instance=int((n == 0).sum()),
                drop_equals_drop_hull=same, definition='components of salt > 0.5 inside drop_hull, >= 3 px at 448')


# ---------------------------------------------------------------- map swap
def swap_section(a, old_summary, iv_path, pairs_path):
    out = {}
    s = read(old_summary)
    r = s['intervention_R2_salt']
    out['old'] = dict(source=str(old_summary), model='第一次投稿单个模型（e2e_v10）', metric='按配方划分逐折平均的分盐 R2',
                      conditions={c: dict(label=lab, R2=dict(zip(SALTS, r[c])), minus_original=dict(zip(SALTS, (np.array(r[c]) - np.array(r['conc'])).tolist()))) for c, lab in SWAP_CONDITIONS})
    iv = read(iv_path)
    if not a.selftest and (iv.get('part') != 'test' or iv.get('provisional')): raise Missing(f"{iv_path}: not the formal result ({iv.get('part')}, {iv.get('provisional')})")
    pairs = (iv.get('original_swap_pairs') or {}).get('total')
    if pairs is None:
        pairs = read(pairs_path)['total']
    out['old_pairs'] = dict(pairs, note='原换图实验按旧代码批内 roll(1,0) 配对；同配方供体与受体浓度完全相同')
    rows = []
    for group in ('main_recipe', 'main_session'):
        sw = iv['swap'].get(group)
        if sw is None:
            if not a.selftest: raise Missing(f'{iv_path}: no swaps of {group}')
            continue
        for row in sw['rows']:
            if row['condition'] in ('X_M', 'X_M_unaligned'):
                rows.append(dict(group=group, condition=row['condition'], set=row['set'], donor_table=row['donor_table'], n_pairs=row['n_pairs'], runs=row['runs'], salts=row['salts']))
    if not rows: raise Missing(f'{iv_path}: no X_M rows')
    out['new'] = dict(source=str(iv_path), rows=rows, nahco3=iv.get('nahco3_xm'))
    return out


# ---------------------------------------------------------------- report
def ci(d):
    if d is None: return '--'
    return f"{fmt(d['value'], 3)} [{fmt(d['ci95'][0], 3)}, {fmt(d['ci95'][1], 3)}]"


def report(res):
    md = ['# 第一次投稿与本次修订的数字对照（协议第 14 次修订 4.6 节）', '']
    if res['provisional']: md += ['**自检或临时输出，不能写入论文：' + '；'.join(res['provisional']) + '**', '']
    md += ['每格为“第一次投稿 / 本次”。第一次投稿的数字由冻结的评价脚本以 `--preset old` 从原结果目录重新计算（只读）。'
           '两次的结果不是同一实验条件：本次改了液滴掩膜目标、物相中心的拟合方式、预训练划分、输入分辨率和基线的测试增强，表中备注列出旧结果的已知问题。', '']
    for tag, title in (('recipe', '按配方划分（逐折指标平均）'), ('session', '按天留出划分（合并指标）')):
        rows = res['metrics'][tag]
        md += [f'## {title}：分盐指标', '', md_table(['模型', '类别', '种子数'] + [f'R2 {s}' for s in SALTS] + [f'MAE {s}' for s in SALTS] + ['R2 三盐', 'R2 七元素', '旧结果备注'],
               [[r['label'], r['kind'], f"{r['old']['n_seeds'] if r['old'] else '--'} / {r['new']['n_seeds'] if r['new'] else '--'}"] +
                [both(pair_value(r['old'], k), pair_value(r['new'], k), k) for k in METRICS] + [r['old_note'] if r['old'] else '第一次投稿没有这一项'] for r in rows])]
    md += ['## 按天留出划分：逐拍摄日（eval_day.py 的口径，单个模型与最强基线）', '',
           md_table(['版本', '模型', '日期', '配方表', '检测器', 'n', 'NaHCO3 真值', 'NaHCO3 平均预测', 'NaHCO3 偏差', 'MAE NaHCO3', 'MAE CaCl2', 'MAE MgSO4', '备注'],
                    [[r['version'], r['model'], r['date'], r['table'], r['detector'], r['n'], fmt(r['true_NaHCO3'], 2), fmt(r['pred_NaHCO3']), fmt(r['bias_NaHCO3'], 3, True),
                      fmt(r['MAE_NaHCO3']), fmt(r['MAE_CaCl2']), fmt(r['MAE_MgSO4']), r['note']] for r in res['by_day']])]
    sd = res['same_droplets']
    md += [f"## 同一批 {sd['n_old']} / {sd['n_new']} 滴：按配方划分与按天留出划分（合并指标）", '',
           md_table(['模型', '协议'] + [f'R2 {s}' for s in SALTS] + [f'MAE {s}' for s in SALTS] + ['旧结果备注'],
                    [[r['label'], r['protocol']] + [both(r['old'] and r['old'].get(k), r['new'] and r['new'].get(k), k) for k in METRICS[:6]] + [r['old_note']] for r in sd['rows']])]
    sub = res['day_subsets']
    md += ['## 按天结果按旧预训练是否见过分开（合并指标）', '',
           f"子集按旧预训练定义：按天划分第 k 折的测试液滴，其配方属于按配方划分第 k 折的训练或验证部分记为“见过”，属于测试部分记为“从未见过”。"
           f"见过 {sub['n']['seen']} 滴，从未见过 {sub['n']['never']} 滴。本次模型的预训练按天划分重做，两个子集对它都没有见过；子集划分只用于同一批液滴上的对照。", '',
           md_table(['折', '测试滴数', '旧预训练训练过', '旧预训练验证过', '从未见过'], [[f['fold'], f['test'], f['seen_train'], f['seen_val'], f['never']] for f in sub['per_fold']])]
    for key, lab in SUBSETS.items():
        md += [f'### {lab}', '', md_table(['模型', '类别', 'n'] + [f'R2 {s}' for s in SALTS] + [f'MAE {s}' for s in SALTS] + ['R2 三盐', 'R2 七元素', '旧结果备注'],
               [[r['label'], r['kind'], (r['old'] or r['new'])['n']] + [both(pair_value(r['old'], k), pair_value(r['new'], k), k) for k in METRICS] + [r['old_note']] for r in sub['rows'] if r['subset'] == key])]
    iou = res['droplet_iou']
    md += ['## 液滴 IoU（各自对自己的训练掩膜）', '', md_table(['划分', '第一次投稿', '种子数', '本次', '种子数', '备注'],
           [[t, fmt(v['old']['mean'], 4), len(v['old']['per_seed']), fmt(v['new']['mean'], 4), len(v['new']['per_seed']), '两次的参考掩膜不同（旧为 EDS 凸包，本次为认可过的 SEM 掩膜），不能直接比较'] for t, v in iou.items()])]
    rc = res['reference_crystals']
    md += ['## 参考晶体实例总数（625 滴）', '', md_table(['版本', '实例总数', '每滴中位数', '没有实例的液滴'],
           [[n, v['total'], fmt(v['median_per_droplet'], 1), v['droplets_without_instance']] for n, v in (('第一次投稿的目标', rc['old']), ('本次的目标', rc['new']))]),
           f"定义：{rc['new']['definition']}。", '']
    sw = res['swap']
    md += ['## 原换图实验与新的 X-M 换图', '', '原换图实验（第一次投稿，' + sw['old']['model'] + '，' + sw['old']['metric'] + '）：', '',
           md_table(['条件'] + [f'R2 {s}' for s in SALTS] + [f'相对原预测 ΔR2 {s}' for s in SALTS],
                    [[v['label']] + [fmt(v['R2'][s]) for s in SALTS] + [fmt(v['minus_original'][s], 3, True) for s in SALTS] for v in sw['old']['conditions'].values()]),
           f"原配对共 {sw['old_pairs']['n']} 对，其中同配方 {sw['old_pairs']['same_recipe']} 对，NaHCO3 浓度相同 {sw['old_pairs']['same_NaHCO3']} 对。原稿对这组数字的归因撤回。", '',
           '新的 X-M 换图（供体来自不同配方，下游全部重算）。两次实验的指标不同：旧实验是换图后的 R2，新实验是传递系数 τ、占全换的比例 ρ、对受体真值的 ΔMAE 和 |Δŷ|，两者不能逐项相减。', '',
           md_table(['模型', '条件', '供体集', '供体表', '配对数', '种子数'] + [f'τ {s}' for s in SALTS] + [f'ρ {s}' for s in SALTS] + [f'ΔMAE {s}' for s in SALTS] + [f'|Δŷ| {s}' for s in SALTS],
                    [[r['group'], r['condition'], r['set'], r['donor_table'], r['n_pairs'], len(r['runs'])] + [ci(r['salts'][s].get('tau')) for s in SALTS] +
                     [ci(r['salts'][s].get('rho')) for s in SALTS] + [ci(r['salts'][s].get('dMAE')) for s in SALTS] + [ci(r['salts'][s].get('abs_change')) for s in SALTS] for r in sw['new']['rows']])]
    if res['missing']: md += ['## 缺少的结果', ''] + [f'- {m}' for m in res['missing']]
    return '\n'.join(md) + '\n'


def csv_text(res):
    buf = io.StringIO(); w = csv.writer(buf, lineterminator='\n')
    w.writerow(['table', 'split_or_subset', 'model', 'metric', 'first_submission', 'revision', 'first_submission_note'])
    for tag, rows in res['metrics'].items():
        for r in rows:
            w.writerows([['metrics', tag, r['label'], k, pair_value(r['old'], k), pair_value(r['new'], k), r['old_note']] for k in METRICS])
    for r in res['same_droplets']['rows']:
        w.writerows([['same_droplets', r['protocol'], r['label'], k, r['old'] and r['old'].get(k), r['new'] and r['new'].get(k), r['old_note']] for k in METRICS[:6]])
    for r in res['day_subsets']['rows']:
        w.writerows([['day_subsets', r['subset'], r['label'], k, pair_value(r['old'], k), pair_value(r['new'], k), r['old_note']] for k in METRICS])
    for t, v in res['droplet_iou'].items():
        w.writerow(['droplet_iou', t, OURS, 'drop_iou', v['old']['mean'], v['new']['mean'], 'different reference masks'])
    w.writerow(['reference_crystals', 'all', '', 'instances', res['reference_crystals']['old']['total'], res['reference_crystals']['new']['total'], ''])
    return buf.getvalue()


def guard_selftest():
    roots = [str((ROOT / 'results').resolve()) + os.sep, str((ROOT / '../../results').resolve()) + os.sep]

    def hook(event, args):
        if event == 'open' and args and isinstance(args[0], (str, bytes, os.PathLike)):
            path = os.path.realpath(os.fsdecode(args[0]))
            if any(path.startswith(r) for r in roots):
                raise PermissionError(f'self-test: reading {path} is not allowed')
    sys.addaudithook(hook)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--results', default='results/cv5'); ap.add_argument('--old_results', default='../../results/cv5')
    ap.add_argument('--new_eval', default='results/rev_eval'); ap.add_argument('--old_eval', default='results/rev_eval_old')
    ap.add_argument('--interventions', default='results/rev_eval_extra/interventions.json')
    ap.add_argument('--swap_pairs', default='results/rev_extra/original_swap_pairs.json')
    ap.add_argument('--old_swap', default='../../results/analysis/infer_summary.json')
    ap.add_argument('--old_targets', default='../../data/derived/e2e_targets'); ap.add_argument('--new_targets', default='../droplet_mask/e2e_targets_v2')
    ap.add_argument('--old_recipe_split', default='../../data/splits/cv5_seed2026.json', help='split of the first-submission pretraining (seen / never seen)')
    ap.add_argument('--out', default='results/rev_eval_extra'); ap.add_argument('--rows', default='results/rev_extra/old_new')
    ap.add_argument('--config'); ap.add_argument('--old_config', help='self-test: json merged over the old preset'); ap.add_argument('--meta')
    ap.add_argument('--split', action='append', default=[], metavar='TAG=PATH')
    ap.add_argument('--n_boot', type=int, default=N_BOOT)
    ap.add_argument('--rerun_old', action='store_true'); ap.add_argument('--allow_missing', action='store_true')
    ap.add_argument('--selftest', action='store_true')
    a = ap.parse_args(argv)
    P = lambda s: (ROOT / s).resolve()
    results, old_results, new_eval, old_eval = P(a.results), P(a.old_results), P(a.new_eval), P(a.old_eval)
    out, rows_dir = P(a.out), P(a.rows)
    if a.selftest:
        for p in (results, old_results, new_eval, old_eval, out, rows_dir, P(a.interventions), P(a.swap_pairs), P(a.old_swap)):
            if not p.is_relative_to(SELFTEST): ap.error(f'--selftest reads results and writes only below {SELFTEST}, not {p}')
        guard_selftest()
    elif a.split or a.config or a.old_config or a.n_boot != N_BOOT or a.results != 'results/cv5' or a.old_results != '../../results/cv5' or a.old_eval != 'results/rev_eval_old' \
            or a.old_recipe_split != '../../data/splits/cv5_seed2026.json':
        ap.error('--split, --config, --old_config, --n_boot and other result directories are self-test options')
    # the revision's own formal evaluation must exist before anything is run
    def formal(name):
        d = read(new_eval / name)
        if d.get('provisional') and not a.selftest: raise Missing(f'{new_eval / name} is provisional')
        return d
    prim_path = new_eval / 'primary.json'
    if a.selftest and not prim_path.is_file(): prim_path = new_eval / 'primary_provisional.json'
    new_prim = read(prim_path)
    if new_prim.get('provisional') and not a.selftest: raise Missing(f'{prim_path} is provisional')
    new_sec, new_day = formal('secondary.json'), formal('day.json')

    ran = run_old_evaluation(a, old_results, old_eval, rows_dir)
    old_prim_path = old_eval / 'primary_provisional.json'
    if not old_prim_path.is_file(): old_prim_path = old_eval / 'primary.json'
    old_prim, old_sec, old_day = read(old_prim_path), read(old_eval / 'secondary.json'), read(old_eval / 'day.json')
    for n, d in (('secondary', old_sec), ('day', old_day)):
        if Path(d['results']).resolve() != old_results: fail(f'{old_eval}/{n}.json was computed from {d["results"]}, not {old_results} (--rerun_old)')

    cfg, old_cfg = load_config(a.config), load_config(a.old_config, 'old')
    for kv in a.split:
        k, v = kv.split('=', 1); cfg['splits'][k] = v; old_cfg['splits'][k] = v
    meta = Meta(a.meta or cfg['meta'])
    splits = {t: Split(t, cfg['splits'][t], meta) for t in ('recipe', 'session')}
    missing = []
    res = dict(created=datetime.datetime.now().astimezone().isoformat(timespec='seconds'), protocol=protocol_info(), script_sha256=sha256(__file__),
               selftest=a.selftest, old_evaluation_run_now=ran, inputs=dict(new_results=str(results), old_results=str(old_results), new_eval=str(new_eval), old_eval=str(old_eval)))

    # notes: which first-submission model groups used the old (recipe-split) pretraining
    inits = {}                                                   # needed for the day-held-out rows only (the recipe pretraining fits the recipe split)
    for label, e in old_sec['splits'].get('session', {}).items():
        if e['kind'] in ('ours', 'control'):
            inits[('session', label)] = old_init(old_results, e['runs'])
    note = lambda tag, label, kind: old_note(kind, tag, label, inits.get((tag, label)))
    res['old_initialisation'] = {l: v for (_, l), v in inits.items()}

    # per-salt metrics of every model on both splits
    metrics = {}
    for tag in ('recipe', 'session'):
        O, N = old_sec['splits'].get(tag, {}), new_sec['splits'].get(tag, {})
        labels = list(N) + [l for l in O if l not in N]
        order = {'ours': 0, 'ensemble': 1, 'control': 2, 'baseline': 3}
        kind = {l: (N.get(l) or O.get(l))['kind'] for l in labels}
        labels.sort(key=lambda l: order[kind[l]])
        metrics[tag] = [dict(label=l, kind=kind[l], old=None if l not in O else dict(n_seeds=O[l]['n_seeds'], runs=O[l]['runs'], mean={k: O[l]['mean'][k] for k in METRICS}),
                             new=None if l not in N else dict(n_seeds=N[l]['n_seeds'], runs=N[l]['runs'], mean={k: N[l]['mean'][k] for k in METRICS}),
                             old_note=note(tag, l, kind[l]) if l in O else '') for l in labels]
    res['metrics'] = metrics
    res['primary'] = {n: {t: dict(strongest=e.get('strongest_label'), difference=e.get('primary'), reported=e.get('reported')) for t, e in d['splits'].items()}
                      for n, d in (('first_submission', old_prim), ('revision', new_prim))}

    # per imaging day (session split): single model and the strongest baseline of that evaluation
    by_day = []
    for version, day, prim in (('第一次投稿', old_day, old_prim), ('本次', new_day, new_prim)):
        strongest = prim['splits'].get('session', {}).get('strongest_label')
        for r in day['splits']['session'].get('day_table', []):
            if r['model'] in (OURS, strongest):
                kind = 'ours' if r['model'] == OURS else 'baseline'
                by_day.append(dict(r, version=version, note=note('session', r['model'], kind) if version == '第一次投稿' else ''))
    res['by_day'] = by_day

    # the same droplets under both protocols
    rows = []
    O, N = old_sec.get('same_droplets', {}), new_sec.get('same_droplets', {})
    if not N or not O: raise Missing('secondary.json lacks same_droplets (both splits needed)')
    for label in list(N['groups']) + [l for l in O['groups'] if l not in N['groups']]:
        kind = next((r['kind'] for r in metrics['session'] if r['label'] == label), 'baseline')
        for proto, name in (('recipe_cv', '按配方划分'), ('day_held_out', '按天留出')):
            o_, n_ = O['groups'].get(label), N['groups'].get(label)
            rows.append(dict(label=label, protocol=name, old=None if o_ is None else {k: o_[proto][k] for k in METRICS[:6]}, new=None if n_ is None else {k: n_[proto][k] for k in METRICS[:6]},
                             old_note='' if o_ is None else note('session' if proto == 'day_held_out' else 'recipe', label, kind)))
    res['same_droplets'] = dict(n_old=O['n'], n_new=N['n'], rows=rows)

    # day-held-out results on the droplets the old pretraining had seen / had never seen, old and new predictions
    pretrain_split = Split('old_recipe', str(P(a.old_recipe_split)), meta)
    sets, per_fold = subsets_by_old_pretraining(splits['session'], pretrain_split)
    G_old, skip_old = session_groups(old_cfg, old_results, splits['session'], meta)
    G_new, skip_new = session_groups(cfg, results, splits['session'], meta)
    if skip_old: missing += [f'first submission, session: {s}' for s in skip_old]
    if skip_new: missing += [f'revision, session: {s}' for s in skip_new]
    if OURS not in G_old or OURS not in G_new: raise Missing('the single model has no complete session runs in one of the two result trees')
    sub_rows = []
    for key in SUBSETS:
        labels = list(G_new) + [l for l in G_old if l not in G_new]
        labels.sort(key=lambda l: {'ours': 0, 'control': 1, 'baseline': 2}[(G_new.get(l) or G_old.get(l))[0]])
        for label in labels:
            o_, n_ = G_old.get(label), G_new.get(label)
            kind = (n_ or o_)[0]
            if o_ and ('session', label) not in inits and kind != 'baseline': inits[('session', label)] = old_init(old_results, o_[1].runs)
            sub_rows.append(dict(subset=key, label=label, kind=kind, old=None if o_ is None else subset_eval(o_[1], sets[key]), new=None if n_ is None else subset_eval(n_[1], sets[key]),
                                 old_note=note('session', label, kind) if o_ else '第一次投稿没有这一项'))
    res['day_subsets'] = dict(definition='session fold k: recipe in train or val of recipe-split fold k = seen by the old pretraining; in its test part = never seen',
                              pretraining_split=dict(path=str(pretrain_split.path), sha256=sha256(pretrain_split.path)),
                              n={k: len(v) for k, v in sets.items()}, per_fold=per_fold, rows=sub_rows)
    if sum(len(v) for v in sets.values()) != sum(len(f['test']) for f in splits['session'].folds): fail('subsets do not cover the session test droplets')
    for G, sec, who in ((G_old, old_sec, 'first submission'), (G_new, new_sec, 'revision')):
        for label, (kind, g) in G.items():
            e = sec['splits']['session'].get(label)
            if e is not None and abs(evaluate(g, 'pooled')['mean']['R2_mean3'] - e['mean']['R2_mean3']) > 1e-8:
                fail(f'{who} {label}: the predictions read here do not give the R2 of secondary.json')

    res['droplet_iou'] = {'按配方划分': dict(old=droplet_iou(old_results, old_cfg['formal']['ours']['recipe'], splits['recipe'], 'fold'),
                                          new=droplet_iou(results, cfg['formal']['ours']['recipe'], splits['recipe'], 'fold')),
                          '按天留出': dict(old=droplet_iou(old_results, old_cfg['formal']['ours']['session'], splits['session'], 'pooled'),
                                       new=droplet_iou(results, cfg['formal']['ours']['session'], splits['session'], 'pooled'))}
    res['reference_crystals'] = dict(old=count_crystals(P(a.old_targets)), new=count_crystals(P(a.new_targets)))
    report_file = ROOT / 'cache/targets_z3/report.json'            # independent count of prep_targets.py (threshold 4 = the revision targets)
    if report_file.is_file() and a.new_targets == '../droplet_mask/e2e_targets_v2':
        z4 = json.loads(report_file.read_text())['summary']['z4']['instances_total']
        res['reference_crystals']['prep_targets_z4_total'] = z4
        if res['reference_crystals']['new']['drop_equals_drop_hull'] and z4 != res['reference_crystals']['new']['total']:
            fail(f"reference crystals of the revision targets: {res['reference_crystals']['new']['total']} here, {z4} in cache/targets_z3/report.json")
    try:
        res['swap'] = swap_section(a, P(a.old_swap), P(a.interventions), P(a.swap_pairs))
    except Missing as e:
        if not a.allow_missing: raise
        missing.append(str(e))
        res['swap'] = dict(old=dict(model='--', metric='--', conditions={}), old_pairs=dict(n='--', same_recipe='--', same_NaHCO3='--'), new=dict(rows=[]))
    res['missing'] = missing
    if missing and not a.allow_missing and not a.selftest: raise Missing('incomplete groups:\n  ' + '\n  '.join(missing))
    res['provisional'] = (['自检'] if a.selftest else []) + (['缺少部分结果'] if missing else [])
    write_json(out / 'old_new.json', res)
    atomic_text(out / 'old_new.md', report(clean(res)))
    atomic_text(out / 'old_new.csv', csv_text(clean(res)))
    print(f"models compared: recipe {len(metrics['recipe'])}, session {len(metrics['session'])}; subsets seen {len(sets['seen'])} / never {len(sets['never'])} droplets; X-M rows {len(res['swap']['new']['rows'])}")
    for m in missing: print('MISSING', m)
    print(f'wrote {out}/old_new.json, .md and .csv')
    return res


if __name__ == '__main__':
    try:
        main()
    except (EvalError, Missing) as e:
        print(f'ERROR: {e}', file=sys.stderr); sys.exit(1)
