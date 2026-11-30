#!/usr/bin/env python
"""Check that the configured runs were launched as the protocol prescribes, from the 'args {...}' line of every train.log.

usage: python scripts/rev/eval_check_runs.py --stage dev       before eval_select.py   (development runs)
       python scripts/rev/eval_check_runs.py --stage formal    before eval_primary.py  (formal runs; needs selection.json)

Verified per run and fold: split file, fold, seed (name suffix _sN), --skip_test (recipe dev 1; session dev and formal 0:
the "test" fold of a session dev run is its development day), --tta 1, --trainval 0,
the flags of the candidate (C1 pool_region, C2 substrate_stats, C3 size 896, C4 Swin-T SEM backbone, C5 photo_aug), the
per-fold phase centroids and warm-up seed cache of the split (our model), the default droplet targets, and for baselines
the backbone and the lr of the ViTs (DINOv2-S 3e-5; ViT-S/16 2e-4, protocol revision 3). Only argument lines are parsed,
no score.
Exit code 0: everything verified; 1: mismatches or runs that cannot be verified.
"""
import argparse
import json
import re
import sys
from itertools import combinations
from pathlib import Path

from eval_common import N_FOLDS, ROOT, EvalError, discover, fail, run_seed
from eval_config import add_args, from_args

DEFAULTS = dict(pool_region=0, substrate_stats=0, size=448, sem_backbone='resnet50', photo_aug=0, no_global=0, detach_concepts=0)
FLAGS = {'C1': dict(pool_region=1), 'C2': dict(substrate_stats=1), 'C3': dict(size=896), 'C4': dict(sem_backbone='swin_tiny'), 'C5': dict(photo_aug=1)}
SPLIT_NAME = {'recipe': 'cv5_seed2026.json', 'session': 'session5.json', 'sessiondev': 'session_dev5.json'}


def parse_args_line(text):
    """last 'args {...}' line of a training run (lines written by --eval_only are skipped) -> {name: value} of its scalar and
    string entries; None: no such line. All argparse entries of train.py precede the multi-line tensors of the dict."""
    lines = [l for l in text.splitlines() if 'args {' in l and "'eval_only': True" not in l]
    if not lines: return None
    out = {}
    for k, v in re.findall(r"'([A-Za-z_0-9]+)': ('[^']*'|[^,{}()\[\]]+)", lines[-1].split('args {', 1)[1]):
        v = v.strip()
        if v.startswith("'"): out[k] = v[1:-1]; continue
        if v in ('True', 'False', 'None'): out[k] = {'True': True, 'False': False, 'None': None}[v]; continue
        try: out[k] = int(v)
        except ValueError:
            try: out[k] = float(v)
            except ValueError: out[k] = v
    return out


def candidate_flags(cand):
    f = {}
    for c in re.findall(r'C\d', cand): f.update(FLAGS.get(c, {}))
    return f


def check_args(a, family, cand, tag, fold, seed, skip_test):
    """-> list of mismatches of one run's arguments."""
    bad = []
    def want(key, value, contains=False):
        if key not in a: bad.append(f'--{key} not recorded'); return
        ok = (str(value) in str(a[key])) if contains else (a[key] == value or (isinstance(value, float) and abs(float(a[key]) - value) < 1e-12))
        if not ok: bad.append(f'--{key} is {a[key]!r}, expected {value!r}')
    if Path(str(a.get('split', ''))).name != SPLIT_NAME[tag]: bad.append(f"--split is {a.get('split')!r}, expected {SPLIT_NAME[tag]}")
    want('fold', fold)
    if seed is not None: want('seed', seed)
    want('skip_test', skip_test); want('tta', 1); want('trainval', 0)
    flags = dict(DEFAULTS, **candidate_flags(cand))
    want('size', flags['size']); want('photo_aug', flags['photo_aug'])
    if 'e2e_targets_v2' not in str(a.get('target_dir', '')): bad.append(f"--target_dir is {a.get('target_dir')!r}, expected the corrected droplet targets e2e_targets_v2")
    if family == 'ours':
        for k in ('pool_region', 'substrate_stats', 'no_global', 'detach_concepts'): want(k, flags[k])
        want('sem_backbone', flags['sem_backbone'], contains=True)
        want('proto', f'{tag}_fold', contains=True)
        want('crystal_dir', f"{tag}_res{flags['size']}_fold", contains=True)
    else:
        want('backbone', family, contains=True)
        if family == 'vit_small_patch14_dinov2': want('lr', 3e-5)
        if family == 'vit_small_patch16_224': want('lr', 2e-4)               # protocol revision 3, item 2
    return bad


def check_run_entry(results, label, spec, family, cand, tag, skip_test, folds, report):
    if isinstance(spec, dict):
        print(f'NOTE {label}: runs of the first submission re-used with test-time augmentation; their arguments are not checked'); return 0
    complete, incomplete = discover(results, spec, 'train.log', folds=folds, marker=None)
    if not complete: report.append(f'{label}: no run with train.log for {spec}'); return 0
    if incomplete: report.append(f'{label}: runs without train.log in every fold {incomplete}')
    n = 0
    for s, name in complete:
        seed = run_seed(name, spec) if isinstance(spec, str) else None
        for f in folds:
            a = parse_args_line((results / name / f'fold{f}' / 'train.log').read_text(errors='replace'))
            bad = ['no args line in train.log'] if a is None else check_args(a, family, cand, tag, f, seed, skip_test)
            report += [f'{label} {name}/fold{f}: {b}' for b in bad]; n += 1
    return n


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0]); add_args(ap)
    ap.add_argument('--stage', required=True, choices=['dev', 'formal'])
    ap.add_argument('--selection', help='selection.json (formal stage; default <out>/selection.json)')
    args = ap.parse_args(argv)
    cfg, results, out = from_args(args, ROOT)
    report, n = [], 0
    if args.stage == 'dev':
        for fam, singles in cfg['dev']['families'].items():
            others = [c for c in singles if c != 'C0']
            for cand in list(singles) + [''.join(sorted(c)) for r in range(2, len(others) + 1) for c in combinations(others, r)]:
                for tag in ('recipe', 'sessiondev'):
                    spec = cfg['dev'].get('overrides', {}).get(f'{fam}/{cand}/{tag}') or cfg['dev']['run'].format(family=fam, cand=cand, tag=tag)
                    runs = discover(results, spec, 'train.log', folds=[], marker=None)[0]
                    if cand not in singles and not runs: continue         # combinations exist only if the rule asked for them
                    folds = [f for f in range(N_FOLDS) if cand in singles or any((results / r / f'fold{f}' / 'train.log').exists() for _, r in runs)]
                    # jobs.py: recipe dev runs skip the (formal) test fold; the test fold of a session dev run is its development day
                    n += check_run_entry(results, f'{fam}/{cand}/{tag}', spec, fam, cand, tag, 1 if tag == 'recipe' else 0, folds, report)
    else:
        sel_path = ROOT / args.selection if args.selection else out / 'selection.json'
        if not sel_path.is_file(): fail(f'formal stage needs the locked selection {sel_path}')
        sel = json.loads(sel_path.read_text())
        final = {fam: v['final'] for fam, v in sel['families'].items()}
        for tag in ('recipe', 'session'):
            n += check_run_entry(results, f"ours ({final['ours']}) {tag}", cfg['formal']['ours'][tag], 'ours', final['ours'], tag, 0, list(range(N_FOLDS)), report)
            for net, spec in cfg['formal']['baselines'].items():
                cand = final.get(net, 'C0')
                n += check_run_entry(results, f'{net} ({cand}) {tag}', spec[tag], net, cand, tag, 0, list(range(N_FOLDS)), report)
        for f, c in enumerate(sel['families']['ours']['nested']['per_fold']):
            if c == final['ours']: continue
            spec = cfg['formal']['nested'].format(cand=c)
            n += check_run_entry(results, f'nested {c} fold {f}', spec, 'ours', c, 'recipe', 0, [f], report)
    for r in report: print('MISMATCH', r)
    print(f'{n} run folds checked, {len(report)} problems')
    return 1 if report else 0


if __name__ == '__main__':
    try:
        sys.exit(main())
    except EvalError as e:
        print(f'ERROR: {e}', file=sys.stderr); sys.exit(1)
