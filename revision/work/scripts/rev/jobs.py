#!/usr/bin/env python
"""Job lists for the experiment campaign of the revision (the protocol described in revision/README.md), run by scripts/rev/run_queue.py.

usage (cwd = revision/work):
  python scripts/rev/jobs.py --stage prep
  python scripts/rev/jobs.py --stage dev                                          # C0..C5 and the three strongest baselines
  python scripts/rev/jobs.py --stage dev --combo C1C5 --cands C1C5 --base none     # second round: a combined configuration
  python scripts/rev/jobs.py --config_from_selection results/rev_eval/selection.json --config_out scripts/rev/final_config.json
  python scripts/rev/jobs.py --stage final --config scripts/rev/final_config.json
  python scripts/rev/jobs.py --check ../queue/lists/dev.jsonl                      # parse every command, list missing inputs
Lists go to revision/queue/lists/<stage>.jsonl (+ .meta.json); a partial or second-round dev list is named after what it
holds (e.g. dev_combo_ours-C1C5_swin-C3C5.jsonl) so that it never overwrites another one. Dev and final lists contain the preparation jobs they
depend on (same ids as in the prep list, so a finished one is skipped). A pretraining whose checkpoint and metrics.json
exist when the list is generated is not listed; seed-cache jobs are always listed, because prep_crystal_seeds.py itself
returns at once for a complete cache and refuses one that was built from other inputs.
Run names are those read by scripts/rev/eval_select.py / eval_*.py (eval_config.py).

One JSON object per line:
  id           unique stable name; claims and done markers in revision/queue/ are keyed by it
  stage, kind  prep | dev | final ; pretrain | crystal | e2e | base | tta
  group, fold  results/cv5 run name (or preparation product), fold
  cwd, cmd     working directory and argv
  env          extra environment variables
  out          output directory, relative to cwd
  done         done marker, relative to the queue directory (written by run_queue.py after exit 0 with all outputs there)
  outputs      files, or {"glob": pattern, "min_count": n}, relative to cwd, that make the job finished
  needs        files / directories that must exist before the job can start
  deps         ids that must be finished first
  gpu_mem      expected GPU memory in MiB (0 = CPU job)
  timeout_min  the job is killed after this time
  fresh        true: a non-empty out directory left by an earlier attempt is renamed before the job starts;
               "incomplete": only if the outputs are not all there
  priority     smaller starts first
"""
import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from collections import Counter, OrderedDict
from pathlib import Path

WORK = Path(__file__).resolve().parents[2]
REV = WORK.parent
PY = os.environ.get('COFFEE_PY') or sys.executable
PAPER = 'scripts/queues/paper_runs.txt'
QUEUE = REV / 'queue'

SPLITS = {'recipe': 'data/splits/cv5_seed2026.json', 'session': 'data/splits/session5.json', 'sessiondev': 'cache/splits/session_dev5.json'}
TARGET_DIR = '../droplet_mask/e2e_targets_v2'
THRESH_DIRS = {3: 'cache/targets_z3', 5: 'cache/targets_z5'}
FOLDS = range(5)
DEV_SEEDS = range(5)

N_DROPLETS = 625

SWIN = 'swin_tiny_patch4_window7_224.ms_in22k_ft_in1k'
CONVNEXT = 'convnext_tiny.fb_in22k_ft_in1k'
DINOV2 = 'vit_small_patch14_dinov2.lvd142m'

# Protocol section 2: every candidate changes exactly one thing with respect to the reference C0 (the e2e_v10 line).
CANDIDATES = OrderedDict([
    ('C0', {}),
    ('C1', {'--pool_region': '1'}),
    ('C2', {'--substrate_stats': '1'}),
    ('C3', {'--size': '896'}),
    ('C4', {'--sem_backbone': SWIN}),
    ('C5', {'--photo_aug': '1'}),
])
# Three strongest baselines on the existing recipe validation sets (mean best_val over 15 runs: Swin-T 0.6365,
# ConvNeXt-T 0.6228, DINOv2-S at lr 3e-5 0.6174; the default-lr DINOv2-S run, 0.3697, is not the strong one).
# Keys are the family names of eval_config.py; groups are their run groups in paper_runs.txt.
TOP3 = OrderedDict([
    ('swin_tiny_patch4_window7_224', dict(flags={'--backbone': SWIN},
        groups=['base_swin_tiny_patch4_window7_224', 'base_tv_swin_tiny_patch4_window7_224', 'base_sess_swin_tiny_patch4_window7_224'])),
    ('convnext_tiny', dict(flags={'--backbone': CONVNEXT},
        groups=['base_convnext_tiny', 'base_tv_convnext_tiny', 'base_sess_convnext_tiny'])),
    ('vit_small_patch14_dinov2', dict(flags={'--backbone': DINOV2, '--lr': '3e-5'},
        groups=['base_lr3e5_vit_small_patch14_dinov2', 'base_tv_lr3e5_vit_small_patch14_dinov2',
                'base_sess_lr3e5_vit_small_patch14_dinov2'])),
])
ALIASES = {'swin': 'swin_tiny_patch4_window7_224', 'convnext': 'convnext_tiny', 'dinov2': 'vit_small_patch14_dinov2'}
BASE_CANDS = ('C0', 'C3', 'C5')      # the baselines get the input-level candidates only (896 input, photometric augmentation)
FORMAL_BASE_SEEDS = range(5)         # protocol revision 3, item 4: baselines run 5 seeds on both formal splits, like our single model
# The two ViT baselines have two learning rates in paper_runs.txt. The formal stage trains the one that is better on the old
# validation sets (the run names read by eval_config.py): DINOv2-S 3e-5, ViT-S/16 2e-4 (protocol revision 3, item 2).
SKIP_BASE_GROUPS = ['base_lr3e5_vit_small_patch16_224', 'base_sess_lr3e5_vit_small_patch16_224',
                    'base_vit_small_patch14_dinov2', 'base_sess_vit_small_patch14_dinov2']
EXPLICIT_LR = {'base_vit_small_patch16_224': '2e-4', 'base_sess_vit_small_patch16_224': '2e-4'}   # written out, so that the logs show it

# train+val groups that the first submission did not have (protocol revision 4): copies of the single-model group of the same
# backbone with the train+val flags of base_tv_convnext_tiny (--trainval 1 --epochs 40)
NEW_TV = OrderedDict([('base_tv_swin_tiny_patch4_window7_224', 'base_swin_tiny_patch4_window7_224'),
                      ('base_tv_lr3e5_vit_small_patch14_dinov2', 'base_lr3e5_vit_small_patch14_dinov2')])

# single-model groups that are also members of a 7-run ensemble (eval_config.py): never replaced by re-used old checkpoints
ENSEMBLE_SINGLES = ('base_swin_tiny_patch4_window7_224', 'base_convnext_tiny', 'base_lr3e5_vit_small_patch14_dinov2',
                    'base_tf_efficientnetv2_s')

# e2e run groups of the first submission -> names of the revision (eval_config.py)
RENAME = {'e2e_v10': 'main_recipe', 'e2e_v10tv': 'main_recipe_tv', 'sess_v10': 'main_session'}


def new_name(group):
    if group in RENAME:
        return RENAME[group]
    return re.sub(r'^abl10_', 'abl_', re.sub(r'^sess10_', 'sess_', group))


# Preparation commands come from the data preparation scripts, so that their settings are defined in one place:
#   pretraining      prep_pretrain.argv(tag, res, fold)  (train_step2 with the settings stored in unet_pc448_reg's best.pt,
#                    --skip_test 1: the test split is not evaluated)
#   warm-up seeds    scripts/rev/prep_crystal_seeds.py --tag --res --fold  (U-Net inference on the GPU + CPU processing;
#                    returns at once for a complete cache, refuses one built from other inputs)
sys.path.insert(0, str(WORK / 'scripts/rev'))
import prep_pretrain  # noqa: E402  (standard library only at import)
CRYSTAL_INPUTS = ['cache/crystal_inputs/crystals_cyto3', 'cache/crystal_inputs/crystals_cpsam']


def mem_e2e(size, R=10):
    base = {448: 8000, 896: 24000}[size]      # measured 5.8 GB / 18.1 GB (GPU smoke test)
    return int(base * (1 + 0.08 * max(0, R - 10)))


MEM_BASE = {448: 8000, 896: 24000}
MEM_PRE = {448: 8000, 896: 16000}      # 896 measured 13.5 GB
MEM_SEED = {448: 4000, 896: 8000}
# Per-attempt limits in minutes, deliberately generous (they only have to catch hung jobs; a job that is killed starts again
# from the beginning). A 448 e2e run takes about 40 min when four share one PRO 6000 (revision/pro_bench) and used about
# 6 GB there; 896 has not been measured, neither has any baseline or pretraining on a shared card.
T_E2E = {448: 240, 896: 900}
T_BASE = {448: 180, 896: 600}
T_PRE = {448: 240, 896: 720}
T_SEED = {448: 120, 896: 180}


def parse_flags(tokens):
    """['--a', '1', '--b', '--a', '2'] -> {'--a': '2', '--b': True}; as in argparse, the last value wins."""
    d = OrderedDict(); i = 0
    while i < len(tokens):
        k = tokens[i]
        assert k.startswith('--'), f'unexpected token {k!r} in {tokens}'
        if i + 1 < len(tokens) and not tokens[i + 1].startswith('--'):
            d[k] = tokens[i + 1]; i += 2
        else:
            d[k] = True; i += 1
    return d


def to_argv(flags):
    out = []
    for k, v in flags.items():
        out += [k] if v is True else [k, str(v)]
    return out


def read_paper_runs():
    """-> list of (tag, group, fold, flags) of scripts/queues/paper_runs.txt."""
    runs = []
    for line in (WORK / PAPER).read_text().splitlines():
        if not line.strip() or line.startswith('#'):
            continue
        tag, fold, rest = line.split(None, 2)
        runs.append((tag, re.sub(r'_s\d+$', '', tag), int(fold), parse_flags(rest.split())))
    return runs


def e2e_reference():
    """The e2e base arguments: the e2e_v10 line of paper_runs.txt without its seed."""
    rows = [f for tag, _, fold, f in read_paper_runs() if tag == 'e2e_v10' and fold == 0]
    assert len(rows) == 1, 'e2e_v10 fold 0 must appear exactly once in paper_runs.txt'
    ref = OrderedDict(rows[0]); ref.pop('--seed')
    expect = {'--seeds', '--phase_label', '--ema', '--sem_branch', '--drop_key', '--map_stats', '--phase_weights', '--phase_feat'}
    assert set(ref) == expect, f'e2e_v10 flags changed: {sorted(ref)} != {sorted(expect)}'
    return ref


def pre_name(tag, res):
    return 'unet_pc448_reg' if (tag, res) == ('recipe', 448) else f'unet_pc{res}_{tag}'


def init_path(tag, res, k):
    return f'results/cv5/{pre_name(tag, res)}/fold{k}/best.pt'


def proto_path(tag, k):
    return f'cache/phases/{tag}_fold{k}.json'


def crystal_path(tag, res, k):
    return f'cache/crystal_ds3/{tag}_res{res}_fold{k}'


def tag_of_split(path):
    for tag, p in SPLITS.items():
        if path.endswith(Path(p).name):
            return tag
    raise ValueError(f'unknown split file {path}')


def outputs_complete(outputs):
    for o in outputs:
        if isinstance(o, dict):
            if len(list(WORK.glob(o['glob']))) < o['min_count']:
                return False
        else:
            p = WORK / o
            if not (p.is_file() and p.stat().st_size > 0):
                return False
    return bool(outputs)


class JobList:
    def __init__(self, stage, force_prep=False):
        self.stage, self.force_prep = stage, force_prep
        self.jobs = OrderedDict()
        self.found = []          # pretrainings already complete on disk
        self.selected = []       # (family, candidate) pairs of a dev list

    def add(self, id, stage, kind, group, fold, cmd, out, outputs, needs, deps, gpu_mem, timeout_min, priority, env=None, fresh=True):
        job = dict(id=id, stage=stage, kind=kind, group=group, fold=fold, cwd=str(WORK), cmd=cmd, env=env or {}, out=out,
                   done=f'done/{id}.json', outputs=outputs, needs=needs, deps=deps, gpu_mem=gpu_mem, timeout_min=timeout_min,
                   fresh=fresh, priority=priority)
        assert re.fullmatch(r'[A-Za-z0-9_.+-]+', id), f'bad id {id}'
        if id in self.jobs:
            assert self.jobs[id] == job, f'two different jobs called {id}'
        self.jobs[id] = job
        return id

    # ---------------- preparation ----------------
    def pretrain(self, tag, res, k):
        """Pretraining job of one fold; returns its id (None: nothing to train, the checkpoint exists)."""
        pre = pre_name(tag, res)
        if pre == 'unet_pc448_reg':                          # the existing recipe-split pretraining is reused (read only)
            return None
        id = f'prep.pretrain.{pre}.f{k}'
        out = f'results/cv5/{pre}/fold{k}'
        outputs = [f'{out}/best.pt', f'{out}/metrics.json']
        if id not in self.jobs and not self.force_prep and outputs_complete(outputs):
            if id not in self.found:
                self.found.append(id)
            return None
        assert prep_pretrain.SPLITS[tag] == SPLITS[tag]
        cmd = [PY] + prep_pretrain.argv(tag, res, k)
        assert cmd[cmd.index('--out') + 1] == out, 'prep_pretrain.py writes somewhere else than the agreed checkpoint path'
        return self.add(id, 'prep', 'pretrain', pre, k, cmd, out, outputs, [SPLITS[tag]], [], MEM_PRE[res], T_PRE[res],
                        int(res != 448), env=dict(prep_pretrain.ENV))

    def crystal(self, tag, res, k):
        out = crystal_path(tag, res, k)
        dep = self.pretrain(tag, res, k)
        outputs = [f'{out}/meta.json', {'glob': f'{out}/*.npz', 'min_count': N_DROPLETS}]
        cmd = [PY, 'scripts/rev/prep_crystal_seeds.py', '--tag', tag, '--res', str(res), '--fold', str(k), '--workers', '8']
        return self.add(f'prep.crystal.{tag}_res{res}.f{k}', 'prep', 'crystal', f'{tag}_res{res}', k, cmd, out, outputs,
                        [SPLITS[tag], init_path(tag, res, k), proto_path(tag, k)] + CRYSTAL_INPUTS, [dep] if dep else [],
                        MEM_SEED[res], T_SEED[res], int(res != 448), fresh='incomplete')

    # ---------------- runs ----------------
    def e2e(self, name, k, flags, priority):
        """flags: the complete model flags including --split (a path) and --seed; the fold / split dependent paths are set here."""
        stage = self.stage
        flags = OrderedDict(flags)
        split = flags.pop('--split', SPLITS['recipe'])
        tag = tag_of_split(split)
        size = int(flags.pop('--size', 448)); R = int(flags.get('--R', 10))
        init = flags.pop('--init', None)
        init = 'none' if init == 'none' else init_path(tag, size, k)
        proto = flags.pop('--proto', proto_path(tag, k)).replace('{fold}', str(k))
        target = flags.pop('--target_dir', TARGET_DIR)
        crystal = flags.pop('--crystal_dir', crystal_path(tag, size, k)).replace('{fold}', str(k))
        skip = int(flags.pop('--skip_test', 0))
        out = f'results/cv5/{name}/fold{k}'
        cmd = [PY, 'src/e2e/train.py', '--fold', str(k), '--out', out, '--split', split, '--init', init, '--proto', proto,
               '--target_dir', target, '--crystal_dir', crystal, '--size', str(size)] + to_argv(flags) + ['--skip_test', str(skip), '--workers', '4']
        needs = [split, proto, target, crystal] + ([init] if init != 'none' else [])
        deps = [self.crystal(tag, size, k)]
        if init != 'none':
            deps.append(self.pretrain(tag, size, k))
        outputs = [f'{out}/best.pt', f'{out}/pred_val.npz', f'{out}/metrics.json'] + ([] if skip else [f'{out}/pred_test.npz'])
        timeout = int(T_E2E[size] * (1.5 if R > 10 else 1))
        return self.add(f'{stage}.e2e.{name}.f{k}', stage, 'e2e', name, k, cmd, out, outputs, needs, [d for d in deps if d],
                        mem_e2e(size, R), timeout, priority)

    def base(self, name, k, flags, priority):
        stage = self.stage
        flags = OrderedDict(flags)
        split = flags.pop('--split', SPLITS['recipe'])
        size = int(flags.pop('--size', 448))
        target = flags.pop('--target_dir', TARGET_DIR)
        skip = int(flags.pop('--skip_test', 0))
        out = f'results/cv5/{name}/fold{k}'
        cmd = [PY, 'src/baselines/cv5_sem_regress.py', '--fold', str(k), '--out', out, '--split', split, '--target_dir', target,
               '--size', str(size)] + to_argv(flags) + ['--skip_test', str(skip)]
        outputs = [f'{out}/best.pt', f'{out}/pred_val.npz', f'{out}/metrics.json'] + ([] if skip else [f'{out}/pred_test.npz'])
        return self.add(f'{stage}.base.{name}.f{k}', stage, 'base', name, k, cmd, out, outputs, [split, target], [],
                        MEM_BASE[size], T_BASE[size], priority)

    def tta(self, group, tags_folds, priority):
        """8-fold test-time augmentation of the original (unchanged) baseline checkpoints, inference only."""
        cmd = [PY, 'scripts/rev/tta_existing.py', '--pattern', f'{group}_s*', '--dst', 'results/cv5_tta']
        return self.add(f'{self.stage}.tta.{group}', self.stage, 'tta', group, -1, cmd, 'results/cv5_tta',
                        [f'results/cv5_tta/{t}/fold{k}/metrics_tta.json' for t, k in tags_folds],
                        [f'../../results/cv5/{t}/fold{k}/best.pt' for t, k in tags_folds], [], 6000, 120, priority, fresh=False)


def split_name(name, allowed=tuple(CANDIDATES)):
    """'C1C5' or 'C1+C5' -> ['C1', 'C5']."""
    parts = re.findall(r'C\d', name)
    assert parts and ''.join(parts) == name.replace('+', '') and set(parts) <= set(allowed), f'unknown candidate {name!r}'
    return parts


def canonical(name, allowed=tuple(CANDIDATES)):
    return ''.join(sorted(set(split_name(name, allowed))))      # the naming of eval_select.py


def merge_candidates(name, allowed=tuple(CANDIDATES)):
    """'C1C5' -> merged flags of C1 and C5."""
    flags = OrderedDict()
    for c in split_name(name, allowed):
        for k, v in CANDIDATES[c].items():
            assert flags.get(k, v) == v, f'{name}: conflicting values of {k}'
            flags[k] = v
    return flags


# ---------------- stages ----------------
def stage_prep(jl, args):
    wanted = [('session', 448), ('sessiondev', 448), ('recipe', 896), ('sessiondev', 896)]   # pretrainings
    for tag, res in wanted:
        for k in FOLDS:
            jl.pretrain(tag, res, k)
    for tag, res in wanted + [('recipe', 448)]:                                              # warm-up seed caches
        for k in FOLDS:
            jl.crystal(tag, res, k)


def e2e_flags(cand, proto, seed):
    f = e2e_reference(); f.update(merge_candidates(cand))
    f['--split'] = SPLITS[proto]; f['--seed'] = str(seed)
    return f


def stage_dev(jl, args):
    cands = list(CANDIDATES) + [canonical(c) for c in (args.combo or [])]
    if args.cands:
        cands = [] if args.cands == 'none' else [canonical(c) for c in args.cands.split(',')]
    bases = OrderedDict((b, list(BASE_CANDS)) for b in TOP3)
    for spec in args.combo_base or []:                        # swin:C3C5
        b, v = spec.split(':'); bases[ALIASES.get(b, b)].append(canonical(v, BASE_CANDS))
    if args.base == 'none':
        bases = OrderedDict()
    elif args.base:                                           # swin or swin:C3C5, comma separated
        sel = OrderedDict()
        for spec in args.base.split(','):
            b, _, v = spec.partition(':'); b = ALIASES.get(b, b)
            sel.setdefault(b, []).extend([canonical(v, BASE_CANDS)] if v else bases[b])
        bases = sel
    seeds = [int(s) for s in args.seeds.split(',')] if args.seeds else list(DEV_SEEDS)
    jl.selected = [('ours', c) for c in cands] + [(b, v) for b, variants in bases.items() for v in variants]
    for s in seeds:
        for proto in ('recipe', 'sessiondev'):
            skip = '1' if proto == 'recipe' else '0'          # sessiondev: its test day is the development day
            for c in cands:
                flags = e2e_flags(c, proto, s); flags['--examples'] = '0'; flags['--skip_test'] = skip
                for k in FOLDS:
                    jl.e2e(f'dev_ours_{c}_{proto}_s{s}', k, flags, 2 if flags.get('--size') == '896' else 3)
            for b, variants in bases.items():
                for v in variants:
                    flags = OrderedDict(TOP3[b]['flags']); flags.update(merge_candidates(v, BASE_CANDS))
                    flags['--split'] = SPLITS[proto]; flags['--seed'] = str(s); flags['--skip_test'] = skip
                    for k in FOLDS:
                        jl.base(f'dev_{b}_{v}_{proto}_s{s}', k, flags, 2 if flags.get('--size') == '896' else 3)


EXAMPLE_CONFIG = {
    'note': 'EXAMPLE ONLY. Write the real one with --config_from_selection after eval_select.py has locked the selection.',
    'main': 'C0',
    'baseline_variants': {b: 'C0' for b in TOP3},
    'nested_formal_needed': {},          # {candidate: [recipe folds]} where the per-fold (nested) choice differs from main
    'baseline_mode': 'retrain_all',      # or reuse_tta: unchanged baselines only get test-time augmentation (results/cv5_tta)
    'session_detach': True,
    'group_overrides': {},               # {run group of the revision, e.g. "abl_nostats": {"--substrate_stats": "0"}}
    'skip_baseline_groups': SKIP_BASE_GROUPS,      # groups of paper_runs.txt that are not retrained
}


def load_config(path, allow_unlocked=False):
    cfg = json.loads(Path(path).read_text())
    assert not str(cfg.get('note', '')).startswith('EXAMPLE'), 'this is still the example config'
    unknown = set(cfg) - set(EXAMPLE_CONFIG) - {'selection'}
    assert not unknown, f'unknown config keys {sorted(unknown)}'
    for key in ('main', 'baseline_variants', 'nested_formal_needed'):
        assert key in cfg, f'config lacks "{key}" (see --write_config_example)'
    for key in ('baseline_mode', 'session_detach', 'group_overrides', 'skip_baseline_groups'):
        cfg.setdefault(key, EXAMPLE_CONFIG[key])
    top = {g for b in TOP3 for g in TOP3[b]['groups']}
    assert not top & set(cfg['skip_baseline_groups']), 'a group of the three strongest baselines cannot be skipped'
    assert set(cfg['baseline_variants']) == set(TOP3), f'baseline_variants must name exactly {list(TOP3)}'
    assert cfg['baseline_mode'] in ('retrain_all', 'reuse_tta')
    cfg['main'] = canonical(cfg['main'])
    cfg['baseline_variants'] = {b: canonical(v, BASE_CANDS) for b, v in cfg['baseline_variants'].items()}
    cfg['nested_formal_needed'] = {canonical(c): sorted(int(f) for f in v) for c, v in cfg['nested_formal_needed'].items()}
    assert cfg['main'] not in cfg['nested_formal_needed'], 'nested_formal_needed lists only choices that differ from main'
    if cfg.get('selection'):                 # written by --config_from_selection: it must still say what the locked file says
        f = Path(cfg['selection']['path'])
        assert f.is_file() and hashlib.sha256(f.read_bytes()).hexdigest() == cfg['selection']['sha256'], \
            f'{f} is missing or has changed since the config was written; rerun --config_from_selection'
        want = selection_choices(json.loads(f.read_text()), f)
        got = {k: cfg[k] for k in want}
        assert got == want, f'the config does not match the locked selection: {got} != {want}'
    else:
        # protocol section 3: formal runs only after the selection is locked
        assert allow_unlocked, ('this config was not written from a locked selection.json (--config_from_selection); '
                                'for a dry run pass --allow_unlocked with --out outside revision/queue/lists')
        print('WARNING this config was not written from a locked selection.json (dry run only)')
    return cfg


def selection_choices(sel, path):
    """The part of the final config that a locked selection.json of eval_select.py fixes."""
    assert sel.get('status') == 'final', f'{path}: status {sel.get("status")}; only a locked (final) selection can start the formal stage'
    fam = sel['families']
    return dict(main=canonical(fam['ours']['final']), baseline_variants={b: canonical(fam[b]['final'], BASE_CANDS) for b in TOP3},
                nested_formal_needed={canonical(c): sorted(int(f) for f in v) for c, v in sel['nested_formal_needed'].items()})


def config_from_selection(path, out):
    sel = json.loads(Path(path).read_text())
    cfg = dict(selection=dict(path=str(Path(path).resolve()), sha256=hashlib.sha256(Path(path).read_bytes()).hexdigest(), created=sel.get('created')),
               **selection_choices(sel, path), baseline_mode=EXAMPLE_CONFIG['baseline_mode'], session_detach=True, group_overrides={},
               skip_baseline_groups=SKIP_BASE_GROUPS)
    if '--substrate_stats' in merge_candidates(cfg['main']):      # protocol revision 4: "no statistics" removes both kinds
        cfg['group_overrides'] = {'abl_nostats': {'--substrate_stats': '0'}}
    Path(out).write_text(json.dumps(cfg, indent=1) + '\n')
    print(json.dumps(cfg, indent=1))


def stage_final(jl, args):
    cfg = load_config(args.config, args.allow_unlocked)
    ref = e2e_reference()
    main = merge_candidates(cfg['main'])
    main_size = int(main.get('--size', 448))
    over = cfg['group_overrides']
    runs = read_paper_runs()
    groups_seen = set()

    def final_e2e(group, seed, k, group_flags):
        """e2e_v10 flags + the flags that make the group what it is; main-model flags only where the group does not set them."""
        own = {key for key, v in group_flags.items() if ref.get(key) != v}
        f = OrderedDict(group_flags)
        for key, v in main.items():
            if key not in own:
                f[key] = v
        f.update(over.get(group, {})); f['--seed'] = str(seed)
        groups_seen.add(group)
        primary = group in ('main_recipe', 'main_session')
        f['--examples'] = '1' if primary and seed == 0 else '0'      # about 164 MB per fold at 448, 650 MB at 896
        jl.e2e(f'{group}_s{seed}', k, f, 2 if f.get('--size') == '896' else (3 if primary else 5))

    # 1. every group of the first submission, under the names of the revision
    base_groups, renamed = OrderedDict(), OrderedDict()
    for tag, group, k, flags in runs:
        if '--backbone' in flags:
            base_groups.setdefault(group, []).append((tag, k, flags))
        else:
            renamed[group] = new_name(group)
            final_e2e(new_name(group), int(flags['--seed']), k, flags)

    for group, source in NEW_TV.items():
        assert group not in base_groups and source in base_groups, (group, source)
        rows = []
        for tag, k, flags in base_groups[source]:
            f = OrderedDict(flags); f['--trainval'] = '1'; f['--epochs'] = '40'
            rows.append((re.sub('^' + source, group, tag), k, f))
        base_groups[group] = rows

    # 2. new groups: no global bypass, window radius, hot-spot threshold, 896 input (protocol section 3; D9, D13, D14)
    new = [('abl_noglobal', 'recipe', {'--no_global': '1'}),
           ('abl_noglobal_detach', 'recipe', {'--no_global': '1', '--detach_concepts': '1'}),
           ('sess_noglobal', 'session', {'--no_global': '1'})]
    if cfg['session_detach']:
        new.append(('sess_noglobal_detach', 'session', {'--no_global': '1', '--detach_concepts': '1'}))
    new += [(f'abl_r{R}', 'recipe', {'--R': str(R)}) for R in (6, 15, 20)]
    new += [(f'abl_z{z}', 'recipe', {'--target_dir': d}) for z, d in THRESH_DIRS.items()]
    if main_size != 896:
        new.append(('abl_896', 'recipe', {'--size': '896'}))
    for group, proto, extra in new:
        for s in range(3):
            for k in FOLDS:
                f = OrderedDict(ref); f.update(extra); f['--seed'] = str(s)
                if proto == 'session':
                    f['--split'] = SPLITS['session']
                final_e2e(group, s, k, f)

    # 3. protocol section 2 rule 5: formal runs of the per-fold (nested) choices that differ from the main model
    seeds = sorted({int(f['--seed']) for _, g, _, f in runs if g == 'e2e_v10'})
    for cand, folds in cfg['nested_formal_needed'].items():
        for s in seeds:                                    # eval_primary.py needs the same seeds as the main model
            for k in folds:
                f = e2e_flags(cand, 'recipe', s); f['--examples'] = '0'
                jl.e2e(f'nested_ours_{cand}_s{s}', k, f, 2 if f.get('--size') == '896' else 4)
    unknown = set(over) - groups_seen - set(base_groups)
    assert not unknown, f'group_overrides names unknown groups {sorted(unknown)}'

    # 4. baselines: every group with 5 seeds (protocol revision 3); the three strongest keep or adopt the input change
    #    decided on the development sets
    assert all(g in base_groups for b in TOP3 for g in TOP3[b]['groups']), 'a TOP3 group is missing in paper_runs.txt'
    skip = set(cfg['skip_baseline_groups'])
    assert skip <= set(base_groups), f'skip_baseline_groups names unknown groups {sorted(skip - set(base_groups))}'
    variant_of = {g: cfg['baseline_variants'][b] for b in TOP3 for g in TOP3[b]['groups']}
    sources, fewer = OrderedDict(), []
    for group, rows in base_groups.items():
        if group in skip:
            continue
        variant = variant_of.get(group, 'C0')
        if variant == 'C0' and cfg['baseline_mode'] == 'reuse_tta' and not group.startswith('base_tv_') and group not in ENSEMBLE_SINGLES:
            sources[group] = 'results/cv5_tta'
            fewer.append(group)
            jl.tta(group, [(tag, k) for tag, k, _ in rows], 4)
            continue
        sources[group] = 'results/cv5'
        per_fold = OrderedDict()
        for _, k, flags in rows:                           # the seeds of a group differ only in --seed
            f = OrderedDict(flags); f.pop('--seed')
            assert per_fold.setdefault(k, f) == f, f'{group} fold {k}: the seed runs of paper_runs.txt differ in more than --seed'
        assert sorted(per_fold) == list(FOLDS) and all(v == per_fold[0] for v in per_fold.values()), f'{group}: folds differ'
        for seed in FORMAL_BASE_SEEDS:
            for k in FOLDS:
                f = OrderedDict(per_fold[k]); f.update(merge_candidates(variant, BASE_CANDS))
                if group in EXPLICIT_LR:
                    assert f.get('--lr', EXPLICIT_LR[group]) == EXPLICIT_LR[group], f'{group}: unexpected --lr {f["--lr"]}'
                    f['--lr'] = EXPLICIT_LR[group]
                f.update(over.get(group, {})); f['--seed'] = str(seed)
                jl.base(f'{group}_s{seed}', k, f, 2 if f.get('--size') == '896' else (3 if group in variant_of else 5))
    if fewer:
        print(f'WARNING baseline_mode reuse_tta: {len(fewer)} baseline groups keep the 2-3 seeds of the first submission; '
              'protocol revision 3 (item 4) asks for 5 seeds, which only retrain_all gives')
    return cfg, dict(renamed_e2e_groups=renamed, baseline_results=sources, baseline_variants=variant_of,
                     baseline_seeds=len(FORMAL_BASE_SEEDS), baseline_groups_skipped=sorted(skip),
                     baseline_groups_with_original_seeds_only=fewer)


# ---------------- check ----------------
PARSE_PROBE = r'''
import argparse, contextlib, importlib, importlib.util, io, json, sys
spec = json.load(sys.stdin)
class Parsed(Exception): pass
orig = argparse.ArgumentParser.parse_args
mod = None
def probe(self, a=None, ns=None):
    argv = sys.argv[1:]
    unknown = [x for x in argv if x.startswith('--') and x.split('=')[0] not in self._option_string_actions]
    if unknown:
        raise Parsed('unknown flags ' + ' '.join(unknown))
    parsed = orig(self, a, ns)
    if hasattr(mod, 'check_artefact_names'):          # train.py: per-fold file names must match --split, --fold and --size
        mod.check_artefact_names(parsed)
    raise Parsed('')
argparse.ArgumentParser.parse_args = probe
target = spec['target']
if target.endswith('.py'):
    sys.path.insert(0, str(__import__('pathlib').Path(target).resolve().parent))
    s = importlib.util.spec_from_file_location('probed', target); mod = importlib.util.module_from_spec(s); s.loader.exec_module(mod)
else:
    mod = importlib.import_module(target)
res = []
for argv in spec['argvs']:
    sys.argv = [target] + argv
    err = io.StringIO()
    try:
        with contextlib.redirect_stderr(err):
            mod.main()
        res.append('main() returned without parsing')
    except Parsed as e:
        res.append(str(e))
    except SystemExit as e:
        res.append(err.getvalue().strip().splitlines()[-1] if err.getvalue().strip() else f'exit: {e.code}')
print('RESULT ' + json.dumps(res))
'''


def read_list(path):
    return [json.loads(l) for l in Path(path).read_text().splitlines() if l.strip() and not l.startswith('#')]


def consistency(jobs):
    """Static checks of the lists, independent of the code that wrote them: run names, splits, folds, resolutions and
    test-set switches, and that everything a fold trains from (init checkpoint, phase centroids, seed cache) belongs to the
    same split, fold and resolution (no information from that fold's test droplets). -> list of problems."""
    bad = []
    producer = {os.path.normpath(j['out']): j for j in jobs.values() if j['kind'] in ('pretrain', 'crystal')}
    for j in jobs.values():
        c = j['cmd'][3:] if j['cmd'][1] == '-m' else j['cmd'][2:]
        f = parse_flags(c)
        def need(cond, what):
            if not cond:
                bad.append(f'{j["id"]}: {what}')
        if j['kind'] in ('e2e', 'base', 'pretrain', 'crystal'):
            need(int(f['--fold']) == j['fold'], f'--fold {f["--fold"]} != fold {j["fold"]}')
        if j['kind'] == 'pretrain':
            tag, res = next((t, r) for t in SPLITS for r in (448, 896) if pre_name(t, r) == j['group'])
            need(f['--split'] == SPLITS[tag] and int(f['--image_size']) == res, 'split / size do not match the run name')
            need(f.get('--skip_test') == '1', 'pretraining must not evaluate the test split')
            need(f['--out'] == j['out'] == f'results/cv5/{j["group"]}/fold{j["fold"]}', 'output path')
        elif j['kind'] == 'crystal':
            tag, res, k = f['--tag'], int(f['--res']), j['fold']
            need(j['out'] == crystal_path(tag, res, k), 'output path')
            need({SPLITS[tag], init_path(tag, res, k), proto_path(tag, k)} <= set(j['needs']), 'needs do not name this split, fold and size')
            p = producer.get(os.path.normpath(os.path.dirname(init_path(tag, res, k))))
            need(p is None or p['id'] in j['deps'], 'does not wait for its pretraining')
        elif j['kind'] in ('e2e', 'base'):
            k = j['fold']; tag = tag_of_split(f['--split'])
            need(f['--out'] == j['out'] == f'results/cv5/{j["group"]}/fold{k}', 'output path')
            allowed = {'dev': ('recipe', 'sessiondev'), 'final': ('recipe', 'session')}[j['stage']]
            need(tag in allowed, f'split {tag} in stage {j["stage"]}')
            skip = int(j['stage'] == 'dev' and tag == 'recipe')       # dev: recipe test folds are the formal test set
            need(int(f['--skip_test']) == skip, f'--skip_test {f["--skip_test"]}, expected {skip}')
            need((f'{j["out"]}/pred_test.npz' in j['outputs']) == (not skip), 'pred_test.npz in outputs')
            if j['stage'] == 'dev':
                need(re.fullmatch(rf'dev_[a-z0-9_]+_(C\d)+_{tag}_s{f["--seed"]}', j['group']), 'run name does not match split / seed')
            else:
                need(j['group'].endswith(f'_s{f["--seed"]}'), 'run name does not match the seed')
                need((tag == 'session') == bool(re.match(r'(main_session|sess_|base_sess_)', j['group'])), 'run name does not match the split')
            if j['kind'] == 'e2e':
                size = int(f['--size'])
                need(f['--proto'] == proto_path(tag, k), f'--proto {f["--proto"]}')
                need(f['--crystal_dir'] == crystal_path(tag, size, k), f'--crystal_dir {f["--crystal_dir"]}')
                need(f['--init'] in ('none', init_path(tag, size, k)), f'--init {f["--init"]}')
                need(f['--target_dir'] in [TARGET_DIR] + list(THRESH_DIRS.values()), f'--target_dir {f["--target_dir"]}')
                need(f'prep.crystal.{tag}_res{size}.f{k}' in j['deps'], 'does not wait for its seed cache')
                p = producer.get(os.path.normpath(os.path.dirname(f['--init'])))
                need(f['--init'] == 'none' or p is None or p['id'] in j['deps'], 'does not wait for its pretraining')
    return bad


def check(paths):
    jobs = OrderedDict((j['id'], j) for p in paths for j in read_list(p))
    problems = consistency(jobs)
    outs = Counter((j['cwd'], j['out']) for j in jobs.values() if j['fresh'])
    problems += [f'out directory used by {n} jobs: {o}' for o, n in outs.items() if n > 1]
    by_script = OrderedDict()
    for j in jobs.values():
        c = j['cmd']
        target, argv = (c[2], c[3:]) if c[1] == '-m' else (c[1], c[2:])
        by_script.setdefault((c[0], j['cwd'], target, j['env'].get('PYTHONPATH', '')), []).append((j['id'], argv))
    for (py, cwd, target, pp), items in by_script.items():
        if target.endswith('.py') and not (Path(cwd) / target).exists():
            problems.append(f'script missing: {target} ({len(items)} jobs)'); continue
        env = dict(os.environ, NO_ALBUMENTATIONS_UPDATE='1', HF_HUB_OFFLINE='1')
        if pp:
            env['PYTHONPATH'] = pp
        r = subprocess.run([py, '-W', 'ignore', '-c', PARSE_PROBE], cwd=cwd, env=env, text=True, capture_output=True,
                           input=json.dumps(dict(target=target, argvs=[a for _, a in items])), timeout=900)
        line = [l for l in r.stdout.splitlines() if l.startswith('RESULT ')]
        if not line:
            problems.append(f'{target}: could not be loaded: {r.stderr.strip().splitlines()[-1:]}'); continue
        bad = OrderedDict()
        for (id, _), msg in zip(items, json.loads(line[0][7:])):
            if msg:
                bad.setdefault(msg, []).append(id)
        problems += [f'{target}: {msg} ({len(ids)} jobs, e.g. {ids[0]})' for msg, ids in bad.items()]
        print(f'parsed {len(items):5d} commands of {target}: {len(items) - sum(map(len, bad.values()))} ok')
    missing = OrderedDict()
    for j in jobs.values():
        produced = set()
        stack = list(j['deps'])
        while stack:
            d = stack.pop()
            if d not in jobs:
                problems.append(f'{j["id"]}: dependency {d} is not in the checked lists'); continue
            for o in jobs[d]['outputs']:
                produced.add(os.path.normpath(o['glob'].rsplit('/', 1)[0] if isinstance(o, dict) else o))
            produced.add(os.path.normpath(jobs[d]['out']))
            stack += jobs[d]['deps']
        for n in j['needs']:
            if not (Path(j['cwd']) / n).exists() and os.path.normpath(n) not in produced:
                missing.setdefault(n, []).append(j['id'])
    print(f'{len(jobs)} jobs; inputs missing now and produced by no listed job: {len(missing)}')
    for n, ids in list(missing.items())[:60]:
        print(f'  missing {n}  ({len(ids)} jobs, e.g. {ids[0]})')
    if len(missing) > 60:
        print(f'  ... {len(missing) - 60} more')
    for p in problems[:80]:
        print('PROBLEM', p)
    return 1 if problems or missing else 0


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--stage', choices=['prep', 'dev', 'final'])
    ap.add_argument('--out', help='list file (default revision/queue/lists/<stage>[_combo].jsonl)')
    ap.add_argument('--config', help='final stage: JSON naming the selected candidates (see --config_from_selection)')
    ap.add_argument('--allow_unlocked', action='store_true', help='dry runs only: a final config without a locked selection')
    ap.add_argument('--combo', action='append', help='dev: add a combined candidate, e.g. C1C5')
    ap.add_argument('--combo_base', action='append', help='dev: add a combined baseline variant, e.g. swin:C3C5')
    ap.add_argument('--cands', help='dev: only these candidates (comma separated; none = no e2e jobs)')
    ap.add_argument('--base', help='dev: only these baselines, e.g. swin,dinov2:C3C5 ; none = no baseline jobs')
    ap.add_argument('--seeds', help='dev: seeds (default 0,1,2,3,4)')
    ap.add_argument('--force_prep', type=int, default=0, help='list pretrainings even if they exist')
    ap.add_argument('--config_from_selection', metavar='SELECTION_JSON', help='write the final config from a locked selection.json')
    ap.add_argument('--config_out', default=str(WORK / 'scripts/rev/final_config.json'))
    ap.add_argument('--check', nargs='+', metavar='LIST', help='parse every command with the target script and list missing inputs')
    ap.add_argument('--write_config_example', metavar='PATH')
    args = ap.parse_args()
    if args.check:
        sys.exit(check(args.check))
    if args.write_config_example:
        Path(args.write_config_example).write_text(json.dumps(EXAMPLE_CONFIG, indent=1) + '\n'); return
    if args.config_from_selection:
        config_from_selection(args.config_from_selection, args.config_out); return
    assert args.stage, 'give --stage, --check, --config_from_selection or --write_config_example'
    # PROTOCOL.md is withheld from the public copy during peer review (revision/README.md); without it the hash is null
    sha = hashlib.sha256((REV / 'PROTOCOL.md').read_bytes()).hexdigest() if (REV / 'PROTOCOL.md').is_file() else None
    # PROTOCOL.sha256: one line per version (amendments are appended); the last one is the version in force
    recorded = [l.split()[0] for l in (REV / 'PROTOCOL.sha256').read_text().splitlines() if l.strip() and not l.startswith('#')]
    jl = JobList(args.stage, bool(args.force_prep))
    cfg = names = None
    if args.stage == 'prep':
        stage_prep(jl, args)
    elif args.stage == 'dev':
        stage_dev(jl, args)
    else:
        assert args.config, 'the final stage needs --config'
        assert not args.allow_unlocked or (args.out and QUEUE.resolve() not in Path(args.out).resolve().parents), \
            '--allow_unlocked writes dry-run lists only: pass --out outside revision/queue'
        cfg, names = stage_final(jl, args)
    name = args.stage
    if args.stage == 'dev' and any([args.combo, args.combo_base, args.cands, args.base, args.seeds]):
        # a partial or second-round list never overwrites dev.jsonl or an earlier partial list
        short = {v: k for k, v in ALIASES.items()}
        what = '_'.join(f'{short.get(f, f)}-{c}' for f, c in jl.selected) + (f'_s{args.seeds.replace(",", "")}' if args.seeds else '')
        if len(what) > 80:
            what = hashlib.sha256(what.encode()).hexdigest()[:10]
        combo = any(len(split_name(c)) > 1 for _, c in jl.selected)
        name = f'dev_{"combo" if combo else "subset"}_{what}'
    out = Path(args.out) if args.out else QUEUE / 'lists' / f'{name}.jsonl'
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(f'.tmp{os.getpid()}')
    tmp.write_text(''.join(json.dumps(j) + '\n' for j in jl.jobs.values()))
    os.replace(tmp, out)
    count = Counter((j['stage'], j['kind']) for j in jl.jobs.values())
    meta = dict(stage=args.stage, generated=time.strftime('%F %T'), argv=sys.argv[1:], jobs=len(jl.jobs),
                counts={f'{s}.{k}': n for (s, k), n in sorted(count.items())},
                groups=len({j['group'] for j in jl.jobs.values()}), pretrainings_found=jl.found,
                protocol_sha256=sha, protocol_sha256_recorded=recorded, config=cfg, names=names,
                sha256={f: hashlib.sha256((WORK / f).read_bytes()).hexdigest()
                        for f in ('scripts/rev/jobs.py', PAPER, 'scripts/rev/prep_pretrain.py', 'scripts/rev/prep_crystal_seeds.py',
                                  'src/e2e/train.py', 'src/e2e/model.py', 'src/e2e/data.py', 'src/baselines/cv5_sem_regress.py',
                                  'src/common/photo_aug.py', 'src/flow/train_step2.py')})
    out.with_suffix('.meta.json').write_text(json.dumps(meta, indent=1) + '\n')
    print(f'{len(jl.jobs)} jobs -> {out}')
    for k, n in meta['counts'].items():
        print(f'  {k:14s} {n}')
    if jl.found:
        print(f'  pretrainings already complete (not listed): {len(jl.found)}')
    if sha is None:
        print('  NOTE PROTOCOL.md is not present (withheld during peer review); protocol_sha256 is written as null')
    elif not recorded or sha != recorded[-1]:
        print('  WARNING PROTOCOL.md does not match the last entry of PROTOCOL.sha256')
    if args.stage == 'final' and '--substrate_stats' in merge_candidates(cfg['main']) and 'abl_nostats' not in cfg['group_overrides']:
        print('  NOTE the main model has --substrate_stats 1; abl_nostats keeps it unless group_overrides says otherwise')


if __name__ == '__main__':
    main()
