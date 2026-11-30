#!/usr/bin/env python
"""Disclosure of data and preprocessing facts (the protocol described in revision/README.md, 14th amendment, section 4.7). CPU only.
Reads images, metadata, split files, the EDS registration, training targets, phase files and the run arguments stored in
checkpoints. Reads no prediction, metric or log file (an audit hook enforces it).

Parts (default: all):
  md5           md5 of the SEM and the 7 EDS files of the 625 droplets (the files the models read, and the raw release):
                groups of byte-identical files and whether they cross test folds (recipe and day-held-out splits)
  sizes         SEM magnification distribution; original sizes of the SEM and EDS files
  registration  droplets that use the median fallback of eds_registration; how far s, tx, ty of the median move when it is
                computed from the training droplets of each fold only
  overlap       old day-held-out runs: test droplets in the training / validation set of the (recipe-split) pretraining or
                never seen; new runs: the init and split recorded in every checkpoint -> overlap must be zero
  phases        phase centroids of every fold; share of crystal labels that differ from the centroids fitted on all data

usage (cwd = revision/work):
  OMP_NUM_THREADS=1 python scripts/rev_extra/data_disclosure.py --workers 16
  --selftest: every output below revision/cache/_selftest_extra (inputs may be the real data: no prediction is read)
Writes <out>/disclosure.{json,md}, disclosure_duplicates.csv, disclosure_phase_changes.csv (default results/rev_eval_extra)
and per-item caches in <rows> (default results/rev_extra/disclosure): rerun to resume.
"""
import argparse
import collections
import csv
import datetime
import hashlib
import io
import json
import os
import re
import sys
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

sys.dont_write_bytecode = True
os.environ['COFFEE_PRECACHE'] = '/nonexistent/coffee_precache'
os.environ.setdefault('NO_ALBUMENTATIONS_UPDATE', '1')
os.environ.setdefault('OMP_NUM_THREADS', '1')

import numpy as np

ROOT = Path(__file__).resolve().parents[2]                       # revision/work
SELFTEST = (ROOT.parent / 'cache/_selftest_extra').resolve()
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'scripts/rev'))
from eval_common import (ELEMENTS, N_FOLDS, EvalError, Meta, Split, clean, fail, md_table, protocol_info, sha256, write_json)  # noqa: E402
from eval_config import load_config  # noqa: E402

PARTS = ['md5', 'sizes', 'registration', 'overlap', 'phases']
FILES = ['sem.jpg'] + [f'{e}.jpeg' for e in ELEMENTS]
RAW_DEFAULT = str(Path(os.environ.get('COFFEE_DATASET_ROOT') or Path(os.environ.get('COFFEE_ROOT') or Path(__file__).resolve().parents[4]).parent / 'CoffeeRing_Crystallization_Dataset') / 'release')
RULE_S, RULE_T = (0.995, 1.03), 20                               # typical range of scripts/register_eds.py finalize()
EPS = 1e-3
REF_SIZE, MIN_REF, MIN_LBL = 896, 3, 5                           # formal runs: 896 px; areas in 448-px units (scaled by 4)
MIN_FIT_AREA = 40                                                # crystals used to fit the phase centroids (prep_phases.py)
ARG_KEYS = ['split', 'fold', 'init', 'trainval', 'size', 'image_size', 'seed', 'proto', 'target_dir']
PHASE_NAMES = ['gypsum', 'halite', 'other']


def atomic_text(path, text):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f'.{path.name}.{os.getpid()}.tmp'
    tmp.write_text(text); os.replace(tmp, path)


def csv_text(header, rows):
    buf = io.StringIO(); w = csv.writer(buf, lineterminator='\n'); w.writerow(header); w.writerows(rows)
    return buf.getvalue()


class JsonCache:
    """path -> [size, mtime_ns, value]; saved atomically every `every` new entries and at the end."""

    def __init__(self, file, tag, every=200):
        self.file, self.every, self.new = Path(file), every, 0
        d = json.loads(self.file.read_text()) if self.file.is_file() else {}
        self.tag, self.d = tag, d.get('entries', {}) if d.get('tag') == tag else {}
        self.reused = 0

    def get(self, p):
        e = self.d.get(str(p))
        if e is None: return None
        st = os.stat(p)
        if e[0] == st.st_size and e[1] == st.st_mtime_ns:
            self.reused += 1
            return e
        return None

    def put(self, p, value):
        st = os.stat(p); self.d[str(p)] = [st.st_size, st.st_mtime_ns, value]; self.new += 1
        if self.new % self.every == 0: self.save()

    def save(self):
        write_json(self.file, dict(tag=self.tag, entries=self.d))


def droplet_folds(splits, meta):
    """per split: droplet -> test fold (None: never a test droplet), and per fold the train+val and test sets."""
    out = {}
    for tag, s in splits.items():
        test = {}
        for k, f in enumerate(s.folds):
            for i in f['test']:
                if i in test: fail(f'{s.path}: {i} is a test droplet in two folds')
                test[i] = k
        out[tag] = dict(test=test, sets=[(set(f['train']) | set(f['val']), set(f['test'])) for f in s.folds])
    return out


# ---------------------------------------------------------------- md5
def md5_of(path):
    h = hashlib.md5()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def md5_tree(label, root, meta, a, rows_dir):
    cache = JsonCache(rows_dir / f'md5_{label}.json', 'md5-1')
    items = [(sid, name, Path(root) / r['path'] / name) for sid, r in sorted(meta.rows.items()) for name in FILES]
    gone = [str(p) for _, _, p in items if not p.is_file()]
    if gone: fail(f'{label}: {len(gone)} files missing, e.g. {gone[:3]}')
    got, todo = {}, []
    for sid, name, p in items:
        e = cache.get(p)
        if e is None: todo.append(p)
        else: got[str(p)] = e[2]
    print(f'md5 {label}: {len(items)} files, {len(items) - len(todo)} from the cache, {len(todo)} to read', flush=True)
    with ThreadPoolExecutor(a.workers) as ex:
        for n, (p, v) in enumerate(zip(todo, ex.map(md5_of, todo)), 1):
            got[str(p)] = v; cache.put(p, v)
            if n % 1000 == 0: print(f'  {n}/{len(todo)}', flush=True)
    cache.save()
    return [(sid, name, p, got[str(p)]) for sid, name, p in items]


def identical_groups(files, folds):
    """files [(droplet, file name, path, md5)] -> groups of byte-identical files with their split membership."""
    by = collections.defaultdict(list)
    for sid, name, p, h in files:
        by[h].append((sid, name, p))
    out = []
    for h, members in sorted(by.items(), key=lambda kv: (-len(kv[1]), kv[1][0][:2])):
        if len(members) < 2: continue
        drops = sorted({m[0] for m in members})
        g = dict(md5=h, n_files=len(members), n_droplets=len(drops), file_names=sorted({m[1] for m in members}), bytes=os.stat(members[0][2]).st_size,
                 members=[dict(droplet=m[0], file=m[1]) for m in members])
        for tag, f in folds.items():
            tf = [f['test'].get(d) for d in drops]
            g[f'{tag}_test_folds'] = sorted({x for x in tf if x is not None})
            g[f'{tag}_droplets_never_tested'] = sum(x is None for x in tf)
            g[f'{tag}_spans_test_folds'] = len({x for x in tf if x is not None}) > 1
            g[f'{tag}_folds_with_members_in_train_or_val_and_in_test'] = [k for k, (tr, te) in enumerate(f['sets']) if any(d in tr for d in drops) and any(d in te for d in drops)]
        out.append(g)
    return out


def add_gray_range(groups, files):
    """minimum and maximum grey level of one file of every group (a blank export is identical by content, not by copying)."""
    from PIL import Image
    path = {(sid, name): p for sid, name, p, _ in files}
    for g in groups:
        m = g['members'][0]
        with Image.open(path[(m['droplet'], m['file'])]) as im:
            a = np.asarray(im.convert('L'))
        g['grey_min'], g['grey_max'] = int(a.min()), int(a.max())


def add_release_flags(groups, a):
    """the notes that the dataset release already gives for the droplets of a group (metadata/quality_flags.csv)."""
    p = Path(a.raw) / 'metadata/quality_flags.csv'
    if a.raw == 'none' or not p.is_file(): return
    notes = collections.defaultdict(list)
    for r in csv.DictReader(open(p)):
        m = re.fullmatch(r'T(\d+)_S(\d+)_R(\d+)', r['droplet_id'])
        if m: notes[f'T{m[1]}_S{m[2]}_{m[3]}_rep'].append(f"{r['flag']}: {r['note']}")
    for g in groups:
        g['release_quality_flags'] = sorted({n for x in g['members'] for n in notes.get(x['droplet'], [])})


def md5_summary(groups, n_files, folds):
    s = dict(n_files=n_files, n_groups=len(groups), n_files_in_groups=sum(g['n_files'] for g in groups),
             groups_across_droplets=sum(g['n_droplets'] > 1 for g in groups), groups_within_one_droplet=sum(g['n_droplets'] == 1 for g in groups),
             groups_of_sem_files=sum('sem.jpg' in g['file_names'] for g in groups))
    for tag in folds:
        s[f'groups_spanning_{tag}_test_folds'] = sum(g[f'{tag}_spans_test_folds'] for g in groups)
        s[f'groups_crossing_train_and_test_{tag}'] = sum(bool(g[f'{tag}_folds_with_members_in_train_or_val_and_in_test']) for g in groups)
    return s


def part_md5(a, meta, splits, rows_dir):
    folds = droplet_folds({t: splits[t] for t in ('recipe', 'session')}, meta)
    out = {}
    trees = [('data', (ROOT / a.data).resolve())]
    if a.raw != 'none':
        trees.append(('raw_release', Path(a.raw) / 'raw'))
    for label, root in trees:
        files = md5_tree(label, root, meta, a, rows_dir)
        groups = identical_groups(files, folds)
        add_gray_range(groups, files)
        add_release_flags(groups, a)
        out[label] = dict(root=str(root), summary=md5_summary(groups, len(files), folds), groups=groups)
        atomic_text(rows_dir / f'md5_{label}.csv', csv_text(['droplet', 'file', 'md5'], [[s, n, h] for s, n, _, h in files]))
        if label == 'raw_release':
            sums = Path(a.raw) / 'MD5SUMS'
            listed = dict((line.split(None, 1)[1].strip(), line.split()[0]) for line in sums.read_text().splitlines() if line.strip())
            bad, absent = [], []
            for sid, name, p, h in files:
                key = 'raw/' + str(p.relative_to(root))
                if key not in listed: absent.append(key)
                elif listed[key] != h: bad.append(key)
            out[label]['against_MD5SUMS'] = dict(file=str(sums), compared=len(files) - len(absent), mismatched=bad, not_listed=absent)
    if 'raw_release' in out:
        d = {(r['droplet'], r['file']): r['md5'] for r in csv.DictReader(open(rows_dir / 'md5_data.csv'))}
        r = {(x['droplet'], x['file']): x['md5'] for x in csv.DictReader(open(rows_dir / 'md5_raw_release.csv'))}
        out['data_against_raw'] = {name: int(sum(d[k] == r[k] for k in d if k[1] == name)) for name in FILES}
    return out


# ---------------------------------------------------------------- sizes and magnification
def image_size(path):
    from PIL import Image
    with Image.open(path) as im:
        return f'{im.width}x{im.height}'


def part_sizes(a, meta, splits):
    folds = droplet_folds({t: splits[t] for t in ('recipe', 'session')}, meta)
    count = lambda vals: dict(sorted(collections.Counter(vals).items(), key=lambda kv: str(kv[0])))
    rows = meta.rows
    mag = dict(all=count(r['sem_mag'] for r in rows.values()))
    for col, name in (('table', 'by_table'), ('sem_date', 'by_imaging_day'), ('sem_signal', 'by_detector_mode')):
        mag[name] = {v: count(r['sem_mag'] for r in rows.values() if r[col] == v) for v in sorted({r[col] for r in rows.values()})}
    for tag, f in folds.items():
        mag[f'by_{tag}_test_fold'] = {str(k): count(rows[i]['sem_mag'] for i, t in f['test'].items() if t == k) for k in range(N_FOLDS)}
    out = dict(magnification=mag, sem_pixel_um=count(r.get('sem_px_um', '') for r in rows.values()),
               metadata=dict(sem_size=count(f"{r['sem_w']}x{r['sem_h']}" for r in rows.values()),
                             eds_size={e: count(f"{r[f'eds_{e}_w']}x{r[f'eds_{e}_h']}" for r in rows.values()) for e in ELEMENTS},
                             eds_export=count(r.get('eds_export', '') for r in rows.values())))
    trees = [('data', (ROOT / a.data).resolve())] + ([('raw_release', Path(a.raw) / 'raw')] if a.raw != 'none' else [])
    ids = sorted(rows)
    for label, root in trees:
        node = {}
        with ThreadPoolExecutor(a.workers) as ex:
            for name in FILES:
                sizes = list(ex.map(image_size, [root / rows[i]['path'] / name for i in ids]))
                node[name] = count(sizes)
                if label == 'data' and name != 'sem.jpg':
                    e = name.split('.')[0]
                    node.setdefault('files_differing_from_metadata', {})[e] = int(sum(s != f"{rows[i][f'eds_{e}_w']}x{rows[i][f'eds_{e}_h']}" for i, s in zip(ids, sizes)))
        out[f'file_sizes_{label}'] = node
    return out


# ---------------------------------------------------------------- registration
def sid_of_rep(rep):
    """'Table_1/Sample_1/1_rep' -> 'T1_S1_1_rep'."""
    m = re.fullmatch(r'Table_(\d+)/Sample_(\d+)/(\d+_rep)', rep)
    if not m: fail(f'unexpected droplet path {rep}')
    return f'T{m[1]}_S{m[2]}_{m[3]}'


def part_registration(a, meta, splits):
    d = json.loads((ROOT / a.reg).read_text())
    rows = {sid_of_rep(r['rep']): r for r in d['droplets']}
    if set(rows) != set(meta.rows): fail('registration file and metadata cover different droplets')
    good = {i: RULE_S[0] <= r['s'] <= RULE_S[1] and abs(r['tx']) <= RULE_T and abs(r['ty']) <= RULE_T for i, r in rows.items()}
    med = {k: float(np.median([rows[i][k] for i in rows if good[i]])) for k in ('s', 'tx', 'ty')}
    if any(abs(med[k] - d['typical'][k]) > 1e-12 for k in med): fail(f'median of the typical fits {med} differs from the stored one {d["typical"]}')
    bad = [i for i, r in rows.items() if r['fallback'] != (not good[i]) or r['use'] != (dict(s=r['s'], tx=r['tx'], ty=r['ty']) if good[i] else d['typical'])]
    if bad: fail(f'stored fallback flags or transforms differ from the rule for {len(bad)} droplets')
    out = dict(file=str(ROOT / a.reg), grid=d.get('grid'), rule=f'per-droplet fit used if {RULE_S[0]} <= s <= {RULE_S[1]} and |tx|, |ty| <= {RULE_T}, else the median of such fits',
               median_all_droplets=med, n_droplets=len(rows), n_fallback=int(sum(not g for g in good.values())), n_fallback_stored=d['n_fallback'], splits={})
    for tag in splits:
        folds = []
        for k, f in enumerate(splits[tag].folds):
            use = [i for i in f['train'] if good[i]]
            m = {x: float(np.median([rows[i][x] for i in use])) for x in ('s', 'tx', 'ty')}
            folds.append(dict(fold=k, train_droplets=len(f['train']), train_droplets_with_typical_fit=len(use), median=m, change={x: m[x] - med[x] for x in m},
                              fallback_droplets_in_train=int(sum(not good[i] for i in f['train'])), fallback_droplets_in_val=int(sum(not good[i] for i in f['val'])),
                              fallback_droplets_in_test=int(sum(not good[i] for i in f['test']))))
        out['splits'][tag] = dict(folds=folds, max_abs_change={x: float(max(abs(y['change'][x]) for y in folds)) for x in ('s', 'tx', 'ty')})
    return out


# ---------------------------------------------------------------- pretraining overlap
def load_args(path):
    """run arguments stored in a checkpoint (None: the checkpoint records none, as for the SEM-only baselines)."""
    import torch
    ck = torch.load(path, map_location='cpu', weights_only=False, mmap=True)
    a = ck.get('args')
    return None if a is None else {k: a[k] for k in ARG_KEYS if k in a}


def checkpoint_args(paths, cache, workers):
    got, todo = {}, []
    for p in paths:
        e = cache.get(p)
        if e is None: todo.append(p)
        else: got[str(p)] = e[2]
    print(f'checkpoint arguments: {len(paths)} files, {len(paths) - len(todo)} from the cache', flush=True)
    with ThreadPoolExecutor(min(workers, 8)) as ex:
        for p, v in zip(todo, ex.map(load_args, todo)):
            got[str(p)] = v; cache.put(p, v)
    cache.save()
    return got


class Splits:
    """split files by path, each read once."""

    def __init__(self, meta):
        self.meta, self.d = meta, {}

    def get(self, path):
        p = Path(path).resolve()
        if p not in self.d: self.d[p] = Split(p.stem, str(p), self.meta)
        return self.d[p]


def folds_equal(a, b):
    return all(a.folds[k][part] == b.folds[k][part] for k in range(N_FOLDS) for part in ('train', 'val', 'test'))


def old_overlap(a, meta, splits, cache):
    old = (ROOT / a.old_results).resolve()
    old_root = old.parents[1]                                    # the first-submission project: <root>/results/cv5
    session, recipe = splits['old_session'], splits['old_recipe']
    per_fold = []
    for k, f in enumerate(session.folds):
        r = recipe.folds[k]
        test = f['test']
        row = dict(fold=k, test=len(test), in_pretraining_train=int(sum(i in set(r['train']) for i in test)),
                   in_pretraining_val=int(sum(i in set(r['val']) for i in test)), never_seen=int(sum(i in set(r['test']) for i in test)))
        if row['in_pretraining_train'] + row['in_pretraining_val'] + row['never_seen'] != len(test): fail(f'old session fold {k}: counts do not add up')
        row['test_days'] = sorted({meta.rows[i]['sem_date'] for i in test})
        per_fold.append(row)
    total = {k: int(sum(r[k] for r in per_fold)) for k in ('test', 'in_pretraining_train', 'in_pretraining_val', 'never_seen')}
    # the init argument of every old day-held-out run and the split of the pretraining it names
    runs = sorted(p.name for p in old.iterdir() if p.is_dir() and re.match(r'^(sess_v10|sess10_)', p.name))
    paths = [old / r / f'fold{k}/best.pt' for r in runs for k in range(N_FOLDS) if (old / r / f'fold{k}/best.pt').is_file()]
    args = checkpoint_args(paths, cache, a.workers)
    used, pre_paths = collections.defaultdict(set), set()
    for p in paths:
        x = args[str(p)]
        if x is None: fail(f'{p}: no arguments recorded')
        init = x.get('init')
        used[p.parent.parent.name].add(str(init))
        if init not in (None, '', 'none'): pre_paths.add((old_root / init.format(fold=int(x['fold'])), int(x['fold'])))
    pre = checkpoint_args([p for p, _ in sorted(pre_paths)], cache, a.workers)
    pretraining = []
    for p, k in sorted(pre_paths):
        x = pre[str(p)]
        sp = Splits(meta).get(old_root / x['split'])
        pretraining.append(dict(checkpoint=str(p), split=x['split'], fold=x['fold'], image_size=x.get('image_size'),
                                is_recipe_split=folds_equal(sp, recipe), same_fold=int(x['fold']) == k))
    affected = sorted(r for r, v in used.items() if any(i not in ('None', '', 'none') for i in v))
    ok = all(x['is_recipe_split'] and x['same_fold'] for x in pretraining)
    return dict(session_split=str(session.path), pretraining_split=str(recipe.path), per_fold=per_fold, total=total, init_by_run={r: sorted(v) for r, v in sorted(used.items())},
                runs_with_pretraining=affected, runs_without_pretraining=sorted(set(used) - set(affected)), pretraining_checkpoints=pretraining,
                counts_apply_to_runs_with_pretraining=ok)


def new_overlap(a, cfg, meta, cache):
    res = (ROOT / a.results).resolve()
    root = (ROOT / a.init_root).resolve()                        # relative init and split paths of the new runs
    S = Splits(meta)
    dirs = sorted(p for p in res.iterdir() if p.is_dir())
    paths, base_runs = [], []
    for d in dirs:
        have = [d / f'fold{k}/best.pt' for k in range(N_FOLDS) if (d / f'fold{k}/best.pt').is_file()]
        if d.name.startswith('base_') or re.match(r'^dev_(?!ours)', d.name):
            base_runs.append((d.name, len(have), have[:1]))       # SEM-only baselines: one checkpoint per run group is read
        else:
            paths += have
    one = {}
    for name, n, first in base_runs:
        if first: one.setdefault(re.sub(r'_s\d+$', '', name), first[0])
    args = checkpoint_args(paths + sorted(one.values()), cache, a.workers)
    baselines = dict(n_run_directories=len(base_runs), n_checkpoints_read=len(one),
                     checkpoints_with_an_init_argument=sorted(g for g, p in one.items() if (args[str(p)] or {}).get('init') not in (None, '', 'none')),
                     note='SEM-only baselines (src/baselines/cv5_sem_regress.py) start from ImageNet weights; one checkpoint per run group was read')
    need_pre = {}
    for p in paths:
        x = args[str(p)]
        if x and x.get('init') not in (None, '', 'none'):
            need_pre[str(p)] = root / x['init'].format(fold=int(x['fold']))
    missing_pre = sorted({str(v) for v in need_pre.values() if not v.is_file()})
    if missing_pre: fail(f'pretraining checkpoints named by --init are missing: {missing_pre[:3]}')
    pre = checkpoint_args(sorted(set(need_pre.values())), cache, a.workers)
    runs, pretraining_runs, problems = {}, [], []
    for p in paths:
        x = args[str(p)]
        run, k = p.parent.parent.name, int(p.parent.name[4:])
        if x is None or 'split' not in x:
            problems.append(f'{p}: no split recorded'); continue
        if int(x['fold']) != k: problems.append(f'{p}: recorded fold {x["fold"]} in directory fold{k}')
        if 'init' not in x:                                       # a map-only pretraining run
            pretraining_runs.append(dict(run=run, fold=k, split=x['split'], image_size=x.get('image_size'))); continue
        sp = S.get(root / x['split'])
        test = set(sp.folds[k]['test'])
        r = runs.setdefault(run, dict(split=x['split'], trainval=int(x.get('trainval') or 0), folds=[], init=set(), test_droplets=0, test_in_pretraining_train=0,
                                      test_in_pretraining_val=0, split_or_fold_mismatch=0, with_init=False))
        r['folds'].append(k); r['init'].add(re.sub(r'fold\d(?=/best\.pt$)', 'fold{fold}', str(x.get('init')))); r['test_droplets'] += len(test)
        if str(p) in need_pre:
            q = pre[str(need_pre[str(p)])]
            ps = S.get(root / q['split'])
            r['with_init'] = True
            same = folds_equal(ps, sp) and int(q['fold']) == k and int(q.get('image_size') or 448) == int(x.get('size') or 448)
            r['split_or_fold_mismatch'] += int(not same)
            pk = ps.folds[int(q['fold'])]
            r['test_in_pretraining_train'] += len(test & set(pk['train'])); r['test_in_pretraining_val'] += len(test & set(pk['val']))
    for r in runs.values():
        r['init'] = sorted(r['init']); r['folds'] = sorted(r['folds'])
    f = cfg['formal']
    expected = {f"{f['ours'][t]}_s{i}" for t in ('recipe', 'session') for i in range(5)} | {r for v in f['ensembles'].values() for r in v.get('recipe', []) if r.startswith(f['ours']['recipe'])}
    absent = sorted(e for e in expected if e not in runs or len(runs[e]['folds']) != N_FOLDS)
    if absent: problems.append(f'main-model runs missing or incomplete: {absent}')
    zero = all(r['test_in_pretraining_train'] == 0 and r['test_in_pretraining_val'] == 0 and r['split_or_fold_mismatch'] == 0 for r in runs.values())
    formal = {n: r for n, r in runs.items() if not n.startswith('dev_')}
    summary = dict(n_runs=len(runs), n_formal_runs=len(formal), n_formal_runs_with_init=sum(r['with_init'] for r in formal.values()),
                   n_formal_fold_checkpoints=sum(len(r['folds']) for r in formal.values()), all_overlaps_zero=bool(zero and not problems),
                   total_test_droplets_in_pretraining_train_or_val=int(sum(r['test_in_pretraining_train'] + r['test_in_pretraining_val'] for r in runs.values())),
                   formal_runs_without_init=sorted(n for n, r in formal.items() if not r['with_init']))
    pre_check = []
    for r in pretraining_runs:
        m = re.fullmatch(r'unet_pc(\d+)_(recipe|session|sessiondev)', r['run'])
        if m:
            want = cfg['splits'][m[2]]
            pre_check.append(folds_equal(S.get(root / r['split']), S.get(ROOT / want if not Path(want).is_absolute() else want)))
    summary['new_pretraining_runs_use_the_split_in_their_name'] = bool(all(pre_check)) if pre_check else None
    return dict(results=str(res), summary=summary, runs=runs, pretraining_runs=pretraining_runs, baselines=baselines, problems=problems)


def part_overlap(a, cfg, meta, rows_dir):
    cache = JsonCache(rows_dir / 'checkpoint_args.json', 'args-1')
    old_splits = {f'old_{t}': Split(f'old_{t}', str((ROOT / p).resolve()), meta) for t, p in (('session', a.old_session_split), ('recipe', a.old_recipe_split))}
    return dict(first_submission=old_overlap(a, meta, old_splits, cache), revision=new_overlap(a, cfg, meta, cache))


# ---------------------------------------------------------------- phase centroids
def name_to_sid(name):
    m = re.fullmatch(r'Table_(\d+)__Sample_(\d+)__(\d+_rep)', name)
    return f'T{m[1]}_S{m[2]}_{m[3]}'


def nearest(X, cent_log):
    return ((X[:, None, :] - cent_log[None]) ** 2).sum(-1).argmin(1)


_DS = None


def _instance_init(data_root, reg, targets):
    global _DS
    import cv2
    import torch
    torch.set_num_threads(1); cv2.setNumThreads(0)
    from data.dataset import CoffeeRingDataset
    keys = [(t, s) for t in range(1, 6) for s in range(1, 26)]
    ds = CoffeeRingDataset(data_root, keys, (REF_SIZE, REF_SIZE), augment=False, eds_align=reg)
    _DS = (ds, {f"T{s['recipe'][0]}_S{s['recipe'][1]}_{s['rep']}": s for s in ds.samples}, Path(targets))


def reference_instances(job):
    """mean log-enrichment of every reference crystal instance of one droplet, computed as the phase labels of training
    (crystal_terms with phase_label='ref') but over the whole instance: -> (means (M,7), area (M,))."""
    sid, out, tag = job
    import torch
    import torch.nn.functional as F
    from scipy import ndimage as ndi
    from common.smooth import gblur
    ds, samples, targets = _DS
    s = samples[sid]
    eds = ds._eds_stack(s['eds'], ds.eds_align[str(Path(s['sem']).parent.relative_to(ds.root))])
    eds = torch.from_numpy(np.ascontiguousarray(eds)).permute(2, 0, 1).float().clamp_(0, 1)
    name = f"Table_{s['recipe'][0]}__Sample_{s['recipe'][1]}__{s['rep']}"
    with np.load(targets / f'{name}.npz') as z:
        drop = torch.from_numpy(z['drop_hull'].astype(np.float32)); salt = torch.from_numpy(z['salt'].astype(np.float32) / 255.0)
    up = lambda x: F.interpolate(x[None, None], size=(REF_SIZE, REF_SIZE), mode='nearest')[0, 0]
    drop, salt = up(drop), up(salt)
    k = REF_SIZE // 448
    lab, _ = ndi.label(((salt > 0.5) & (drop > 0)).numpy())
    size = np.bincount(lab.ravel()); lab[np.isin(lab, np.where(size < MIN_REF * k * k)[0])] = 0
    ids = np.unique(lab); ids = ids[ids > 0]
    dmean = (eds * drop[None]).sum((1, 2)) / drop.sum().clamp(min=1)
    ct = ((gblur(eds[None], 1.0 * k)[0] + EPS) / (dmean[:, None, None] + EPS)).log().numpy()
    means = np.stack([ndi.mean(c, lab, ids) for c in ct], 1) if len(ids) else np.zeros((0, 7))
    area = np.bincount(lab.ravel(), minlength=int(lab.max()) + 1)[ids] if len(ids) else np.zeros(0)
    tmp = Path(out).with_name(f'.{sid}.{os.getpid()}.tmp.npz')
    np.savez(tmp, tag=np.array(tag), means=means.astype(np.float32), area=area.astype(np.int64))
    os.replace(tmp, out)
    return sid


def all_reference_instances(a, meta, rows_dir):
    d = rows_dir / 'ref_instances'; d.mkdir(parents=True, exist_ok=True)
    targets = (ROOT / a.targets).resolve()
    reg = (ROOT / a.reg).resolve()
    jobs, files = [], {}
    base = hashlib.sha256(json.dumps([REF_SIZE, MIN_REF, sha256(reg), str((ROOT / a.data).resolve()), 'inst-1']).encode()).hexdigest()[:12]
    for sid, r in sorted(meta.rows.items()):
        t = targets / (r['path'].replace('/', '__') + '.npz')
        tag = f'{base}:{os.stat(t).st_mtime_ns}'
        f = d / f'{sid}.npz'; files[sid] = f
        done = False
        if f.is_file():
            with np.load(f) as z: done = str(z['tag']) == tag
        if not done: jobs.append((sid, str(f), tag))
    print(f'reference crystal instances: {len(files)} droplets, {len(files) - len(jobs)} from the cache', flush=True)
    if jobs:
        init = (str((ROOT / a.data).resolve()), str(reg), str(targets))
        with ProcessPoolExecutor(a.workers, initializer=_instance_init, initargs=init) as ex:
            for n, _ in enumerate(ex.map(reference_instances, jobs, chunksize=2), 1):
                if n % 100 == 0: print(f'  {n}/{len(jobs)}', flush=True)
    out = {}
    for sid, f in files.items():
        with np.load(f) as z: out[sid] = (z['means'], z['area'])
    return out


def change_table(X_by, sel, fold_c, full):
    """share of the crystals of the droplets in `sel` whose nearest centroid differs between the fold fit and each full fit."""
    X = np.concatenate([X_by[i] for i in sel]) if sel else np.zeros((0, 7))
    if not len(X): return dict(n_crystals=0)
    lab = nearest(X, fold_c)
    row = dict(n_crystals=int(len(X)), share_fold_fit=(np.bincount(lab, minlength=3) / len(X)).tolist())
    for name, c in full.items():
        other = nearest(X, c)
        row[f'changed_against_{name}'] = float((lab != other).mean())
        row[f'share_{name}'] = (np.bincount(other, minlength=3) / len(X)).tolist()
    return row


def part_phases(a, cfg, meta, splits, rows_dir):
    old = json.loads((ROOT / a.old_proto).read_text())
    report = json.loads((ROOT / a.fit_report).read_text())
    full = {'all_data_new_masks': np.log(np.array(report['all_droplets_new_mask_information_only']['centroids'])),
            'all_data_first_submission': np.log(np.array(old['centroids_enrichment']))}
    out = dict(full_data_fits=dict(
        all_data_new_masks=dict(centroids=report['all_droplets_new_mask_information_only']['centroids'], n=report['all_droplets_new_mask_information_only']['n'],
                                definition='k-means on the fitting crystals of all 625 droplets, revision droplet masks (recorded by prep_phases.py); differs from the fold fits only in which droplets are used'),
        all_data_first_submission=dict(centroids=old['centroids_enrichment'], n=old['n'], file=str((ROOT / a.old_proto).resolve()),
                                       definition='the file used by the first submission: all 625 droplets, EDS Otsu masks')),
        elements=ELEMENTS, phases=PHASE_NAMES, folds={})
    orig = (ROOT / a.old_proto_original).resolve()
    if orig.is_file():
        out['first_submission_file_identical_to_original'] = json.loads(orig.read_text())['centroids_enrichment'] == old['centroids_enrichment']
    feats = (ROOT / a.feats).resolve()
    fit_X = {}
    for sid, r in meta.rows.items():
        with np.load(feats / (r['path'].replace('/', '__') + '.npz')) as z:
            keep = z['area'] >= MIN_FIT_AREA
            fit_X[sid] = np.log((z['comp'][keep] + 1e-3) / (z['drop_mean'] + 1e-3)).astype(np.float64)
    inst = all_reference_instances(a, meta, rows_dir)
    k2 = (REF_SIZE // 448) ** 2
    ref_X = {sid: m[area >= MIN_LBL * k2].astype(np.float64) for sid, (m, area) in inst.items()}
    out['reference_instances'] = dict(n_all=int(sum(len(a_) for _, a_ in inst.values())), n_with_phase_label=int(sum(len(v) for v in ref_X.values())),
                                      definition=f'components of salt > 0.5 inside drop_hull at {REF_SIZE} px; phase label only if area >= {MIN_LBL} px in 448 units; '
                                                 'mean log-enrichment of the sigma-1 (448 units) smoothed registered EDS over the whole instance (training averages over '
                                                 'the part of the instance inside the window of the matched seed)')
    allids = sorted(meta.rows)
    for tag, split in splits.items():
        for k in range(N_FOLDS):
            p = (ROOT / a.phases / f'{tag}_fold{k}.json').resolve()
            d = json.loads(p.read_text())
            c = np.log(np.array(d['centroids_enrichment']))
            fo = split.folds[k]
            row = dict(file=str(p), centroids=d['centroids_enrichment'], n_fit_crystals=d['n'], fit_on=d.get('fit_on'),
                       max_relative_difference={n: float(np.abs(np.exp(c - v) - 1).max()) for n, v in full.items()})
            for kind, X in (('fitting_crystals', fit_X), ('training_reference_crystals', ref_X)):
                row[kind] = {s: change_table(X, ids, c, full) for s, ids in (('all_droplets', allids), ('train_droplets', fo['train']), ('test_droplets', fo['test']))}
            if int(sum(len(fit_X[i]) for i in fo['train'])) != d['n']: fail(f'{p}: fitted on {d["n"]} crystals, the training droplets have {sum(len(fit_X[i]) for i in fo["train"])}')
            rec = report['folds'].get(f'{tag}_fold{k}', {}).get('labels_changed_vs_v2_on_all_new_mask_crystals')
            if rec is not None:
                here = row['fitting_crystals']['all_droplets']['changed_against_all_data_first_submission']
                row['recorded_by_prep_phases_changed_against_first_submission'] = rec
                if abs(here - rec) > 1e-3: fail(f'{p}: share of changed labels {here:.5f}, prep_phases recorded {rec:.5f}')
            out['folds'][f'{tag}_fold{k}'] = row
    return out


# ---------------------------------------------------------------- report
def pc(x, d=2):
    return '--' if x is None else f'{100 * x:.{d}f}%'


def report_md(res):
    md = ['# 数据与预处理披露（协议第 14 次修订 4.7 节）', '']
    if res['selftest']: md += ['输出写在自检目录；本脚本不读任何预测结果。', '']
    if 'md5' in res:
        md += ['## 逐字节相同的文件', '']
        for label, name in (('data', '模型实际读取的文件（data/）'), ('raw_release', '原始发布文件（release/raw）')):
            if label not in res['md5']: continue
            s = res['md5'][label]['summary']
            md += [f'### {name}', '',
                   md_table(['文件数', '相同组数', '组内文件数', '跨液滴的组', '同一液滴内的组', '含 SEM 的组', '跨按配方测试折的组', '跨按天测试折的组', '训练/验证与测试都出现（按配方）', '训练/验证与测试都出现（按天）'],
                            [[s['n_files'], s['n_groups'], s['n_files_in_groups'], s['groups_across_droplets'], s['groups_within_one_droplet'], s['groups_of_sem_files'],
                              s['groups_spanning_recipe_test_folds'], s['groups_spanning_session_test_folds'], s['groups_crossing_train_and_test_recipe'], s['groups_crossing_train_and_test_session']]])]
            G = res['md5'][label]['groups']
            if G:
                md += [md_table(['文件数', '液滴数', '文件名', '灰度范围', '按配方测试折', '按天测试折', '成员（最多列 6 个）', '发布数据集的质量标记'],
                                [[g['n_files'], g['n_droplets'], ', '.join(g['file_names']), f"{g['grey_min']}–{g['grey_max']}", g['recipe_test_folds'], g['session_test_folds'] or '不在按天测试集',
                                  '; '.join(f"{m['droplet']}:{m['file']}" for m in g['members'][:6]) + (' …' if len(g['members']) > 6 else ''),
                                  '; '.join(g.get('release_quality_flags', [])) or '无'] for g in G[:60]])]
                if len(G) > 60: md += ['只列前 60 组，全部见 disclosure_duplicates.csv。', '']
        if 'against_MD5SUMS' in res['md5'].get('raw_release', {}):
            c = res['md5']['raw_release']['against_MD5SUMS']
            md += [f"原始发布文件与 MD5SUMS 对照 {c['compared']} 个，不一致 {len(c['mismatched'])} 个，清单中没有 {len(c['not_listed'])} 个。", '']
        if 'data_against_raw' in res['md5']:
            md += ['data/ 与原始发布逐字节相同的文件数（每类 625 个）：' + '，'.join(f'{k} {v}' for k, v in res['md5']['data_against_raw'].items()) + '。', '']
    if 'sizes' in res:
        s = res['sizes']
        keys = sorted(s['magnification']['all'], key=lambda v: float(v))
        md += ['## 放大倍数与原始尺寸', '', md_table(['分组'] + [f'{k}x' for k in keys],
               [['全部'] + [s['magnification']['all'].get(k, 0) for k in keys]] +
               [[f'配方表 {t}'] + [v.get(k, 0) for k in keys] for t, v in s['magnification']['by_table'].items()] +
               [[f'拍摄日 {t}'] + [v.get(k, 0) for k in keys] for t, v in s['magnification']['by_imaging_day'].items()])]
        for label in ('data', 'raw_release'):
            node = s.get(f'file_sizes_{label}')
            if node:
                md += [f'{label} 文件尺寸（宽x高：个数）：' + '；'.join(f'{n} ' + ', '.join(f'{k}: {v}' for k, v in node[n].items()) for n in FILES) + '。', '']
        if 'file_sizes_data' in s:
            md += ['data/ 中与元数据记录尺寸不同的 EDS 文件数：' + '，'.join(f'{k} {v}' for k, v in s['file_sizes_data']['files_differing_from_metadata'].items()) + '。', '']
    if 'registration' in res:
        r = res['registration']
        md += ['## SEM 与 EDS 配准的中位数回退', '',
               f"配准规则：{r['rule']}。{r['n_droplets']} 滴中有 {r['n_fallback']} 滴使用中位数回退。全体液滴的中位数为 s={r['median_all_droplets']['s']}，tx={r['median_all_droplets']['tx']}，ty={r['median_all_droplets']['ty']}（EDS 栅格像素）。", '']
        for tag, v in r['splits'].items():
            md += [f'### 中位数改用训练液滴（{tag}）', '', md_table(['折', '训练滴数', '其中典型拟合', 's', 'tx', 'ty', 'Δs', 'Δtx', 'Δty', '测试折中回退滴数'],
                   [[f['fold'], f['train_droplets'], f['train_droplets_with_typical_fit'], f"{f['median']['s']:.4f}", f['median']['tx'], f['median']['ty'], f"{f['change']['s']:+.4f}",
                     f"{f['change']['tx']:+g}", f"{f['change']['ty']:+g}", f['fallback_droplets_in_test']] for f in v['folds']]),
                   f"最大绝对变化：s {v['max_abs_change']['s']:.4f}，tx {v['max_abs_change']['tx']:g}，ty {v['max_abs_change']['ty']:g}。", '']
    if 'overlap' in res:
        o = res['overlap']['first_submission']
        md += ['## 预训练与测试液滴的重叠', '', '### 第一次投稿的按天实验（预训练按配方划分）', '',
               md_table(['按天折', '拍摄日', '测试滴数', '在预训练训练集', '在预训练验证集', '从未见过'],
                        [[f['fold'], ', '.join(f['test_days']), f['test'], f['in_pretraining_train'], f['in_pretraining_val'], f['never_seen']] for f in o['per_fold']] +
                        [['合计', '', o['total']['test'], o['total']['in_pretraining_train'], o['total']['in_pretraining_val'], o['total']['never_seen']]]),
               f"以上重叠适用于使用该预训练的旧运行（{', '.join(o['runs_with_pretraining'])}）；不使用预训练的旧运行是 {', '.join(o['runs_without_pretraining']) or '无'}。"
               f"检查点记录核对{'通过' if o['counts_apply_to_runs_with_pretraining'] else '未通过'}：所用预训练确为按配方划分的同一折。", '']
        n = res['overlap']['revision']
        s = n['summary']
        md += ['### 本次的运行（读检查点记录的 init 与 split）', '',
               f"检查了 {s['n_runs']} 个端到端运行目录（其中正式运行 {s['n_formal_runs']} 个、{s['n_formal_fold_checkpoints']} 个折检查点，{s['n_formal_runs_with_init']} 个使用预训练初始化）。"
               f"测试液滴落在所用预训练训练集或验证集中的总数为 {s['total_test_droplets_in_pretraining_train_or_val']}；全部为零且划分、折号、分辨率一致：{'是' if s['all_overlaps_zero'] else '否'}。", '',
               md_table(['运行', '划分', '折数', 'train+val', '初始化', '测试滴数', '测试∩预训练训练', '测试∩预训练验证', '划分或折不一致'],
                        [[k, v['split'], len(v['folds']), v['trainval'], v['init'][0] if len(v['init']) == 1 else ', '.join(v['init']), v['test_droplets'], v['test_in_pretraining_train'],
                          v['test_in_pretraining_val'], v['split_or_fold_mismatch']] for k, v in n['runs'].items() if not k.startswith('dev_')]),
               f"开发阶段运行（dev_）{sum(k.startswith('dev_') for k in n['runs'])} 个，同样纳入上面的总数核对。{n['baselines']['note']}。", '']
        if n['problems']: md += ['问题：', ''] + [f'- {p}' for p in n['problems']] + ['']
    if 'phases' in res:
        p = res['phases']
        md += ['## 每折物相中心与晶体标签改变比例', '', f"中心为晶体平均组成相对液滴平均的富集倍数，元素顺序 {', '.join(p['elements'])}。", '']
        rows = [[name, ph] + [f'{v:.3f}' for v in d['centroids'][j]] for name, d in list(p['full_data_fits'].items()) + list(p['folds'].items()) for j, ph in enumerate(p['phases'])]
        md += [md_table(['拟合', '物相'] + p['elements'], rows),
               '改变比例的对照有两个：同一套新掩膜上用全部液滴拟合的中心（只反映“只用训练液滴”带来的变化）和第一次投稿使用的全数据中心（同时包含掩膜的变化）。', '']
        for kind, title in (('training_reference_crystals', f"训练用参考晶体（{p['reference_instances']['n_with_phase_label']} 个有物相标签）"), ('fitting_crystals', '拟合中心所用的晶体')):
            md += [f'### {title}', '', md_table(['折', '晶体数（全部液滴）', '相对全数据新掩膜：全部', '训练液滴', '测试液滴', '相对第一次投稿中心：全部', '训练液滴', '测试液滴'],
                   [[name, v[kind]['all_droplets']['n_crystals']] + [pc(v[kind][s].get(f'changed_against_{c}')) for c in ('all_data_new_masks', 'all_data_first_submission')
                    for s in ('all_droplets', 'train_droplets', 'test_droplets')] for name, v in p['folds'].items()])]
    return '\n'.join(md) + '\n'


def guard_no_predictions():
    """this script reads no prediction, metric or log file."""
    pattern = re.compile(r'^(pred_.*\.(npz|pt)|metrics.*\.json|train\.log|stdout.*\.log|primary.*\.json|secondary.*|identity\.npz|heads\.npz|node\.npz|swap\.npz)$')

    def hook(event, args):
        if event == 'open' and args and isinstance(args[0], (str, bytes, os.PathLike)):
            if pattern.match(os.path.basename(os.fsdecode(args[0]))):
                raise PermissionError(f'data_disclosure reads no results: {os.fsdecode(args[0])}')
    sys.addaudithook(hook)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--parts', nargs='+', default=PARTS, choices=PARTS)
    ap.add_argument('--data', default='data'); ap.add_argument('--raw', default=RAW_DEFAULT, help="release directory with raw/ and MD5SUMS, or 'none'")
    ap.add_argument('--meta'); ap.add_argument('--config'); ap.add_argument('--reg', default='data/derived/eds_registration.json')
    ap.add_argument('--results', default='results/cv5'); ap.add_argument('--init_root', default='.', help='directory the relative --init / --split of the new runs refer to')
    ap.add_argument('--old_results', default='../../results/cv5')
    ap.add_argument('--old_session_split', default='../../data/splits/session5.json'); ap.add_argument('--old_recipe_split', default='../../data/splits/cv5_seed2026.json')
    ap.add_argument('--targets', default='../droplet_mask/e2e_targets_v2'); ap.add_argument('--feats', default='cache/phase_feats_v2')
    ap.add_argument('--phases', default='cache/phases'); ap.add_argument('--fit_report', default='cache/phases/fit_report.json')
    ap.add_argument('--old_proto', default='results/crystal_phases_v2.json'); ap.add_argument('--old_proto_original', default='../../results/crystal_phases_v2.json')
    ap.add_argument('--out', default='results/rev_eval_extra'); ap.add_argument('--rows', default='results/rev_extra/disclosure')
    ap.add_argument('--workers', type=int, default=16)
    ap.add_argument('--selftest', action='store_true')
    a = ap.parse_args(argv)
    if not 1 <= a.workers <= 16: ap.error('--workers: 1 to 16 on the shared server')
    out, rows_dir = (ROOT / a.out).resolve(), (ROOT / a.rows).resolve()
    if a.selftest and not (out.is_relative_to(SELFTEST) and rows_dir.is_relative_to(SELFTEST)):
        ap.error(f'--selftest writes only below {SELFTEST}')
    guard_no_predictions()
    cfg = load_config(a.config)
    meta = Meta(a.meta or cfg['meta'])
    if len(meta.rows) != 625: fail(f'{meta.path}: {len(meta.rows)} droplets')
    splits = {t: Split(t, cfg['splits'][t], meta) for t in ('recipe', 'session', 'sessiondev')}
    rows_dir.mkdir(parents=True, exist_ok=True)
    res = dict(created=datetime.datetime.now().astimezone().isoformat(timespec='seconds'), protocol=protocol_info(), script_sha256=sha256(__file__), selftest=a.selftest,
               parts=a.parts, inputs=dict(metadata=str(meta.path), splits={t: dict(path=str(s.path), sha256=sha256(s.path)) for t, s in splits.items()}))
    funcs = dict(md5=lambda: part_md5(a, meta, splits, rows_dir), sizes=lambda: part_sizes(a, meta, splits), registration=lambda: part_registration(a, meta, splits),
                 overlap=lambda: part_overlap(a, cfg, meta, rows_dir), phases=lambda: part_phases(a, cfg, meta, splits, rows_dir))
    for name in PARTS:
        if name not in a.parts: continue
        t = datetime.datetime.now()
        res[name] = funcs[name]()
        res.setdefault('seconds', {})[name] = round((datetime.datetime.now() - t).total_seconds(), 1)
        print(f"part {name} done in {res['seconds'][name]}s", flush=True)
        write_json(rows_dir / f'part_{name}.json', res[name])
    stem = 'disclosure' if a.parts == PARTS else 'disclosure_' + '_'.join(a.parts)
    write_json(out / f'{stem}.json', res)
    atomic_text(out / f'{stem}.md', report_md(clean(res)))
    if 'md5' in res:
        atomic_text(out / 'disclosure_duplicates.csv', csv_text(['tree', 'group', 'md5', 'droplet', 'file', 'recipe_test_folds', 'session_test_folds'],
                    [[t, i, g['md5'], m['droplet'], m['file'], g['recipe_test_folds'], g['session_test_folds']] for t in ('data', 'raw_release') if t in res['md5']
                     for i, g in enumerate(res['md5'][t]['groups']) for m in g['members']]))
    if 'phases' in res:
        atomic_text(out / 'disclosure_phase_changes.csv', csv_text(['fold', 'crystals', 'droplets', 'n_crystals', 'changed_against_all_data_new_masks', 'changed_against_first_submission'],
                    [[f, kind, s, v[kind][s]['n_crystals'], v[kind][s].get('changed_against_all_data_new_masks'), v[kind][s].get('changed_against_all_data_first_submission')]
                     for f, v in res['phases']['folds'].items() for kind in ('fitting_crystals', 'training_reference_crystals') for s in v[kind]]))
    if 'overlap' in res:
        s = res['overlap']['revision']['summary']
        print(f"old day-held-out test droplets: {res['overlap']['first_submission']['total']}")
        print(f"new runs: {s['n_runs']} checked, overlap total {s['total_test_droplets_in_pretraining_train_or_val']}, all zero: {s['all_overlaps_zero']}")
    print(f'wrote {out}/{stem}.json and .md')
    return res


if __name__ == '__main__':
    try:
        main()
    except EvalError as e:
        print(f'ERROR: {e}', file=sys.stderr); sys.exit(1)
