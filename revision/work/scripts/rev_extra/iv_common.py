"""Shared helpers of the test-time intervention analysis (the protocol described in revision/README.md, 14th amendment, section 1).

Import this module before any project module: it switches off byte-code writing (nothing is written into src/ or
scripts/rev/) and points COFFEE_PRECACHE to a path that does not exist, so CoffeeRingDataset neither reads nor writes the
shared resized-image cache (protocol 0.3.1).
"""
import os
import sys

sys.dont_write_bytecode = True
os.environ['COFFEE_PRECACHE'] = '/nonexistent/coffee_precache'
os.environ.setdefault('NO_ALBUMENTATIONS_UPDATE', '1')
os.environ.setdefault('HF_HUB_OFFLINE', '1')

import csv
import hashlib
import io
import json
import re
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

WORK = Path(__file__).resolve().parents[2]                      # revision/work
REV = WORK.parent
SELFTEST = REV / 'cache' / '_selftest_extra'
RESULTS = WORK / 'results' / 'cv5'                              # formal runs (read only)
OUT_EXTRA = WORK / 'results' / 'rev_extra'                      # per-sample outputs
OUT_EVAL = WORK / 'results' / 'rev_eval_extra'                  # summaries
for _p in (WORK / 'scripts' / 'rev', WORK / 'src'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from baselines.tta import DIHEDRAL                              # noqa: E402  identity first
from data.constants import ELEMENTS                             # noqa: E402
from data.splits import load_split                              # noqa: E402
from e2e.model import E2EModel, EPS                             # noqa: E402,F401

assert DIHEDRAL[0] == (0, False) and len(DIHEDRAL) == 8
N_T = len(DIHEDRAL)
SPLIT_FILE = {'recipe': 'data/splits/cv5_seed2026.json', 'session': 'data/splits/session5.json'}
RUN_GROUPS = {'main_recipe': [f'main_recipe_s{i}' for i in range(5)],
              'main_session': [f'main_session_s{i}' for i in range(5)],
              'noglobal': [f'abl_noglobal_s{i}' for i in range(3)],
              'noglobal_detach': [f'abl_noglobal_detach_s{i}' for i in range(3)]}
ALL_RUNS = [r for v in RUN_GROUPS.values() for r in v]


def run_info(run):
    """run name -> (group, split tag, seed)."""
    for group, names in RUN_GROUPS.items():
        if run in names:
            return group, ('session' if group == 'main_session' else 'recipe'), int(re.search(r'_s(\d+)$', run).group(1))
    raise ValueError(f'{run}: not one of the runs of protocol section 1 ({ALL_RUNS})')


# ---------------------------------------------------------------- dihedral transforms (same as evaluate() in e2e/train.py)
def tf(x, t):
    k, fl = DIHEDRAL[t]
    x = torch.rot90(x, k, (-2, -1))
    return torch.flip(x, (-1,)) if fl else x


def tf_inv(x, t):
    k, fl = DIHEDRAL[t]
    x = torch.flip(x, (-1,)) if fl else x
    return torch.rot90(x, -k, (-2, -1))


# ---------------------------------------------------------------- files
def sha256_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 22), b''):
            h.update(block)
    return h.hexdigest()


def save_npz(path, compressed=False, **arrays):
    """atomic npz write (temporary file in the same directory, then rename)."""
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f'{path.stem}.tmp{os.getpid()}.npz')
    (np.savez_compressed if compressed else np.savez)(tmp, **arrays)
    os.replace(tmp, path)


def _clean(x):
    if isinstance(x, dict): return {str(k): _clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)): return [_clean(v) for v in x]
    if isinstance(x, np.ndarray): return _clean(x.tolist())
    if isinstance(x, np.integer): return int(x)
    if isinstance(x, np.bool_): return bool(x)
    if isinstance(x, (float, np.floating)): return float(x) if np.isfinite(x) else None
    if isinstance(x, Path): return str(x)
    return x


def json_text(obj):
    return json.dumps(_clean(obj), indent=1, ensure_ascii=False)


def save_json(path, obj):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f'{path.name}.tmp{os.getpid()}')
    tmp.write_text(json_text(obj))
    os.replace(tmp, path)


def save_text(path, text):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f'{path.name}.tmp{os.getpid()}')
    tmp.write_text(text)
    os.replace(tmp, path)


def save_csv(path, header, rows):
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator='\n'); w.writerow(header); w.writerows(rows)
    save_text(path, buf.getvalue())


def inside(path, root):
    return Path(path).resolve().is_relative_to(Path(root).resolve())


def check_out_dir(out, part):
    """validation (self-test) outputs only below revision/cache/_selftest_extra; test outputs only below results/rev_extra
    or results/rev_eval_extra (protocol 0.3.1), so that a mistyped --out cannot write into an existing result directory."""
    if part == 'val' and not inside(out, SELFTEST):
        sys.exit(f'ABORT: --part val is a self-test and may only write below {SELFTEST} (got {out})')
    if part == 'test' and not (inside(out, OUT_EXTRA) or inside(out, OUT_EVAL)):
        sys.exit(f'ABORT: test-set outputs belong below {OUT_EXTRA} or {OUT_EVAL} (got {out})')


# ---------------------------------------------------------------- droplets and splits
SID = re.compile(r'^T(\d+)_S(\d+)_(\d+)_rep$')


def parse_sid(sid):
    """'T1_S5_3_rep' -> (table, sample, replicate)."""
    return tuple(int(v) for v in SID.match(str(sid)).groups())


def recipe_name(sid):
    return '_'.join(str(sid).split('_')[:2])


def read_ids_file(path):
    return [l.strip() for l in Path(path).read_text().splitlines() if l.strip()] if path else None


def base_dataset(split_path, fold, part, root='data'):
    """CoffeeRingDataset of one split part; only lists files, no image is read until an item is requested."""
    from data.dataset import CoffeeRingDataset
    keys = load_split(str(WORK / split_path), fold)[{'train': 0, 'val': 1, 'test': 2}[part]]
    return CoffeeRingDataset(str(WORK / root), keys, (896, 896), augment=False)


def sample_ids_of(ds):
    """ids in dataset order."""
    return [f"T{s['recipe'][0]}_S{s['recipe'][1]}_{s['rep']}" for s in ds.samples]


def fold_ids(split_path, fold, part, ids_filter=None):
    """sorted sample ids of a split part, optionally restricted to the ids in ids_filter."""
    ids = sorted(sample_ids_of(base_dataset(split_path, fold, part)))
    if ids_filter is not None:
        keep = set(ids_filter)
        ids = [i for i in ids if i in keep]
    return ids


def _first(batch):
    return batch[0]


def load_droplets(args, fold, part, ids, workers=4):
    """E2EDataset items (identity coordinates, no augmentation) of the sorted sample ids `ids`, built exactly as the
    formal runs built them (target directory, seed cache, split, input size from the checkpoint args)."""
    from e2e.data import E2EDataset
    keys = load_split(str(WORK / args['split']), fold)[{'train': 0, 'val': 1, 'test': 2}[part]]
    ds = E2EDataset(str(WORK / args['root']), keys, False, str(WORK / args['eds_align']), crystal_dir=WORK / args['crystal_dir'].format(fold=fold),
                    target_dir=WORK / args['target_dir'], size=args['size'], drop_key=args['drop_key'])
    pos = {s: i for i, s in enumerate(sample_ids_of(ds.base))}
    missing = [i for i in ids if i not in pos]
    if missing:
        raise RuntimeError(f'droplets not in the {part} part of fold {fold}: {missing[:5]}')
    sub = torch.utils.data.Subset(ds, [pos[i] for i in ids])
    dl = torch.utils.data.DataLoader(sub, batch_size=1, shuffle=False, num_workers=workers, collate_fn=_first)
    out = []
    for sid, it in zip(ids, dl):
        assert it['sample_id'] == sid
        out.append(dict(sample_id=sid, sem=it['sem'].clone(), eds=it['eds'].clone(), drop=it['drop'].clone(), salt=it['salt'].clone(),
                        ref=it['ref'].clone(), conc=it['conc'].clone()))
    return out


# ---------------------------------------------------------------- models
def segments(model):
    """index ranges of the concentration-head input (protocol 1.1), checked against the layer widths."""
    widths = [('cnn', 64 * 4 * 4), ('tok', model.tok[2].out_features)]
    if not model.no_global:
        widths.append(('glob', model.glob[0].out_features))
    widths += [('stats', model.n_phase + 1), ('ring', model.stats_mlp[0].out_features)]
    if model.sem_branch is not None:
        widths.append(('sem', model.sem_proj[0].out_features))
    seg, o = {}, 0
    for name, w in widths:
        seg[name] = (o, o + w); o += w
    want = ({'cnn': (0, 1024), 'tok': (1024, 1088), 'stats': (1088, 1092), 'ring': (1092, 1156)} if model.no_global else
            {'cnn': (0, 1024), 'tok': (1024, 1088), 'glob': (1088, 1216), 'stats': (1216, 1220), 'ring': (1220, 1284), 'sem': (1284, 1540)})
    assert seg == want, (seg, want)
    assert model.head[0].in_features == o == (1156 if model.no_global else 1540), (model.head[0].in_features, o)
    return seg


def load_run(run, fold, device, results=RESULTS):
    """Model of one run and fold, built from the checkpoint args (strict load, per-fold phase centroids), with the settings
    of the protocol asserted."""
    group, tag, seed = run_info(run)
    path = Path(results) / run / f'fold{fold}' / 'best.pt'
    ck = torch.load(path, map_location='cpu', weights_only=False)
    a = ck['args']
    assert int(a['fold']) == fold and int(a['seed']) == seed, (run, fold, a['fold'], a['seed'])
    assert a['split'] == SPLIT_FILE[tag], (run, a['split'])
    want = dict(size=896, seeds='pred', sem_branch=1, map_stats=1, substrate_stats=0, pool_region=0, conc_mode='el', phase_feat=0, amp=1,
                no_concept=0, fixed_disk=0.0, no_crystals=False, drop_key='drop_hull', phase_label='ref', no_radial=0, pool='gated', iters=2,
                no_global=int(group.startswith('noglobal')), detach_concepts=int(group == 'noglobal_detach'))
    bad = {k: (a.get(k), v) for k, v in want.items() if a.get(k) != v}
    assert not bad, f'{run} fold {fold}: unexpected settings (found, expected) {bad}'
    proto_file = WORK / a['proto'].format(fold=fold)
    ph = json.loads(proto_file.read_text())
    assert [n.split()[0] for n in ph['names']] == ['gypsum', 'halite', 'other'], ph['names']
    assert f'_fold{fold}' in proto_file.name and proto_file.name.startswith(tag), proto_file
    proto = np.log(np.array(ph['centroids_enrichment'], np.float32))
    model = E2EModel.from_args(a, proto, pretrained=False)
    model.load_state_dict(ck['state_dict'], strict=True)
    model.to(device).eval()
    assert model.seeds == 'pred' and model.scale == 2
    ystats = [torch.as_tensor(x).float().cpu() for x in ck['ystats']]
    # arguments of crystal_terms() for the matching rule and the reference phase labels
    targs = SimpleNamespace(grow_pw=a['grow_pw'], phase_label='ref', proto0=torch.tensor(proto), min_lbl_area=a['min_lbl_area'])
    return SimpleNamespace(run=run, group=group, tag=tag, seed=seed, fold=fold, model=model, args=a, ystats=ystats, targs=targs,
                           seg=segments(model), path=path, proto_file=proto_file, epoch=ck['epoch'], device=torch.device(device),
                           results=Path(results))
