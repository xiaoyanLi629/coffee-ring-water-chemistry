"""Frozen metrics of the revision (the protocol described in revision/README.md), shared by all scripts/rev/eval_*.py. CPU only.

Salt concentrations (mM) from the 7 predicted elements are exactly to_salts() of scripts/make_tables.py, compare_runs.py and
e2e_analysis.py (the numbers of the paper tables):
    NaHCO3 = (C + Na) / 2,  CaCl2 = (Ca + (Cl - 2*0.25) / 2) / 2,  MgSO4 = (S + Mg - 0.25) / 2        (MgCl2 fixed at 0.25 mM)
Per-salt R^2 and MAE are computed on these salt values. Two aggregations:
    fold   : R^2 / MAE per fold, averaged over folds (recipe split; protocol section 2.1)
    pooled : droplets of all folds concatenated, then R^2 / MAE (session splits: one held-out day has a single NaHCO3 level)
A group is a set of seed runs; a group value is the mean over seeds of the per-run metric.
"""
import csv
import functools
import hashlib
import json
import math
import os
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]            # revision/work (project root of all runs)
ELEMENTS = ['C', 'Ca', 'Cl', 'Mg', 'Na', 'O', 'S']
SALTS = ['NaHCO3', 'CaCl2', 'MgSO4']
COLS = SALTS + ELEMENTS                               # column order of Group.P / Group.Y: 3 salts, then 7 elements
MGCL2 = 0.25
N_FOLDS = 5
N_BOOT = 1000
BOOT_SEED = 0
PRIMARY_MODE = {'recipe': 'fold', 'session': 'pooled', 'sessiondev': 'pooled'}
DEV_DAYS = ['2021-08-15', '2021-08-16', '2021-08-19', '2021-08-23', '2021-08-24']
CLAIM_ZH = {'superior': '在该协议下精度优于基线。',
            'comparable': '精度与强基线相当，贡献在于可检查的中间输出和批次混杂分析。',
            'inferior': '如实报告略逊于基线，说明取舍。'}


class EvalError(RuntimeError):
    pass


def fail(msg):
    raise EvalError(msg)


# ---------------------------------------------------------------- basic metrics
def to_salts(y):
    """(N,7) element mM in ELEMENTS order -> (N,3) salt mM NaHCO3, CaCl2, MgSO4."""
    y = np.asarray(y, np.float64)
    return np.stack([(y[:, 0] + y[:, 4]) / 2, (y[:, 1] + (y[:, 2] - 2 * MGCL2) / 2) / 2, (y[:, 6] + y[:, 3] - MGCL2) / 2], 1)


def r2_runs(P, Y):
    """P (S,N,D) predictions of S runs, Y (N,D) truth -> (S,D) R^2; NaN where the truth is constant."""
    res = ((P - Y[None]) ** 2).sum(1)
    tot = ((Y - Y.mean(0)) ** 2).sum(0)
    ok = tot > 1e-9
    return np.where(ok[None], 1 - res / np.where(ok, tot, 1.0)[None], np.nan)


def mae_runs(P, Y):
    return np.abs(P - Y[None]).mean(1)


# ---------------------------------------------------------------- metadata and splits
def find_meta(path=None):
    cands = [path] if path else [Path(os.environ.get('COFFEE_DATASET_ROOT') or Path(os.environ.get('COFFEE_ROOT') or Path(__file__).resolve().parents[4]).parent / 'CoffeeRing_Crystallization_Dataset') / 'metadata/samples.csv']
    for c in cands:
        if c and Path(c).is_file():
            return Path(c)
    fail(f'metadata samples.csv not found (tried {[str(c) for c in cands]})')


class Meta:
    """samples.csv keyed by the sample id used in the prediction files, e.g. 'T1_S5_1_rep'."""

    def __init__(self, path=None):
        self.path = find_meta(path)
        self.rows = {}
        for r in csv.DictReader(open(self.path)):
            sid = f"T{int(r['table'])}_S{int(r['sample'])}_{int(r['replicate'])}_rep"
            if sid in self.rows: fail(f'duplicate droplet {sid} in {self.path}')
            self.rows[sid] = r

    def col(self, ids, name):
        return np.array([self.rows[str(i)][name] for i in ids])

    def salts(self, ids):
        return np.array([[float(self.rows[str(i)][f'{s}_mM']) for s in SALTS] for i in ids])


def recipe_of(ids):
    return np.array(['_'.join(str(s).split('_')[:2]) for s in ids])


def load_split_file(path):
    p = Path(path)
    if not p.is_absolute(): p = ROOT / p
    if not p.is_file(): fail(f'split file not found: {p}')
    d = json.loads(p.read_text())
    if len(d['folds']) != N_FOLDS: fail(f'{p}: expected {N_FOLDS} folds, found {len(d["folds"])}')
    return d


class Split:
    """Sample ids of every fold of a split file; keys (table, sample) are whole recipes, (table, sample, replicate) single droplets."""

    def __init__(self, tag, path, meta):
        self.tag, self.raw = tag, load_split_file(path)
        self.path = Path(path) if Path(path).is_absolute() else ROOT / path
        by_recipe = {}
        for sid, r in meta.rows.items():
            by_recipe.setdefault((int(r['table']), int(r['sample'])), []).append(sid)
        self.folds = []
        for k, f in enumerate(self.raw['folds']):
            out = {}
            for part in ('train', 'val', 'test'):
                ids = []
                for key in f[part]:
                    key = tuple(int(v) for v in key)
                    if len(key) == 2: ids += by_recipe[key]
                    else: ids.append(f'T{key[0]}_S{key[1]}_{key[2]}_rep')
                unknown = [i for i in ids if i not in meta.rows]
                if unknown: fail(f'{self.path} fold {k} {part}: droplets not in the metadata, e.g. {unknown[:3]}')
                if len(set(ids)) != len(ids): fail(f'{self.path} fold {k} {part}: duplicated droplets')
                out[part] = sorted(ids)
            for a, b in (('train', 'val'), ('train', 'test'), ('val', 'test')):
                both = set(recipe_of(out[a])) & set(recipe_of(out[b]))
                if both: fail(f'{self.path} fold {k}: recipes shared between {a} and {b}: {sorted(both)[:5]}')
            self.folds.append(out)


def check_dev_split(dev, session, meta):
    """Protocol section 2.2: folds of the session dev split evaluate on 15, 16, 19, 23 and 24 August; none of these droplets
    is ever a session5 test droplet. Returns a list of notes (non-fatal deviations)."""
    notes, days_seen = [], []
    session_test = set(i for f in session.folds for i in f['test'])
    session_days = set(meta.col(sorted(session_test), 'sem_date'))
    for k, f in enumerate(dev.folds):
        days = sorted(set(meta.col(f['test'], 'sem_date')))
        if len(days) != 1 or days[0] not in DEV_DAYS: fail(f'{dev.path} fold {k}: evaluation droplets are from {days}, expected one of {DEV_DAYS}')
        days_seen.append(days[0])
        if set(f['test']) & session_test or set(days) & session_days: fail(f'{dev.path} fold {k}: dev evaluation overlaps the formal session test set')
        all_day = [i for i, r in meta.rows.items() if r['sem_date'] == days[0]]
        if set(all_day) != set(f['test']): notes.append(f'dev fold {k}: evaluates {len(f["test"])} of the {len(all_day)} droplets of {days[0]}')
        if not f['val']: fail(f'{dev.path} fold {k}: empty validation set')
    if sorted(days_seen) != DEV_DAYS: fail(f'{dev.path}: evaluation days {days_seen} are not exactly {DEV_DAYS}')
    return notes


# ---------------------------------------------------------------- run discovery and prediction loading
def run_seed(name, prefix):
    m = re.fullmatch(re.escape(prefix) + r'(?:_s(\d+))?', name)
    return None if m is None else int(m.group(1) or 0)


@functools.lru_cache(maxsize=None)
def run_dirs(results):
    """names of the run directories, listed once per process (the results lie on slow shared storage)."""
    if not os.path.isdir(results): return ()
    with os.scandir(results) as it:
        return tuple(e.name for e in it if e.is_dir())


def discover(results, spec, fname, folds=range(N_FOLDS), marker='metrics.json'):
    """spec: a run-name prefix (seed runs prefix, prefix_s0, prefix_s1, ... are found) or an explicit list of run names.
    A run is complete when every requested fold has <fname> and the end-of-run marker file (only its existence is tested).
    Returns (complete [(seed, name)], incomplete [name])."""
    results = Path(results)
    if isinstance(spec, (list, tuple)):
        found = [(i, n) for i, n in enumerate(spec)]
    else:
        found = sorted((run_seed(n, spec), n) for n in run_dirs(str(results)) if run_seed(n, spec) is not None)
        if len(set(s for s, _ in found)) != len(found): fail(f'two runs with the same seed number for prefix {spec}: {[n for _, n in found]}')
    ok = lambda n: all((results / n / f'fold{f}' / fname).exists() and (marker is None or (results / n / f'fold{f}' / marker).exists()) for f in folds)
    return [(s, n) for s, n in found if ok(n)], [n for _, n in found if not ok(n)]


def run_entry(entry, results, part='test'):
    """A configured run entry -> (results directory, name prefix or list of run names, prediction file, completion marker).
    Besides a prefix or list, an entry may be {'runs': ..., 'results': dir, 'file': name, 'marker': name}, e.g. baselines of
    the first submission re-evaluated with test-time augmentation (results/cv5_tta, pred_test_tta.npz)."""
    if isinstance(entry, dict):
        res = (ROOT / entry['results']).resolve() if 'results' in entry else Path(results)
        other = part != 'test' and 'file' in entry
        return res, entry['runs'], f'pred_{part}.npz' if other else entry.get('file', f'pred_{part}.npz'), entry.get('marker', 'metrics.json')
    return Path(results), entry, f'pred_{part}.npz', 'metrics.json'


def pred_file(results, run, fold, fname):
    return Path(results) / run / f'fold{fold}' / fname


_PRED = {}                                           # path -> (ids, pred, target) of files that passed the droplet check


def load_pred(path, expected_ids, meta):
    """-> (ids sorted, pred (N,7), target (N,7)). The sample ids are read and checked first: a file whose droplets are not
    exactly the expected set of the split fold is rejected before its predictions are read."""
    def check(ids):
        if len(ids) != len(expected_ids) or set(ids) != set(expected_ids):
            fail(f'{path}: droplets differ from the split fold ({len(ids)} in file, {len(expected_ids)} expected, '
                 f'{len(set(ids) & set(expected_ids))} in common) - wrong split or wrong run')
    if str(path) in _PRED:
        check(_PRED[str(path)][0]); return _PRED[str(path)]
    if not Path(path).is_file(): fail(f'missing prediction file {path}')
    with np.load(path) as z:
        ids = np.array([str(i) for i in z['sample_ids']])
        check(ids)
        P = z['pred_point'] if 'pred_point' in z.files else z['pred']           # staged runs keep K samples in 'pred'
        T = z['target']
    o = np.argsort(ids)
    ids, P, T = ids[o], np.asarray(P, np.float64)[o], np.asarray(T, np.float64)[o]
    if P.shape != (len(ids), 7) or T.shape != P.shape: fail(f'{path}: unexpected shapes pred {P.shape} target {T.shape}')
    if not np.isfinite(P).all(): fail(f'{path}: non-finite predictions')
    if np.abs(to_salts(T) - meta.salts(ids)).max() > 1e-4: fail(f'{path}: targets disagree with the recipe concentrations')
    _PRED[str(path)] = (ids, P, T)
    return ids, P, T


class Group:
    """Predictions of S runs over folds: P[f] (S,N_f,10), Y[f] (N_f,10) with columns COLS, ids[f] sorted sample ids."""

    def __init__(self, name, ids, P, Y, runs):
        self.name, self.ids, self.P, self.Y, self.runs = name, ids, P, Y, runs

    @property
    def n_seeds(self):
        return self.P[0].shape[0]

    @staticmethod
    def build(name, preds, runs):
        """preds[s][f] = (ids, pred7, target7)."""
        ids, P, Y = [], [], []
        for f in range(len(preds[0])):
            i0, _, T0 = preds[0][f]
            for s in range(1, len(preds)):
                if not np.array_equal(preds[s][f][0], i0) or np.abs(preds[s][f][2] - T0).max() > 1e-6:
                    fail(f'{name}: runs {runs[0]} and {runs[s]} differ in droplets or targets on fold {f}')
            stack = np.stack([preds[s][f][1] for s in range(len(preds))])
            ids.append(i0)
            P.append(np.concatenate([np.stack([to_salts(p) for p in stack]), stack], -1))
            Y.append(np.concatenate([to_salts(T0), T0], -1))
        return Group(name, ids, P, Y, runs)

    def ensemble(self, name=None):
        """mean prediction of the seed runs, as one run."""
        return Group(name or self.name + ' (seed ensemble)', self.ids, [p.mean(0, keepdims=True) for p in self.P], self.Y, self.runs)

    def subset(self, keep):
        """restrict to the droplets in `keep` (folds that become empty are dropped)."""
        keep = set(keep); ids, P, Y = [], [], []
        for f in range(len(self.ids)):
            k = np.array([i in keep for i in self.ids[f]])
            if k.any(): ids.append(self.ids[f][k]); P.append(self.P[f][:, k]); Y.append(self.Y[f][k])
        return Group(self.name, ids, P, Y, self.runs)

    def pooled(self):
        """(ids, P (S,N,10), Y (N,10)) over all folds."""
        return np.concatenate(self.ids), np.concatenate(self.P, 1), np.concatenate(self.Y)


def load_group(name, results, runs, split, part, meta, fname=None, folds=range(N_FOLDS)):
    """runs: run names (one per seed); part: 'val' or 'test' of `split`; folds: which folds to load, in order."""
    fname = fname or f'pred_{part}.npz'
    if not runs: fail(f'{name}: no runs')
    preds = [[load_pred(pred_file(results, r, f, fname), split.folds[f][part], meta) for f in folds] for r in runs]
    return Group.build(name, preds, list(runs))


def check_same_droplets(groups):
    g0 = groups[0]
    for g in groups[1:]:
        if len(g.ids) != len(g0.ids) or any(not np.array_equal(a, b) for a, b in zip(g.ids, g0.ids)):
            fail(f'{g.name} and {g0.name} do not cover the same droplets fold by fold')
        if any(np.abs(a - b).max() > 1e-6 for a, b in zip(g.Y, g0.Y)): fail(f'{g.name} and {g0.name} have different targets')


# ---------------------------------------------------------------- metric bundle and bootstrap
def bundle(g, mode, idx=None):
    """-> (r2, mae), each (S,10); idx: per-fold index arrays (bootstrap resample)."""
    P = g.P if idx is None else [p[:, i] for p, i in zip(g.P, idx)]
    Y = g.Y if idx is None else [y[i] for y, i in zip(g.Y, idx)]
    if mode == 'pooled':
        P, Y = np.concatenate(P, 1), np.concatenate(Y)
        return r2_runs(P, Y), mae_runs(P, Y)
    if mode != 'fold': fail(f'unknown mode {mode}')
    return np.mean([r2_runs(p, y) for p, y in zip(P, Y)], 0), np.mean([mae_runs(p, y) for p, y in zip(P, Y)], 0)


METRICS = (['R2_mean3'] + [f'R2_{s}' for s in SALTS] + ['R2_CaMg'] + ['MAE_mean3'] + [f'MAE_{s}' for s in SALTS] + ['R2_el7', 'MAE_el7']
           + [f'R2_{e}' for e in ELEMENTS])
HIGHER_BETTER = {m: not m.startswith('MAE') for m in METRICS}


def named(r2, mae):
    """per-run metrics (S,10) -> dict metric -> (S,) array."""
    d = {'R2_mean3': r2[:, :3].mean(1)}
    d.update({f'R2_{s}': r2[:, j] for j, s in enumerate(SALTS)})
    d['R2_CaMg'] = r2[:, 1:3].mean(1)
    d['MAE_mean3'] = mae[:, :3].mean(1)
    d.update({f'MAE_{s}': mae[:, j] for j, s in enumerate(SALTS)})
    d['R2_el7'] = r2[:, 3:].mean(1); d['MAE_el7'] = mae[:, 3:].mean(1)
    d.update({f'R2_{e}': r2[:, 3 + j] for j, e in enumerate(ELEMENTS)})
    return d


def evaluate(g, mode):
    """-> dict(mean={metric: mean over seeds}, seeds={metric: [per seed]})."""
    d = named(*bundle(g, mode))
    return dict(n_seeds=g.n_seeds, runs=g.runs, mean={k: float(v.mean()) for k, v in d.items()}, seeds={k: [float(x) for x in v] for k, v in d.items()})


def recipe_resamples(ids, n_boot=N_BOOT, seed=BOOT_SEED):
    """Recipe bootstrap: within every fold, recipes are drawn with replacement (all test droplets of a drawn recipe come along);
    same procedure and random stream as scripts/compare_runs.py. ids: per-fold sample ids -> list of per-fold index arrays."""
    rng = np.random.default_rng(seed)
    recs = [recipe_of(i) for i in ids]; ur = [np.unique(r) for r in recs]
    where = [{u: np.flatnonzero(recs[f] == u) for u in ur[f]} for f in range(len(ids))]
    return [[np.concatenate([where[f][u] for u in rng.choice(ur[f], len(ur[f]))]) for f in range(len(ids))] for _ in range(n_boot)]


def boot_values(g, mode, resamples):
    """-> dict metric -> (B,) values of the group (mean over seeds) on every resample."""
    out = {k: np.empty(len(resamples)) for k in METRICS}
    for b, idx in enumerate(resamples):
        for k, v in named(*bundle(g, mode, idx)).items():
            out[k][b] = v.mean()
    return out


def ci_of(values, level=95.0):
    v = np.asarray(values, float); fin = v[np.isfinite(v)]
    if not len(fin): return [float('nan'), float('nan')], len(v)
    lo, hi = np.percentile(fin, [(100 - level) / 2, 100 - (100 - level) / 2])
    return [float(lo), float(hi)], int(len(v) - len(fin))


def difference(a_eval, a_boot, b_eval, b_boot, metric):
    """a - b with the percentile 95% interval of the paired recipe bootstrap."""
    d = a_eval['mean'][metric] - b_eval['mean'][metric]
    ci, bad = ci_of(a_boot[metric] - b_boot[metric])
    return dict(delta=float(d), ci95=ci, n_nonfinite=bad)


def claim_of(ci95):
    lo, hi = ci95
    if not (math.isfinite(lo) and math.isfinite(hi)): fail('confidence interval is not finite')
    return 'superior' if lo > 0 else 'inferior' if hi < 0 else 'comparable'


# ---------------------------------------------------------------- output helpers
def clean(x):
    """JSON-safe copy (NaN / inf -> None, numpy scalars -> python)."""
    if isinstance(x, dict): return {str(k): clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)): return [clean(v) for v in x]
    if isinstance(x, np.ndarray): return clean(x.tolist())
    if isinstance(x, (np.integer,)): return int(x)
    if isinstance(x, (np.bool_,)): return bool(x)
    if isinstance(x, (float, np.floating)): return float(x) if math.isfinite(x) else None
    if isinstance(x, Path): return str(x)
    return x


def write_json(path, obj):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(str(path) + '.tmp'); tmp.write_text(json.dumps(clean(obj), indent=1, ensure_ascii=False)); os.replace(tmp, path)


def fmt(x, d=3, sign=False):
    if x is None or (isinstance(x, (float, np.floating)) and not math.isfinite(x)): return '--'
    return f'{x:+.{d}f}' if sign else f'{x:.{d}f}'


def fmt_ci(d, k=3):
    return '--' if d is None else f"{fmt(d['delta'], k, True)} [{fmt(d['ci95'][0], k, True)}, {fmt(d['ci95'][1], k, True)}]"


def md_table(header, rows):
    out = ['| ' + ' | '.join(header) + ' |', '|' + '---|' * len(header)]
    return '\n'.join(out + ['| ' + ' | '.join(str(c) for c in r) + ' |' for r in rows]) + '\n'


def write_csv(path, header, rows):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w', newline='') as f:
        w = csv.writer(f); w.writerow(header); w.writerows(rows)


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def require_lock(out, selection, preset, allow_provisional):
    """Formal test results are computed only after eval_select.py has locked the model (protocol section 3); --preset old
    (the published runs of the first submission) is exempt. -> list of reasons that make the results provisional."""
    if preset == 'old': return []
    p = Path(selection) if selection else Path(out) / 'selection.json'
    if not p.is_absolute(): p = ROOT / p
    if p.is_file() and json.loads(p.read_text()).get('status') == 'final': return []
    if allow_provisional: return [f'no locked selection at {p}']
    fail(f'no locked selection at {p}; formal test results are computed only after eval_select.py has locked the model')


def protocol_info():
    p, h = ROOT.parent / 'PROTOCOL.md', ROOT.parent / 'PROTOCOL.sha256'
    if not p.is_file(): return dict(path=str(p), found=False)      # the public copy: withheld during peer review
    # PROTOCOL.sha256: one line per frozen version (amendments are appended); the last one is the version in force
    rec = [l.split()[0] for l in h.read_text().splitlines() if l.strip() and not l.startswith('#')] if h.is_file() else []
    now = sha256(p)
    return dict(path=str(p), found=True, sha256=now, recorded_sha256=rec, matches_last_recorded=bool(rec) and now == rec[-1])


# ---------------------------------------------------------------- read guard (used by eval_select.py)
GUARDED_NAMES = re.compile(r'^(pred_.*\.(npz|pt)|metrics.*\.json|train\.log|stdout.*|orig_.*|best\.pt)$')


def install_read_guard(allowed_files, guarded_roots, opened=None):
    """From now on this process may open, of all result files, only `allowed_files`: any other prediction, metric, log or
    checkpoint file, and any file below `guarded_roots`, raises PermissionError (audit hook; cannot be removed)."""
    allowed = {os.path.realpath(str(f)) for f in allowed_files}
    roots = [os.path.realpath(str(r)) + os.sep for r in guarded_roots]

    def hook(event, args):
        if event != 'open' or not args or not isinstance(args[0], (str, bytes, os.PathLike)):
            return
        raw = os.fsdecode(args[0]); real = os.path.realpath(raw)
        if real in allowed:
            if opened is not None: opened.add(real)
            return
        if GUARDED_NAMES.match(os.path.basename(raw)) or GUARDED_NAMES.match(os.path.basename(real)) or any(real.startswith(r) for r in roots):
            raise PermissionError(f'eval read guard: reading {raw} is not allowed here')
    sys.addaudithook(hook)
    return hook
