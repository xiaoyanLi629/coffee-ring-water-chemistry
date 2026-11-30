#!/usr/bin/env python
"""8-fold test-time augmentation of the two reference models of the first submission (the protocol described in revision/README.md, 14th revision,
section 2). Inference only, nothing is trained.

  reader : ../../results/cv5/step3_oracle_maps/fold{k}  (reads the true, unregistered 224 px EDS maps; 1 seed)
  staged : stage 1 ../../results/cv5/unet_pc448_reg/fold{k}/best.pt (SEM 448 -> 7 maps), stage 2
           ../../results/cv5/step3_unet_pc448_reg{,_s1,_s2}/fold{k}/best.pt (SEM 224 + stage-1 maps -> 7 mM)
Split cv5_seed2026.json only (the reference models have no day-held-out version). float32, as the original scripts.
Precision: "float32" in the original GPU runs means PyTorch defaults, i.e. TF32 cuDNN convolutions on the GPU; a CPU run is
true float32. Emulating the TF32 rounding on validation folds 0 and 1 changes the predictions by 0.0005-0.0006 (reader) and
0.003-0.005 (staged) training SDs on average, at most 0.035, well inside the reproduction tolerance below. --device cuda keeps
the PyTorch defaults.
reader: the whole 14-channel tensor (7 EDS maps + 7 zero channels) goes through the 8 transforms of src/baselines/tta.py and
the mM outputs are averaged. staged: SEM at 448 and at 224 (each resized from the original frame) get the same transform; for
every transform stage 1 is run again (clip to 0..1, average-pool to 224, times 255, round, divide by 255, append 7 zero
channels), then stage 2, and the mM outputs are averaged. Stage 1 is identical for the 3 staged seeds, so it runs once per fold.

Checks, all done before anything of a fold is written; any failure stops the run (protocol 0.3 item 5):
  * the identity prediction reproduces the stored pred_point of the first submission: mean |difference| <= 0.02 and
    maximum <= 0.5, each element in units of its training-fold standard deviation (ddof 1, as the training scripts);
  * if the stage-1 map cache is readable, the identity stage-1 maps differ from maps_{part}.npz by at most 0.5/255 on average.

Writes <dst>/{run}/fold{k}/pred_test_tta.npz (pred = augmentation mean, pred_identity, target, sample_ids) and, last,
metrics_tta.json (a fold that has it is skipped). Default dst: results/cv5_tta.

usage (cwd = revision/work):
  formal   : OMP_NUM_THREADS=16 python scripts/rev_extra/tta_reference.py --device cpu
  self-test: OMP_NUM_THREADS=16 python scripts/rev_extra/tta_reference.py --selftest --folds 0
The self-test uses validation folds only (no validation predictions of these models are stored, so the identity predictions
are compared with the validation metrics saved in each checkpoint), adds a synthetic check of the augmentation average and
writes only below revision/cache/_selftest_extra/.
"""
import argparse
import datetime
import json
import os
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True                                          # nothing is written into src/ or scripts/rev/
os.environ['COFFEE_PRECACHE'] = '/nonexistent/coffee_ring_precache'     # never read or write the shared image cache
os.environ.setdefault('NO_ALBUMENTATIONS_UPDATE', '1')

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]                              # revision/work
SELFTEST = (ROOT.parent / 'cache/_selftest_extra').resolve()            # revision/cache/_selftest_extra
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'scripts/rev'))
from data.constants import ELEMENTS  # noqa: E402
from data.dataset import CoffeeRingDataset, collate  # noqa: E402
from data.splits import load_split  # noqa: E402
from baselines.tta import DIHEDRAL, dihedral  # noqa: E402
from baselines.models.unet_baseline import UNetBaseline  # noqa: E402
from cbm.model import ConceptRegressor  # noqa: E402
from utils.unified_metrics import step3_metrics  # noqa: E402
from eval_common import SALTS, mae_runs, r2_runs, sha256, to_salts, write_json  # noqa: E402

READER = 'step3_oracle_maps'
STAGED = ['step3_unet_pc448_reg', 'step3_unet_pc448_reg_s1', 'step3_unet_pc448_reg_s2']
STAGE1 = 'unet_pc448_reg'
SPLIT = 'data/splits/cv5_seed2026.json'


class Stop(RuntimeError):
    pass


def check(cond, msg):
    if not cond:
        raise Stop(msg)


def inside(p, d):
    return Path(p).resolve().is_relative_to(Path(d).resolve())


def atomic_npz(path, **arrays):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f'{path.stem}.{os.getpid()}.tmp.npz')
    np.savez(tmp, **arrays)
    os.replace(tmp, path)


def hard_class(P):
    """USGS hardness class of (N,7) element mM, definition A7 of scripts/e2e_analysis.py: 100.09 * (Ca + Mg) mg/L CaCO3."""
    return np.digitize(100.09 * (P[:, 1] + P[:, 3]), [60, 120, 180])


def fold_metrics(P, T):
    P, T = np.asarray(P, np.float64), np.asarray(T, np.float64)
    s, t = to_salts(P), to_salts(T)
    r, m, re = r2_runs(s[None], t)[0], mae_runs(s[None], t)[0], r2_runs(P[None], T)[0]
    return dict(R2_salt={n: float(r[j]) for j, n in enumerate(SALTS)}, MAE_salt={n: float(m[j]) for j, n in enumerate(SALTS)},
                R2_el7=float(re.mean()), hardness_acc=float((hard_class(P) == hard_class(T)).mean()))


# ---------------------------------------------------------------- data
def load_inputs(keys, size, args):
    """SEM, EDS (unregistered, as ConceptDataset of the original runs), concentrations and ids of one set at one size."""
    ds = CoffeeRingDataset(args.root, keys, (size, size), augment=False)
    dl = DataLoader(ds, batch_size=args.batch, shuffle=False, num_workers=args.workers, collate_fn=collate)
    sem, eds, conc, ids = [], [], [], []
    for i, b in enumerate(dl):
        sem.append(b['sem']); conc.append(b['conc']); ids += b['sample_id']
        if size == 224: eds.append(b['eds'])
        if args.limit and len(ids) >= args.limit: break
    n = args.limit or len(ids)
    return dict(sem=torch.cat(sem)[:n], eds=torch.cat(eds)[:n] if eds else None, conc=torch.cat(conc)[:n], ids=ids[:n])


def train_sd(args, keys):
    """training-fold standard deviation of the 7 concentrations (from the recipe table; no image is read)."""
    ds = CoffeeRingDataset(args.root, keys, (224, 224), augment=False)
    return torch.tensor(np.array([s['conc'] for s in ds.samples]), dtype=torch.float32).std(0).numpy()


# ---------------------------------------------------------------- models
def load_ck(path):
    check(path.is_file(), f'missing checkpoint {path}')
    return torch.load(path, map_location='cpu', weights_only=False)


def load_regressor(path, run, fold, dev):
    ck = load_ck(path)
    a = ck['args']
    mode = 'oracle_maps' if run == READER else 'unet'
    check(ck['mode'] == mode and a['fold'] == fold and Path(a['split']).name == Path(SPLIT).name, f'{path}: unexpected mode / fold / split')
    check(a['image_size'] == 224 and not a.get('phase_stats') and not a.get('phase_maps'), f'{path}: unexpected arguments')
    check(bool(ck['use_sem']) == (run != READER) and ck['concept_channels'] == 14, f'{path}: unexpected model layout')
    if run != READER:
        check(Path(a['maps_dir']).parts[-2:] == (STAGE1, f'fold{fold}'), f'{path}: stage-2 model was trained on other maps: {a["maps_dir"]}')
    model = ConceptRegressor(use_sem=ck['use_sem'], concept_channels=14, pretrained=False)
    model.load_state_dict(ck['state_dict'], strict=True)
    return model.to(dev).eval(), ck


def load_stage1(path, fold, dev):
    ck = load_ck(path)
    a = ck['args']
    check(a['fold'] == fold and Path(a['split']).name == Path(SPLIT).name and a['image_size'] == 448 and a['eval_down'] == 224,
          f'{path}: unexpected stage-1 arguments')
    net = UNetBaseline(pretrained=False, encoder=a['encoder'], in_channels=3)
    net.load_state_dict(ck['state_dict'], strict=True)
    return net.to(dev).eval(), ck


@torch.no_grad()
def stage1_maps(net, x448, dev, batch):
    """(N,3,448,448) -> (N,7,224,224) uint8, exactly as Step2Runner.predict_loader / cache_maps of src/flow/train_step2.py."""
    out = []
    for i in range(0, len(x448), batch):
        m = F.avg_pool2d(net(x448[i:i + batch].to(dev))['element_maps'].clamp(0, 1), 2)
        out.append((m.cpu() * 255).round().clamp(max=255).to(torch.uint8))
    return torch.cat(out)


@torch.no_grad()
def regress(model, sem, concept, dev, batch):
    out = []
    for i in range(0, len(concept), batch):
        s = None if sem is None else sem[i:i + batch].to(dev)
        out.append(model(s, concept[i:i + batch].to(dev)).float().cpu())
    return torch.cat(out)


def with_zero_std(maps):
    """7 map channels -> 14-channel concept tensor (the std channels are zero for these deterministic sources)."""
    return torch.cat([maps, torch.zeros_like(maps)], 1)


def reader_all(model, concept14, dev, batch):
    """-> (8,N,7) mM, one prediction per transform of the whole 14-channel tensor (identity first)."""
    return torch.stack([regress(model, None, dihedral(concept14, k, fl), dev, batch) for k, fl in DIHEDRAL])


def staged_maps_all(net, sem448, dev, batch):
    return [stage1_maps(net, dihedral(sem448, k, fl), dev, batch) for k, fl in DIHEDRAL]


def staged_all(model, sem224, maps_all, dev, batch):
    return torch.stack([regress(model, dihedral(sem224, k, fl), with_zero_std(maps_all[t].float() / 255.0), dev, batch)
                        for t, (k, fl) in enumerate(DIHEDRAL)])


# ---------------------------------------------------------------- checks
def check_cache(args, fold, part, ids, maps0):
    """identity stage-1 maps against the maps the stage-2 models were trained and evaluated on (if the cache is readable)."""
    f = Path(args.cache_dir) / STAGE1 / f'fold{fold}' / f'maps_{part}.npz'
    if not f.is_file() or not os.access(f, os.R_OK):
        return dict(checked=False, path=str(f), reason='cache not readable')
    z = np.load(f)
    where = {str(s): i for i, s in enumerate(z['sample_ids'])}
    check(all(s in where for s in ids) and (args.limit or len(where) == len(ids)), f'{f}: droplets differ from the {part} set of fold {fold}')
    cached = z['samples'][[where[s] for s in ids], 0]
    d = np.abs(maps0.numpy().astype(np.int16) - cached.astype(np.int16))
    rep = dict(checked=True, path=str(f), mean_abs_diff_255=float(d.mean()), max_abs_diff_255=int(d.max()),
               share_of_equal_pixels=float((d == 0).mean()), tol_mean_255=0.5)
    rep['pass'] = bool(rep['mean_abs_diff_255'] <= 0.5)
    check(rep['pass'], f'stage-1 identity maps of fold {fold} differ from the cache: {rep}')
    return rep


def check_old_test(args, run, fold, data, plain, sd):
    f = args.src / run / f'fold{fold}' / 'pred_test.npz'
    z = np.load(f)
    where = {str(s): i for i, s in enumerate(z['sample_ids'])}
    check(set(where) == set(data['ids']), f'{f}: droplets differ from the test fold')
    o = [where[s] for s in data['ids']]
    check(np.allclose(z['target'][o], data['conc'].numpy(), atol=1e-5), f'{f}: targets differ')
    d = np.abs(plain - z['pred_point'][o]) / sd[None]
    rep = dict(reference='stored pred_point of the first submission', source=str(f), mean_abs_diff_std=float(d.mean()),
               max_abs_diff_std=float(d.max()), max_abs_diff_mM=float(np.abs(plain - z['pred_point'][o]).max()),
               tol_mean=args.tol_mean, tol_max=args.tol_max)
    rep['pass'] = bool(rep['mean_abs_diff_std'] <= args.tol_mean and rep['max_abs_diff_std'] <= args.tol_max)
    return rep


def check_stored_val(args, ck, data, plain):
    """self-test: the checkpoint stores the validation MSE and metrics of the very epoch that was saved."""
    if args.limit:
        return dict(reference='none (--limit: stored validation metrics need the whole fold)', **{'pass': True})
    T = data['conc'].numpy()
    mse = float(((plain - T) ** 2).mean())
    now, old = step3_metrics(plain, T), ck['val']
    dr = max(abs(now[f'{e}_r2'] - old[f'{e}_r2']) for e in ELEMENTS)
    dm = max(abs(now[f'{e}_mae'] - old[f'{e}_mae']) for e in ELEMENTS)
    rel = abs(mse - ck['val_mse']) / ck['val_mse']
    rep = dict(reference='validation metrics stored in the checkpoint', val_mse=mse, val_mse_stored=float(ck['val_mse']),
               rel_diff_val_mse=float(rel), max_abs_diff_element_R2=float(dr), max_abs_diff_element_MAE_mM=float(dm),
               tol_rel_val_mse=0.01, tol_R2=0.01, tol_MAE_mM=0.005)
    # the original GPU runs used cuDNN's default TF32 convolutions; against full float32 this alone moves the staged model's
    # validation MSE by up to about 0.3 % (self-test diagnostic of 2026-11-29), hence these self-test tolerances
    rep['pass'] = bool(rel <= 0.01 and dr <= 0.01 and dm <= 0.005)
    return rep


def synthetic_check(args, dev):
    """averaging over the 8 transforms has to give the same output for every transformed copy of the input."""
    g = torch.Generator().manual_seed(0)
    out = {}
    m, _ = load_regressor(args.src / READER / 'fold0/best.pt', READER, 0, dev)
    c = with_zero_std(torch.rand(2, 7, 224, 224, generator=g))
    base = reader_all(m, c, dev, 2).mean(0)
    out['reader_max_diff_mM'] = max(float((reader_all(m, dihedral(c, k, fl), dev, 2).mean(0) - base).abs().max()) for k, fl in DIHEDRAL[1:])
    out['reader_identity_spread_mM'] = float((reader_all(m, c, dev, 2)[1:] - reader_all(m, c, dev, 2)[:1]).abs().max())
    net, _ = load_stage1(args.src / STAGE1 / 'fold0/best.pt', 0, dev)
    s2, _ = load_regressor(args.src / STAGED[0] / 'fold0/best.pt', STAGED[0], 0, dev)
    x448, x224 = torch.randn(1, 3, 448, 448, generator=g), torch.randn(1, 3, 224, 224, generator=g)
    base = staged_all(s2, x224, staged_maps_all(net, x448, dev, 1), dev, 1).mean(0)
    diffs = []
    for k, fl in (DIHEDRAL[1], DIHEDRAL[2], DIHEDRAL[7]):
        diffs.append(float((staged_all(s2, dihedral(x224, k, fl), staged_maps_all(net, dihedral(x448, k, fl), dev, 1), dev, 1).mean(0) - base).abs().max()))
    out['staged_max_diff_mM'] = max(diffs)
    out['pass'] = bool(out['reader_max_diff_mM'] < 1e-4 and out['staged_max_diff_mM'] < 1e-4)   # rot90 / flip are exact permutations
    return out


# ---------------------------------------------------------------- one fold
def run_fold(args, fold, dev):
    part = args.part
    suffix = '' if part == 'test' else f'{part}_'
    marker = lambda r: args.dst / r / f'fold{fold}' / f'metrics_{suffix}tta.json'
    todo = []
    for r in args.runs:
        if marker(r).is_file() and not args.overwrite:
            old = json.loads(marker(r).read_text())
            check(old['checkpoint_sha256'] == sha256(args.src / r / f'fold{fold}/best.pt'), f'{marker(r)} was made from another checkpoint')
            print(f'fold {fold} {r}: finished, skipped', flush=True)
        else:
            todo.append(r)
    if not todo:
        return []
    t0 = time.time()
    tr_k, va_k, te_k = load_split(ROOT / SPLIT, fold)
    keys = {'val': va_k, 'test': te_k}[part]
    d224 = load_inputs(keys, 224, args)
    sd = train_sd(args, tr_k)
    staged_todo = [r for r in todo if r in STAGED]
    maps_all, cache_rep, s1ck = None, None, None
    if staged_todo:
        d448 = load_inputs(keys, 448, args)
        check(d448['ids'] == d224['ids'], 'the 448 and 224 datasets list different droplets')
        net, s1ck = load_stage1(args.src / STAGE1 / f'fold{fold}/best.pt', fold, dev)
        maps_all = staged_maps_all(net, d448['sem'], dev, args.batch)
        cache_rep = check_cache(args, fold, part, d224['ids'], maps_all[0])
        del net, d448
        print(f'fold {fold} stage 1 done, cache check {cache_rep}', flush=True)
    results, done = {}, []
    for r in todo:
        path = args.src / r / f'fold{fold}/best.pt'
        model, ck = load_regressor(path, r, fold, dev)
        if r == READER:
            allp = reader_all(model, with_zero_std(d224['eds']), dev, args.batch)
        else:
            allp = staged_all(model, d224['sem'], maps_all, dev, args.batch)
        plain, avg = allp[0].numpy(), allp.mean(0).numpy()
        rep = check_old_test(args, r, fold, d224, plain, sd) if part == 'test' else check_stored_val(args, ck, d224, plain)
        if not rep['pass']:
            msg = f'fold {fold} {r}: the identity prediction does not reproduce the stored result: {rep}'
            check(args.selftest and args.allow_repro_fail, msg)
            print('WARNING ' + msg, flush=True)
        results[r] = (plain, avg, rep, ck, path)
    for r, (plain, avg, rep, ck, path) in results.items():          # written only after every run of the fold passed its checks
        out = args.dst / r / f'fold{fold}'
        T, ids = d224['conc'].numpy(), np.array(d224['ids'])
        atomic_npz(out / f'pred_{part}_tta.npz', pred=avg, pred_identity=plain, target=T, sample_ids=ids)
        if part != 'test':                                           # the "before augmentation" file of the self-test
            atomic_npz(out / f'pred_{part}.npz', pred=plain, target=T, sample_ids=ids)
        m = dict(run=r, kind='reader' if r == READER else 'staged', fold=fold, part=part, split=SPLIT, n=len(ids), limit=args.limit,
                 tta=len(DIHEDRAL), precision='float32', epoch=int(ck['epoch']), reproduction=rep, tta_metrics=fold_metrics(avg, T),
                 identity_metrics=fold_metrics(plain, T), train_sd_mM=sd.tolist(), checkpoint=str(path), checkpoint_sha256=sha256(path),
                 stage1_checkpoint=None if r == READER else str(args.src / STAGE1 / f'fold{fold}/best.pt'),
                 stage1_checkpoint_sha256=None if r == READER else sha256(args.src / STAGE1 / f'fold{fold}/best.pt'),
                 stage1_cache_check=None if r == READER else cache_rep, device=str(dev), torch=torch.__version__,
                 script_sha256=sha256(__file__), created=datetime.datetime.now().astimezone().isoformat(timespec='seconds'))
        write_json(marker(r), m)                                     # written last: marks the run-fold as finished
        done.append(m)
        s = m['tta_metrics']['R2_salt']
        print(f"fold {fold} {r}: n={len(ids)} reproduction pass={rep['pass']} {{" +
              ', '.join(f'{k}={v:.2e}' for k, v in rep.items() if isinstance(v, float)) + '}' +
              (f" | {part} R2 identity {' '.join(f'{v:.3f}' for v in m['identity_metrics']['R2_salt'].values())}"
               f" tta {' '.join(f'{v:.3f}' for v in s.values())}"), flush=True)
    print(f'fold {fold} finished in {time.time() - t0:.0f}s', flush=True)
    return done


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--src', default='../../results/cv5', help='results of the first submission (read only)')
    ap.add_argument('--dst', default=None, help='default results/cv5_tta (self-test: revision/cache/_selftest_extra/cv5_tta_val)')
    ap.add_argument('--root', default='data'); ap.add_argument('--cache_dir', default=str(Path(os.environ.get('COFFEE_CACHE') or Path(os.environ.get('COFFEE_ROOT') or Path(__file__).resolve().parents[4]) / 'cache')))
    ap.add_argument('--runs', nargs='+', default=[READER] + STAGED, choices=[READER] + STAGED)
    ap.add_argument('--folds', type=int, nargs='+', default=[0, 1, 2, 3, 4])
    ap.add_argument('--batch', type=int, default=16); ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--device', default='cpu'); ap.add_argument('--threads', type=int, default=16)
    ap.add_argument('--tol_mean', type=float, default=0.02); ap.add_argument('--tol_max', type=float, default=0.5)
    ap.add_argument('--overwrite', type=int, default=0)
    ap.add_argument('--selftest', action='store_true', help='validation folds only, output below revision/cache/_selftest_extra')
    ap.add_argument('--limit', type=int, default=0, help='self-test only: first N droplets of each fold')
    ap.add_argument('--allow_repro_fail', action='store_true', help='self-test only: warn instead of stopping')
    args = ap.parse_args()
    args.part = 'val' if args.selftest else 'test'
    if (args.tol_mean, args.tol_max) != (0.02, 0.5) and not args.selftest:
        ap.error('the tolerance of protocol 0.3 item 5 may only be changed after a protocol revision')
    if (args.limit or args.allow_repro_fail) and not args.selftest:
        ap.error('--limit and --allow_repro_fail are self-test options')
    args.src = (ROOT / args.src).resolve()
    args.dst = (ROOT / args.dst).resolve() if args.dst else (SELFTEST / 'cv5_tta_val' if args.selftest else ROOT / 'results/cv5_tta')
    args.root = str(ROOT / args.root) if not os.path.isabs(args.root) else args.root
    if args.selftest and not inside(args.dst, SELFTEST):
        ap.error(f'self-test output must lie below {SELFTEST}')
    if not args.selftest and not (inside(args.dst, ROOT / 'results/cv5_tta')):
        ap.error(f'formal output must lie below {ROOT / "results/cv5_tta"}')
    torch.set_num_threads(min(args.threads, 16) if args.device == 'cpu' else 4)
    dev = torch.device(args.device)
    print(f'tta_reference: part={args.part} device={dev} src={args.src} dst={args.dst} runs={args.runs} folds={args.folds}', flush=True)
    if args.selftest:
        syn = synthetic_check(args, dev)
        write_json(args.dst / 'synthetic_check.json', syn)
        print(f'synthetic check {syn}', flush=True)
        check(syn['pass'], 'synthetic augmentation check failed')
    for k in args.folds:
        run_fold(args, k, dev)
    print('tta_reference done', flush=True)


if __name__ == '__main__':
    try:
        main()
    except Stop as e:
        print(f'STOP: {e}', file=sys.stderr, flush=True); sys.exit(1)
