#!/usr/bin/env python
"""Test-time interventions and swaps (protocol, 14th amendment, section 1): inference over all runs and folds.

usage (cwd = revision/work):
  python scripts/rev_extra/iv_run.py --part test --shard 0/1 --device cuda            # formal, after the freeze record
  OMP_NUM_THREADS=16 python scripts/rev_extra/iv_run.py --part val --device cpu --runs main_recipe_s0 --folds 0 \
      --donors ../cache/_selftest_extra/iv/donors --out ../cache/_selftest_extra/iv/run --ids_file ids.txt   # self-test

Per run and fold (every fold's model sees only the droplets of its own part; donors come from the same part):
  main_recipe_s0-4          all node conditions, head-input swaps (R10, ST4, SR); X-M aligned for seeds 0-2 (R5, ST4, SR),
                            X-M unaligned for seed 0 (R5); maps224
  main_session_s0-4         head-input swaps (R10, SR); X-M aligned for seeds 0-2 (R5, SR)
  abl_noglobal[_detach]_s0-2  H, REF_ALL, CTL_ALL; single-segment swaps and full swap (R10, ST4, SR)

Output <out>/<run>/fold<k>/: heads.npz, node.npz, swap.npz, identity.npz, repro.json, maps224.npz (main_recipe), done.json.
The eight dihedral transforms are computed one after the other and stored in parts/t<k>.npz, so an interrupted fold
continues where it stopped. Before the final files are written, the unmodified prediction (mean over the 8 transforms)
has to reproduce the stored pred_<part>.npz (per element in training-set SDs: fold mean <= 0.02, largest <= 0.5) and the
identity-frame droplet IoU has to agree with metrics.json within 0.002 (whole folds only). A failure stops the program.
"""
import argparse
import csv
import json
import os
import shutil
import sys
import time
from pathlib import Path
from types import SimpleNamespace

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
from iv_common import (ALL_RUNS, DIHEDRAL, N_T, OUT_EXTRA, RESULTS, RUN_GROUPS, WORK, check_out_dir, fold_ids, load_droplets,  # noqa: E402
                       load_run, parse_sid, read_ids_file, run_info, save_json, save_npz, sha256_file, tf, tf_inv)
import numpy as np                                                       # noqa: E402
import torch                                                             # noqa: E402
import torch.nn.functional as F                                          # noqa: E402
from iv_model import (COMBINED, HEAD_MAIN, HEAD_NOGLOBAL, NODE_ALL, RefMatch, Runner, align_maps, droplet_geom, forward_net,  # noqa: E402
                      head_forward, identity_outputs, node_conditions, pack, random_seed_map, ref_seed_map, sem_vector,
                      stats_forward, swap_segments)

TOL_MEAN, TOL_MAX = 0.02, 0.5                # protocol 0.3.5 (as tta_existing.py); loosening needs a protocol amendment first
TOL_IOU = 0.002
TOL_FULL_SWAP = 1e-4
SEED_RANDOM = 20261129
INFO_KEYS = ('n_seeds', 'matched', 'labelled', 'zero_fallback', 'ctl_seeds')
ID_VAR = ('ids', 'pi', 'r', 'area', 'att', 'mu', 'comp_pred')            # one entry per crystal
ID_FIX = ('seeds', 'region_half', 'region_argmax', 'droplet', 'n_crystals', 'drop_iou', 'drop_area', 'phase_frac', 'prof_pred', 'prof_ref')


def run_plan(run):
    group, tag, seed = run_info(run)
    noglobal = group.startswith('noglobal')
    main = group.startswith('main')
    return dict(group=group, tag=tag, seed=seed,
                node=NODE_ALL[1:] if group == 'main_recipe' else (list(COMBINED) if noglobal else []),
                head=HEAD_NOGLOBAL if noglobal else HEAD_MAIN,
                xm=(['R5', 'ST4', 'SR'] if tag == 'recipe' else ['R5', 'SR']) if main and seed <= 2 else [],
                xm_unaligned=['R5'] if run == 'main_recipe_s0' else [],
                maps224=group == 'main_recipe')


def in_sets(pair, sets):
    _, _, name, order = pair
    return name in sets or ('R5' in sets and name == 'R10' and order < 5)


def read_pairs(donors, tag, fold, part, ids, subset):
    """donor rows of one fold -> [(recipient index, donor index, set, order)] and the sha256 of the table."""
    path = Path(donors) / f'donors_{tag}.csv'
    summary = json.loads((Path(donors) / 'donors_summary.json').read_text())
    sha = sha256_file(path)
    assert summary['part'] == part and summary['splits'][tag]['sha256'] == sha, f'{path}: not the table recorded in donors_summary.json for part {part}'
    with open(path, newline='') as f:
        rows = [r for r in csv.DictReader(f) if int(r['fold']) == fold]
    assert rows and all(r['part'] == part and r['split'] == tag for r in rows), f'{path}: no rows or wrong part for fold {fold}'
    pos = {s: i for i, s in enumerate(ids)}
    if not subset:
        assert {r['recipient'] for r in rows} == set(ids), f'{path} fold {fold}: recipients differ from the droplets of the fold'
        assert all(r['donor'] in pos for r in rows), f'{path} fold {fold}: donor outside the fold'
    if part == 'test':
        n = lambda s: np.bincount([pos[r['recipient']] for r in rows if r['set'] == s], minlength=len(ids))
        assert (n('R10') == 10).all() and (tag != 'recipe' or (n('ST4') == 4).all())
    pairs = [(pos[r['recipient']], pos[r['donor']], r['set'], int(r['order'])) for r in rows if r['recipient'] in pos and r['donor'] in pos]
    return pairs, sha


# ---------------------------------------------------------------- one transform
def compute_part(M, runner, drops, t, plan, pairs, rand, cache_dev, log):
    dev, model = M.device, M.model
    N, P, C = len(drops), len(pairs), len(NODE_ALL)
    D = M.seg[list(M.seg)[-1]][1]
    node_pred = np.full((C, N, 7), np.nan, np.float32)
    info = {k: np.full((C, N), -1, np.int32) for k in INFO_KEYS}
    z = np.zeros((N, D), np.float32); stat = np.zeros((N, 29), np.float32); geom = np.zeros((N, 3), np.float64); nseed = np.zeros(N, np.int32)
    need_cache = bool(plan['xm'] or plan['xm_unaligned'])
    cache = [None] * N
    maps224 = np.zeros((N, 7, 224, 224), np.float16) if plan['maps224'] else None
    identity = []
    t0 = time.time()
    for i, drp in enumerate(drops):
        eds_id = drp['eds'].to(dev)
        sem = tf(drp['sem'].to(dev), t)[None].contiguous()
        maps, a, deep = forward_net(model, sem)
        sc = sem_vector(model, sem)
        orig = runner.rest(maps, a, deep, sem, sc)
        node_pred[0, i] = orig.conc.cpu().numpy(); info['n_seeds'][0, i] = orig.n_seeds
        z[i] = orig.z.cpu().numpy(); stat[i] = orig.stat.cpu().numpy(); geom[i] = droplet_geom(a[0, 0]); nseed[i] = orig.n_seeds
        if t == 0:                                            # identity frame: intermediate outputs and random-seed control
            io = identity_outputs(model, orig, eds_id, drp['drop'].to(dev))
            identity.append(io)
            if 'S_destr' in plan['node']:
                rng = np.random.default_rng([SEED_RANDOM, *parse_sid(drp['sample_id'])])
                lab, placed = random_seed_map(io['droplet'], io['n_crystals'], rng, model.scale)
                rand['maps'][i] = lab.astype(np.int16); rand['n'][i] = placed; rand['wanted'][i] = io['n_crystals']
        if plan['node']:
            move = lambda x: tf(x, t).contiguous()
            eds = move(eds_id); drop = move(drp['drop'].to(dev)); ref = move(drp['ref'].to(dev))
            d = SimpleNamespace(sem=sem, eds=eds, eds_identity=eds_id, tf=move, drop=drop, refseed=move(drp['refseed'].to(dev)), n_ref=drp['n_ref'],
                                randseed=move(torch.from_numpy(rand['maps'][i].astype(np.int64)).to(dev)) if 'S_destr' in plan['node'] else None,
                                maps=maps, a=a, deep=deep, sem_cache=sc, match=RefMatch(M.targs, eds, drop, ref, model.scale))
            for cond, r in node_conditions(M, runner, d, orig, plan['node']).items():
                c = NODE_ALL.index(cond)
                node_pred[c, i] = r['pred'].cpu().numpy()
                for k in INFO_KEYS:
                    if k in r:
                        info[k][c, i] = r[k]
        if need_cache:
            keep = lambda x: None if x is None else pack(x).to(cache_dev)
            cache[i] = (keep(maps), keep(a), keep(deep), None if sc is None else sc.to(cache_dev))
        if maps224 is not None:
            maps224[i] = F.avg_pool2d(tf_inv(maps, t), 4)[0].half().cpu().numpy()
        if (i + 1) % 10 == 0 or i + 1 == N:
            log(f'    t{t}: droplet {i + 1}/{N}, {time.time() - t0:.0f}s')

    if 'R_donor' in plan['node']:                             # ring statistics of the first R10 donor, same transform
        c = NODE_ALL.index('R_donor')
        lo, hi = M.seg['ring']
        for ri, di, name, order in pairs:
            if name == 'R10' and order == 0:
                zz = torch.from_numpy(z[ri:ri + 1]).to(dev).clone()
                zz[:, lo:hi] = stats_forward(model, torch.from_numpy(stat[di:di + 1]).to(dev))
                node_pred[c, ri] = head_forward(model, zz)[0].cpu().numpy(); info['n_seeds'][c, ri] = nseed[ri]

    xm = np.full((P, 7), np.nan, np.float32); xm_un = np.full((P, 7), np.nan, np.float32)
    xm_empty = np.full(P, -1, np.int8); xm_seeds = np.full(P, -1, np.int32)
    if need_cache:
        todo = {}
        for p, pair in enumerate(pairs):
            al, un = in_sets(pair, plan['xm']), in_sets(pair, plan['xm_unaligned'])
            if al or un:
                todo.setdefault(pair[0], []).append((p, pair[1], al, un))
        up = lambda x: None if x is None else x.to(dev).float()
        t1 = time.time()
        for n, (ri, lst) in enumerate(sorted(todo.items())):
            _, a_r, deep_r, sc_r = (up(x) for x in cache[ri])
            sem = tf(drops[ri]['sem'].to(dev), t)[None].contiguous()
            for p, di, al, un in lst:
                donor = up(cache[di][0])
                if al:
                    moved, empty = align_maps(donor, tuple(geom[di]), tuple(geom[ri]))
                    r = runner.rest(moved, a_r, deep_r, sem, sc_r)
                    xm[p] = r.conc.cpu().numpy(); xm_empty[p] = int(empty); xm_seeds[p] = r.n_seeds
                if un:
                    xm_un[p] = runner.rest(donor, a_r, deep_r, sem, sc_r).conc.cpu().numpy()
            if (n + 1) % 20 == 0 or n + 1 == len(todo):
                log(f'    t{t}: X-M recipient {n + 1}/{len(todo)}, {time.time() - t1:.0f}s')

    part = dict(node_pred=node_pred, z=z, stat29=stat, geom=geom, n_seeds=nseed, xm=xm, xm_unaligned=xm_un, xm_empty=xm_empty, xm_seeds=xm_seeds,
                seconds=np.float64(time.time() - t0), **{f'info_{k}': v for k, v in info.items()})
    if maps224 is not None:
        part['maps224'] = maps224
    if t == 0:
        part['id_offsets'] = np.concatenate([[0], np.cumsum([x['n_crystals'] for x in identity])]).astype(np.int64)
        for k in ID_VAR:
            part[f'id_{k}'] = np.concatenate([x[k] for x in identity])
        for k in ID_FIX:
            part[f'id_{k}'] = np.stack([np.asarray(x[k]) for x in identity])
        if 'S_destr' in plan['node']:
            part.update(rand_maps=rand['maps'], rand_n=rand['n'], rand_wanted=rand['wanted'])
    return part


# ---------------------------------------------------------------- merge, checks, final files
def merge(M, parts, drops, plan, pairs, part_name, whole, out, sig, log):
    dev, model = M.device, M.model
    ids = [d['sample_id'] for d in drops]
    N, P = len(ids), len(pairs)
    mu, sd = (x.numpy() for x in M.ystats)
    stack = lambda k, axis: np.stack([p[k] for p in parts], axis)
    node_pred = stack('node_pred', 2)                              # (C,N,8,7)
    z = stack('z', 1); stat = stack('stat29', 1); geom = stack('geom', 1); nseed = stack('n_seeds', 1)
    orig = node_pred[0]                                            # (N,8,7) standardised
    target = np.stack([d['conc'].numpy() for d in drops])

    # reproduction of the stored predictions and of the identity droplet IoU
    src = M.results / M.run / f'fold{M.fold}'
    with np.load(src / f'pred_{part_name}.npz') as f:
        pos = {str(s): i for i, s in enumerate(f['sample_ids'])}
        stored = f['pred'][[pos[i] for i in ids]]; stored_t = f['target'][[pos[i] for i in ids]]
        n_stored = len(pos)
    assert np.allclose(stored_t, target, atol=1e-5), 'targets differ from the stored ones'
    assert (not whole) or n_stored == N
    pred = orig.mean(1) * sd + mu
    diff = np.abs(pred - stored) / sd
    iou = parts[0]['id_drop_iou']
    repro = dict(run=M.run, fold=M.fold, part=part_name, n=N, whole_fold=whole, mean_abs_diff_sd=float(diff.mean()), max_abs_diff_sd=float(diff.max()),
                 max_abs_diff_mM=float(np.abs(pred - stored).max()), tol_mean=TOL_MEAN, tol_max=TOL_MAX, identity_drop_iou=float(iou.mean()), device=str(dev))
    ok = repro['mean_abs_diff_sd'] <= TOL_MEAN and repro['max_abs_diff_sd'] <= TOL_MAX
    if whole:
        m = json.loads((src / 'metrics.json').read_text())
        ref_iou = (m if part_name == 'test' else m['val_selected'])['drop_iou']
        repro.update(stored_drop_iou=float(ref_iou), iou_diff=float(abs(iou.mean() - ref_iou)), tol_iou=TOL_IOU)
        ok = ok and repro['iou_diff'] < TOL_IOU
    repro['passed'] = bool(ok)
    save_json(out / 'repro.json', repro)
    log(f"  reproduction: mean |d| {repro['mean_abs_diff_sd']:.5f} SD, max {repro['max_abs_diff_sd']:.5f} SD" +
        (f", identity IoU difference {repro['iou_diff']:.5f}" if whole else ' (subset of the fold: IoU not compared)') + f" -> {'ok' if ok else 'FAILED'}")
    if not ok:
        sys.exit(f'ABORT: {M.run} fold {M.fold} does not reproduce the stored results (see {out}/repro.json). Find the cause before anything else is run; '
                 'the tolerance may only be changed after a protocol amendment.')

    # swaps of the concentration-head input
    ri = np.array([p[0] for p in pairs]); di = np.array([p[1] for p in pairs])
    heads = list(plan['head'])
    hp = np.zeros((len(heads), P, N_T, 7), np.float32)
    zt = torch.from_numpy(z).to(dev)
    for t in range(N_T):
        for b0 in range(0, P, 2048):
            r, d = torch.from_numpy(ri[b0:b0 + 2048]).to(dev), torch.from_numpy(di[b0:b0 + 2048]).to(dev)
            for h, cond in enumerate(heads):
                hp[h, b0:b0 + 2048, t] = head_forward(model, swap_segments(M.seg, zt[r, t], zt[d, t], cond)).cpu().numpy()
    full = float(np.abs(hp[heads.index('X_full')] - orig[di]).max())
    assert full <= TOL_FULL_SWAP, f'full swap differs from the donor prediction by {full}'
    ring_check = None
    if 'R_donor' in plan['node']:
        c = NODE_ALL.index('R_donor')
        first = [p for p, pr in enumerate(pairs) if pr[2] == 'R10' and pr[3] == 0]
        ring_check = float(np.abs(hp[heads.index('X_ring')][first] - node_pred[c][ri[first]]).max()) if first else None
        assert ring_check is None or ring_check <= TOL_FULL_SWAP, f'R_donor differs from the ring-statistics swap by {ring_check}'

    conditions = ['orig'] + list(plan['node'])
    sel = [NODE_ALL.index(c) for c in conditions]
    have_rows = np.array([any(p[0] == i and p[2] == 'R10' and p[3] == 0 for p in pairs) for i in range(N)])
    for c, name in zip(sel, conditions):
        rows = have_rows if name == 'R_donor' else np.ones(N, bool)
        assert np.isfinite(node_pred[c][rows]).all(), f'non-finite predictions in condition {name}'
    xm = stack('xm', 1); xm_un = stack('xm_unaligned', 1)          # (P,8,7)
    for p, pair in enumerate(pairs):
        assert np.isfinite(xm[p]).all() == in_sets(pair, plan['xm']) and np.isfinite(xm_un[p]).all() == in_sets(pair, plan['xm_unaligned'])

    names = np.array(ids)
    n_ref = np.array([d['n_ref'] for d in drops], np.int32)
    base = dict(sample_ids=names, target=target, y_mean=mu, y_std=sd)
    save_npz(out / 'heads.npz', z=z, pred=orig, stat29=stat, geom=geom, n_seeds=nseed, phase_frac0=parts[0]['id_phase_frac'], n_ref=n_ref,
             segments=np.array(json.dumps(M.seg)), **base)
    extra = {}
    if 'S_destr' in plan['node']:
        extra.update(rand_n=parts[0]['rand_n'], rand_wanted=parts[0]['rand_wanted'])
    save_npz(out / 'node.npz', conditions=np.array(conditions), pred=node_pred[sel], n_ref=n_ref, **{k: stack(f'info_{k}', 2)[sel] for k in INFO_KEYS}, **extra, **base)
    save_npz(out / 'swap.npz', recipient=names[ri], donor=names[di], set=np.array([p[2] for p in pairs]), order=np.array([p[3] for p in pairs], np.int32),
             head_conditions=np.array(heads), head_pred=hp, xm_pred=xm, xm_unaligned=xm_un, xm_empty=stack('xm_empty', 1), xm_seeds=stack('xm_seeds', 1),
             xm_sets=np.array(plan['xm'], dtype='<U4'), xm_unaligned_sets=np.array(plan['xm_unaligned'], dtype='<U4'), **base)
    p0 = parts[0]
    save_npz(out / 'identity.npz', compressed=True, sample_ids=names, n_ref=n_ref, offsets=p0['id_offsets'], drop_iou=p0['id_drop_iou'],
             **{k: p0[f'id_{k}'] for k in ID_VAR + ID_FIX if k != 'drop_iou'})
    if plan['maps224']:
        acc = np.zeros(parts[0]['maps224'].shape, np.float32)
        for p in parts:
            acc += p['maps224']
        save_npz(out / 'maps224.npz', maps=(acc / N_T).astype(np.float16), sample_ids=names)
    info = stack('info_n_seeds', 2)
    done = dict(run=M.run, fold=M.fold, part=part_name, whole_fold=whole, n_droplets=N, n_pairs=P, signature=sig, repro=repro, conditions=conditions,
                head_conditions=heads, xm_sets=plan['xm'], xm_unaligned_sets=plan['xm_unaligned'], full_swap_max_abs_diff=full, R_donor_vs_X_ring=ring_check,
                droplets_without_reference_instance=int((n_ref == 0).sum()), mean_seeds_orig=float(info[0].mean()),
                seconds=float(sum(float(p['seconds']) for p in parts)), epoch=M.epoch, torch=torch.__version__,
                device=torch.cuda.get_device_name(dev) if dev.type == 'cuda' else 'cpu', finished=time.strftime('%Y-%m-%d %H:%M:%S'))
    save_json(out / 'done.json', done)                              # written last: marks the fold as finished


def run_fold(args, run, fold, data_cache, log):
    plan = run_plan(run)
    out = Path(args.out) / run / f'fold{fold}'
    src = Path(args.results) / run / f'fold{fold}'
    a = torch.load(src / 'best.pt', map_location='cpu', weights_only=False)['args']
    flt = read_ids_file(args.ids_file)
    ids = fold_ids(a['split'], fold, args.part, flt)
    whole = len(ids) == len(fold_ids(a['split'], fold, args.part))
    assert ids and (whole or args.part == 'val')
    pairs, donors_sha = read_pairs(args.donors, plan['tag'], fold, args.part, ids, subset=not whole)
    here = Path(__file__).resolve().parent
    code = {n: sha256_file(here / n) for n in ('iv_common.py', 'iv_model.py', 'iv_run.py')}
    code.update({n: sha256_file(WORK / n) for n in ('src/e2e/model.py', 'src/e2e/train.py')})
    sig = dict(run=run, fold=fold, part=args.part, ids=len(ids), ids_sha=__import__('hashlib').sha256('\n'.join(ids).encode()).hexdigest(),
               donors_sha256=donors_sha, checkpoint_sha256=sha256_file(src / 'best.pt'), code=code, plan=plan, torch=torch.__version__, device=torch.device(args.device).type)
    done = out / 'done.json'
    if done.is_file() and not args.overwrite:
        if json.loads(done.read_text())['signature'] == json.loads(json.dumps(sig)):
            log(f'{run} fold{fold}: finished before, skipped'); return False
        sys.exit(f'ABORT: {done} exists from a different code, donor table, checkpoint or device; move it away or pass --overwrite 1')
    parts_dir = out / 'parts'
    if args.overwrite:
        shutil.rmtree(parts_dir, ignore_errors=True); done.unlink(missing_ok=True)

    M = load_run(run, fold, args.device, results=args.results)
    key = (plan['tag'], fold, args.part, tuple(ids), a['crystal_dir'].format(fold=fold), a['target_dir'], a['root'], a['eds_align'], a['split'])
    if key not in data_cache:
        data_cache.clear()
        t0 = time.time()
        drops = load_droplets(M.args, fold, args.part, ids, workers=args.workers)
        for d in drops:
            lab, n = ref_seed_map(d['ref'].numpy(), d['salt'].numpy(), M.model.scale)
            d['refseed'] = torch.from_numpy(lab.astype(np.int64)); d['n_ref'] = n
            del d['salt']
        data_cache[key] = drops
        log(f'  loaded {len(drops)} droplets and built the reference seeds in {time.time() - t0:.0f}s')
    drops = data_cache[key]
    log(f'{run} fold{fold} ({args.part}): {len(ids)} droplets, {len(pairs)} donor pairs, node conditions {len(plan["node"])}, X-M sets {plan["xm"]} + {plan["xm_unaligned"]} unaligned')
    runner = Runner(M.model)
    cache_dev = M.device if args.cache_device == 'device' else torch.device('cpu')
    sig_text = json.dumps(sig, sort_keys=True)
    parts, rand, computed = [], dict(maps=np.zeros((len(ids), 896, 896), np.int16), n=np.zeros(len(ids), np.int32), wanted=np.zeros(len(ids), np.int32)), 0
    for t in range(N_T):
        f = parts_dir / f't{t}.npz'
        if f.is_file():
            with np.load(f) as z:
                if str(z['signature']) != sig_text:
                    sys.exit(f'ABORT: {f} belongs to a different code, donor table, checkpoint or device; remove {parts_dir} and start the fold again')
                p = {k: z[k] for k in z.files if k != 'signature'}
            log(f'  transform {t} {DIHEDRAL[t]}: read from {f.name}')
            if t == 0 and 'rand_maps' in p:
                rand = dict(maps=p['rand_maps'], n=p['rand_n'], wanted=p['rand_wanted'])
        else:
            if args.max_parts and computed >= args.max_parts:
                log(f'  stopping after {computed} transforms (--max_parts)'); runner.close(); return None
            p = compute_part(M, runner, drops, t, plan, pairs, rand, cache_dev, log)
            save_npz(f, compressed=t == 0, signature=np.array(sig_text), **p)
            computed += 1
            log(f'  transform {t} {DIHEDRAL[t]}: {float(p["seconds"]):.0f}s')
        parts.append(p)
    runner.close()
    merge(M, parts, drops, plan, pairs, args.part, whole, out, sig, log)
    shutil.rmtree(parts_dir)
    return True


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--part', required=True, choices=['test', 'val'], help='test: the formal run; val: self-test on validation droplets')
    ap.add_argument('--runs', nargs='+', default=[], help=f'run names (default: all {len(ALL_RUNS)})')
    ap.add_argument('--group', nargs='+', default=[], choices=sorted(RUN_GROUPS), help='instead of --runs: whole groups')
    ap.add_argument('--folds', type=int, nargs='+', default=[0, 1, 2, 3, 4])
    ap.add_argument('--shard', default='0/1', help='i/n: every n-th job starting at i (parallel processes)')
    ap.add_argument('--results', default=str(RESULTS)); ap.add_argument('--donors', default=str(OUT_EXTRA)); ap.add_argument('--out', default=str(OUT_EXTRA))
    ap.add_argument('--ids_file', help='self-test only: restrict the validation part to these sample ids')
    ap.add_argument('--device', default='cuda'); ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--cache_device', choices=['device', 'cpu'], default='device', help='where the per-transform cache for X-M is kept (about 30 MB per droplet)')
    ap.add_argument('--threads', type=int, default=16, help='CPU threads (at most 16 on the shared server)')
    ap.add_argument('--overwrite', type=int, default=0)
    ap.add_argument('--max_parts', type=int, default=0, help='self-test of resuming: stop a fold after computing this many transforms')
    args = ap.parse_args(argv)
    check_out_dir(args.out, args.part)
    if args.part == 'test' and (args.ids_file or Path(args.results).resolve() != RESULTS.resolve()):
        sys.exit('ABORT: the formal run covers whole test folds of the formal runs')
    torch.set_num_threads(min(args.threads, 16))
    runs = args.runs or [r for g in (args.group or RUN_GROUPS) for r in RUN_GROUPS[g]]
    jobs = sorted(((run, k) for run in runs for k in args.folds), key=lambda j: (run_info(j[0])[1], j[1], ALL_RUNS.index(j[0])))
    i, n = (int(x) for x in args.shard.split('/'))
    jobs = jobs[i::n]
    log_dir = Path(args.out) / 'logs'; log_dir.mkdir(parents=True, exist_ok=True)
    logf = open(log_dir / f'iv_run_{args.part}_shard{i}of{n}.log', 'a')

    def log(m):
        m = f'{time.strftime("%H:%M:%S")} {m}'
        print(m, flush=True); logf.write(m + '\n'); logf.flush()

    log(f'{len(jobs)} fold jobs, shard {args.shard}, part {args.part}, device {args.device}, torch {torch.__version__}, threads {torch.get_num_threads()}, pid {os.getpid()}')
    data_cache, t0, n_done = {}, time.time(), 0
    for c, (run, fold) in enumerate(jobs, 1):
        t1 = time.time()
        r = run_fold(args, run, fold, data_cache, log)
        if r:
            n_done += 1
            log(f'[{c}/{len(jobs)}] {run} fold{fold} done in {time.time() - t1:.0f}s')
    log(f'finished: {n_done} folds computed, {len(jobs) - n_done} skipped or stopped, {time.time() - t0:.0f}s')


if __name__ == '__main__':
    main()
