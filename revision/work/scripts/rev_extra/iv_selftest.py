#!/usr/bin/env python
"""Self-tests of the intervention code (protocol, 14th amendment, section 1.8). Validation droplets, validation predictions
and synthetic numbers only; every output goes to revision/cache/_selftest_extra/. No test droplet is predicted and no test
metric is read or printed.

usage (cwd = revision/work; CPU):
  export OMP_NUM_THREADS=16 PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=
  python scripts/rev_extra/iv_selftest.py unit                 # checks on 2 validation droplets of 4 runs
  python scripts/rev_extra/iv_selftest.py timing               # CPU time per forward and per _rest
  python scripts/rev_extra/iv_selftest.py timing --device cuda --tag gpu   # the same on a GPU (validation droplets), before the formal run
  python scripts/rev_extra/iv_selftest.py outputs --a <run dir> [--b <eval dir>]   # entries of an end-to-end validation run
      recomputed through E2EModel.forward() / _rest() / head with loop and scipy code that does not use iv_model.py
  python scripts/rev_extra/iv_selftest.py repro --runs main_recipe_s0     # whole validation fold against pred_val.npz
  python scripts/rev_extra/iv_selftest.py math                 # bootstrap and metric formulas against brute force
  python scripts/rev_extra/iv_selftest.py synthetic            # eval_interventions.py on invented result files with known answers
  python scripts/rev_extra/iv_selftest.py ids                  # small validation subsets for the end-to-end run
      then iv_donors.py / iv_run.py / eval_interventions.py with --part val (commands are printed)
  python scripts/rev_extra/iv_selftest.py resume --a <dir> --b <dir>      # two runs of the same fold give the same files
  python scripts/rev_extra/iv_selftest.py tree                 # validation copy of the results tree for eval_tradeoff.py
"""
import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
from iv_common import (N_T, RESULTS, RUN_GROUPS, SELFTEST, SPLIT_FILE, WORK, fold_ids, load_droplets, load_run, parse_sid,   # noqa: E402
                       recipe_name, run_info, save_json, tf, tf_inv)
import numpy as np                                                                                                           # noqa: E402
import torch                                                                                                                 # noqa: E402
from scipy import ndimage as ndi                                                                                             # noqa: E402
import iv_model as im                                                                                                        # noqa: E402
from common.smooth import gblur                                                                                              # noqa: E402

UNIT_RUNS = ['main_recipe_s0', 'main_session_s0', 'abl_noglobal_s0', 'abl_noglobal_detach_s0']
CPU = torch.device('cpu')
CHECKS = []


def check(name, ok, detail=''):
    CHECKS.append(dict(check=name, passed=bool(ok), detail=detail))
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f': {detail}' if detail else ''), flush=True)


def prepare(drp, t, model):
    move = lambda x: tf(x, t).contiguous()
    sem = move(drp['sem'])[None]
    eds, drop, ref = move(drp['eds']), move(drp['drop']), move(drp['ref'])
    return sem, eds, drop, ref, move


def ref_seeds(drp, s=2):
    lab, n = im.ref_seed_map(drp['ref'].numpy(), drp['salt'].numpy(), s)
    drp['refseed'], drp['n_ref'] = torch.from_numpy(lab.astype(np.int64)), n
    return lab, n


def maxdiff(a, b):
    return float((a.double() - b.double()).abs().max())


# ---------------------------------------------------------------- independent (loop) versions of the region and label rules
def brute_regions(c, ref, s):
    """protocol 1.3 written out seed by seed and pixel by pixel in numpy: -> (match, T, reference A, control A)."""
    flat, valid, d2, A = (c[k].numpy() for k in ('flat', 'valid', 'd2', 'A'))
    own = c['own'].numpy() & valid
    film = c['film_p'].numpy().ravel()
    refv = ref.numpy().ravel()
    K, O = flat.shape
    match = np.zeros(K, np.int64); T = np.zeros((K, O), bool)
    for k in range(K):
        near = refv[flat[k][valid[k] & (d2[k] <= 2.5 * s * s)]]
        match[k] = near.max() if near.size else 0
        if match[k] > 0:
            T[k] = (refv[flat[k]] == match[k]) & valid[k]
    best = {}
    for k in range(K):
        for o in range(O):
            p = flat[k, o]; best[p] = max(best.get(p, 0.0), A[k, o])
    hard = np.array([[(A[k, o] >= best[flat[k, o]] and A[k, o] > film[flat[k, o]]) or own[k, o] for o in range(O)] for k in range(K)])

    def finish(new, covered, keep_core_if_empty):
        for k in range(K):
            if match[k] > 0:
                if keep_core_if_empty and new[k].sum() == 0:
                    new[k] = own[k]
                continue
            new[k] = A[k] * np.array([p not in covered for p in flat[k]], np.float32)
            if new[k].sum() < s * s:
                new[k] = own[k]
        return new
    nearest = {}                                              # pixel -> (distance, seed, offset) of the nearest claiming seed
    for k in range(K):
        for o in np.flatnonzero(T[k]):
            p, cand = flat[k, o], (d2[k, o], k, o)
            if p not in nearest or cand[:2] < nearest[p][:2]:
                nearest[p] = cand
    ref_A = A.copy(); ref_A[match > 0] = 0
    for _, k, o in nearest.values():
        ref_A[k, o] = 1
    ref_A = finish(ref_A, set(nearest), True)
    ctl_A = A.copy(); ctl_A[match > 0] = hard[match > 0]
    covered = {flat[k, o] for k in np.flatnonzero(match > 0) for o in np.flatnonzero(hard[k])}
    ctl_A = finish(ctl_A, covered, False)
    return match, T, ref_A, ctl_A


def brute_labels(c, match, T, eds, drop, proto, s, min_area):
    """reference phase label per seed: nearest centroid of the mean log-enrichment of the blurred reference EDS over T."""
    dmean = (eds * drop[None]).sum((1, 2)) / drop.sum().clamp(min=1)
    ct = ((gblur(eds[None], 1.0 * s)[0] + im.EPS) / (dmean[:, None, None] + im.EPS)).log().reshape(7, -1).numpy()
    flat = c['flat'].numpy(); out = np.full(len(match), -1, np.int64)
    for k in range(len(match)):
        if match[k] > 0 and T[k].sum() >= min_area * s * s:
            mean = ct[:, flat[k][T[k]]].astype(np.float64).mean(1)
            out[k] = int(((mean[None] - proto) ** 2).sum(1).argmin())
    return out


def edge_cases(M, runner, drp, group):
    """droplets without predicted seeds, without a predicted droplet, and seed cores on the image border."""
    model = M.model
    sem, eds, drop, ref, move = prepare(drp, 0, model)
    maps, a, deep = im.forward_net(model, sem)
    sc = im.sem_vector(model, sem)
    conds = [x for x in (im.NODE_ALL[1:] if group == 'main_recipe' else im.COMBINED) if x != 'R_donor']
    for what, channel in (('no predicted seed', 2), ('empty predicted droplet', 0)):
        a2 = a.clone(); a2[:, channel] = -30.0
        r = runner.rest(maps, a2, deep, sem, sc)
        io = im.identity_outputs(model, r, drp['eds'], drp['drop'])
        rand = torch.from_numpy(im.random_seed_map(io['droplet'], io['n_crystals'], np.random.default_rng(0), model.scale)[0].astype(np.int64))
        d = SimpleNamespace(sem=sem, eds=eds, eds_identity=drp['eds'], tf=move, drop=drop, refseed=drp['refseed'], n_ref=drp['n_ref'], randseed=rand,
                            maps=maps, a=a2, deep=deep, sem_cache=sc, match=im.RefMatch(M.targs, eds, drop, ref, model.scale))
        out = im.node_conditions(M, runner, d, r, conds)
        check(f'{M.run} {drp["sample_id"]}: {what}: every node condition runs and stays finite', r.n_seeds == 0 and all(torch.isfinite(v['pred']).all() for v in out.values()),
              f'{r.n_seeds} seeds, {len(out)} conditions')
    moved, flag = im.align_maps(maps, (0.0, 0.0, 0.0), (100.0, 10.0, 10.0))
    check(f'{M.run} {drp["sample_id"]}: an empty droplet is recorded and the donor maps stay unmoved', flag and moved is maps)
    # seed cores in the corners and on the borders of the image
    H = maps.shape[-1]
    lab = torch.zeros(H, H, dtype=torch.long)
    boxes = [(0, 3, 0, 3), (0, 3, H - 3, H), (H - 3, H, 0, 3), (H - 5, H, H - 5, H), (0, 5, 400, 405), (400, 405, H - 5, H)]
    for k, (y0, y1, x0, x1) in enumerate(boxes, 1):
        lab[y0:y1, x0:x1] = k
    sizes = torch.tensor([float((y1 - y0) * (x1 - x0)) for y0, y1, x0, x1 in boxes])
    rc = runner.rest(maps, a, deep, sem, sc, seeds=lab, edit=im.region_edit(model, 'core', H * H))
    rh = runner.rest(maps, a, deep, sem, sc, seeds=lab, edit=im.region_edit(model, 'hard', H * H))
    rp = runner.rest(maps, a, deep, sem, sc, seeds=lab)
    raw = float(rp.c['own'].sum(1).float().sub(sizes).sum())
    outside = max(float(x.c['A'][~x.c['valid']].abs().max()) for x in (rc, rh, rp))
    check(f'{M.run}: seed cores on the image border: A = 0 outside the image and core-only areas equal the core sizes', outside == 0 and torch.equal(rc.c['area'], sizes),
          f'areas {rc.c["area"].tolist()}; unmasked own cores would add {raw:.0f} duplicated positions')


# ---------------------------------------------------------------- unit checks
def unit(args):
    for run in args.runs or UNIT_RUNS:
        group, tag, seed = run_info(run)
        M = load_run(run, args.fold, 'cpu')
        model = M.model
        print(f'== {run} fold {args.fold} ({group}), head input {M.seg}', flush=True)
        ids = fold_ids(SPLIT_FILE[tag], args.fold, 'val')
        ids = [ids[0], ids[len(ids) // 2]][:args.n]
        drops = load_droplets(M.args, args.fold, 'val', ids, workers=0)
        runner = im.Runner(model)
        zs, preds = [], []
        for di, drp in enumerate(drops):
            lab, n_inst = ref_seeds(drp)
            for t in (0, 5):
                tagt = f'{run} {drp["sample_id"]} t{t}'
                sem, eds, drop, ref, move = prepare(drp, t, model)
                maps, a, deep = im.forward_net(model, sem)
                # captured module outputs -> segments of the head input
                got, hooks = {}, []
                for name, mod in (('cnn', model.concept_cnn), ('glob', getattr(model, 'glob', None)), ('ring', model.stats_mlp), ('sem', getattr(model, 'sem_proj', None))):
                    if mod is not None:
                        hooks.append(mod.register_forward_hook(lambda m, i, o, name=name: got.__setitem__(name, o.detach())))
                toks = []
                hooks.append(model.pool.register_forward_hook(lambda m, i, o: toks.append(o[0].detach())))
                with torch.no_grad(), torch.autocast('cpu', dtype=torch.bfloat16):
                    full = model(sem, torch.zeros(1, *sem.shape[-2:], dtype=torch.long))
                for h in hooks:
                    h.remove()
                sc = im.sem_vector(model, sem)
                r = runner.rest(maps, a, deep, sem, sc)
                d_fw = maxdiff(r.conc, full['conc'][0].float())
                check(f'{tagt}: wrapped model without intervention equals forward() (< 1e-5)', d_fw < 1e-5 and torch.equal(r.out['maps'], full['maps']), f'max |diff| {d_fw:.2e}, maps identical')
                seg_ok = all(maxdiff(r.z[M.seg[k][0]:M.seg[k][1]], v[0]) < 1e-5 for k, v in got.items()) and (not toks or maxdiff(r.z[slice(*M.seg['tok'])], toks[-1]) < 1e-5)
                c = r.c
                frac = (c['area'][:, None] * c['pi']).sum(0) / r.out['dp'][0].sum().clamp(min=1)
                want = torch.cat([frac * 100, torch.log(torch.tensor([float(c['ids'].numel())]))])
                seg_ok = seg_ok and maxdiff(r.z[slice(*M.seg['stats'])], want) < 1e-5 and set(got) >= {'cnn', 'ring'}
                check(f'{tagt}: head-input segments are the module outputs in the order of protocol 1.1', seg_ok, f'checked {sorted(got) + ["tok", "stats"]}')
                r0 = runner.rest(maps, a, deep, sem, None)
                check(f'{tagt}: SEM cache does not change the output', maxdiff(r0.conc, r.conc) < 1e-6 and maxdiff(r0.z, r.z) < 1e-6, f'max |diff| {maxdiff(r0.conc, r.conc):.2e}' + ('' if model.sem_branch is not None else ' (no SEM branch)'))
                npix = sem.shape[-1] * sem.shape[-2]
                same_A = lambda cc, x: im.recompute_regions(model, cc, cc['A'].clone(), x)
                rA = runner.rest(maps, a, deep, sem, sc, edit=same_A)
                check(f'{tagt}: re-injecting the original A leaves the output unchanged', maxdiff(rA.conc, r.conc) < 1e-6 and all(torch.equal(rA.c[k], c[k]) for k in ('mu', 'nu', 'r', 'area', 'comp_pred', 'pi', 'logits')),
                      f'max |diff| {maxdiff(rA.conc, r.conc):.2e}; area, mu, nu, r, comp_pred, logits, pi bit-identical')

                def same_pi(cc, x):
                    cc = dict(cc); cc['pi'] = cc['pi'].clone(); return cc
                rP = runner.rest(maps, a, deep, sem, sc, edit=same_pi)
                rAP = runner.rest(maps, a, deep, sem, sc, edit=im.chain(same_A, same_pi))
                check(f'{tagt}: re-injecting the original pi (and A + pi) leaves the output unchanged', max(maxdiff(rP.conc, r.conc), maxdiff(rAP.conc, r.conc)) < 1e-6, f'{maxdiff(rP.conc, r.conc):.2e} / {maxdiff(rAP.conc, r.conc):.2e}')
                rS = runner.rest(maps, a, deep, sem, sc, seeds=r.out['inst'][0])
                check(f'{tagt}: passing the predicted seeds as given seeds leaves the output unchanged', maxdiff(rS.conc, r.conc) < 1e-6 and model.seeds == 'pred', f'{maxdiff(rS.conc, r.conc):.2e}')

                # reference droplet
                rD = runner.rest(maps, im.set_droplet(a, drop > 0.5), deep, sem, sc)
                dp = rD.out['dp'][0]
                check(f'{tagt}: reference droplet condition: dp equals the target mask', torch.equal(dp > 0.5, drop > 0.5) and maxdiff(dp, (drop > 0.5).float()) < 1e-6, f'max |dp - mask| {maxdiff(dp, (drop > 0.5).float()):.2e}')
                dp_bin = torch.sigmoid(a[0, 0]) > 0.5
                rC = runner.rest(maps, im.set_droplet(a, dp_bin), deep, sem, sc)
                check(f'{tagt}: same-form droplet control keeps the predicted seeds', torch.equal(rC.out['inst'], r.out['inst']) and torch.equal(rC.out['dp'][0] > 0.5, dp_bin))
                sh = im.shrink_mask(dp_bin)
                check(f'{tagt}: destructive droplet has half the area', abs(float(sh.sum()) / max(1, float(dp_bin.sum())) - 0.5) < 0.01, f'ratio {float(sh.sum()) / max(1, float(dp_bin.sum())):.4f}')

                # reference seeds, matching, regions
                if t == 0:
                    ref_np = drp['ref'].numpy()
                    inst = [i for i in np.unique(ref_np) if i > 0]
                    owners = [np.unique(ref_np[lab == k]) for k in range(1, n_inst + 1)]
                    check(f'{tagt}: reference seeds: one core per instance, inside it, at most 5x5', n_inst == min(len(inst), 800) and all(len(o) == 1 and o[0] > 0 for o in owners) and len({int(o[0]) for o in owners}) == n_inst
                          and int(np.bincount(lab.ravel())[1:].max(initial=0)) <= 25, f'{len(inst)} instances, {n_inst} cores')
                match = im.RefMatch(M.targs, eds, drop, ref, model.scale)
                m = match.get(c, 'pred')                                    # asserts the count against crystal_terms
                npx = npix
                A_ref, empty = im.region_reference(c, m, model.scale, npx)
                mt = m.match > 0
                tgt = A_ref[mt]
                owner = torch.zeros(npx).index_add(0, c['flat'][mt].reshape(-1), tgt.reshape(-1))
                covered = torch.zeros(npx, dtype=torch.bool); covered[c['flat'][m.T]] = True
                fb = (~mt) & (A_ref == im.own_core(c).float()).all(1)
                zero_on_cov = bool((A_ref[~mt & ~fb] * covered[c['flat'][~mt & ~fb]]).sum() == 0)
                ok = bool(((tgt == 0) | (tgt == 1)).all()) and not bool((tgt.bool() & ~(m.T[mt] | im.own_core(c)[mt])).any()) and float(owner.max()) <= 1 and zero_on_cov
                check(f'{tagt}: matching equals crystal_terms; reference regions are binary, inside T, exclusive; unmatched seeds are zero where covered', ok,
                      f'{m.n_match}/{len(mt)} seeds matched, {m.n_lbl} labelled, {empty} matched without pixels, {int(fb.sum())} unmatched on own core')
                A_ctl = im.region_control(c, m, model.scale, npx)
                hard = im.hard_regions(c, npx)
                check(f'{tagt}: control regions: matched seeds take their predicted hard region', torch.equal(A_ctl[mt].bool(), hard[mt]) and not bool((im.own_core(c) & ~hard).any()))
                if di == 0:
                    bm, bT, bref, bctl = brute_regions(c, ref, model.scale)
                    same = np.array_equal(bm, m.match.numpy()) and np.array_equal(bT, m.T.numpy()) and np.array_equal(bref, A_ref.numpy()) and np.array_equal(bctl, A_ctl.numpy())
                    check(f'{tagt}: matching, reference regions and control regions equal a seed-by-seed numpy implementation of protocol 1.3', same,
                          f'{len(bm)} seeds, reference |diff| {np.abs(bref - A_ref.numpy()).max():.1e}, control |diff| {np.abs(bctl - A_ctl.numpy()).max():.1e}')
                    lbl = brute_labels(c, bm, bT, eds, drop, M.targs.proto0.numpy(), model.scale, M.targs.min_lbl_area)
                    check(f'{tagt}: reference phase labels equal a seed-by-seed implementation (labelled only from 5 s^2 pixels of T)', np.array_equal(lbl, m.lbl.numpy()),
                          f'{int((lbl >= 0).sum())} labelled, counts {np.bincount(lbl[lbl >= 0], minlength=3).tolist()}')
                lab_ref = move(drp['refseed'])
                match_r = im.RefMatch(M.targs, eds, drop, ref, model.scale)
                info = {}
                rRef = runner.rest(maps, a, deep, sem, sc, seeds=lab_ref, edit=im.region_edit(model, 'ref', npix, match_r, 'ref', info))
                check(f'{tagt}: reference seeds are used and match their instances', rRef.n_seeds == drp['n_ref'] and info['matched'] >= 0.95 * rRef.n_seeds, f"{rRef.n_seeds} seeds, {info['matched']} matched")
                cl, ncl = im.ctl_seed_map(a[0, 2], a[0, 0], drp['n_ref'], model.scale)
                p = torch.sigmoid(a[0, 2]) * dp_bin
                check(f'{tagt}: control seeds: count and support', ncl <= drp['n_ref'] and int(cl.max()) == ncl and bool((p[cl > 0] > 0).all()), f'{ncl}/{drp["n_ref"]} placed')
                if t == 0:
                    K0 = r.n_seeds
                    rng = np.random.default_rng([20261129, *parse_sid(drp['sample_id'])])
                    rl, nr = im.random_seed_map(dp_bin.numpy(), K0, rng, model.scale)
                    rl2, _ = im.random_seed_map(dp_bin.numpy(), K0, np.random.default_rng([20261129, *parse_sid(drp['sample_id'])]), model.scale)
                    from scipy import ndimage as ndi
                    cen = np.array([[(o[0].start + o[0].stop - 1) / 2, (o[1].start + o[1].stop - 1) / 2] for o in ndi.find_objects(rl) if o is not None])
                    cheb = np.abs(cen[:, None] - cen[None]).max(-1) + 1e9 * np.eye(len(cen))
                    check(f'{tagt}: random seeds: reproducible, as many as predicted, 5x5 cores, centres >= 5 px apart, centres in the droplet',
                          np.array_equal(rl, rl2) and nr == K0 and cheb.min() >= 5 and int(np.bincount(rl.ravel())[1:].max()) <= 25 and bool(dp_bin.numpy()[cen[:, 0].round().astype(int), cen[:, 1].round().astype(int)].all()),
                          f'{nr}/{K0}, minimum centre distance {cheb.min():.0f}')
                # hardening keeps the seeds
                rH = runner.rest(maps, im.set_droplet(a, dp_bin), deep, sem, sc, edit=im.chain(im.region_edit(model, 'hard', npix), im.phase_edit('hard')))
                check(f'{tagt}: H keeps the seeds and gives binary regions and one-hot phases', torch.equal(rH.out['inst'], r.out['inst']) and bool(((rH.c['A'] == 0) | (rH.c['A'] == 1)).all()) and bool((rH.c['pi'].max(1).values == 1).all()))
                # ring statistics
                dpp = torch.sigmoid(a[:, 0]); rmap = model.radial_map(dpp)
                with torch.no_grad():
                    same = im.ref_ring_stat(model, dpp, rmap, maps, r.stat)
                check(f'{tagt}: ring statistics of the predicted maps reproduce the stats_mlp input', maxdiff(same[0], r.stat) < 1e-5, f'max |diff| {maxdiff(same[0], r.stat):.2e}')
                x = im.ref_ring_stat(model, dpp, rmap, eds[None], r.stat)
                z = r.z.clone()[None]; z[:, slice(*M.seg['ring'])] = im.stats_forward(model, x)
                via_head = im.head_forward(model, z)[0]
                rR = runner.rest(maps, a, deep, sem, sc, ring_input=x)
                check(f'{tagt}: R computed on the head input equals the stats_mlp pre-hook inside _rest', maxdiff(via_head, rR.conc) < 1e-5 and not torch.equal(rR.conc, r.conc) and torch.equal(rR.z[:M.seg['ring'][0]], r.z[:M.seg['ring'][0]]), f'max |diff| {maxdiff(via_head, rR.conc):.2e}')
                # X-M alignment onto itself, bf16 cache
                g = im.droplet_geom(a[0, 0])
                moved, empty_flag = im.align_maps(maps, g, g)
                rM = runner.rest(moved, a, deep, sem, sc)
                check(f'{tagt}: alignment of a droplet onto itself keeps the maps and the output', not empty_flag and maxdiff(moved, maps) < 1e-4 and maxdiff(rM.conc, r.conc) < 1e-3, f'maps {maxdiff(moved, maps):.2e}, output {maxdiff(rM.conc, r.conc):.2e}')
                gh = (g[0] * 4, g[1] + 10, g[2] - 20)
                moved, _ = im.align_maps(maps, gh, g)
                yy, xx = 300, 500
                ys, xs = gh[1] + (yy - g[1]) * 2.0, gh[2] + (xx - g[2]) * 2.0
                y0, x0 = int(math.floor(ys)), int(math.floor(xs)); wy, wx = ys - y0, xs - x0
                clip = lambda v: min(max(v, 0), maps.shape[-1] - 1)
                want = sum(w * maps[0, :, clip(i), clip(j)].double() for i, j, w in ((y0, x0, (1 - wy) * (1 - wx)), (y0, x0 + 1, (1 - wy) * wx), (y0 + 1, x0, wy * (1 - wx)), (y0 + 1, x0 + 1, wy * wx)))
                check(f'{tagt}: aligned maps follow x_d = c_d + (x - c_r) R_d / R_r with bilinear sampling', maxdiff(moved[0, :, yy, xx], want) < 1e-4, f'max |diff| {maxdiff(moved[0, :, yy, xx], want):.2e}')
                check(f'{tagt}: network outputs are stored losslessly in bfloat16', all(im.pack(v).dtype == torch.bfloat16 for v in (maps, a, deep)))
                zs.append(r.z); preds.append(r.conc)
                # all conditions through the same code path as the formal run
                if t == 5:
                    rng = np.random.default_rng([20261129, *parse_sid(drp['sample_id'])])
                    r_id = runner.rest(*im.forward_net(model, drp['sem'][None]), drp['sem'][None], None)
                    rand = move(torch.from_numpy(im.random_seed_map(r_id.out['dp'][0].numpy() > 0.5, r_id.n_seeds, rng, model.scale)[0].astype(np.int64)))
                    d = SimpleNamespace(sem=sem, eds=eds, eds_identity=drp['eds'], tf=move, drop=drop, refseed=move(drp['refseed']), n_ref=drp['n_ref'], randseed=rand,
                                        maps=maps, a=a, deep=deep, sem_cache=sc, match=im.RefMatch(M.targs, eds, drop, ref, model.scale))
                    conds = [x for x in (im.NODE_ALL[1:] if group == 'main_recipe' else im.COMBINED) if x != 'R_donor']
                    t0 = time.time()
                    out = im.node_conditions(M, runner, d, r, conds)
                    fin = all(torch.isfinite(v['pred']).all() for v in out.values())
                    unchanged = [k for k, v in out.items() if torch.equal(v['pred'], r.conc)]
                    check(f'{tagt}: all {len(conds)} node conditions run, give finite outputs and change the prediction', fin and not unchanged,
                          f'{time.time() - t0:.1f}s; mean |change| (standardised) ' + ', '.join(f"{k} {float((v['pred'] - r.conc).abs().mean()):.3f}" for k, v in out.items()) + (f'; unchanged {unchanged}' if unchanged else ''))
                    d.n_ref = 0
                    out0 = im.node_conditions(M, runner, d, r, [x for x in conds if x in im.NEEDS_REF])
                    check(f'{tagt}: without reference instances the reference-dependent conditions keep the original output', all(torch.equal(v['pred'], r.conc) for v in out0.values()), f'{sorted(out0)}')
        # full swap equals the donor's prediction
        z = torch.stack(zs); p = torch.stack(preds)
        order = torch.arange(len(z)).roll(1)
        heads = im.HEAD_NOGLOBAL if model.no_global else im.HEAD_MAIN
        full = im.head_forward(model, im.swap_segments(M.seg, z, z[order], 'X_full'))
        check(f'{run}: X-full equals the donor prediction', maxdiff(full, p[order]) < 1e-4, f'max |diff| {maxdiff(full, p[order]):.2e} over {len(z)} droplet-transforms')
        ok = True
        for cond in heads:
            zz = im.swap_segments(M.seg, z, z[order], cond)
            mask = torch.zeros(z.shape[1], dtype=torch.bool)
            for name in im.HEAD_SEGMENTS[cond]:
                if name in M.seg:
                    mask[slice(*M.seg[name])] = True
            ok = ok and torch.equal(zz[:, mask], z[order][:, mask]) and torch.equal(zz[:, ~mask], z[:, ~mask])
        if not model.no_global:
            both = im.swap_segments(M.seg, im.swap_segments(M.seg, z, z[order], 'X_C'), z[order], 'X_B')
            ok = ok and torch.equal(both, z[order]) and sum(b - a_ for k, (a_, b) in M.seg.items() if k in im.HEAD_SEGMENTS['X_C']) == 1156 and sum(b - a_ for k, (a_, b) in M.seg.items() if k in im.HEAD_SEGMENTS['X_B']) == 384
        check(f'{run}: every head swap replaces exactly its segments' + ('' if model.no_global else ' (concept path 1156, bypass 384 values, together the whole input)'), ok)
        edge_cases(M, runner, drops[0], group)
        runner.close()
    return dict(runs=args.runs or UNIT_RUNS, fold=args.fold)


# ---------------------------------------------------------------- timing
def timing(args):
    run = (args.runs or ['main_recipe_s0'])[0]
    dev = torch.device(args.device)
    M = load_run(run, args.fold, dev); model = M.model
    ids = fold_ids(SPLIT_FILE[run_info(run)[1]], args.fold, 'val')[::13][:4]
    t0 = time.time(); drops = load_droplets(M.args, args.fold, 'val', ids, workers=0); load_s = (time.time() - t0) / len(ids)
    runner = im.Runner(model)
    rows = {}
    sync = torch.cuda.synchronize if dev.type == 'cuda' else (lambda: None)

    def timed(name, f, *a):
        sync(); w, c = time.perf_counter(), time.process_time()
        out = f(*a)
        sync(); rows.setdefault(name, []).append((time.perf_counter() - w, time.process_time() - c))
        return out
    if dev.type == 'cuda':                                    # warm-up (cuDNN selection, allocator), not timed
        x = drops[0]['sem'][None].to(dev)
        r = runner.rest(*im.forward_net(model, x), x, None); runner.rest(*im.forward_net(model, x), x, im.sem_vector(model, x))
    for k, drp in enumerate(drops):
        timed('reference seeds (identity frame, once per droplet)', ref_seeds, drp)
        drp = {key: (v.to(dev) if torch.is_tensor(v) else v) for key, v in drp.items()}
        for t in (0, 3, 6):
            sem, eds, drop, ref, move = prepare(drp, t, model)
            maps, a, deep = timed('forward: U-Net + aux head (bfloat16)', im.forward_net, model, sem)
            sc = timed('SEM backbone (cached per droplet and transform)', im.sem_vector, model, sem)
            r = timed('_rest with SEM cache', lambda: runner.rest(maps, a, deep, sem, sc))
            timed('_rest without SEM cache', lambda: runner.rest(maps, a, deep, sem, None))

            def whole():
                with torch.no_grad(), torch.autocast(dev.type, dtype=torch.bfloat16):
                    return model(sem, torch.zeros(1, 896, 896, dtype=torch.long, device=dev))
            timed('forward() as in evaluate() (U-Net + aux + _rest)', whole)
            match = im.RefMatch(M.targs, eds, drop, ref, model.scale)
            timed('crystal_terms matching and labels (3 per droplet and transform)', match.get, r.c, 'pred')
            timed('control seeds', im.ctl_seed_map, a[0, 2], a[0, 0], drp['n_ref'], model.scale)
            d = SimpleNamespace(sem=sem, eds=eds, eds_identity=drp['eds'], tf=move, drop=drop, refseed=move(drp['refseed']), n_ref=drp['n_ref'], randseed=move(drp['refseed']),
                                maps=maps, a=a, deep=deep, sem_cache=sc, match=match)
            if k < 2:
                timed('19 _rest node conditions + R_ref (one droplet, one transform)', im.node_conditions, M, runner, d, r, [x for x in im.NODE_ALL[1:] if x != 'R_donor'])
    runner.close()
    table = {n: dict(n=len(v), wall_median_s=float(np.median([x[0] for x in v])), wall_mean_s=float(np.mean([x[0] for x in v])), cpu_median_s=float(np.median([x[1] for x in v]))) for n, v in rows.items()}
    for n, v in table.items():
        print(f"  {n:70s} wall median {v['wall_median_s']:.3f}s (mean {v['wall_mean_s']:.3f}) process CPU {v['cpu_median_s']:.2f}s  n={v['n']}")
    device = torch.cuda.get_device_name(dev) if dev.type == 'cuda' else 'cpu'
    print(f'  device {device}; data loading per droplet (1 process): {load_s:.2f}s; threads {torch.get_num_threads()}; load average {os.getloadavg()}')
    check('timing measured', True)
    return dict(run=run, device=device, threads=torch.get_num_threads(), loadavg=os.getloadavg(), load_seconds_per_droplet=load_s, seconds=table)


# ---------------------------------------------------------------- reproduction of pred_val.npz on a whole validation fold
def repro(args):
    from iv_run import TOL_IOU, TOL_MAX, TOL_MEAN
    out = {}
    for run in args.runs or ['main_recipe_s0']:
        tag = run_info(run)[1]
        M = load_run(run, args.fold, 'cpu'); model = M.model
        all_ids = fold_ids(SPLIT_FILE[tag], args.fold, 'val')
        ids = all_ids[::args.every]
        drops = load_droplets(M.args, args.fold, 'val', ids, workers=4)
        runner = im.Runner(model)
        pred, iou, t0 = [], [], time.time()
        for i, drp in enumerate(drops):
            per = []
            for t in range(N_T):
                sem = tf(drp['sem'], t)[None].contiguous()
                maps, a, deep = im.forward_net(model, sem)
                r = runner.rest(maps, a, deep, sem, None)
                per.append(r.conc)
                if t == 0:
                    iou.append(im.identity_outputs(model, r, drp['eds'], drp['drop'])['drop_iou'])
            pred.append(torch.stack(per).mean(0))
            if (i + 1) % 10 == 0:
                print(f'  {run}: {i + 1}/{len(ids)} droplets, {time.time() - t0:.0f}s', flush=True)
        runner.close()
        P = torch.stack(pred).numpy() * M.ystats[1].numpy() + M.ystats[0].numpy()
        with np.load(RESULTS / run / f'fold{args.fold}' / 'pred_val.npz') as f:
            pos = {str(s): i for i, s in enumerate(f['sample_ids'])}
            stored = f['pred'][[pos[s] for s in ids]]
            check(f'{run}: validation droplets are those of pred_val.npz', set(pos) == set(all_ids), f'{len(pos)} droplets')
        d = np.abs(P - stored) / M.ystats[1].numpy()
        res = dict(n=len(ids), of=len(all_ids), mean_abs_diff_sd=float(d.mean()), max_abs_diff_sd=float(d.max()), max_abs_diff_mM=float(np.abs(P - stored).max()),
                   identity_drop_iou=float(np.mean(iou)), seconds=time.time() - t0)
        check(f'{run} fold {args.fold}: validation predictions reproduced on CPU ({len(ids)} of {len(all_ids)} droplets, 8 transforms)', d.mean() <= TOL_MEAN and d.max() <= TOL_MAX,
              f"mean |diff| {d.mean():.5f} SD (<= {TOL_MEAN}), max {d.max():.4f} SD (<= {TOL_MAX})")
        if len(ids) == len(all_ids):
            ref = json.loads((RESULTS / run / f'fold{args.fold}' / 'metrics.json').read_text())['val_selected']['drop_iou']
            res['stored_val_drop_iou'] = ref
            check(f'{run} fold {args.fold}: identity droplet IoU of the validation fold agrees with metrics.json val_selected (< {TOL_IOU})', abs(np.mean(iou) - ref) < TOL_IOU, f'{np.mean(iou):.5f} vs {ref:.5f}')
        out[run] = res
    return out


# ---------------------------------------------------------------- formulas of the evaluation against brute force
def math_checks(args):
    import eval_interventions as ev
    from eval_common import recipe_of, recipe_resamples
    rng = np.random.default_rng(7)
    ids = [np.array(sorted(f'T{t}_S{f * 100 + s}_{r}_rep' for t in range(1, 4) for s in range(1, 5) for r in range(1, 4))) for f in range(3)]
    B = 200
    counts, ur = ev.recipe_counts(ids, B)
    R = recipe_resamples(ids, B, 0)
    ok = all(np.array_equal(np.bincount(np.searchsorted(ur[f], recipe_of(ids[f])[R[b][f]]), minlength=len(ur[f])) / 3, counts[f][b]) for b in range(B) for f in range(3))
    check('two-way bootstrap draws the same recipes as recipe_resamples()', ok)
    # pairs of a synthetic donor table; brute force: expand every pair by its multiplicity
    pairs = [[(i, int(j)) for i in range(len(ids[f])) for j in rng.choice(len(ids[f]), 5, replace=False) if j != i] for f in range(3)]
    fold = np.concatenate([[f] * len(p) for f, p in enumerate(pairs)])
    W = []
    for f in range(3):
        rr = np.searchsorted(ur[f], recipe_of(ids[f][[p[0] for p in pairs[f]]])); rd = np.searchsorted(ur[f], recipe_of(ids[f][[p[1] for p in pairs[f]]]))
        W.append(np.where(rr == rd, counts[f][:, rr], counts[f][:, rr] * counts[f][:, rd]))
    W = np.concatenate(W, 1)
    n = len(fold)
    dy = rng.normal(size=(n, 3)); dy[:, 0] = 0
    dyhat = 0.6 * dy[None] + rng.normal(0, 0.2, (2, n, 3))
    tp, tb = ev.tau_of(dyhat, dy, W)
    check('tau: a salt whose dy is zero in every pair is not reported', np.isnan(tp[:, 0]).all() and np.isnan(tb[:, :, 0]).all())
    bad_t, bad_f, bad_p = 0.0, 0.0, 0.0
    x = rng.normal(size=(2, n, 3))
    _, fb = ev.agg_of(x, fold, W, 'fold', 3)
    _, pb = ev.agg_of(x, fold, W, 'pooled', 3)
    for b in range(0, B, 17):
        mult = []
        o = 0
        for f in range(3):
            c = {u: counts[f][b][k] for k, u in enumerate(ur[f])}
            for i, j in pairs[f]:
                a_, d_ = recipe_name(ids[f][i]), recipe_name(ids[f][j])
                mult.append(int(c[a_] if a_ == d_ else c[a_] * c[d_]))
        rep = np.repeat(np.arange(n), mult)
        t = np.mean([(dyhat[s][rep] * dy[rep]).sum(0)[1:] / (dy[rep] ** 2).sum(0)[1:] for s in range(2)], 0)
        bad_t = max(bad_t, np.abs(t - tb[:, b, 1:].mean(0)).max())
        fm = np.mean([[x[s][rep][fold[rep] == f].mean(0) for f in range(3) if (fold[rep] == f).any()] for s in range(2)], (0, 1))
        bad_f = max(bad_f, np.abs(fm - fb[b]).max()); bad_p = max(bad_p, np.abs(x[:, rep].mean((0, 1)) - pb[b]).max())
    check('weighted tau and weighted pair means equal the brute-force expansion of the draws', max(bad_t, bad_f, bad_p) < 1e-9, f'{bad_t:.1e} {bad_f:.1e} {bad_p:.1e}')
    point = np.mean([(dyhat[s] * dy).sum(0)[1:] / (dy ** 2).sum(0)[1:] for s in range(2)], 0)
    check('tau point estimate: per seed over all pairs, then mean over seeds', np.allclose(point, tp[:, 1:].mean(0)))
    # leakage formulas with a synthetic Pairs object: swapped = orig + k * dy gives tau = k
    P = SimpleNamespace(set=np.array(['R10'] * n), order=np.zeros(n, int), same_table=np.zeros(n, bool), dy=dy, W=W, mask=lambda name, table=None: np.ones(n, bool))
    orig = rng.normal(size=(2, n, 3))
    k = dict(X_C=0.7, X_B=0.2, X_full=0.8)
    lk = ev.leakage(P, orig, {c: {s: orig[s] + v * dy for s in range(2)} for c, v in k.items()}, [0, 1])
    check('G, bypass share, concept share and remainder on synthetic swaps with known coefficients',
          abs(lk['G_CaMg']['value'] - 0.5 / 0.8) < 1e-9 and abs(lk['bypass_share']['CaMg']['value'] - 0.25) < 1e-9 and abs(lk['concept_share']['CaMg']['value'] - 0.875) < 1e-9
          and abs(lk['remainder_1_minus_both']['CaMg']['value'] + 0.125) < 1e-9 and lk['bypass_share'].get('NaHCO3') is None and '概念通路' in lk['G_verdict'])
    check('verdict sentences follow the sign of the interval', ev.verdict_contrast([0.1, 0.2]) == '把该节点换成参考值能改善预测' and ev.verdict_contrast([-0.2, -0.1]) == '换成参考值使预测变差'
          and ev.verdict_contrast([-0.1, 0.1]) == '没有可检出的差别' and ev.verdict_destructive([-0.2, -0.1]) == '浓度预测依赖该节点' and ev.verdict_destructive([-0.1, 0.1]) == '未检出依赖'
          and '跟随旁路' in ev.verdict_G([-0.2, -0.1]) and '没有可检出的差别' in ev.verdict_G([-0.1, 0.1]))
    return {}


# ---------------------------------------------------------------- evaluation on synthetic result files with known answers
def synthetic(args):
    """fake outputs of all 16 runs and 5 folds (validation droplet ids, invented predictions) in the format of iv_run.py;
    eval_interventions.py then has to return the values that were built in."""
    import csv
    import subprocess
    from iv_common import ALL_RUNS, save_npz
    from iv_run import run_plan
    from eval_common import Meta
    import eval_interventions as ev
    out = SELFTEST / 'iv' / 'synth'
    here = Path(__file__).resolve().parent
    subprocess.run([sys.executable, str(here / 'iv_donors.py'), '--part', 'val', '--out', str(out / 'donors'), '--overwrite', '1'], check=True)
    meta = Meta()
    table = {t: list(csv.DictReader(open(out / 'donors' / f'donors_{t}.csv'))) for t in ('recipe', 'session')}
    sha = json.loads((out / 'donors' / 'donors_summary.json').read_text())['splits']
    for run in ALL_RUNS:
        plan = run_plan(run); tag = plan['tag']
        for fold in range(5):
            rng = np.random.default_rng([11, fold, ALL_RUNS.index(run)])
            ids = fold_ids(SPLIT_FILE[tag], fold, 'val'); N = len(ids); pos = {s: i for i, s in enumerate(ids)}
            y = meta.salts(ids)
            mu = np.linspace(0.5, 3, 7).astype(np.float32); sd = np.linspace(0.3, 1.5, 7).astype(np.float32)
            elements = lambda s: np.stack([s[..., 0], s[..., 1], 0.5 + 2 * s[..., 1], 0.25 + s[..., 2], s[..., 0], 3 * s[..., 0] + 4 * s[..., 2], s[..., 2]], -1)
            std = lambda s: np.repeat(((elements(s) - mu) / sd)[..., None, :], 8, -2).astype(np.float32)
            frac = np.zeros((N, 3), np.float32); gyp = np.arange(N) % 2 == 0
            frac[gyp, 0] = 2; frac[~gyp, 1] = 2
            conds = ['orig'] + plan['node']
            node = {}
            noisy = y + rng.normal(0, 0.3, y.shape)
            exact = plan['group'] != 'main_recipe'               # node part: noisy predictions; swap part: predictions = truth
            for c in conds:
                node[c] = noisy.copy()
            if 'D_ref' in node:
                node['D_ref'] = y.copy()
                shift = np.zeros_like(y); shift[:, 1] = np.where(gyp, -0.1, 0.1); shift[:, 0] = np.where(gyp, 0.05, -0.05)
                node['P_destr'] = noisy + shift
            head_orig = y
            rows = [r for r in table[tag] if int(r['fold']) == fold]
            ri = np.array([pos[r['recipient']] for r in rows]); di = np.array([pos[r['donor']] for r in rows]); P = len(rows)
            sets = np.array([r['set'] for r in rows]); order = np.array([int(r['order']) for r in rows], np.int32)
            dy = y[di] - y[ri]
            heads = list(plan['head'])
            k = dict(X_C=0.7, X_B=0.2, X_glob=0.1, X_sem=0.1, X_cnn=0.4, X_tok=0.1, X_stats=0.1, X_ring=0.1, X_full=1.0)
            hp = np.stack([std(y[ri] + k[h] * dy) for h in heads])
            xm = np.full((P, 8, 7), np.nan, np.float32); xu = xm.copy(); empty = np.full((P, 8), -1, np.int8)
            for arr, want, coef in ((xm, plan['xm'], 0.5), (xu, plan['xm_unaligned'], 0.3)):
                m = np.array([(s in want) or ('R5' in want and s == 'R10' and o < 5) for s, o in zip(sets, order)])
                if m.any():
                    arr[m] = std(y[ri][m] + coef * dy[m])
                    if arr is xm: empty[m] = 0
            d = out / 'run' / run / f'fold{fold}'
            base = dict(sample_ids=np.array(ids), target=elements(y).astype(np.float32), y_mean=mu, y_std=sd)
            save_npz(d / 'heads.npz', pred=std(head_orig), phase_frac0=frac, **base)
            C = len(conds)
            info = {k_: np.full((C, N, 8), -1, np.int32) for k_ in ('n_seeds', 'matched', 'labelled', 'zero_fallback', 'ctl_seeds')}
            info['n_seeds'][:] = 100
            for j, c in enumerate(conds):
                if c in ('A_ref', 'REF_ALL', 'CTL_ALL', 'A_ctl', 'P_ref', 'P_ctl'):
                    info['matched'][j] = 80; info['labelled'][j] = 60
                if c in ('S_ctl', 'CTL_ALL'):
                    info['ctl_seeds'][j] = 90
            extra = dict(rand_n=np.full(N, 100), rand_wanted=np.full(N, 100)) if 'S_destr' in conds else {}
            save_npz(d / 'node.npz', conditions=np.array(conds), pred=np.stack([std(node[c]) for c in conds]), n_ref=np.full(N, 100, np.int32), **info, **extra, **base)
            save_npz(d / 'swap.npz', recipient=np.array(ids)[ri], donor=np.array(ids)[di], set=sets, order=order, head_conditions=np.array(heads), head_pred=hp, xm_pred=xm, xm_unaligned=xu,
                     xm_empty=empty, xm_seeds=empty.astype(np.int32), xm_sets=np.array(plan['xm'], dtype='<U4'), xm_unaligned_sets=np.array(plan['xm_unaligned'], dtype='<U4'), **base)
            save_json(d / 'done.json', dict(part='val', whole_fold=True, repro=dict(passed=True), signature=dict(donors_sha256=sha[tag]['sha256'], code={}, checkpoint_sha256='synthetic')))
    t0 = time.time()
    res = ev.main(['--part', 'val', '--iv', str(out / 'run'), '--donors', str(out / 'donors'), '--out', str(out / 'eval')])
    secs = time.time() - t0
    near = lambda a, b: abs(a - b) < 2e-5
    check('synthetic: all four groups with all seeds and folds analysed', set(res['swap']) == set(ev.RUN_GROUPS) and not res['missing'] and len(res['swap']['main_recipe']['runs']) == 5, f'{secs:.0f}s')
    lk = res['swap']['main_recipe']['leakage']
    check('synthetic: G, shares and remainder equal the built-in values (0.5, 0.2, 0.7, 0.1)', near(lk['G_CaMg']['value'], 0.5) and near(lk['bypass_share']['CaMg']['value'], 0.2) and near(lk['concept_share']['CaMg']['value'], 0.7)
          and near(lk['remainder_1_minus_both']['CaMg']['value'], 0.1) and near(lk['G_CaMg']['ci95'][0], 0.5) and near(lk['G_CaMg']['ci95'][1], 0.5), json.dumps({k_: round(lk[k_]['CaMg']['value'], 4) for k_ in ('bypass_share', 'concept_share')}))
    def rows(g, c, s, t='all'):
        return [r for r in res['swap'][g]['rows'] if r['condition'] == c and r['set'] == s and r['donor_table'] == t][0]
    a, b, c_ = rows('main_recipe', 'X_M', 'R5'), rows('main_recipe', 'X_M_unaligned', 'R5'), rows('main_session', 'X_M', 'SR')
    check('synthetic: X-M tau and rho, seeds 0-2 aligned, seed 0 unaligned', all(near(a['salts'][s]['tau']['value'], 0.5) and near(a['salts'][s]['rho']['value'], 0.5) for s in ('CaCl2', 'MgSO4')) and len(a['runs']) == 3
          and near(b['salts']['MgSO4']['tau']['value'], 0.3) and b['runs'] == ['main_recipe_s0'] and len(c_['runs']) == 3 and 'tau' not in c_['salts']['CaCl2'])
    st4 = rows('main_recipe', 'X_C', 'ST4'); same = rows('main_recipe', 'X_C', 'R10', 'same'); other = rows('main_recipe', 'X_C', 'R10', 'other')
    check('synthetic: NaHCO3 has no tau for same-table donors and ST4, and tau 0.7 for other-table donors', st4['salts']['NaHCO3']['tau'] is None and same['salts']['NaHCO3']['tau'] is None and near(other['salts']['NaHCO3']['tau']['value'], 0.7)
          and near(same['salts']['NaHCO3']['abs_change']['value'], 0.0) and len(res['nahco3_xm']) == 2)
    full = rows('main_recipe', 'X_full', 'R10'); q = full['salts']['CaCl2']
    # predictions equal the truth, so |change| = |dy| and dMAE = |dy|
    check('synthetic: dMAE and |change| of the full swap equal the mean |dy|', near(q['dMAE']['value'], q['abs_change']['value']) and q['abs_change']['value'] > 0.2)
    nd = res['node']['main_recipe']
    con = {r['a']: r for r in nd['contrast_reference_minus_control']}
    check('synthetic: node R^2, contrast verdict and phase direction', near(nd['conditions']['D_ref']['metrics']['R2_mean3'], 1.0) and con['D_ref']['verdict']['R2_mean3'] == '把该节点换成参考值能改善预测'
          and con['S_ref']['verdict']['R2_mean3'] == '没有可检出的差别' and nd['phase_direction']['verdict'].startswith('四个变化量') and near(nd['phase_direction']['rows'][0]['mean_change_mM'], -0.1)
          and near(nd['conditions']['P_destr']['abs_change_mM']['CaCl2'], 0.1))
    check('synthetic: no-bypass groups have only the combined conditions and no leakage index', set(res['node']['noglobal']['conditions']) == {'orig', 'H', 'REF_ALL', 'CTL_ALL'} and 'leakage' not in res['swap']['noglobal'])
    return dict(eval_seconds=secs)


# ---------------------------------------------------------------- inputs of the end-to-end self-test
def ids_files(args):
    """12 validation recipes (one replicate each, two replicates of the first two recipes of different tables)."""
    out = SELFTEST / 'iv'; out.mkdir(parents=True, exist_ok=True)
    for tag in ('recipe', 'session'):
        by = {}
        for i in fold_ids(SPLIT_FILE[tag], args.fold, 'val'):
            by.setdefault(recipe_name(i), []).append(i)
        recs = sorted(by, key=lambda r: (int(r.split('_')[1][1:]) % 5, r))[:12]
        ids = [by[r][0] for r in recs] + [by[r][1] for r in recs if len(by[r]) > 1][:2]
        (out / f'ids_{tag}.txt').write_text('\n'.join(sorted(ids)) + '\n')
        check(f'{tag}: validation subset written', len(recs) >= 10, f'{len(ids)} droplets of {len(recs)} recipes -> {out}/ids_{tag}.txt' + (' (R10 shorter than 10: this validation part has too few recipes)' if len(recs) < 11 else ''))
    return {}


def resume(args):
    """two directories hold the same fold computed in one go and in pieces: every array has to be identical."""
    a, b = Path(args.a), Path(args.b)
    for name in ('heads.npz', 'node.npz', 'swap.npz', 'identity.npz', 'maps224.npz'):
        fa, fb = sorted(a.rglob(name)), sorted(b.rglob(name))
        for x in fa:
            y = b / x.relative_to(a)
            if not y.is_file():
                continue
            za, zb = np.load(x), np.load(y)
            diff = [k for k in za.files if not (np.array_equal(za[k], zb[k], equal_nan=True) if za[k].dtype.kind == 'f' else np.array_equal(za[k], zb[k]))]
            check(f'resumed run equals the uninterrupted one: {x.relative_to(a)}', not diff and set(za.files) == set(zb.files), f'differences in {diff}' if diff else f'{len(za.files)} arrays identical')
    return {}


def tree(args):
    """copy of the results tree for eval_tradeoff.py: validation predictions as 'test' predictions, the validation block of
    metrics.json, split files whose test part is the validation part. Nothing of any test set is copied."""
    from eval_config import load_config
    cfg = load_config()
    out = SELFTEST / 'iv' / 'tree'
    net = 'swin_tiny_patch4_window7_224'
    n = 0
    for tag in ('recipe', 'session'):
        sp = json.loads((WORK / SPLIT_FILE[tag]).read_text())
        sp['folds'] = [dict(train=f['train'], val=[], test=f['val']) for f in sp['folds']]
        save_json(out / f'split_{tag}.json', sp)
        prefixes = [cfg['formal']['ours'][tag], cfg['formal']['baselines'][net][tag]] + [cfg['formal']['controls'][l][tag] for l in ('No global bypass', 'No global bypass, concept gradient cut', 'Step losses off, init kept')]
        for pre in prefixes:
            for d in sorted(RESULTS.glob(pre + '_s?')):
                for k in range(5):
                    src, dst = d / f'fold{k}', out / 'results' / d.name / f'fold{k}'
                    if not (src / 'pred_val.npz').is_file():
                        continue
                    dst.mkdir(parents=True, exist_ok=True)
                    (dst / 'pred_test.npz').write_bytes((src / 'pred_val.npz').read_bytes())
                    m = json.loads((src / 'metrics.json').read_text())
                    save_json(dst / 'metrics.json', m.get('val_selected', {}))
                    n += 1
    save_json(out / 'primary.json', dict(splits={t: dict(strongest=net) for t in ('recipe', 'session')}, note='synthetic file for the self-test'))
    check('validation copy of the results tree written', n > 0, f'{n} fold directories -> {out}')
    return dict(folds=n)


# ---------------------------------------------------------------- independent recomputation of an end-to-end validation run
# Everything below is written out again from protocol section 1 (numpy / scipy / loops) and goes through E2EModel.forward(),
# model._rest() and model.head only: no Runner and no function of iv_model.py. It checks the assembled files of iv_run.py,
# i.e. that every number sits at the droplet, transform, donor and condition it claims to belong to.
HEAD_INDEX = {False: dict(cnn=[(0, 1024)], tok=[(1024, 1088)], glob=[(1088, 1216)], stats=[(1216, 1220)], ring=[(1220, 1284)], sem=[(1284, 1540)],
                          C=[(0, 1088), (1216, 1284)], B=[(1088, 1216), (1284, 1540)], full=[(0, 1540)]),
              True: dict(cnn=[(0, 1024)], tok=[(1024, 1088)], stats=[(1088, 1092)], ring=[(1092, 1156)], full=[(0, 1156)])}


def d4(x, t):
    """protocol 0.3.3: rot90 by t // 2, then a flip of the last axis for odd t (identity = 0)."""
    y = np.rot90(x, t // 2, axes=(-2, -1))
    return np.ascontiguousarray(y[..., ::-1] if t % 2 else y)


def d4_inv(x, t):
    y = x[..., ::-1] if t % 2 else x
    return np.ascontiguousarray(np.rot90(y, -(t // 2), axes=(-2, -1)))


def forward_hooked(model, sem, inst=None, droplet=None):
    """E2EModel.forward() under the autocast of evaluate(). inst: given seed cores (H,W); droplet: bool mask (H,W) written
    into channel 0 of the aux output as +30 / -30. -> (output dict, head input)"""
    got = {}
    hooks = [model.head.register_forward_pre_hook(lambda m, i: got.__setitem__('z', i[0].detach().clone()))]
    if droplet is not None:
        def aux_hook(m, i, o):
            o = o.clone(); o[:, 0] = torch.where(droplet, 30.0, -30.0).to(o.dtype)
            return o
        hooks.append(model.aux.register_forward_hook(aux_hook))
    prev = model.seeds
    if inst is not None:
        model.seeds = 'given'
    try:
        with torch.no_grad(), torch.autocast('cpu', dtype=torch.bfloat16):
            out = model(sem, inst[None] if inst is not None else torch.zeros(1, *sem.shape[-2:], dtype=torch.long))
    finally:
        model.seeds = prev
        for h in hooks:
            h.remove()
    return out, got['z'][0]


def net_outputs(model, sem):
    with torch.no_grad(), torch.autocast('cpu', dtype=torch.bfloat16):
        feats = model.unet.encoder(sem); dec = model.unet.decoder(feats)
        return torch.sigmoid(model.unet.segmentation_head(dec)).float(), model.aux(dec).float(), feats[-1].float()


def rest_indep(model, maps, a, deep, sem, inst=None, edit=None):
    """model._rest() with the instance's grow() followed by edit(crystals, comp, emb, maps, rmap). -> conc (7,)"""
    def grow(lab, comp, emb, film, m, rmap, sl=None, feat=None):
        c = type(model).grow(model, lab, comp, emb, film, m, rmap, sl, feat)
        return c if c is None or edit is None else edit(c, comp, emb, m, rmap)
    prev = model.seeds
    model.grow = grow
    if inst is not None:
        model.seeds = 'given'
    try:
        with torch.no_grad(), torch.autocast('cpu', enabled=False):
            out = model._rest(maps, a, deep, sem, None if inst is None else inst[None], None)
    finally:
        model.seeds = prev
        del model.grow
    return out['conc'][0].float()


def indep_edit(M, region, phase, ref, eds, drop):
    """region: None | 'ref' | 'ctl' | 'core' | 'hard'; phase: None | 'ref' | 'ctl' | 'swap' | 'hard'."""
    model = M.model; s = model.scale

    def edit(c, comp, emb, maps, rmap):
        if region in ('ref', 'ctl') or phase in ('ref', 'ctl'):
            match, T, ref_A, ctl_A = brute_regions(c, ref, s)
        if region is not None:
            flat = c['flat']
            if region in ('ref', 'ctl'):
                A = torch.from_numpy(ref_A if region == 'ref' else ctl_A)
            else:
                own = c['own'] & c['valid']
                if region == 'core':
                    A = own
                else:
                    f, v = flat.numpy(), c['A'].numpy()
                    best = np.zeros(maps.shape[-1] * maps.shape[-2], np.float32); np.maximum.at(best, f.ravel(), v.ravel())
                    A = torch.from_numpy((v >= best[f]) & (v > c['film_p'].numpy().ravel()[f])) | own
            A = A.to(c['A'].dtype)
            a = A.sum(-1).clamp(min=1e-4)
            mean = lambda x: (x.reshape(x.shape[0], -1)[:, flat] * A).sum(-1).T / a[:, None]
            mu, nu, cp = mean(comp), mean(emb), mean(maps)
            r = (rmap.reshape(-1)[flat] * A).sum(-1) / a
            logits = model.phase_logits(mu, nu, r, a, None)
            c = dict(c, A=A, area=a, mu=mu, nu=nu, r=r, comp_pred=cp, logits=logits, pi=logits.softmax(-1))
        if phase is not None:
            pi = c['pi'].clone()
            if phase == 'swap':
                pi = torch.stack([pi[:, 1], pi[:, 0], pi[:, 2]], 1)
            elif phase == 'hard':
                pi = torch.eye(3)[pi.argmax(1)]
            else:
                lbl = torch.from_numpy(brute_labels(c, match, T, eds, drop, M.targs.proto0.numpy(), s, M.targs.min_lbl_area))
                ok = lbl >= 0
                pi[ok] = torch.eye(3)[(lbl if phase == 'ref' else pi.argmax(1))[ok]]
            c = dict(c, pi=pi)
        return c
    return edit


def brute_ref_seeds(ref, salt, s=2, cap=800):
    H, W = ref.shape
    ys, xs = np.nonzero(ref)
    cands = []
    for i in np.unique(ref[ys, xs]):
        k = ref[ys, xs] == i
        y, x = ys[k], xs[k]
        v, cy, cx = salt[y, x], y.mean(), x.mean()
        j = min(range(len(y)), key=lambda j: (-v[j], round(float((y[j] - cy) ** 2 + (x[j] - cx) ** 2), 6), y[j], x[j]))
        cands.append((-float(v[j]), int(i), int(y[j]), int(x[j])))
    lab, n = np.zeros((H, W), np.int64), 0
    for _, i, y, x in sorted(cands)[:cap]:
        free = [(p, q) for p in range(max(0, y - s), min(H, y + s + 1)) for q in range(max(0, x - s), min(W, x + s + 1)) if ref[p, q] == i and lab[p, q] == 0]
        if free:
            n += 1
            for p, q in free:
                lab[p, q] = n
    return lab, n


def brute_ctl_seeds(p, n, s=2):
    """p (H,W) float32: seed probability times the predicted droplet."""
    H, W = p.shape
    ys, xs = np.nonzero((p == ndi.maximum_filter(p, size=4 * s + 1, mode='constant', cval=0.0)) & (p > 0))
    lab, k = np.zeros((H, W), np.int64), 0
    for neg, y, x in sorted(zip((-p[ys, xs]).tolist(), ys.tolist(), xs.tolist())):
        if k >= n:
            break
        if lab[y, x]:
            continue
        k += 1
        for q in range(max(0, y - s), min(H, y + s + 1)):
            for r in range(max(0, x - s), min(W, x + s + 1)):
                if p[q, r] > min(0.25, 0.5 * -neg) and lab[q, r] == 0:
                    lab[q, r] = k
    return lab, k


def brute_random_seeds(mask, n, rng, s=2):
    H, W = mask.shape
    pix = np.flatnonzero(mask)
    lab, centres, k = np.zeros((H, W), np.int64), np.zeros((max(n, 1), 2), np.int64), 0
    if n and len(pix):
        for j in rng.permutation(len(pix)):
            y, x = divmod(int(pix[j]), W)
            if k and (np.abs(centres[:k] - (y, x)).max(1) < 2 * s + 1).any():
                continue
            centres[k] = (y, x); k += 1
            lab[max(0, y - s):y + s + 1, max(0, x - s):x + s + 1] = k
            if k == n:
                break
    return lab, k


def brute_shrink(mask):
    if not mask.any():
        return mask.copy()
    H, W = mask.shape
    ys, xs = np.nonzero(mask)
    f = 1 / math.sqrt(2)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float64)
    sy = np.round(ys.mean() + (yy - ys.mean()) / f).astype(np.int64); sx = np.round(xs.mean() + (xx - xs.mean()) / f).astype(np.int64)
    ok = (sy >= 0) & (sy < H) & (sx >= 0) & (sx < W)
    return ok & mask[np.clip(sy, 0, H - 1), np.clip(sx, 0, W - 1)]


def brute_smooth(maps):
    """(7,H,W) -> Gaussian sigma 4 (radius 12, mirrored border), clipped to [0, 1]."""
    return np.clip(np.stack([ndi.gaussian_filter(x.astype(np.float64), 4.0, mode='mirror', truncate=3.0) for x in maps]), 0, 1).astype(np.float32)


def brute_align(donor, dp_donor, dp_recipient):
    if not dp_donor.any() or not dp_recipient.any():
        return donor
    H, W = dp_donor.shape
    geom = lambda m: (np.nonzero(m)[0].mean(), np.nonzero(m)[1].mean(), math.sqrt(m.sum() / math.pi))
    (cyd, cxd, rd), (cyr, cxr, rr) = geom(dp_donor), geom(dp_recipient)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float64)
    coords = [cyd + (yy - cyr) * rd / rr, cxd + (xx - cxr) * rd / rr]
    return np.stack([ndi.map_coordinates(ch.astype(np.float64), coords, order=1, mode='nearest') for ch in donor]).astype(np.float32)


def ring_head(model, z, eds, out, stat29):
    """head output when the 28 zone log means come from the unsmoothed reference maps and the model's droplet and zones."""
    dp, rmap = out['dp'][0], out['rmap'][0]
    values = []
    for zone in (torch.ones_like(rmap), (rmap < 0.5).float(), ((rmap >= 0.5) & (rmap < 0.85)).float(), (rmap >= 0.85).float()):
        w = dp * zone
        values.append(((eds * w[None]).sum((1, 2)) / w.sum().clamp(min=1) + 1e-3).log())
    x = torch.cat(values + [stat29[28:29]])[None]
    z = z.clone()[None]
    lo, hi = HEAD_INDEX[model.no_global]['ring'][0]
    with torch.no_grad():
        z[:, lo:hi] = model.stats_mlp(x)
        return model.decode_conc(model.head(z).float())[0][0]


def outputs(args):
    root = Path(args.a)
    assert SELFTEST.resolve() in root.resolve().parents, 'only validation outputs below the self-test directory'
    runs = args.runs or sorted(p.parent.parent.name for p in root.glob(f'*/fold{args.fold}/done.json'))
    result = {}
    for run in runs:
        t_run = time.time()
        d = root / run / f'fold{args.fold}'
        assert json.loads((d / 'done.json').read_text())['part'] == 'val'
        heads, node, swap, ident = (dict(np.load(d / f'{n}.npz')) for n in ('heads', 'node', 'swap', 'identity'))
        ids = [str(s) for s in heads['sample_ids']]
        tag = run_info(run)[1]
        assert set(ids) <= set(fold_ids(SPLIT_FILE[tag], args.fold, 'val')), 'not validation droplets'
        M = load_run(run, args.fold, 'cpu'); model = M.model
        pos = {s: i for i, s in enumerate(ids)}
        ri = np.array([pos[str(s)] for s in swap['recipient']]); di = np.array([pos[str(s)] for s in swap['donor']])
        sets = np.array([str(s) for s in swap['set']]); order = swap['order']
        conds = [str(c) for c in node['conditions']]
        has_xm = np.isfinite(swap['xm_pred']).all((1, 2))
        # recipients: first one with a same-recipe donor (covers SR), then the first droplet
        chosen = list(dict.fromkeys([int(ri[sets == 'SR'][0])] if (sets == 'SR').any() else []))
        chosen = (chosen + [i for i in range(len(ids)) if i not in chosen])[:args.n]
        picks = {i: [int(np.flatnonzero((ri == i) & (sets == s))[0]) for s in ('R10', 'ST4', 'SR') if ((ri == i) & (sets == s)).any()] for i in chosen}
        need = sorted({ids[i] for i in chosen} | {ids[di[p]] for i in chosen for p in picks[i]})
        drops = {x['sample_id']: x for x in load_droplets(M.args, args.fold, 'val', need, workers=0)}
        worst = {}

        def keep(name, value, ref):
            value = value.numpy() if torch.is_tensor(value) else value
            worst[name] = max(worst.get(name, 0.0), float(np.abs(np.asarray(value, np.float64) - np.asarray(ref, np.float64)).max()))
        counts_ok = True
        for i in chosen:
            drp = drops[ids[i]]
            lab_ref, n_ref = brute_ref_seeds(drp['ref'].numpy(), drp['salt'].numpy())
            counts_ok = counts_ok and n_ref == int(heads['n_ref'][i])
            eds_id = drp['eds'].numpy()
            ref_maps_id = brute_smooth(eds_id)
            sem_id = drp['sem'][None]
            out_id, _ = forward_hooked(model, sem_id)
            inst_id = out_id['inst'][0].numpy()
            K_id = len(np.setdiff1d(np.unique(inst_id), [0]))
            mask_id = (out_id['dp'][0] > 0.5).numpy()
            # identity.npz
            c = out_id['crystals'][0]
            a0, a1 = int(ident['offsets'][i]), int(ident['offsets'][i + 1])
            counts_ok = counts_ok and np.array_equal(ident['seeds'][i], inst_id) and np.array_equal(ident['droplet'][i], mask_id) and a1 - a0 == K_id
            if c is not None:
                for k in ('pi', 'r', 'area', 'att', 'mu'):
                    keep(f'identity.{k}', c[k], ident[k][a0:a1])
                half, grown = np.zeros(inst_id.size, np.int64), np.zeros(inst_id.size, np.int64)
                flat, A, cid = c['flat'].numpy(), c['A'].numpy(), c['ids'].numpy()
                best = np.zeros(inst_id.size, np.float32); np.maximum.at(best, flat.ravel(), A.ravel())
                for k in range(len(cid) - 1, -1, -1):                       # descending: the first seed wins a tie
                    half[flat[k][A[k] >= 0.5]] = cid[k]
                    grown[flat[k][(A[k] >= best[flat[k]]) & (A[k] > c['film_p'].numpy().ravel()[flat[k]])]] = cid[k]
                counts_ok = counts_ok and np.array_equal(half, ident['region_half'][i].ravel()) and np.array_equal(grown, ident['region_argmax'][i].ravel())
            for t in args.transforms:
                sem = torch.from_numpy(d4(drp['sem'].numpy(), t))[None]
                eds = torch.from_numpy(d4(eds_id, t))
                drop = torch.from_numpy(d4(drp['drop'].numpy(), t))
                ref = torch.from_numpy(d4(drp['ref'].numpy(), t))
                out, z = forward_hooked(model, sem)
                orig = out['conc'][0].float()
                keep('node.orig', orig, node['pred'][0, i, t]); keep('heads.pred', orig, heads['pred'][i, t]); keep('heads.z', z, heads['z'][i, t])
                maps, a, deep = net_outputs(model, sem)
                dp_bin = torch.sigmoid(a[0, 0]) > 0.5
                if len(conds) > 1:
                    smooth_pred = torch.from_numpy(brute_smooth(maps[0].numpy()))[None]
                    ref_maps = torch.from_numpy(d4(ref_maps_id, t))[None]
                    p_seed = (torch.sigmoid(a[0, 2]) * dp_bin).numpy()
                    seeds_ref = torch.from_numpy(d4(lab_ref, t))
                    rng = np.random.default_rng([20261129, *parse_sid(ids[i])])
                    memo = {}

                    def ctl():
                        if 'ctl' not in memo:
                            memo['ctl'] = torch.from_numpy(brute_ctl_seeds(p_seed, n_ref)[0])
                        return memo['ctl']

                    def edit(region=None, phase=None):
                        return indep_edit(M, region, phase, ref, eds, drop)

                    def with_drop(mask):
                        a2 = a.clone(); a2[:, 0] = torch.where(mask, 30.0, -30.0)
                        return a2
                    mix = lambda new: torch.stack([new[0, e] if e in (3, 6) else maps[0, e] for e in range(7)])[None]
                    for j, cond in enumerate(conds[1:], 1):
                        if cond in im.NEEDS_REF and n_ref == 0:
                            got = orig
                        elif cond in ('D_ref', 'D_ctl', 'D_destr'):
                            mask = drop > 0.5 if cond == 'D_ref' else dp_bin if cond == 'D_ctl' else torch.from_numpy(brute_shrink(dp_bin.numpy()))
                            got = forward_hooked(model, sem, droplet=mask)[0]['conc'][0].float()
                        elif cond in ('S_ref', 'S_ctl', 'S_destr'):
                            lab = seeds_ref if cond == 'S_ref' else ctl() if cond == 'S_ctl' else torch.from_numpy(d4(brute_random_seeds(mask_id, K_id, rng)[0], t))
                            got = forward_hooked(model, sem, inst=lab)[0]['conc'][0].float()
                        elif cond in ('A_ref', 'A_ctl', 'A_destr'):
                            got = rest_indep(model, maps, a, deep, sem, edit=edit(region='core' if cond == 'A_destr' else cond[2:]))
                        elif cond in ('P_ref', 'P_ctl', 'P_destr'):
                            got = rest_indep(model, maps, a, deep, sem, edit=edit(phase='swap' if cond == 'P_destr' else cond[2:]))
                        elif cond.startswith('M_'):
                            new = ref_maps if cond.startswith('M_ref') else smooth_pred
                            got = rest_indep(model, mix(new) if cond.endswith('MgS') else new, a, deep, sem)
                        elif cond == 'H':
                            got = rest_indep(model, maps, with_drop(dp_bin), deep, sem, edit=edit('hard', 'hard'))
                        elif cond == 'REF_ALL':
                            got = rest_indep(model, ref_maps, with_drop(drop > 0.5), deep, sem, inst=seeds_ref, edit=edit('ref', 'ref'))
                        elif cond == 'CTL_ALL':
                            got = rest_indep(model, smooth_pred, with_drop(dp_bin), deep, sem, inst=ctl(), edit=edit('ctl', 'ctl'))
                        elif cond == 'R_ref':
                            got = ring_head(model, z, eds, out, torch.from_numpy(heads['stat29'][i, t]))
                        elif cond == 'R_donor':
                            p = np.flatnonzero((ri == i) & (sets == 'R10') & (order == 0))
                            zz = z.clone()
                            lo, hi = HEAD_INDEX[model.no_global]['ring'][0]
                            zz[lo:hi] = torch.from_numpy(heads['z'][di[p[0]], t, lo:hi])
                            with torch.no_grad():
                                got = model.decode_conc(model.head(zz[None]).float())[0][0]
                        else:
                            raise ValueError(cond)
                        keep(f'node.{cond}', got, node['pred'][j, i, t])
                for p in picks[i]:                                          # swaps of the element maps
                    if not has_xm[p]:
                        continue
                    donor_sem = torch.from_numpy(d4(drops[ids[di[p]]]['sem'].numpy(), t))[None]
                    donor_maps, donor_a, _ = net_outputs(model, donor_sem)
                    moved = brute_align(donor_maps[0].numpy(), (torch.sigmoid(donor_a[0, 0]) > 0.5).numpy(), dp_bin.numpy())
                    keep(f'swap.X_M[{sets[p]}]', rest_indep(model, torch.from_numpy(np.ascontiguousarray(moved))[None], a, deep, sem), swap['xm_pred'][p, t])
                    if np.isfinite(swap['xm_unaligned'][p]).all():
                        keep(f'swap.X_M_unaligned[{sets[p]}]', rest_indep(model, donor_maps, a, deep, sem), swap['xm_unaligned'][p, t])
        # swaps of the head input: every pair and transform
        z_all = torch.from_numpy(heads['z'])
        for h, cond in enumerate(str(x) for x in swap['head_conditions']):
            zz = z_all[ri].clone()
            for lo, hi in HEAD_INDEX[model.no_global][cond[2:]]:
                zz[..., lo:hi] = z_all[di][..., lo:hi]
            with torch.no_grad():
                got = torch.stack([model.decode_conc(model.head(zz[:, t]).float())[0] for t in range(N_T)], 1)
            keep(f'swap.{cond}', got, swap['head_pred'][h])
        if (d / 'maps224.npz').is_file():
            stored = np.load(d / 'maps224.npz')['maps'][chosen[0]].astype(np.float64)
            acc = 0
            for t in range(N_T):
                m = net_outputs(model, torch.from_numpy(d4(drops[ids[chosen[0]]]['sem'].numpy(), t))[None])[0][0].numpy()
                m = d4_inv(m, t).astype(np.float64)
                acc = acc + m.reshape(7, 224, 4, 224, 4).mean((2, 4))
            keep('maps224', acc / N_T, stored)
        tol = lambda k: 2e-3 if k == 'maps224' else 1e-4
        bad = {k: v for k, v in worst.items() if v > tol(k)}
        n_node = sum(k.startswith('node.') for k in worst)
        check(f'{run}: seeds, droplet, grown regions and counts of identity.npz / heads.npz equal an independent computation', counts_ok, f'{len(chosen)} droplets')
        check(f'{run}: node.npz, swap.npz, heads.npz, identity.npz and maps224.npz equal an independent recomputation', not bad and n_node == len(conds),
              f'{len(chosen)} droplets, transforms {args.transforms}, {n_node} node conditions, {len(swap["head_conditions"])} head swaps over {len(ri)} pairs, '
              f'X-M pairs {sum(int(has_xm[p]) for i in chosen for p in picks[i])}; largest |diff| {max(v for k, v in worst.items() if k != "maps224"):.2e}'
              + (f', maps224 {worst["maps224"]:.2e}' if 'maps224' in worst else '') + (f'; differences above tolerance {bad}' if bad else ''))
        result[run] = dict(max_abs_diff=worst, droplets=[ids[i] for i in chosen], seconds=time.time() - t_run)
    if args.b:
        result['evaluation'] = outputs_eval(root, Path(args.b), args.fold)
    return result


def outputs_eval(root, evdir, fold):
    """point estimates of interventions.json (one fold, every group with one seed or several) recomputed with explicit loops."""
    res = json.loads((evdir / 'interventions.json').read_text())
    assert res['part'] == 'val'
    salts = lambda e: np.stack([(e[..., 0] + e[..., 4]) / 2, (e[..., 1] + (e[..., 2] - 0.5) / 2) / 2, (e[..., 6] + e[..., 3] - 0.25) / 2], -1)
    worst, n = 0.0, 0
    for group, sw in res['swap'].items():
        per_seed = []
        for run in sw['runs']:
            d = root / run / f'fold{fold}'
            heads, node, swap = (dict(np.load(d / f'{k}.npz')) for k in ('heads', 'node', 'swap'))
            ids = [str(s) for s in heads['sample_ids']]
            pos = {s: i for i, s in enumerate(ids)}
            mM = lambda x: salts(np.asarray(x, np.float64).mean(-2) * heads['y_std'] + heads['y_mean'])
            Y = salts(np.asarray(heads['target'], np.float64))
            base = mM(heads['pred'])
            tau = {}
            for h, cond in enumerate(str(x) for x in swap['head_conditions']):
                sw_pred = mM(swap['head_pred'][h])
                num, den, dmae, count = np.zeros(3), np.zeros(3), np.zeros(3), 0
                for p in range(len(swap['set'])):
                    if swap['set'][p] != 'R10':
                        continue
                    i, j = pos[str(swap['recipient'][p])], pos[str(swap['donor'][p])]
                    dy, dh = Y[j] - Y[i], sw_pred[p] - base[i]
                    dy[np.abs(dy) < 1e-9] = 0
                    num += dh * dy; den += dy ** 2; dmae += np.abs(sw_pred[p] - Y[i]) - np.abs(base[i] - Y[i]); count += 1
                tau[cond] = (np.where(den > 0, num / np.where(den > 0, den, 1), np.nan), dmae / count)
            node_r2 = {}
            for k, cond in enumerate(str(x) for x in node['conditions']):
                P = mM(node['pred'][k])
                node_r2[cond] = 1 - ((P - Y) ** 2).sum(0) / ((Y - Y.mean(0)) ** 2).sum(0)
            per_seed.append((tau, node_r2))
        for r in sw['rows']:
            if r['set'] != 'R10' or r['donor_table'] != 'all' or r['condition'].startswith('X_M'):
                continue
            for j, salt in enumerate(('NaHCO3', 'CaCl2', 'MgSO4')):
                t = np.mean([s[0][r['condition']][0][j] for s in per_seed])
                m = np.mean([s[0][r['condition']][1][j] for s in per_seed])
                if r['salts'][salt].get('tau') is not None:
                    worst = max(worst, abs(t - r['salts'][salt]['tau']['value'])); n += 1
                worst = max(worst, abs(m - r['salts'][salt]['dMAE']['value'])); n += 1
        if 'leakage' in sw:
            cm = lambda c: np.array([s[0][c][0][1] + s[0][c][0][2] for s in per_seed])
            g = np.mean((cm('X_C') - cm('X_B')) / cm('X_full')); b = np.mean(cm('X_B') / cm('X_full'))
            worst = max(worst, abs(g - sw['leakage']['G_CaMg']['value']), abs(b - sw['leakage']['bypass_share']['CaMg']['value'])); n += 2
        for cond, e in res['node'].get(group, {}).get('conditions', {}).items():
            for j, salt in enumerate(('NaHCO3', 'CaCl2', 'MgSO4')):
                v = np.mean([s[1][cond][j] for s in per_seed])
                worst = max(worst, abs(v - e['metrics'][f'R2_{salt}'])); n += 1
    check('interventions.json: transfer coefficients, dMAE, G, bypass share and node R^2 equal explicit loops over the files', n > 0 and worst < 1e-8, f'{n} numbers, largest |diff| {worst:.1e}')
    return dict(numbers=n, max_abs_diff=worst)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('stage', choices=['unit', 'timing', 'repro', 'math', 'synthetic', 'ids', 'resume', 'tree', 'outputs'])
    ap.add_argument('--runs', nargs='+'); ap.add_argument('--fold', type=int, default=0); ap.add_argument('--n', type=int, default=2)
    ap.add_argument('--every', type=int, default=1, help='repro: every n-th validation droplet')
    ap.add_argument('--a'); ap.add_argument('--b'); ap.add_argument('--tag', default='')
    ap.add_argument('--device', default='cpu', help='timing only')
    ap.add_argument('--transforms', type=int, nargs='+', default=[0, 5], help='outputs: dihedral transforms to recompute')
    args = ap.parse_args()
    torch.set_num_threads(min(16, int(os.environ.get('OMP_NUM_THREADS', 16))))
    t0 = time.time()
    extra = dict(unit=unit, timing=timing, repro=repro, math=math_checks, synthetic=synthetic, ids=ids_files, resume=resume, tree=tree, outputs=outputs)[args.stage](args)
    failed = [c for c in CHECKS if not c['passed']]
    name = f'iv_selftest_{args.stage}' + (f'_{args.tag}' if args.tag else '')
    save_json(SELFTEST / 'iv' / f'{name}.json', dict(stage=args.stage, argv=sys.argv[1:], seconds=time.time() - t0, torch=torch.__version__, threads=torch.get_num_threads(),
                                                     passed=len(CHECKS) - len(failed), failed=len(failed), checks=CHECKS, result=extra))
    print(f'{args.stage}: {len(CHECKS) - len(failed)} passed, {len(failed)} failed, {time.time() - t0:.0f}s -> {SELFTEST / "iv" / (name + ".json")}')
    sys.exit(1 if failed else 0)


if __name__ == '__main__':
    main()
