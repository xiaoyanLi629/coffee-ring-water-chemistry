#!/usr/bin/env python
"""Crystal stratification and hot-spot-threshold / window-radius sensitivity on all droplets (protocol section 4.1). CPU only.

Inputs: identity.npz of iv_run.py (main_recipe_s0-4) and of infer_crystal.py (abl_r6, r15, r20, z3, z5, seeds 0-2), the
training targets cache/targets_z3, ../droplet_mask/e2e_targets_v2 (z=4), cache/targets_z5, the registered EDS maps
(CoffeeRingDataset), the phase centroids of the fold and, for the check, metrics.json.

usage (cwd = revision/work):
  OMP_NUM_THREADS=1 python scripts/rev_extra/eval_crystal_strata.py --part test --workers 12
  If the check below fails for a main run (identity.npz of iv_run.py), make the main-run identity files with the batch size
  of the training evaluation and point --main_dir at them:
  python scripts/rev_extra/infer_crystal.py --part test --device cuda --runs main_recipe_s0 main_recipe_s1 main_recipe_s2 \
      main_recipe_s3 main_recipe_s4 --out results/rev_extra/crystal_main_b8
  OMP_NUM_THREADS=1 python scripts/rev_extra/eval_crystal_strata.py --part test --workers 12 --main_dir results/rev_extra/crystal_main_b8
  self-test: scripts/rev_extra/st_crystal.py (validation droplets; the identity files made on the CPU are compared with
  values that train.evaluate() gives on the same machine, passed with --results, because CPU and GPU bfloat16 differ).

Definitions (reference and seed scores exactly as seed_scores() / crystal_terms() of src/e2e/train.py at 896 px; all areas
below are in 448-px units = 896-px count / 4):
  reference instance  4-connected component of salt > 0.5 inside drop_hull, area >= 3, 12 or 50; z = 3, 4, 5.
  area bins           3-4, 5-9, 10-19, 20-49, >= 50.
  reference phase     nearest centroid (cache/phases/recipe_fold{k}.json) of the mean log-enrichment of the registered EDS
                      (blurred sigma 1) over the whole instance; area < 5 = unlabelled.
  seed recall         reference instances touched by the seeds inside drop_hull dilated by 1 px (2 px at 896).
  seed precision      seeds inside drop_hull touching (salt > 0.25 inside drop_hull) dilated by 1 px.
  matching            per seed the largest instance id within d^2 <= 2.5 (448 units) of the seed centre, inside the window.
  region IoU          pixels with soft assignment A >= 0.5 against the matched instance: "window" = instance clipped to the
                      seed window without other seeds' cores (as in training); "full" = the whole instance.
  coverage            fraction of a whole instance covered by all predicted regions (A >= 0.5; also by the grown regions,
                      A largest and above the film probability).
  beyond window       share of matched seed-instance pairs (and of matched instances, all their seeds) whose instance has
                      pixels outside the circular seed window (radius of the run).
  phase               predicted = argmax of the phase probabilities; label "window" = nearest centroid over the clipped
                      instance with area >= 5 (the training definition, metrics.json phase_bacc); label "full" = reference
                      phase of the whole instance.
Aggregation: "pooled" merges instances / seed-instance pairs / seeds over all droplets of all folds; "droplet average" is
the train.py convention (per-droplet value, mean over the droplets of a fold that have one; phase balanced accuracy pooled
within the fold), averaged over folds. Every seed run is computed first, then the mean over seeds. Differences sensitivity
minus main (main seeds 0-2) with the recipe bootstrap of eval_common (1000 resamples, seed 0), paired.

Before any summary is written, the droplet-average values at the run's own threshold and area >= 3 are compared with
metrics.json (val_selected for --part val): seed recall, seed precision, region IoU, phase balanced accuracy (also with
the nearest prototype) and droplet IoU must differ by less than 0.002; a failure of a main-model run stops the program.

Outputs: <work_out>/ref/fold<k>.npz and runs/<run>_fold<k>.npz (resumable), <out>/crystal_strata.{json,md,csv} and
crystal_strata_check.json.
"""
import argparse
import csv
import hashlib
import json
import math
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
os.environ['COFFEE_PRECACHE'] = '/nonexistent/coffee_precache'
os.environ.setdefault('NO_ALBUMENTATIONS_UPDATE', '1')

import cv2                                             # noqa: E402
import numpy as np                                     # noqa: E402
import torch                                           # noqa: E402
from scipy import ndimage as ndi                       # noqa: E402

HERE = Path(__file__).resolve()
WORK = HERE.parents[2]
REV = WORK.parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(WORK / 'scripts' / 'rev'))
sys.path.insert(0, str(WORK / 'src'))
import infer_crystal as IC                             # noqa: E402  (run families, atomic writers, self-test guard)
from eval_common import ci_of, recipe_resamples        # noqa: E402
from common.smooth import gblur                        # noqa: E402
from data.dataset import CoffeeRingDataset             # noqa: E402
from data.splits import load_split                     # noqa: E402
from e2e.model import EPS                              # noqa: E402

H = W = 896
NPIX = H * W
S2 = 4                                                 # 896 px per 448 px
Z = (3, 4, 5)
AMIN = (3, 12, 50)
VAR = [(z, a) for z in Z for a in AMIN]
COMMON = VAR.index((4, 3))
TDIR = {3: 'cache/targets_z3', 4: '../droplet_mask/e2e_targets_v2', 5: 'cache/targets_z5'}
AREA_EDGES = (5, 10, 20, 50)
AREA_BINS = ['3-4', '5-9', '10-19', '20-49', '>=50']
PHASES = ['gypsum', 'halite', 'other']
PHASE_STRATA = PHASES + ['unlabelled']
PAREA_EDGES = (3, 5, 10, 20, 50)
PAREA_BINS = ['<3', '3-4', '5-9', '10-19', '20-49', '>=50']
MIN_LBL = 5                                            # min_lbl_area of training, 448 units
TOL = 0.002
CHECKED = ('seed_recall', 'seed_precision', 'region_iou', 'phase_bacc', 'phase_bacc_nearest_proto', 'drop_iou')
MAIN_RUNS = [f'main_recipe_s{s}' for s in range(5)]
SENS = ['r6', 'r15', 'r20', 'z3', 'z5']
ALL_RUNS = MAIN_RUNS + [f'abl_{x}_s{s}' for x in SENS for s in range(3)]
GROUPS = {'main': MAIN_RUNS, 'main_s012': MAIN_RUNS[:3], **{x: [f'abl_{x}_s{s}' for s in range(3)] for x in SENS}}
GROUP_LABEL = {'main': 'Main model (R=10, z=4), 5 seeds', 'main_s012': 'Main model, seeds 0-2', 'r6': 'Window radius 6', 'r15': 'Window radius 15',
               'r20': 'Window radius 20', 'z3': 'Hot-spot threshold z=3', 'z5': 'Hot-spot threshold z=5'}

# statistics of one droplet, one reference variant: an overall block, 5 area blocks, 4 phase blocks, and extra columns
BLOCK = (['n_inst', 'n_det', 'cov', 'cov_grown', 'inst_matched', 'inst_beyond', 'n_pair', 'iou_window', 'iou_full', 'pair_beyond']
         + [f'confW{i}{j}' for i in range(3) for j in range(3)] + [f'confF{i}{j}' for i in range(3) for j in range(3)])
NB = len(BLOCK)
BI = {k: i for i, k in enumerate(BLOCK)}
N_STRATA = 1 + len(AREA_BINS) + len(PHASE_STRATA)
EXTRA = [f'confB{i}{j}' for i in range(3) for j in range(3)] + ['recall_d', 'recall_valid', 'iouw_d', 'iouf_d', 'iou_valid']
EI = {k: N_STRATA * NB + i for i, k in enumerate(EXTRA)}
NV = N_STRATA * NB + len(EXTRA)
# statistics of one droplet, one threshold, independent of the minimum area: the seeds
SEEDC = (['n', 'on', 'prec_d', 'prec_valid', 'nseeds', 'drop_iou'] + [f'{k}_a{i}' for i in range(len(PAREA_BINS)) for k in ('n', 'on')]
         + [f'{k}_p{i}' for i in range(3) for k in ('n', 'on')])
SI = {k: i for i, k in enumerate(SEEDC)}
NS = len(SEEDC)


def own_variant(run):
    fam = IC.run_family(run)[0]
    return VAR.index(({'abl_z3': 3, 'abl_z5': 5}.get(fam, 4), 3))


def up(a):
    """448 -> 896, nearest neighbour (the resize of E2EDataset)."""
    return np.repeat(np.repeat(a, 2, 0), 2, 1)


CROSS = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], np.uint8)


def dilate2(mask):
    """scipy.ndimage.binary_dilation(mask, iterations=2) (cross structure), faster."""
    return cv2.dilate(mask.astype(np.uint8), CROSS, iterations=2) > 0


def _worker_init():
    torch.set_num_threads(1)
    cv2.setNumThreads(0)


# ---------------------------------------------------------------- reference data of one droplet (independent of the model)
def reference_droplet(task):
    key, proto = task                                  # (table, sample, replicate), (3,7) log centroids float32
    root = WORK / 'data'
    ds = CoffeeRingDataset(str(root), [key], (H, W), augment=False, eds_align=str(root / 'derived/eds_registration.json'))
    assert len(ds.samples) == 1, key
    s = ds.samples[0]
    align = ds.eds_align[str(Path(s['sem']).parent.relative_to(ds.root))]
    eds = torch.from_numpy(np.ascontiguousarray(ds._eds_stack(s['eds'], align))).permute(2, 0, 1).float().clamp_(0, 1)   # as __getitem__
    name = f"Table_{key[0]}__Sample_{key[1]}__{s['rep']}"
    drop448, salt448 = None, {}
    for z in Z:
        with np.load(WORK / TDIR[z] / f'{name}.npz') as f:
            d, salt448[z] = f['drop_hull'], f['salt']
        if drop448 is None:
            drop448 = d
        assert np.array_equal(d, drop448), (name, 'drop_hull differs between the target directories')
    return reference_from_arrays(eds, drop448, salt448, proto)


def reference_from_arrays(eds, drop448, salt448, proto):
    """eds (7,896,896) float tensor in [0,1], drop448 (448,448), salt448 {z: (448,448) 0-255}, proto (3,7) log centroids."""
    salt = {z: up(salt448[z]).astype(np.float32) / 255.0 for z in Z}
    drop = up(drop448.astype(np.float32)) > 0
    dt = torch.from_numpy(drop.astype(np.float32))
    dmean = (eds * dt[None]).sum((1, 2)) / dt.sum().clamp(min=1)
    ct = ((gblur(eds[None], 2.0)[0] + EPS) / (dmean[:, None, None] + EPS)).log().reshape(7, -1).numpy()
    union = np.zeros((H, W), bool)
    for z in Z:
        union |= (salt[z] > 0.5) & drop
    uidx = np.flatnonzero(union).astype(np.int32)
    uct = ct[:, uidx].T.astype(np.float32)
    out = dict(uidx=uidx, uct=uct, drop=np.packbits(drop.ravel()),
               dil=np.stack([np.packbits(ndi.binary_dilation((salt[z] > 0.25) & drop, iterations=2).ravel()) for z in Z]))
    for z in Z:
        lab, n = ndi.label((salt[z] > 0.5) & drop)
        size = np.bincount(lab.ravel(), minlength=n + 1)
        for a in AMIN:
            v = VAR.index((z, a))
            keep = size >= a * S2; keep[0] = False
            lut = np.zeros(n + 1, np.int32); lut[keep] = np.arange(1, keep.sum() + 1)     # order preserved (matching takes the max id)
            l2 = lut[lab].ravel()
            idx = np.flatnonzero(l2).astype(np.int32)
            lb = l2[idx]
            area = size[keep].astype(np.int64)
            assert (area % S2 == 0).all()
            k = len(area)
            comp = np.stack([np.bincount(lb - 1, weights=ct[c, idx].astype(np.float64), minlength=k) for c in range(7)], 1) / np.maximum(area, 1)[:, None] if k else np.zeros((0, 7))
            phase = ((comp.astype(np.float32)[:, None, :] - proto[None]) ** 2).sum(-1).argmin(1).astype(np.int8) if k else np.zeros(0, np.int8)
            phase[area < MIN_LBL * S2] = -1
            out[f'idx{v}'], out[f'lab{v}'], out[f'area{v}'], out[f'phase{v}'] = idx, lb.astype(np.int32), area, phase
    return out


def pack_reference(rows, ids):
    d = dict(sample_ids=np.array(ids), uoff=np.concatenate([[0], np.cumsum([len(r['uidx']) for r in rows])]),
             uidx=np.concatenate([r['uidx'] for r in rows]), uct=np.concatenate([r['uct'] for r in rows]),
             drop=np.stack([r['drop'] for r in rows]), dil=np.stack([r['dil'] for r in rows]))
    for v in range(len(VAR)):
        d[f'poff{v}'] = np.concatenate([[0], np.cumsum([len(r[f'idx{v}']) for r in rows])])
        d[f'ioff{v}'] = np.concatenate([[0], np.cumsum([len(r[f'area{v}']) for r in rows])])
        for k in ('idx', 'lab', 'area', 'phase'):
            d[f'{k}{v}'] = np.concatenate([r[f'{k}{v}'] for r in rows])
    return d


# ---------------------------------------------------------------- one seed run on one droplet
def disk_offsets(R):
    dy, dx = np.mgrid[-R:R + 1, -R:R + 1]
    keep = dy ** 2 + dx ** 2 <= R * R
    return dy[keep], dx[keep]


def seed_windows(seeds_flat, ids, off):
    """windows of the seeds exactly as in E2EModel.grow(): float32 centroids of the cores, offsets about the rounded centre,
    pixels of other cores excluded. -> flat (K,O), valid, inimage, near (d^2 <= 2.5 s^2 inside the valid window)."""
    nz = np.flatnonzero(seeds_flat)
    vals = seeds_flat[nz].astype(np.int64)
    m = int(vals.max()) + 1 if len(vals) else 1
    cnt = np.bincount(vals, minlength=m)
    assert np.array_equal(np.flatnonzero(cnt[1:] > 0) + 1, ids), 'crystal ids differ from the seed map'
    sy = np.bincount(vals, weights=nz // W, minlength=m)[ids].astype(np.float32) / cnt[ids].astype(np.float32)
    sx = np.bincount(vals, weights=nz % W, minlength=m)[ids].astype(np.float32) / cnt[ids].astype(np.float32)
    py = np.rint(sy).astype(np.int64)[:, None] + off[0][None]
    px = np.rint(sx).astype(np.int64)[:, None] + off[1][None]
    inimg = (py >= 0) & (py < H) & (px >= 0) & (px < W)
    flat = np.clip(py, 0, H - 1) * W + np.clip(px, 0, W - 1)
    d2 = (py.astype(np.float32) - sy[:, None]) ** 2 + (px.astype(np.float32) - sx[:, None]) ** 2
    lab_at = seeds_flat[flat]
    valid = inimg & ((lab_at == 0) | (lab_at == ids[:, None]))
    near = (d2 <= np.float32(2.5 * S2)) & valid
    return flat, valid, inimg, near


class Buffers:
    def __init__(self):
        self.ref = np.zeros(NPIX, np.int32)
        self.pos = np.full(NPIX, -1, np.int64)


def run_droplet(buf, run, ref_i, identity, off, proto, want_pairs=False):
    """ref_i: reference data of the droplet; identity: dict(seeds, half, argm (896x896), ids, pi, mu, drop_iou).
    -> (V (9, NV), S (3, NS))[, per-variant match details when want_pairs]"""
    drop = np.unpackbits(ref_i['drop'])[:NPIX].astype(bool)
    dil = [np.unpackbits(x)[:NPIX].astype(bool) for x in ref_i['dil']]
    seeds = identity['seeds'].ravel().astype(np.int64)
    half = identity['half'].ravel().astype(np.int64)
    argm = identity['argm'].ravel() > 0
    ids = identity['ids'].astype(np.int64)
    pi, mu = identity['pi'].astype(np.float32), identity['mu'].astype(np.float32)
    K = len(ids)
    pred = pi.argmax(1) if K else np.zeros(0, np.int64)
    base = ((mu[:, None, :] - proto[None]) ** 2).sum(-1).argmin(1) if K else np.zeros(0, np.int64)
    lab_in = np.where(drop, seeds, 0)
    nz_in = np.flatnonzero(lab_in)
    did = np.unique(lab_in[nz_in])
    dil_seed = dilate2((lab_in > 0).reshape(H, W)).ravel()
    M = int(max(ids.max() if K else 0, half.max())) + 1
    half_area = np.bincount(half[half > 0], minlength=M)
    row_of = np.zeros(M, np.int64); row_of[ids] = np.arange(K)

    S = np.zeros((len(Z), NS))
    for zi in range(len(Z)):
        s = S[zi]
        s[SI['nseeds']] = len(did); s[SI['drop_iou']] = identity['drop_iou']
        if len(did):
            on = np.bincount(lab_in[nz_in], weights=dil[zi][nz_in], minlength=M)[did] > 0
            s[SI['n']], s[SI['on']] = len(did), on.sum()
            s[SI['prec_d']], s[SI['prec_valid']] = on.mean(), 1
            ab = np.digitize(half_area[did] / S2, PAREA_EDGES)
            for i in range(len(PAREA_BINS)):
                s[SI[f'n_a{i}']], s[SI[f'on_a{i}']] = (ab == i).sum(), on[ab == i].sum()
            pp = pred[row_of[did]]
            for i in range(3):
                s[SI[f'n_p{i}']], s[SI[f'on_p{i}']] = (pp == i).sum(), on[pp == i].sum()

    if K:
        flat, valid, inimg, near = seed_windows(seeds, ids, off)
        ncol = np.flatnonzero(off[0] ** 2 + off[1] ** 2 <= 25)      # every pixel with d^2 <= 10 of the centre lies in these
        flat_n, near_n = flat[:, ncol], near[:, ncol]
    uidx = ref_i['uidx']; uct = ref_i['uct']
    buf.pos[uidx] = np.arange(len(uidx))
    V = np.zeros((len(VAR), NV))
    details = []
    for v, (z, amin) in enumerate(VAR):
        idx, lb, area, phase = ref_i[f'idx{v}'], ref_i[f'lab{v}'], ref_i[f'area{v}'], ref_i[f'phase{v}'].astype(np.int64)
        n = len(area)
        buf.ref[idx] = lb
        area0 = np.concatenate([[0], area])
        # ---- instances
        det = np.zeros(n + 1, bool)
        if len(did):
            det[lb[dil_seed[idx]]] = True
        cov = np.bincount(lb, weights=half[idx] > 0, minlength=n + 1)[1:] / np.maximum(area, 1)
        cov_g = np.bincount(lb, weights=argm[idx], minlength=n + 1)[1:] / np.maximum(area, 1)
        # ---- matching of seeds to instances
        match = (buf.ref[flat_n] * near_n).max(1).astype(np.int64) if K else np.zeros(0, np.int64)
        m = np.flatnonzero(match > 0)
        mi = match[m]
        nm = len(m)
        if nm:
            same = buf.ref[flat[m]] == mi[:, None]
            T = same & valid[m]
            ta = T.sum(1)
            n_disk = (same & inimg[m]).sum(1)
            beyond = (n_disk < area0[mi]).astype(np.float64)
            rh = half[idx]; sel = rh > 0
            keys, cnts = np.unique(rh[sel] * (n + 1) + lb[sel], return_counts=True)
            q = ids[m] * (n + 1) + mi
            inter = np.zeros(nm)
            if len(keys):
                j = np.minimum(np.searchsorted(keys, q), len(keys) - 1)
                inter = np.where(keys[j] == q, cnts[j], 0).astype(np.float64)
            a_k = half_area[ids[m]]
            iou_w = inter / np.maximum(a_k + ta - inter, 1)
            iou_f = inter / np.maximum(a_k + area0[mi] - inter, 1)
            ki, oi = np.nonzero(T)
            p = buf.pos[flat[m][ki, oi]]
            assert (p >= 0).all()
            sums = np.stack([np.bincount(ki, weights=uct[p, c].astype(np.float64), minlength=nm) for c in range(7)], 1)
            cbT = (sums / np.maximum(ta, 1)[:, None]).astype(np.float32)
            lbl = ((cbT[:, None, :] - proto[None]) ** 2).sum(-1).argmin(1)
            lbl[ta < MIN_LBL * S2] = -1
        else:
            ta = beyond = iou_w = iou_f = np.zeros(0); lbl = np.zeros(0, np.int64)
        pm = pred[m]
        matched = np.zeros(n + 1, bool); matched[mi] = True
        all_beyond = np.ones(n + 1); np.minimum.at(all_beyond, mi, beyond)
        inst_beyond = (matched & (all_beyond > 0))[1:]
        # ---- strata: 0 overall, 1..5 area bin, 6..9 phase of the whole instance
        ga = 1 + np.digitize(area / S2, AREA_EDGES)
        gp = 1 + len(AREA_BINS) + np.where(phase < 0, 3, phase)
        row = V[v]
        for gi, gm in ((np.zeros(n, np.int64), np.zeros(nm, np.int64)), (ga, ga[mi - 1]), (gp, gp[mi - 1])):
            bc = lambda g, w=None: np.bincount(g, weights=w, minlength=N_STRATA)
            cols = dict(n_inst=bc(gi), n_det=bc(gi, det[1:]), cov=bc(gi, cov), cov_grown=bc(gi, cov_g), inst_matched=bc(gi, matched[1:]),
                        inst_beyond=bc(gi, inst_beyond), n_pair=bc(gm), iou_window=bc(gm, iou_w), iou_full=bc(gm, iou_f), pair_beyond=bc(gm, beyond))
            used = np.unique(np.concatenate([gi, gm]))
            for k, val in cols.items():
                row[used * NB + BI[k]] = val[used]
            for tag, lab_ in (('W', lbl), ('F', phase[mi - 1] if nm else lbl)):
                ok = lab_ >= 0
                conf = np.bincount(gm[ok] * 9 + lab_[ok] * 3 + pm[ok], minlength=N_STRATA * 9).reshape(N_STRATA, 9)
                start = BI[f'conf{tag}00']
                for g in used:
                    row[g * NB + start:g * NB + start + 9] = conf[g]
        ok = lbl >= 0
        row[EI['confB00']:EI['confB00'] + 9] = np.bincount(lbl[ok] * 3 + base[m][ok], minlength=9)
        if n and len(did):
            row[EI['recall_d']], row[EI['recall_valid']] = det[1:].mean(), 1
        if nm:
            row[EI['iouw_d']], row[EI['iouf_d']], row[EI['iou_valid']] = iou_w.mean(), iou_f.mean(), 1
        if want_pairs:
            details.append(dict(match=match, ta=ta, iou_w=iou_w, lbl=lbl, det=det[1:]))
        buf.ref[idx] = 0
    buf.pos[uidx] = -1
    return (V, S, details) if want_pairs else (V, S)


def load_reference(path):
    with np.load(path) as z:
        d = {k: z[k] for k in z.files}
    return d


def reference_of(ref, i):
    """reference data of droplet i from the packed fold arrays."""
    a, b = ref['uoff'][i], ref['uoff'][i + 1]
    out = dict(uidx=ref['uidx'][a:b], uct=ref['uct'][a:b], drop=ref['drop'][i], dil=ref['dil'][i])
    for v in range(len(VAR)):
        a, b = ref[f'poff{v}'][i], ref[f'poff{v}'][i + 1]
        out[f'idx{v}'], out[f'lab{v}'] = ref[f'idx{v}'][a:b], ref[f'lab{v}'][a:b]
        a, b = ref[f'ioff{v}'][i], ref[f'ioff{v}'][i + 1]
        out[f'area{v}'], out[f'phase{v}'] = ref[f'area{v}'][a:b], ref[f'phase{v}'][a:b]
    return out


def run_settings(run, fold, results):
    path = Path(results) / run / f'fold{fold}' / 'best.pt'
    fam, seed = IC.run_family(run)
    R, tdir = IC.FAMILIES[fam]
    ck = torch.load(path, map_location='cpu', weights_only=False, mmap=True)
    a = ck['args']
    want = dict(fold=fold, seed=seed, split=IC.SPLIT, R=R, target_dir=tdir, size=896, seeds='pred', drop_key='drop_hull',
                proto=f'cache/phases/recipe_fold{fold}.json', phase_label='ref', min_lbl_area=float(MIN_LBL), no_crystals=False, fixed_disk=0.0,
                eds_align='data/derived/eds_registration.json', root='data')
    bad = {k: (a.get(k), v) for k, v in want.items() if a.get(k) != v}
    assert not bad, f'{run} fold {fold}: unexpected settings (found, expected) {bad}'
    return int(a['R'])


def proto_of(fold):
    ph = json.loads((WORK / f'cache/phases/recipe_fold{fold}.json').read_text())
    assert [x.split()[0] for x in ph['names']] == PHASES, ph['names']
    return np.log(np.array(ph['centroids_enrichment'], np.float32))


def analyse_run(task):
    run, fold, id_file, ref_file, results, out_file, sig = task
    if out_file.is_file():
        with np.load(out_file) as z:
            if str(z['signature']) == sig:
                return run, fold, 'skipped', 0.0
    t0 = time.time()
    R = run_settings(run, fold, results)
    off = disk_offsets(R * 2)
    proto = proto_of(fold)
    ref = load_reference(ref_file)
    with np.load(id_file) as z:
        I = {k: z[k] for k in ('sample_ids', 'offsets', 'drop_iou', 'ids', 'pi', 'mu', 'seeds', 'region_half', 'region_argmax')}
    ids = [str(s) for s in ref['sample_ids']]
    pos = {str(s): i for i, s in enumerate(I['sample_ids'])}
    assert set(pos) == set(ids), f'{id_file}: droplets differ from the reference droplets of the fold'
    buf = Buffers()
    V, S = [], []
    for j, sid in enumerate(ids):
        i = pos[sid]
        a, b = I['offsets'][i], I['offsets'][i + 1]
        ident = dict(seeds=I['seeds'][i], half=I['region_half'][i], argm=I['region_argmax'][i], ids=I['ids'][a:b], pi=I['pi'][a:b], mu=I['mu'][a:b],
                     drop_iou=float(I['drop_iou'][i]))
        v, s = run_droplet(buf, run, reference_of(ref, j), ident, off, proto)
        V.append(v); S.append(s)
    IC.save_npz(out_file, V=np.stack(V), S=np.stack(S), sample_ids=np.array(ids), signature=np.array(sig))
    return run, fold, 'computed', time.time() - t0


# ---------------------------------------------------------------- metrics from summed statistics (vectorised over leading axes)
def _div(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return np.where(b > 0, a / np.where(b > 0, b, 1), np.nan)


def conf_scores(c):
    """c (..., 9) rows = label, columns = prediction -> (balanced accuracy over the classes present, per-class recall (...,3), n)."""
    c = np.asarray(c, float).reshape(c.shape[:-1] + (3, 3))
    row = c.sum(-1)
    rec = _div(np.einsum('...ii->...i', c), row)
    present = (row > 0).sum(-1)
    return _div(np.nansum(rec, -1), present), rec, row.sum(-1)


def block_metrics(b):
    """b (..., NB) summed statistics of one stratum -> dict of metrics."""
    g = lambda k: b[..., BI[k]]
    out = dict(n_instances=g('n_inst'), recall=_div(g('n_det'), g('n_inst')), coverage=_div(g('cov'), g('n_inst')),
               coverage_grown=_div(g('cov_grown'), g('n_inst')), matched_share=_div(g('inst_matched'), g('n_inst')),
               beyond_window_instances=_div(g('inst_beyond'), g('inst_matched')), n_pairs=g('n_pair'), iou_window=_div(g('iou_window'), g('n_pair')),
               iou_full=_div(g('iou_full'), g('n_pair')), beyond_window_pairs=_div(g('pair_beyond'), g('n_pair')))
    for tag, name in (('W', 'phase_window'), ('F', 'phase_full')):
        i = BI[f'conf{tag}00']
        bacc, rec, n = conf_scores(b[..., i:i + 9])
        out[f'{name}_bacc'], out[f'{name}_n'] = bacc, n
        out.update({f'{name}_recall_{p}': rec[..., k] for k, p in enumerate(PHASES)})
    return out


STRATA = [('overall', 'all')] + [('area', a) for a in AREA_BINS] + [('phase', p) for p in PHASE_STRATA]


def pooled_metrics(V, S):
    """V (..., NV), S (..., NS) summed over droplets -> {(stratum type, stratum): {metric: value}}."""
    out = {key: block_metrics(V[..., g * NB:(g + 1) * NB]) for g, key in enumerate(STRATA)}
    out[('overall', 'all')]['precision'] = _div(S[..., SI['on']], S[..., SI['n']])
    out[('overall', 'all')]['n_seeds_total'] = S[..., SI['n']]
    out[('overall', 'all')]['phase_nearest_bacc'] = conf_scores(V[..., EI['confB00']:EI['confB00'] + 9])[0]
    for i, a in enumerate(PAREA_BINS):
        out[('predicted_area', a)] = dict(n_seeds=S[..., SI[f'n_a{i}']], precision=_div(S[..., SI[f'on_a{i}']], S[..., SI[f'n_a{i}']]))
    for i, p in enumerate(PHASES):
        out[('predicted_phase', p)] = dict(n_seeds=S[..., SI[f'n_p{i}']], precision=_div(S[..., SI[f'on_p{i}']], S[..., SI[f'n_p{i}']]))
    return out


def fold_metrics(V, S, n):
    """train.py convention from the sums of one fold (n = number of droplets in it, an array for resamples)."""
    conf = V[..., BI['confW00']:BI['confW00'] + 9]
    return dict(seed_recall=_div(V[..., EI['recall_d']], V[..., EI['recall_valid']]), seed_precision=_div(S[..., SI['prec_d']], S[..., SI['prec_valid']]),
                n_seeds=_div(S[..., SI['nseeds']], n), region_iou=_div(V[..., EI['iouw_d']], V[..., EI['iou_valid']]),
                region_iou_full=_div(V[..., EI['iouf_d']], V[..., EI['iou_valid']]), phase_bacc=conf_scores(conf)[0],
                phase_bacc_nearest_proto=conf_scores(V[..., EI['confB00']:EI['confB00'] + 9])[0], n_phase_lbl=conf.sum(-1),
                drop_iou=_div(S[..., SI['drop_iou']], n))


class Run:
    def __init__(self, V, S):
        self.V, self.S = V, S                        # lists over folds: (N_f, 9, NV), (N_f, 3, NS)

    def values(self, v, weights=None):
        """metrics at reference variant v. weights: per fold (B, N_f) multiplicities of a bootstrap resample, or None."""
        zi = Z.index(VAR[v][0])
        if weights is None:
            fv = [x[:, v].sum(0) for x in self.V]; fs = [x[:, zi].sum(0) for x in self.S]; n = [len(x) for x in self.V]
        else:
            fv = [w @ x[:, v] for w, x in zip(weights, self.V)]; fs = [w @ x[:, zi] for w, x in zip(weights, self.S)]
            n = [w.sum(1) for w in weights]
        pooled = pooled_metrics(sum(fv), sum(fs))
        per = [fold_metrics(a, b, m) for a, b, m in zip(fv, fs, n)]
        avg = {k: np.mean(np.stack([np.asarray(p[k], float) for p in per]), 0) for k in per[0]}
        return pooled, avg


def mean_of(dicts):
    return {k: np.mean(np.stack([np.asarray(d[k], float) for d in dicts]), 0) for k in dicts[0]}


def group_values(runs, v, weights=None):
    vals = [r.values(v, weights) for r in runs]
    pooled = {key: mean_of([x[0][key] for x in vals]) for key in vals[0][0]}
    return pooled, mean_of([x[1] for x in vals]), vals


def clean(x):
    if isinstance(x, dict): return {str(k): clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)): return [clean(v) for v in x]
    if isinstance(x, np.ndarray): return clean(x.tolist())
    if isinstance(x, np.integer): return int(x)
    if isinstance(x, np.bool_): return bool(x)
    if isinstance(x, (float, np.floating)): return float(x) if math.isfinite(x) else None
    return x


def f3(x):
    return '--' if x is None or not math.isfinite(float(x)) else f'{float(x):.3f}'


def table(header, rows):
    return ['| ' + ' | '.join(header) + ' |', '|' + '---|' * len(header)] + ['| ' + ' | '.join(str(c) for c in r) + ' |' for r in rows] + ['']


def check_against_metrics(runs, fold_ids, args):
    """droplet-average values of every whole fold at the run's own reference against metrics.json."""
    rows, failed_main = [], []
    for run, R_ in runs.items():
        v = own_variant(run); zi = Z.index(VAR[v][0])
        for j, fold in enumerate(args.folds):
            whole = len(fold_ids[fold]) == len(load_split(str(WORK / IC.SPLIT), fold)[{'val': 1, 'test': 2}[args.part]]) * 5
            if not whole:
                rows.append(dict(run=run, fold=fold, compared=False, reason='subset of the fold'))
                continue
            got = fold_metrics(R_.V[j][:, v].sum(0), R_.S[j][:, zi].sum(0), len(fold_ids[fold]))
            m = json.loads((Path(args.results) / run / f'fold{fold}' / 'metrics.json').read_text())
            m = m if args.part == 'test' else m['val_selected']
            stored = dict(seed_recall=m['seed_recall'], seed_precision=m['seed_precision'], n_seeds=m['n_seeds'], region_iou=m['region_iou']['grown'],
                          phase_bacc=m['phase_bacc'], phase_bacc_nearest_proto=m['phase_bacc_nearest_proto'], n_phase_lbl=m['n_phase_lbl'], drop_iou=m['drop_iou'])
            vals = {k: dict(computed=float(got[k]), stored=float(stored[k]), difference=float(got[k]) - float(stored[k])) for k in stored}
            ok = all(abs(vals[k]['difference']) < TOL for k in CHECKED)
            rows.append(dict(run=run, fold=fold, compared=True, passed=bool(ok), values=vals))
            if not ok and run.startswith('main_recipe'):
                failed_main.append((run, fold))
    return rows, failed_main


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--part', required=True, choices=['test', 'val'])
    ap.add_argument('--runs', nargs='+', default=ALL_RUNS)
    ap.add_argument('--folds', type=int, nargs='+', default=[0, 1, 2, 3, 4])
    ap.add_argument('--main_dir', default=str(WORK / 'results/rev_extra'), help='identity.npz of the main runs (iv_run.py)')
    ap.add_argument('--abl_dir', default=str(WORK / 'results/rev_extra'), help='identity.npz of the sensitivity runs (infer_crystal.py)')
    ap.add_argument('--results', default=str(WORK / 'results/cv5'))
    ap.add_argument('--work_out', default=str(WORK / 'results/rev_extra/crystal_strata'))
    ap.add_argument('--out', default=str(WORK / 'results/rev_eval_extra'))
    ap.add_argument('--workers', type=int, default=8, help='worker processes (each single threaded; at most 16)')
    ap.add_argument('--n_boot', type=int, default=1000)
    args = ap.parse_args(argv)
    args.workers = max(1, min(args.workers, 16))
    for d in (args.out, args.work_out):
        IC.check_out_dir(d, args.part)
    if args.part == 'test':
        if (set(args.runs) != set(ALL_RUNS) or args.folds != [0, 1, 2, 3, 4] or args.n_boot != 1000
                or Path(args.results).resolve() != (WORK / 'results/cv5').resolve()):
            sys.exit('ABORT: the formal run covers all 20 runs, all five folds and 1000 resamples')
    runs_list = [r for r in ALL_RUNS if r in set(args.runs)]
    assert runs_list and len(runs_list) == len(set(args.runs)), 'unknown run names'
    torch.set_num_threads(1)
    t0 = time.time()
    log = lambda m: print(f'{time.strftime("%H:%M:%S")} {m}', flush=True)
    code = {n: IC.sha256_file(HERE.parent / n) for n in ('eval_crystal_strata.py', 'infer_crystal.py')}

    # ---- identity files and droplets of every fold
    id_files, fold_ids, id_sha = {}, {}, {}
    missing = []
    for fold in args.folds:
        for run in runs_list:
            d = Path(args.main_dir if run.startswith('main') else args.abl_dir) / run / f'fold{fold}'
            if not ((d / 'identity.npz').is_file() and (d / 'done.json').is_file()):
                missing.append(str(d)); continue
            done = json.loads((d / 'done.json').read_text())
            assert done['part'] == args.part and done['run'] == run and done['fold'] == fold, (str(d), done['part'], done['run'])
            with np.load(d / 'identity.npz') as z:
                ids = sorted(str(s) for s in z['sample_ids'])
            if fold not in fold_ids:
                fold_ids[fold] = ids
            assert fold_ids[fold] == ids, f'{d}: droplets differ from those of {runs_list[0]}'
            id_files[run, fold] = d / 'identity.npz'
            id_sha[run, fold] = IC.sha256_file(d / 'identity.npz')
    if missing:
        sys.exit(f'ABORT: identity files missing: {missing[:5]} ({len(missing)} in total)')
    keys_of = {}
    for fold in args.folds:
        part_keys = load_split(str(WORK / IC.SPLIT), fold)[{'val': 1, 'test': 2}[args.part]]
        expect = {f'T{t}_S{s}_{r}_rep' for t, s in part_keys for r in range(1, 6)}
        got = set(fold_ids[fold])
        assert got <= expect, f'fold {fold}: droplets outside the {args.part} part'
        if args.part == 'test':
            assert got == expect and len(got) == 125, f'fold {fold}: {len(got)} droplets, expected the whole test fold'
        keys_of[fold] = [(int(s.split('_')[0][1:]), int(s.split('_')[1][1:]), int(s.split('_')[2])) for s in fold_ids[fold]]

    ctx = mp.get_context('spawn')
    work = Path(args.work_out)
    # ---- stage 1: reference data
    ref_files, ref_sha = {}, {}
    for fold in args.folds:
        f = work / 'ref' / f'fold{fold}.npz'
        proto = proto_of(fold)
        sig = json.dumps(dict(code=code, ids=hashlib.sha256('\n'.join(fold_ids[fold]).encode()).hexdigest(),
                              proto=IC.sha256_file(WORK / f'cache/phases/recipe_fold{fold}.json')), sort_keys=True)
        fresh = True
        if f.is_file():
            with np.load(f) as z:
                fresh = str(z['signature']) != sig
        if fresh:
            t1 = time.time()
            with ctx.Pool(args.workers, initializer=_worker_init) as pool:
                rows = pool.map(reference_droplet, [(k, proto) for k in keys_of[fold]], chunksize=1)
            IC.save_npz(f, signature=np.array(sig), **pack_reference(rows, fold_ids[fold]))
            log(f'reference fold {fold}: {len(rows)} droplets in {time.time() - t1:.0f}s')
        else:
            log(f'reference fold {fold}: finished before')
        ref_files[fold], ref_sha[fold] = f, IC.sha256_file(f)
    # ---- stage 2: every run and fold
    tasks = []
    for fold in args.folds:
        for run in runs_list:
            sig = json.dumps(dict(code=code, identity=id_sha[run, fold], reference=ref_sha[fold], run=run, fold=fold), sort_keys=True)
            tasks.append((run, fold, id_files[run, fold], ref_files[fold], args.results, work / 'runs' / f'{run}_fold{fold}.npz', sig))
    with ctx.Pool(min(args.workers, len(tasks)), initializer=_worker_init) as pool:
        for c, (run, fold, state, sec) in enumerate(pool.imap_unordered(analyse_run, tasks), 1):
            log(f'[{c}/{len(tasks)}] {run} fold{fold} {state} ({sec:.0f}s)')
    runs = {}
    for run in runs_list:
        V, S = [], []
        for fold in args.folds:
            with np.load(work / 'runs' / f'{run}_fold{fold}.npz') as z:
                assert [str(s) for s in z['sample_ids']] == fold_ids[fold]
                V.append(z['V']); S.append(z['S'])
        runs[run] = Run(V, S)

    # ---- check against the training script before any summary
    out_dir = Path(args.out)
    check, failed_main = check_against_metrics(runs, fold_ids, args)
    compared = [r for r in check if r['compared']]
    IC.save_json(out_dir / 'crystal_strata_check.json', clean(dict(part=args.part, tolerance=TOL, checked=list(CHECKED),
                                                                   n_compared=len(compared), n_failed=sum(not r['passed'] for r in compared), rows=check)))
    log(f'check against metrics.json: {len(compared)} run-folds compared, {sum(not r["passed"] for r in compared)} outside {TOL}')
    if failed_main:
        sys.exit(f'ABORT: main-model values differ from metrics.json by {TOL} or more for {failed_main}; see {out_dir}/crystal_strata_check.json. '
                 'No summary was written. Check that the identity files were made on the GPU model of the formal training; main-run files '
                 'can also be made with infer_crystal.py (batch 8) and given with --main_dir (see the usage notes of this script).')

    # ---- point values
    groups = {g: [runs[r] for r in names if r in runs] for g, names in GROUPS.items()}
    groups = {g: v for g, v in groups.items() if v}
    result = dict(part=args.part, folds=args.folds, complete={g: len(v) == len(GROUPS[g]) for g, v in groups.items()},
                  n_droplets=int(sum(len(fold_ids[f]) for f in args.folds)), definitions=__doc__, code=code,
                  check=dict(n_compared=len(compared), n_failed=sum(not r['passed'] for r in compared)), groups={})
    csv_rows = []
    P, D = {}, {}
    for g, rs in groups.items():
        result['groups'][g] = dict(runs=[r for r in GROUPS[g] if r in runs], variants={})
        for v, (z, amin) in enumerate(VAR):
            pooled, avg, per_seed = group_values(rs, v)
            P[g, v], D[g, v] = pooled, avg
            entry = dict(droplet_average=avg, pooled={f'{a}|{b}': m for (a, b), m in pooled.items()},
                         per_seed=[dict(droplet_average=x[1], pooled_overall=x[0][('overall', 'all')]) for x in per_seed])
            conf = {}
            for tag, name in (('W', 'phase_window'), ('F', 'phase_full')):
                i = BI[f'conf{tag}00']
                conf[name] = {f'{a}|{b}': np.mean([sum(x[:, v].sum(0) for x in r.V)[s * NB + i:s * NB + i + 9] for r in rs], 0).reshape(3, 3)
                              for s, (a, b) in enumerate(STRATA)}
            entry['confusion_mean_over_seeds'] = conf
            result['groups'][g]['variants'][f'z{z}_min{amin}'] = clean(entry)
            for k, val in avg.items():
                csv_rows.append(['value', g, z, amin, 'droplet_average', 'overall', 'all', k, float(val), '', '', len(rs)])
            for (a, b), m in pooled.items():
                for k, val in m.items():
                    csv_rows.append(['value', g, z, amin, 'pooled', a, b, k, float(val), '', '', len(rs)])
    # reference counts do not depend on the model
    first = next(iter(runs.values()))
    ref_counts = {}
    for v, (z, amin) in enumerate(VAR):
        b = sum(x[:, v].sum(0) for x in first.V)
        ref_counts[f'z{z}_min{amin}'] = {f'{a}|{n}': int(b[s * NB + BI['n_inst']]) for s, (a, n) in enumerate(STRATA)}
        ref_counts[f'z{z}_min{amin}']['droplets_without_instance'] = int(sum((x[:, v, BI['n_inst']] == 0).sum() for x in first.V))
    result['reference_counts'] = ref_counts
    result['droplets_without_seeds'] = {r: int(sum((x[:, 1, SI['nseeds']] == 0).sum() for x in R_.S)) for r, R_ in runs.items()}

    # ---- differences sensitivity minus main (seeds 0-2), paired recipe bootstrap
    res = recipe_resamples([np.array(fold_ids[f]) for f in args.folds], args.n_boot, 0)
    weights = []
    for j, fold in enumerate(args.folds):
        n = len(fold_ids[fold])
        weights.append(np.stack([np.bincount(res[b][j], minlength=n) for b in range(args.n_boot)]).astype(float))
    diffs = {}
    main_boot = {}
    avg_keys = ('seed_recall', 'seed_precision', 'n_seeds', 'region_iou', 'region_iou_full', 'phase_bacc')
    pooled_keys = {('overall', 'all'): ('recall', 'precision', 'coverage', 'coverage_grown', 'iou_window', 'iou_full', 'beyond_window_pairs',
                                        'phase_window_bacc', 'phase_full_bacc')}
    for key in STRATA[1:]:
        pooled_keys[key] = ('recall', 'coverage', 'iou_window', 'iou_full', 'phase_window_bacc')
    for x in SENS:
        if x not in groups or 'main_s012' not in groups:
            continue
        vs = [COMMON] + ([VAR.index((int(x[1:]), 3))] if x.startswith('z') else [])
        for v in vs:
            z, amin = VAR[v]
            paired = len(groups[x]) == len(groups['main_s012'])
            if v not in main_boot:
                main_boot[v] = group_values(groups['main_s012'], v, weights)[:2]
            bp, ba = group_values(groups[x], v, weights)[:2]
            pa, aa = group_values(groups[x], v)[:2]
            pm, am = group_values(groups['main_s012'], v)[:2]
            d = dict(reference=f'z{z}_min{amin}', same_number_of_seeds=paired, droplet_average={}, pooled={})
            for k in avg_keys:
                ci, bad = ci_of(ba[k] - main_boot[v][1][k])
                d['droplet_average'][k] = dict(delta=float(aa[k] - am[k]), ci95=ci, n_nonfinite=bad, model=float(aa[k]), main=float(am[k]))
                csv_rows.append(['difference', x, z, amin, 'droplet_average', 'overall', 'all', k, float(aa[k] - am[k]), ci[0], ci[1], len(groups[x])])
            for key, ks in pooled_keys.items():
                for k in ks:
                    ci, bad = ci_of(bp[key][k] - main_boot[v][0][key][k])
                    delta = float(pa[key][k] - pm[key][k])
                    d['pooled'][f'{key[0]}|{key[1]}|{k}'] = dict(delta=delta, ci95=ci, n_nonfinite=bad, model=float(pa[key][k]), main=float(pm[key][k]))
                    csv_rows.append(['difference', x, z, amin, 'pooled', key[0], key[1], k, delta, ci[0], ci[1], len(groups[x])])
            diffs[f'{x} - main_s012 @ z{z}_min{amin}'] = d
    result['differences'] = clean(diffs)
    IC.save_json(out_dir / 'crystal_strata.json', clean(result))
    tmp = out_dir / f'crystal_strata.csv.tmp{os.getpid()}'
    with open(tmp, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['kind', 'group', 'reference_z', 'min_area', 'convention', 'stratum_type', 'stratum', 'metric', 'value', 'ci_low', 'ci_high', 'n_seeds'])
        w.writerows([['' if isinstance(c, float) and not math.isfinite(c) else c for c in r] for r in csv_rows])
    os.replace(tmp, out_dir / 'crystal_strata.csv')
    write_markdown(out_dir / 'crystal_strata.md', result, groups, P, D, diffs)
    log(f'written {out_dir}/crystal_strata.json, .md, .csv ({time.time() - t0:.0f}s)')


def write_markdown(path, result, groups, P, D, diffs):
    ov = ('overall', 'all')
    L = ['# Crystal localisation on all droplets: strata and threshold / radius sensitivity (protocol 4.1)', '',
         f"Part: {result['part']}, folds {result['folds']}, {result['n_droplets']} droplets. Areas in 448-px units. References are EDS-derived hot spots "
         '(salt > 0.5 inside drop_hull), not ground truth. Concentration results of these runs are in results/rev_eval/secondary.md and are not recomputed here.',
         f"Check against metrics.json: {result['check']['n_compared']} run-folds compared, {result['check']['n_failed']} outside {TOL} "
         '(crystal_strata_check.json).']
    if not all(result['complete'].values()):
        L.append('INCOMPLETE groups (fewer seeds than planned): ' + ', '.join(g for g, c in result['complete'].items() if not c))
    L += ['', '## Reference instances (all droplets)', '']
    rc = result['reference_counts']
    L += table(['reference', 'instances'] + [f'area {a}' for a in AREA_BINS] + PHASE_STRATA + ['droplets without instance'],
               [[k, v['overall|all']] + [v[f'area|{a}'] for a in AREA_BINS] + [v[f'phase|{p}'] for p in PHASE_STRATA] + [v['droplets_without_instance']]
                for k, v in rc.items()])

    def overall(title, rows_spec):
        out = [f'## {title}', '', 'Droplet average (train.py convention, mean over folds):', '']
        out += table(['model', 'reference', 'seed recall', 'seed precision', 'seeds per droplet', 'region IoU (window)', 'region IoU (full)', 'phase bacc (window)'],
                     [[GROUP_LABEL[g], f'z{VAR[v][0]} min{VAR[v][1]}'] + [f3(D[g, v][k]) for k in ('seed_recall', 'seed_precision')] + [f"{float(D[g, v]['n_seeds']):.1f}"]
                      + [f3(D[g, v][k]) for k in ('region_iou', 'region_iou_full', 'phase_bacc')] for g, v in rows_spec])
        out += ['Pooled over instances / pairs / seeds:', '']
        keys = ('recall', 'precision', 'iou_window', 'iou_full', 'coverage', 'coverage_grown', 'beyond_window_pairs', 'beyond_window_instances',
                'phase_window_bacc', 'phase_full_bacc')
        out += table(['model', 'reference', 'recall', 'precision', 'IoU window', 'IoU full', 'coverage A>=0.5', 'coverage grown', 'beyond window (pairs)',
                      'beyond window (instances)', 'phase bacc (window label)', 'phase bacc (full label)'],
                     [[GROUP_LABEL[g], f'z{VAR[v][0]} min{VAR[v][1]}'] + [f3(P[g, v][ov][k]) for k in keys] for g, v in rows_spec])
        return out

    L += overall('All models on the common reference (z=4, area >= 3)', [(g, COMMON) for g in groups])
    own = [(g, VAR.index((z, 3))) for z, gs in ((3, ('z3', 'main_s012', 'main')), (5, ('z5', 'main_s012', 'main'))) for g in gs if g in groups]
    L += overall('Threshold models on their own reference (main model on the same reference for comparison)', own)
    for g in [x for x in ('main',) if x in groups]:
        L += overall('Main model: reference threshold x minimum area', [(g, v) for v in range(len(VAR))])
    g = 'main' if 'main' in groups else next(iter(groups))
    keys = ('recall', 'iou_window', 'iou_full', 'coverage', 'beyond_window_pairs', 'beyond_window_instances', 'phase_window_bacc')
    for title, strata in (('by reference area', [('area', a) for a in AREA_BINS]), ('by reference phase', [('phase', p) for p in PHASE_STRATA])):
        L += [f'## {GROUP_LABEL[g]}: {title} (z=4, area >= 3, pooled)', '']
        L += table(['stratum', 'instances', 'recall', 'matched pairs', 'IoU window', 'IoU full', 'coverage', 'beyond window (pairs)', 'beyond window (instances)',
                    'phase bacc (window label)', 'recall gypsum', 'recall halite', 'recall other', 'phase recall of full label'],
                   [[b, int(round(float(P[g, COMMON][a, b]['n_instances']))), f3(P[g, COMMON][a, b]['recall']), f"{float(P[g, COMMON][a, b]['n_pairs']):.0f}"]
                    + [f3(P[g, COMMON][a, b][k]) for k in keys[1:]] + [f3(P[g, COMMON][a, b][f'phase_window_recall_{p}']) for p in PHASES]
                    + [f3(P[g, COMMON][a, b][f'phase_full_recall_{b}']) if a == 'phase' and b in PHASES else '--'] for a, b in strata])
        L += ['"recall gypsum / halite / other" are phase-classification recalls by the window label among the matched pairs of the stratum.', '']
    L += [f'## {GROUP_LABEL[g]}: seed precision by the predicted region (z=4)', '',
          'Precision has no reference stratum (a false seed has no reference instance), so it is stratified by the area of the predicted region (A >= 0.5) '
          'and by the predicted phase.', '']
    L += table(['predicted stratum', 'seeds', 'precision'],
               [[f'{a} {b}', f"{float(P[g, COMMON][a, b]['n_seeds']):.0f}", f3(P[g, COMMON][a, b]['precision'])]
                for a, b in [('predicted_area', x) for x in PAREA_BINS] + [('predicted_phase', p) for p in PHASES]])
    L += [f'## {GROUP_LABEL[g]}: phase confusion (z=4, area >= 3, counts averaged over seeds; rows = reference, columns = prediction)', '']
    conf = result['groups'][g]['variants']['z4_min3']['confusion_mean_over_seeds']
    for name, lab in (('phase_window', 'window label (training definition)'), ('phase_full', 'full-instance label')):
        L += [f'{lab}:', '']
        L += table(['reference'] + PHASES, [[p] + [f'{x:.1f}' for x in conf[name]['overall|all'][i]] for i, p in enumerate(PHASES)])
    L += ['## Sensitivity model minus main model (seeds 0-2), recipe bootstrap 95 % interval', '']
    rows = []
    names = dict(seed_recall='seed recall', seed_precision='seed precision', n_seeds='seeds per droplet', region_iou='region IoU (window)',
                 region_iou_full='region IoU (full)', phase_bacc='phase bacc (window)')
    ci = lambda d: f"{d['delta']:+.3f} [{d['ci95'][0]:+.3f}, {d['ci95'][1]:+.3f}]" if math.isfinite(d['delta']) else '--'
    for name, d in diffs.items():
        for k, lab in names.items():
            rows.append([name, 'droplet average', lab, f3(d['droplet_average'][k]['model']), f3(d['droplet_average'][k]['main']), ci(d['droplet_average'][k])])
        for k in ('recall', 'precision', 'iou_window', 'iou_full', 'coverage', 'phase_window_bacc'):
            e = d['pooled'][f'overall|all|{k}']
            rows.append([name, 'pooled', k, f3(e['model']), f3(e['main']), ci(e)])
    L += table(['comparison', 'convention', 'metric', 'model', 'main', 'difference [95 % CI]'], rows)
    for k, lab in (('recall', 'seed recall'), ('iou_window', 'region IoU (window)')):
        L += [f'Differences by stratum, pooled {lab}:', '']
        L += table(['comparison'] + [f'area {a}' for a in AREA_BINS] + PHASE_STRATA,
                   [[name] + [ci(d['pooled'][f'{a}|{b}|{k}']) for a, b in STRATA[1:]] for name, d in diffs.items()])
    L += ['Intervals are not corrected for multiple comparisons. All of this is a secondary analysis.']
    tmp = path.with_name(f'{path.name}.tmp{os.getpid()}')
    tmp.write_text('\n'.join(L) + '\n')
    os.replace(tmp, path)


if __name__ == '__main__':
    main()
