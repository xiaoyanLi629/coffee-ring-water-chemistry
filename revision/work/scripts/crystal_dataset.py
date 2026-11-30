#!/usr/bin/env python
"""SEM-only crystal dataset with EDS-derived phase labels.

For every droplet (test-time path uses SEM only):
  droplet mask  <- out-of-fold PREDICTED element maps (unet_pc448_reg cache, test split of each fold)
  crystals      <- merge of contrast-filtered cyto3 + black-hat dark blobs + contrast-filtered cpsam inside it
Training labels (EDS only used here): per-crystal mean registered EDS -> log enrichment vs droplet mean ->
nearest phase centroid from results/crystal_phases_v2.json (gypsum / halite / other).
The defaults reproduce data/derived/crystal_ds3 used by the end-to-end model (CRYSTAL_DS, PHASES, MIN_LABEL_AREA override them).
Per split fold (revision): scripts/rev/prep_crystal_seeds.py calls process() with its own predicted maps, centroids and
output directory.
Saved per droplet: $COFFEE_CACHE/crystal_ds3/<Table_t__Sample_s__k_rep>.npz
  patches  uint8 (n, 2, 64, 64)   SEM window 96x96 around the crystal resized to 64, + this-crystal mask
  feats    float32 (n, 5)         log area, radial position, mean brightness, contrast, bbox aspect
  label    int16 (n,)             phase id, -1 if the crystal is too small on the EDS grid (< 6 px)
  comp     float32 (n, 7)         mean registered EDS (for reference)
  ids      int32 (n,)             crystal id in lab448
  lab448   int32 (448, 448)       crystal label image (nearest) in the SEM frame, for rasterising phase maps
"""
import json, os, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import cv2, numpy as np
from scipy import ndimage as ndi

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src')); sys.path.insert(0, str(ROOT / 'scripts'))
import crystal_unit_test as CU  # noqa
from data.constants import ELEMENTS  # noqa
C = Path(os.environ.get('COFFEE_CACHE') or Path(os.environ.get('COFFEE_ROOT') or Path(__file__).resolve().parents[3]) / 'cache'); OUT = C / os.environ.get('CRYSTAL_DS', 'crystal_ds3')
MAX_PER_DROPLET = 800
CENT = np.log(np.array(json.loads((ROOT / os.environ.get('PHASES', 'results/crystal_phases_v2.json')).read_text())['centroids_enrichment']))
MIN_LABEL_AREA = float(os.environ.get('MIN_LABEL_AREA', 20))


def pred_masks():
    """sample_id 'T1_S15_3_rep' -> predicted maps (7,224,224) float, out-of-fold."""
    out = {}
    for f in range(5):
        z = np.load(C / 'unet_pc448_reg' / f'fold{f}' / 'maps_test.npz')
        for sid, m in zip(z['sample_ids'], z['samples'][:, 0]):
            out[str(sid)] = m.astype(np.float32) / 255.0
    return out


def droplet_mask_from_pred(maps):
    tot = cv2.GaussianBlur(sum(m / (m.mean() + 1e-6) for m in maps), (0, 0), 3)
    b8 = cv2.normalize(tot, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    _, bw = cv2.threshold(b8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    n, lab, st, _ = cv2.connectedComponentsWithStats(bw, 8)
    return ndi.binary_fill_holes(lab == 1 + np.argmax(st[1:, cv2.CC_STAT_AREA]))


def process(args):
    """(rep, maps[, cfg]); cfg overrides the module defaults: out, cent (log centroids), cyto3, cpsam, min_label_area."""
    rep, maps = args[:2]
    cfg = args[2] if len(args) > 2 else {}
    out, cent = Path(cfg.get('out', OUT)), cfg.get('cent', CENT)
    name = rep.replace('/', '__'); f = out / f'{name}.npz'
    if f.exists():
        return name
    sem = cv2.imread(str(ROOT / 'data' / rep / 'sem.jpg'), 0).astype(np.float32)
    Hs, Ws = sem.shape
    dm = cv2.resize(droplet_mask_from_pred(maps).astype(np.uint8), (Ws, Hs), interpolation=cv2.INTER_NEAREST) > 0
    cy = np.load(Path(cfg.get('cyto3', C / 'crystals_cyto3')) / f'{name}.npz')['masks'].astype(np.int32)
    cp = np.load(Path(cfg.get('cpsam', C / 'crystals_cpsam')) / f'{name}.npz')['masks'].astype(np.int32)
    cy = CU.contrast_filter(np.where(dm, cy, 0), sem, 1.0)
    cp = CU.contrast_filter(np.where(dm, cp, 0), sem, 1.0)
    bh = cv2.morphologyEx(cv2.GaussianBlur(sem, (0, 0), 1.5), cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (41, 41)))
    dk, _ = ndi.label((bh > bh.mean() + 4 * bh.std()) & dm)
    sz = np.bincount(dk.ravel()); dk[np.isin(dk, np.where(sz < 80)[0])] = 0
    lab = CU.add_instances(np.zeros_like(cy), cy); lab = CU.add_instances(lab, dk); lab = CU.add_instances(lab, cp)
    ids = np.unique(lab); ids = ids[ids > 0]
    # labels from registered EDS on the EDS grid
    eds = CU.eds_grid(rep, True)
    labg = cv2.resize(lab.astype(np.float32), (CU.W, CU.H), interpolation=cv2.INTER_NEAREST).astype(np.int32)
    dmg = cv2.resize(dm.astype(np.uint8), (CU.W, CU.H), interpolation=cv2.INTER_NEAREST) > 0
    dmean = np.array([e[dmg].mean() for e in eds])
    areag = ndi.sum(np.ones_like(labg), labg, ids)
    comp = np.stack([ndi.mean(e, labg, ids) for e in eds], 1) if len(ids) else np.zeros((0, 7))
    comp = np.nan_to_num(comp)
    enr = np.log((comp + 1e-3) / (dmean + 1e-3))
    label = np.argmin(((enr[:, None, :] - cent[None]) ** 2).sum(-1), 1).astype(np.int16) if len(ids) else np.zeros(0, np.int16)
    label[areag < cfg.get('min_label_area', MIN_LABEL_AREA)] = -1
    # geometry / appearance features at full res
    area = ndi.sum(np.ones_like(lab), lab, ids)
    com = np.array(ndi.center_of_mass(np.ones_like(lab), lab, ids)) if len(ids) else np.zeros((0, 2))
    yy, xx = np.nonzero(dm); cy0, cx0 = yy.mean(), xx.mean(); rad = np.sqrt(dm.sum() / np.pi)
    rpos = np.hypot(com[:, 0] - cy0, com[:, 1] - cx0) / rad if len(ids) else np.zeros(0)
    bright = ndi.mean(sem, lab, ids)
    dil = ndi.grey_dilation(lab, size=(9, 9)); ring = np.where(lab == 0, dil, 0)
    contrast = (bright - ndi.mean(sem, ring, ids)) / (np.nan_to_num(ndi.standard_deviation(sem, ring, ids)) + 5)
    sl = ndi.find_objects(lab)
    aspect = np.array([(s[0].stop - s[0].start) / max(s[1].stop - s[1].start, 1) if s is not None else 1.0 for s in sl])[ids - 1] if len(ids) else np.zeros(0)
    feats = np.stack([np.log(area + 1), rpos, bright / 255.0, np.nan_to_num(contrast), np.log(aspect + 1e-3)], 1).astype(np.float32) if len(ids) else np.zeros((0, 5), np.float32)
    # keep the largest MAX_PER_DROPLET crystals
    order = np.argsort(-area)[:MAX_PER_DROPLET]
    ids, label, comp, feats, com, area = ids[order], label[order], comp[order], feats[order], com[order], area[order]
    pad = 48
    semp = np.pad(sem, pad, mode='reflect'); labp = np.pad(lab, pad)
    patches = np.zeros((len(ids), 2, 64, 64), np.uint8)
    for i, (cid, (y, x)) in enumerate(zip(ids, com)):
        y, x = int(round(y)) + pad, int(round(x)) + pad
        w = semp[y - 48:y + 48, x - 48:x + 48]; m = (labp[y - 48:y + 48, x - 48:x + 48] == cid).astype(np.float32)
        patches[i, 0] = cv2.resize(w, (64, 64), interpolation=cv2.INTER_AREA).clip(0, 255).astype(np.uint8)
        patches[i, 1] = (cv2.resize(m, (64, 64), interpolation=cv2.INTER_AREA) * 255).astype(np.uint8)
    lab448 = cv2.resize(np.where(np.isin(lab, ids), lab, 0).astype(np.float32), (448, 448), interpolation=cv2.INTER_NEAREST).astype(np.int32)
    tmp = out / f'{name}.{os.getpid()}.tmp.npz'   # an interrupted run must not leave a truncated file that would be reused
    np.savez_compressed(tmp, patches=patches, feats=feats, label=label, comp=comp.astype(np.float32), ids=ids.astype(np.int32), lab448=lab448)
    os.replace(tmp, f)
    return name


def main():
    OUT.mkdir(exist_ok=True)
    pm = pred_masks()
    reps = sorted(str(p.relative_to(ROOT / 'data')) for p in ROOT.glob('data/Table_*/Sample_*/*_rep'))
    jobs = []
    for rep in reps:
        t, s, k = rep.split('/')
        sid = f"T{t.split('_')[1]}_S{s.split('_')[1]}_{k}"
        jobs.append((rep, pm[sid]))
    with ProcessPoolExecutor(24) as ex:
        done = list(ex.map(process, jobs, chunksize=2))
    tot = lab = 0; hist = np.zeros(len(CENT), int)
    for n in done:
        z = np.load(OUT / f'{n}.npz'); tot += len(z['label']); l = z['label']; lab += (l >= 0).sum(); hist += np.bincount(l[l >= 0], minlength=len(CENT))
    print('droplets', len(done), 'crystals', tot, 'labelled', lab, 'phase counts', hist.tolist())


if __name__ == '__main__':
    main()
