#!/usr/bin/env python
"""Real tensors of one test droplet through the revision model (896 px), for the architecture figure
(revision counterpart of scripts/export_flow.py; the JSON keys are those read by make_fig_arch_paper_v4.py).

Model: main_recipe_s0 of the fold in which the droplet is a test droplet, CPU, bfloat16 as in evaluation. The seeds are
the stored GPU seeds of the revision run (crystal_main_b8), so that regions and tokens correspond to the other figures;
region phases, attention and compositions are taken from the stored output, the soft assignment (for token positions,
film and concept tensor) from the CPU pass; the agreement of the two is recorded in 'meta'.
Coordinates are exported in 448-px units (the units of the drawing script), shapes as they are in the model (896).
Writes img_data/flow_<sid>.json.   usage: img_export_arch.py [SID=T3_S14_5_rep]
"""
import base64
import io
import json
import sys

import cv2
import numpy as np
from PIL import Image

import img_common as C
import torch
import torch.nn.functional as F

sys.path.insert(0, str(C.WORK / 'scripts/rev_extra'))
sys.path.insert(0, str(C.WORK / 'src'))
import infer_crystal as IC                                      # noqa: E402
from img_infer import dataset_item, stored                      # noqa: E402

SID = sys.argv[1] if len(sys.argv) > 1 else 'T3_S14_5_rep'
EL = C.EL
CM = {'C': (60, 60, 60), 'Ca': (200, 40, 40), 'Cl': (30, 140, 60), 'Mg': (120, 70, 160), 'Na': (230, 120, 20), 'O': (40, 90, 200), 'S': (190, 150, 0)}
PH_COL = np.array([[230, 64, 51], [51, 140, 230], [242, 204, 38]], np.float32)
MEAN = np.array([0.485, 0.456, 0.406])[:, None, None]; STD = np.array([0.229, 0.224, 0.225])[:, None, None]


def png(a, size=160):
    a = np.asarray(a)
    if a.dtype != np.uint8: a = (np.clip(a, 0, 1) * 255).astype(np.uint8)
    im = Image.fromarray(a); im = im.resize((size, size), Image.NEAREST if size >= a.shape[0] else Image.LANCZOS)
    b = io.BytesIO(); im.save(b, 'PNG', optimize=True); return 'data:image/png;base64,' + base64.b64encode(b.getvalue()).decode()


def pca_rgb(f):
    Cn, H, W = f.shape; X = f.reshape(Cn, -1).T; X = X - X.mean(0)
    U, S, Vt = np.linalg.svd(X[np.random.default_rng(0).choice(len(X), min(len(X), 20000), replace=False)], full_matrices=False)
    Y = X @ Vt[:3].T; lo, hi = np.percentile(Y, 1, 0), np.percentile(Y, 99, 0)
    return np.clip((Y - lo) / (hi - lo + 1e-6), 0, 1).reshape(H, W, 3)


def tint(x, el, mask):
    x = cv2.GaussianBlur(x.astype(np.float32), (0, 0), 4); hi = np.percentile(x[mask > 0], 99.5) if mask.any() else x.max()
    v = np.clip(x / max(hi, 1e-6), 0, 1)[..., None]; c = np.array(CM[el], np.float32) / 255
    return np.where(mask[..., None] > 0, 1 - v * (1 - c), 1.0)


@torch.no_grad()
def main():
    torch.set_num_threads(8)
    f = C.fold_of(SID)
    ck, ckpath = IC.load_checkpoint('main_recipe_s0', f, C.CV)
    m = IC.build_model(ck, 'cpu'); a = ck['args']; ys = [np.asarray(x) for x in ck['ystats']]
    it = dataset_item(SID, f, a)
    B = stored(C.B8 / 'main_recipe_s0' / f'fold{f}' / 'identity.npz', SID)
    sem = it['sem'][None]; inst = torch.from_numpy(B['seeds'].astype(np.int64))[None]
    m.seeds = 'given'
    dblk = []
    hs = [blk.register_forward_hook(lambda mod, i, o: dblk.append(o.detach())) for blk in m.unet.decoder.blocks]
    with torch.autocast('cpu', dtype=torch.bfloat16, enabled=True):
        feats = m.unet.encoder(sem); dec = m.unet.decoder(feats)
        maps = torch.sigmoid(m.unet.segmentation_head(dec)).float(); aux = m.aux(dec).float()
    for h in hs: h.remove()
    out = m._rest(maps, aux, feats[-1].float(), sem, inst, None)
    c = out['crystals'][0]
    g = (it['sem'].numpy() * STD + MEAN).clip(0, 1).mean(0); G = np.repeat(g[..., None], 3, -1)
    dp = out['dp'][0].numpy(); drop = dp > 0.5; rmap = out['rmap'][0].numpy()
    T = {}
    T['sem'] = dict(img=png(G, 220), shape='3x896x896')
    for k, ft in enumerate(feats[1:]):
        ft = ft[0].float().numpy(); T[f'enc{k}'] = dict(img=png(pca_rgb(ft), 120), shape=list(ft.shape))
    for k, o in enumerate(dblk[:-1]):
        o = o[0].float().numpy(); T[f'd{k}'] = dict(img=png(pca_rgb(o), 120), shape=list(o.shape))
    d = dec[0].float().numpy(); T['dec'] = dict(img=png(pca_rgb(d), 160), shape=list(d.shape))
    dr = G * 0.55 + 0.45 * np.where(drop[..., None], np.array([0.1, 0.55, 0.5]), 0)
    for rr in (0.5, 0.85): dr[(np.abs(rmap - rr) < 0.008) & drop] = 1
    T['drop'] = dict(img=png(dr, 160))
    T['maps'] = []
    dt = C.to_size(it['drop'].numpy().astype(np.uint8), 896)
    for e, el in enumerate(EL):
        T['maps'].append(dict(el=el, img=png(tint(maps[0, e].numpy(), el, drop), 96), eds=png(tint(it['eds'][e].numpy(), el, dt > 0), 96)))
    sp = torch.sigmoid(out['seed_logit'][0].float()).numpy()
    Wz = 224; dens = cv2.blur((B['seeds'] > 0).astype(np.float32), (Wz, Wz)); dens[:Wz // 2] = dens[-Wz // 2:] = 0; dens[:, :Wz // 2] = dens[:, -Wz // 2:] = 0
    cy, cx = np.unravel_index(dens.argmax(), dens.shape); y0, x0 = cy - Wz // 2, cx - Wz // 2
    crop = lambda im: im[y0:y0 + Wz, x0:x0 + Wz]
    T['zoom_box_896'] = [int(x0), int(y0), Wz]
    seed_img = G.copy(); gate = sp * (dp > 0.5); seed_img[..., 0] = np.maximum(seed_img[..., 0], gate); seed_img[..., 1] = np.maximum(seed_img[..., 1], gate * 0.8)
    T['seedp'] = dict(img=png(crop(seed_img), 160))
    emb = aux[0, 3:].numpy(); T['emb'] = dict(img=png(crop(pca_rgb(emb)), 160))
    lab = B['seeds'].astype(np.int64); ids = np.unique(lab); ids = ids[ids > 0]
    from scipy import ndimage as ndi
    cen = np.array(ndi.center_of_mass(np.ones_like(lab), lab, ids)) if len(ids) else np.zeros((0, 2))
    T['seeds_xy'] = [[float((y - y0) / 2), float((x - x0) / 2)] for y, x in cen if y0 <= y < y0 + Wz and x0 <= x < x0 + Wz]
    T['seeds'] = dict(img=png(crop(G), 160), n=int(len(ids)))
    argm = B['argm'].astype(np.int64)
    rng = np.random.default_rng(3); col = rng.uniform(0.35, 1, (int(argm.max()) + 1, 3)); reg = G.copy(); mk = argm > 0; reg[mk] = 0.3 * G[mk] + 0.7 * col[argm[mk]]
    T['regions'] = dict(img=png(crop(reg), 160))
    sids = B['ids'].astype(np.int64); pi = B['pi']; ph = pi.argmax(1)
    gph = C.label_phase(argm, sids, pi)
    phimg = G.copy(); mp = gph >= 0; phimg[mp] = 0.25 * G[mp] + 0.75 * PH_COL[gph[mp]] / 255
    T['phase'] = dict(img=png(crop(phimg), 160), full=png(phimg, 160))
    pm = out['phase_maps'][0].numpy()
    concept = np.concatenate([maps[0].numpy(), dp[None], (rmap * dp)[None], pm], 0)
    cp_ = F.avg_pool2d(torch.from_numpy(concept)[None].float(), 4)[0].numpy()
    T['concept'] = dict(img=png(pca_rgb(cp_), 140), shape=list(cp_.shape))
    att = B['att']; area = B['area']; r = B['r']
    A = c['A']; fl = c['flat']; fy = (fl // 896).float(); fx = (fl % 896).float()
    cyx = torch.stack([(A * fy).sum(1) / A.sum(1).clamp(min=1e-6), (A * fx).sum(1) / A.sum(1).clamp(min=1e-6)], 1).numpy() / 2
    film = c['film_p'].float().numpy()
    cpc = np.clip(1 - film, 0, 1)[..., None]
    T['film'] = dict(img=png(crop(G * (1 - cpc) + cpc * np.array([0.95, 0.45, 0.1])), 160))
    mu = B['mu']
    assert np.array_equal(c['ids'].numpy(), sids)
    T['tokens_all'] = [dict(cy=round(float(cyx[k, 0]), 1), cx=round(float(cyx[k, 1]), 1), mu=[round(float(v), 3) for v in mu[k]], pi=[round(float(v), 3) for v in pi[k]], r=round(float(r[k]), 3),
                            att=round(float(att[k]), 5), area=round(float(area[k] / 4), 1)) for k in range(len(att))]
    T['prototypes'] = dict(el=EL, P=[[round(float(v), 3) for v in row] for row in m.proto.detach().numpy()])
    rr = torch.linspace(0, 1.4, 29)[:, None]
    T['radial_prior'] = dict(r=[round(float(v), 3) for v in rr[:, 0]], logit=[[round(float(v), 3) for v in row] for row in m.radial(rr).numpy()])
    T['growth_params'] = dict(s=float(m.log_s.exp()), tau=float(m.log_tc.exp()), kappa=float(m.kappa), g=float(m.g), R_896=int(m.R), offsets=int(m.off.shape[0]), iters=int(m.iters))
    # phase area share of the droplet (stored soft fractions) and the phase probabilities of the most attended region
    sz = np.load(C.B8 / 'main_recipe_s0' / f'fold{f}' / 'identity.npz'); i = [str(s) for s in sz['sample_ids']].index(SID)
    frac = sz['phase_frac'][i]
    T['phase_frac'] = [float(v) for v in frac]
    T['pi_top'] = [float(v) for v in pi[int(np.argmax(att))]]
    ids_t, P, Y = C.pred_fold('main_recipe_s0', f); j = list(ids_t).index(SID)
    sal = lambda v: [float(x) for x in C.to_salts(v)[0]]
    T['conc'] = dict(el=EL, pred=[float(v) for v in P[j]], true=[float(v) for v in Y[j]], salt_pred=sal(P[j]), salt_true=sal(Y[j]))
    n_par = lambda mod: int(sum(p.numel() for p in mod.parameters()))
    T['params'] = dict(total=n_par(m), unet=n_par(m.unet), sem_branch=n_par(m.sem_branch))
    cpu_att = c['att'].numpy()
    cpu_best = torch.zeros(896 * 896, dtype=A.dtype).scatter_reduce(0, fl.reshape(-1), A.reshape(-1), 'amax')
    win = (A >= cpu_best[fl]) & (A > c['film_p'].reshape(-1)[fl])
    cpu_cover = torch.zeros(896 * 896, dtype=torch.bool); cpu_cover[fl[win]] = True
    T['meta'] = dict(sid=SID, fold=f, run='main_recipe_s0', K=int(len(ids)), checkpoint=str(ckpath),
                     cpu_vs_stored=dict(att_max_abs_diff=float(np.abs(cpu_att - att).max()), att_max=float(att.max()),
                                        pi_argmax_agreement=float((c['pi'].numpy().argmax(1) == ph).mean()),
                                        grown_pixel_iou=float((cpu_cover.numpy().reshape(896, 896) & mk).sum() / max((cpu_cover.numpy().reshape(896, 896) | mk).sum(), 1))))
    (C.DATA / f'flow_{SID}.json').write_text(json.dumps(T)); print(json.dumps(dict(T['meta'], growth=T['growth_params'], params=T['params'], conc=T['conc'], phase_frac=T['phase_frac'], pi_top=T['pi_top'],
                                                                                   shapes={k: v.get('shape') for k, v in T.items() if isinstance(v, dict) and 'shape' in v}), indent=1))


if __name__ == '__main__':
    main()
