#!/usr/bin/env python
"""Real tensors of one test droplet as it flows through the end-to-end model, for the data-flow animation.
Writes results/analysis/flow/<sid>.json: base64 PNG thumbnails of every intermediate tensor (feature maps shown as
PCA -> RGB), their shapes, crystal tokens with attention weights, and the final concentrations.
usage: export_flow.py [SID=T1_S22_4_rep] [RUN=e2e_v10]
"""
import base64
import io
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

os.environ.setdefault('HF_HUB_OFFLINE', '1')
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src')); sys.path.insert(0, str(ROOT / 'scripts'))
from data.splits import load_split  # noqa
from e2e.data import E2EDataset  # noqa
from e2e_infer_all import load_model  # noqa
import e2e_infer_all as EI  # noqa

SID = sys.argv[1] if len(sys.argv) > 1 else 'T1_S22_4_rep'
EI.RUN = sys.argv[2] if len(sys.argv) > 2 else 'e2e_v10'
OUT = ROOT / 'results/analysis/flow'; OUT.mkdir(parents=True, exist_ok=True)
EL = ['C', 'Ca', 'Cl', 'Mg', 'Na', 'O', 'S']
CM = {'C': (60, 60, 60), 'Ca': (200, 40, 40), 'Cl': (30, 140, 60), 'Mg': (120, 70, 160), 'Na': (230, 120, 20), 'O': (40, 90, 200), 'S': (190, 150, 0)}
PH_COL = np.array([[230, 64, 51], [51, 140, 230], [242, 204, 38]], np.float32)
MEAN = np.array([0.485, 0.456, 0.406])[:, None, None]; STD = np.array([0.229, 0.224, 0.225])[:, None, None]


def png(a, size=160):
    a = np.asarray(a)
    if a.dtype != np.uint8: a = (np.clip(a, 0, 1) * 255).astype(np.uint8)
    im = Image.fromarray(a); im = im.resize((size, size), Image.NEAREST if size >= a.shape[0] else Image.LANCZOS)
    b = io.BytesIO(); im.save(b, 'PNG', optimize=True); return 'data:image/png;base64,' + base64.b64encode(b.getvalue()).decode()


def pca_rgb(f):
    """(C,H,W) -> (H,W,3) first 3 principal components, robustly scaled."""
    C, H, W = f.shape; X = f.reshape(C, -1).T; X = X - X.mean(0)
    U, S, Vt = np.linalg.svd(X[np.random.default_rng(0).choice(len(X), min(len(X), 20000), replace=False)], full_matrices=False)
    Y = X @ Vt[:3].T; lo, hi = np.percentile(Y, 1, 0), np.percentile(Y, 99, 0)
    return np.clip((Y - lo) / (hi - lo + 1e-6), 0, 1).reshape(H, W, 3)


def tint(x, el, mask):
    x = cv2.GaussianBlur(x.astype(np.float32), (0, 0), 2); hi = np.percentile(x[mask > 0], 99.5) if mask.any() else x.max()
    v = np.clip(x / max(hi, 1e-6), 0, 1)[..., None]; c = np.array(CM[el], np.float32) / 255
    return np.where(mask[..., None] > 0, 1 - v * (1 - c), 1.0)


@torch.no_grad()
def main():
    dev = 'cuda'
    fold = next(f for f in range(5) if any(f'T{t}_S{s}' == '_'.join(SID.split('_')[:2]) for t, s in load_split(str(ROOT / 'data/splits/cv5_seed2026.json'), f)[2]))
    m, a, ys = load_model(fold, dev)
    _, _, te = load_split(str(ROOT / 'data/splits/cv5_seed2026.json'), fold)
    ds = E2EDataset(str(ROOT / 'data'), te, False, str(ROOT / 'data/derived/eds_registration.json'), drop_key=a['drop_key'])
    i = next(k for k in range(len(ds)) if ds.base.samples[k] and f"T{ds.base.samples[k]['recipe'][0]}_S{ds.base.samples[k]['recipe'][1]}_{ds.base.samples[k]['rep']}" == SID)
    b = ds[i]; sem = b['sem'][None].to(dev); inst = b['inst'][None].to(dev)
    dblk = []
    hs = [blk.register_forward_hook(lambda mod, i, o: dblk.append(o.detach())) for blk in m.unet.decoder.blocks]
    feats = m.unet.encoder(sem); dec = m.unet.decoder(feats)
    for h in hs: h.remove()
    maps = torch.sigmoid(m.unet.segmentation_head(dec)).float(); aux = m.aux(dec).float()
    out = m._rest(maps, aux, feats[-1].float(), sem, inst, dec.float() if m.phase_feat else None)
    c = out['crystals'][0]
    g = (b['sem'].numpy() * STD + MEAN).clip(0, 1).transpose(1, 2, 0).mean(-1); G = np.repeat(g[..., None], 3, -1)
    dp = out['dp'][0].cpu().numpy(); drop = dp > 0.5; rmap = out['rmap'][0].cpu().numpy()
    T = {}
    T['sem'] = dict(img=png(G, 220), shape='3 × 448 × 448', name='SEM 图像')
    enc_names = ['stem', 'layer1', 'layer2', 'layer3', 'layer4']
    for k, f in enumerate(feats[1:]):
        f = f[0].float().cpu().numpy(); T[f'enc{k}'] = dict(img=png(pca_rgb(f), 120), shape=f'{f.shape[0]} × {f.shape[1]} × {f.shape[2]}', name=f'编码器 {enc_names[k]}')
    for k, o in enumerate(dblk[:-1]):
        o = o[0].float().cpu().numpy(); T[f'd{k}'] = dict(img=png(pca_rgb(o), 120), shape=f'{o.shape[0]} × {o.shape[1]} × {o.shape[2]}', name=f'解码块 {k + 1}')
    d = dec[0].float().cpu().numpy(); T['dec'] = dict(img=png(pca_rgb(d), 160), shape=f'{d.shape[0]} × {d.shape[1]} × {d.shape[2]}', name='解码器特征')
    dr = G * 0.55 + 0.45 * np.where(drop[..., None], np.array([0.1, 0.55, 0.5]), 0)
    for rr in (0.5, 0.85): dr[(np.abs(rmap - rr) < 0.008) & drop] = 1
    T['drop'] = dict(img=png(dr, 160), shape='1 × 448 × 448', name='液滴概率 + 径向坐标 r')
    T['maps'] = []
    for e, el in enumerate(EL):
        T['maps'].append(dict(el=el, img=png(tint(maps[0, e].cpu().numpy(), el, drop), 96), eds=png(tint(b['eds'][e].numpy(), el, b['drop'].numpy() > 0), 96)))
    sp = torch.sigmoid(out['seed_logit'][0]).cpu().numpy()
    W = 112; dens = cv2.blur((out['inst'][0].cpu().numpy() > 0).astype(np.float32), (W, W)); dens[:W // 2] = dens[-W // 2:] = 0; dens[:, :W // 2] = dens[:, -W // 2:] = 0
    cy, cx = np.unravel_index(dens.argmax(), dens.shape); y0, x0 = cy - W // 2, cx - W // 2
    crop = lambda im: im[y0:y0 + W, x0:x0 + W]
    T['zoom_box'] = [int(x0), int(y0), W]
    seed_img = G.copy(); seed_img[..., 0] = np.maximum(seed_img[..., 0], sp); seed_img[..., 1] = np.maximum(seed_img[..., 1], sp * 0.8)
    T['seedp'] = dict(img=png(crop(seed_img), 160), shape='1 × 448 × 448', name='晶种概率（放大）')
    emb = aux[0, 3:].cpu().numpy(); T['emb'] = dict(img=png(crop(pca_rgb(emb)), 160), shape='8 × 448 × 448', name='像素嵌入（放大）')
    lab = out['inst'][0].cpu().numpy(); ids = np.unique(lab); ids = ids[ids > 0]
    from scipy import ndimage as ndi
    cen = np.array(ndi.center_of_mass(np.ones_like(lab), lab, ids)) if len(ids) else np.zeros((0, 2))
    s_img = (crop(G) * 255).astype(np.uint8).copy()
    T['seeds_xy'] = [[float(y - y0), float(x - x0)] for y, x in cen if y0 <= y < y0 + W and x0 <= x < x0 + W]
    T['seeds'] = dict(img=png(crop(G), 160), shape=f'K = {len(ids)} 个晶种', name='晶种（局部极大值）', n=int(len(ids)))
    # growth: soft assignment A (K, O) -> winner label per pixel, both rounds share the final A; show final + film prob
    H, Wd = lab.shape; flat = c['flat']; A = c['A']
    best = torch.zeros(H * Wd, device=dev).scatter_reduce(0, flat.reshape(-1), A.reshape(-1), 'amax')
    win = (A >= best[flat]) & (A > c['film_p'].view(-1)[flat])
    kk = torch.arange(1, A.shape[0] + 1, device=dev)[:, None].expand_as(A)
    gl = torch.zeros(H * Wd, device=dev); gl[flat[win]] = kk[win].float(); gl = gl.view(H, Wd).cpu().numpy().astype(int)
    rng = np.random.default_rng(3); col = rng.uniform(0.35, 1, (gl.max() + 1, 3)); reg = G.copy(); mk = gl > 0; reg[mk] = 0.3 * G[mk] + 0.7 * col[gl[mk]]
    T['regions'] = dict(img=png(crop(reg), 160), shape=f'A: K × {A.shape[1]} 软分配', name='区域生长（放大）')
    pi = c['pi'].cpu().numpy(); ph = pi.argmax(1); phimg = G.copy(); phimg[mk] = 0.25 * G[mk] + 0.75 * PH_COL[ph[gl[mk] - 1]] / 255
    T['phase'] = dict(img=png(crop(phimg), 160), full=png(phimg, 160), shape=f'π: K × 3', name='物相（放大）')
    pm = out['phase_maps'][0].cpu().numpy()
    concept = np.concatenate([maps[0].cpu().numpy(), dp[None], (rmap * dp)[None], pm], 0)
    T['concept'] = dict(img=png(pca_rgb(F.avg_pool2d(torch.from_numpy(concept)[None], 2)[0].numpy()), 140), shape='12 × 224 × 224', name='概念张量')
    att = c['att'].cpu().numpy(); area = c['area'].cpu().numpy(); r = c['r'].cpu().numpy()
    top = np.argsort(-att)[:12]
    T['tokens'] = [dict(att=float(att[k]), phase=int(ph[k]), area=float(area[k]), r=float(r[k])) for k in top]
    T['att_phase'] = [float((att * (ph == p)).sum()) for p in range(3)]
    mu = c['mu'].cpu().numpy()
    fl = c['flat']; Aw = c['A']; fy = (fl // 448).float(); fx = (fl % 448).float()
    cyx = torch.stack([(Aw * fy).sum(1) / Aw.sum(1).clamp(min=1e-6), (Aw * fx).sum(1) / Aw.sum(1).clamp(min=1e-6)], 1).cpu().numpy()
    film = c['film_p'].float().cpu().numpy()
    cp = np.clip(1 - film, 0, 1)[..., None]                                  # crystal (non-film) probability
    T['film'] = dict(img=png(crop(G * (1 - cp) + cp * np.array([0.95, 0.45, 0.1])), 160), name='crystal probability 1 - film (zoom)')
    att_img = G.copy() * 0.55
    for k in range(len(att)):
        yy, xx = int(round(cyx[k, 0])), int(round(cyx[k, 1]))
        cv2.circle(att_img, (xx, yy), int(round(3 + 14 * (att[k] / att.max()) ** 0.5)), (1.0, 0.8, 0.15) if ph[k] == 0 else ((0.3, 0.6, 1.0) if ph[k] == 1 else (0.95, 0.85, 0.2)), -1)
    T['att_overlay'] = dict(img=png(att_img, 220), name='注意力叠加（圆大小∝a_k）')
    T['tokens_all'] = [dict(cy=round(float(cyx[k, 0]), 1), cx=round(float(cyx[k, 1]), 1), mu=[round(float(v), 3) for v in mu[k]], pi=[round(float(v), 3) for v in pi[k]], r=round(float(r[k]), 3),
                            att=round(float(att[k]), 4), area=round(float(area[k]), 1)) for k in range(len(att))]
    T['prototypes'] = dict(el=EL, P=[[round(float(v), 3) for v in row] for row in m.proto.detach().cpu().numpy()])
    rr = torch.linspace(0, 1.4, 29, device=dev)[:, None]
    T['radial_prior'] = dict(r=[round(float(v), 3) for v in rr[:, 0].cpu()], logit=[[round(float(v), 3) for v in row] for row in m.radial(rr).cpu().numpy()])
    T['growth_params'] = dict(s=float(m.log_s.exp()), tau=float(m.log_tc.exp()), kappa=float(m.kappa), g=float(m.g), R=int(m.R), iters=int(m.iters))
    conc = (out['conc'][0].float() * ys[1] + ys[0]).cpu().numpy(); y = b['conc'].numpy()
    sal = lambda v: [float((v[0] + v[4]) / 2), float((v[1] + (v[2] - 0.5) / 2) / 2), float((v[6] + v[3] - 0.25) / 2)]
    T['conc'] = dict(el=EL, pred=[float(v) for v in conc], true=[float(v) for v in y], salt_pred=sal(conc), salt_true=sal(y))
    T['head_dims'] = dict(concept_cnn=1024, tokens=64, glob=128, stats=4, sem_branch=256, ring_stats=64)
    T['meta'] = dict(sid=SID, fold=fold, run=EI.RUN, K=int(len(ids)), offsets=int(A.shape[1]))
    (OUT / f'{SID}.json').write_text(json.dumps(T)); print('wrote', OUT / f'{SID}.json', (OUT / f'{SID}.json').stat().st_size // 1024, 'KB')


if __name__ == '__main__':
    main()
