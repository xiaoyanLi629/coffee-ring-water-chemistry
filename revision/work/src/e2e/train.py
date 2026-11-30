"""Train / evaluate the end-to-end model on one fold.

usage: python src/e2e/train.py --fold 0 --out results/cv5/e2e_v1/fold0 [--w_conc 1 ...]
Every step has its own loss; the total is their weighted sum. Metrics are reported per step on val/test:
  1 droplet IoU | 2 per-image r at sigma 0/2/4 (224), whole image and inside the reference droplet |
  3 crystal composition r (grown vs core regions), region purity (grown vs core), phase balanced accuracy |
  4 concentration R^2 per element.

Outputs in --out: train.log, best.pt, pred_val.npz (selected checkpoint, same format as pred_test.npz), metrics.json
and, unless --skip_test 1, pred_test.npz (+ pred_test_examples.pt with --examples 1).
With --skip_test 1 (development stage) the test set is never built or evaluated and metrics.json has validation numbers only.
All pixel-based constants below are in 448-px units and are scaled by size // 448 at --size 896.
"""
import argparse, json, math, os, re, sys, time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

os.environ.setdefault('NO_ALBUMENTATIONS_UPDATE', '1')
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data.constants import ELEMENTS  # noqa
from data.splits import load_split  # noqa
from common.smooth import gblur, per_image_pearson  # noqa
from common.train_utils import set_seed  # noqa
from e2e.data import E2EDataset, collate, CACHE  # noqa
from e2e.model import E2EModel, EPS  # noqa
READER = None   # frozen maps-only concentration reader trained on TRUE EDS maps (step3_oracle_maps); set in main() when --reader is given


def read_maps(maps):
    """(B,7,H,H) predicted maps -> (B,7) mM read by the frozen EDS-trained reader (224 px input, zero std channels)."""
    pm = F.avg_pool2d(maps.float(), maps.shape[-1] // 224)
    return READER(None, torch.cat([pm, torch.zeros_like(pm)], 1))

ROOT = Path(__file__).resolve().parents[2]
CRYSTAL_CACHE = CACHE / 'crystal_ds3'
# split file -> tag used in the names of the per-fold artefacts (phase centroids, warm-up seed caches)
SPLIT_TAGS = {'cv5_seed2026.json': 'recipe', 'session5.json': 'session', 'session_dev5.json': 'sessiondev'}


def px_scale(x):
    """Pixel scale of a (..., H, W) tensor relative to the 448-px frame (1 or 2)."""
    assert x.shape[-1] in (448, 896), x.shape
    return x.shape[-1] // 448


def crystal_terms(c, eds_b, maps_b, dmean_true, phase_b, args=None, ref_b=None):
    """Losses / statistics of one image's grown crystals against the registered EDS."""
    A, flat = c['A'], c['flat']
    a = c['area']
    s = px_scale(eds_b); s2 = s * s
    et = eds_b.reshape(7, -1)[:, flat]                                             # (7,K,O) true EDS
    tmean = (et * A).sum(-1).T / a[:, None]                                         # (K,7) true crystal mean (same soft region)
    ct = ((gblur(eds_b[None], 1.0 * s)[0] + EPS) / (dmean_true[:, None, None] + EPS)).log().reshape(7, -1)[:, flat]
    cbar = (ct * A).sum(-1) / a                                                    # (7,K)
    purity = ((((ct - cbar[:, :, None]) ** 2) * A).sum(-1) / a).mean(0)            # (K,) weighted variance of true composition
    # core-only reference purity
    w = c['own'].float(); wa = w.sum(-1).clamp(min=1)
    cbar0 = (ct * w).sum(-1) / wa
    purity0 = ((((ct - cbar0[:, :, None]) ** 2) * w).sum(-1) / wa).mean(0)
    # same-area disk reference (geometry only): is composition-aware growth purer than a disk of equal area?
    with torch.no_grad():
        rk2 = (a / math.pi)[:, None]
        wd = ((c['d2'] <= rk2) & c['valid']).float() + c['own'].float() * 0
        wda = wd.sum(-1).clamp(min=1)
        cbd = (ct * wd).sum(-1) / wda
        purity_disk = ((((ct - cbd[:, :, None]) ** 2) * wd).sum(-1) / wda).mean(0)
        pdk = (maps_b.reshape(7, -1)[:, flat] * wd).sum(-1).T / wda[:, None]; tdk = (et * wd).sum(-1).T / wda[:, None]
    # composition: Poisson NLL on crystal means (area weighted) + 1 - corr across crystals
    p = c['comp_pred'].clamp(min=1e-4)
    nll = ((p - tmean * p.log()) * a[:, None]).sum() / (a.sum() * 7)
    big = a >= 4 * s2
    r = None
    if big.sum() >= 5:
        x = p[big] - p[big].mean(0); y = tmean[big] - tmean[big].mean(0)
        r = (x * y).sum(0) / ((x.pow(2).sum(0) * y.pow(2).sum(0)).sqrt() + 1e-8)
    # core-only composition correlation (reference: no growth)
    pc = (maps_b.reshape(7, -1)[:, flat] * w).sum(-1).T / wa[:, None]
    tc = (et * w).sum(-1).T / wa[:, None]
    r0 = None
    if big.sum() >= 5:
        x = pc[big] - pc[big].mean(0); y = tc[big] - tc[big].mean(0)
        r0 = (x * y).sum(0) / ((x.pow(2).sum(0) * y.pow(2).sum(0)).sqrt() + 1e-8)
    rd = None
    if big.sum() >= 5:
        x = pdk[big] - pdk[big].mean(0); y = tdk[big] - tdk[big].mean(0)
        rd = (x * y).sum(0) / ((x.pow(2).sum(0) * y.pow(2).sum(0)).sqrt() + 1e-8)
    # phase labels of the seeds
    # 3b supervision: match each seed to the EDS hot-spot instance at its core (1-2 px tolerance); target region = that instance
    grow_l = iou_g = iou_d = iou_c = None; match = None; iou_f = None; comp_r = (None, None); area_r = None
    if ref_b is not None:
        rv = ref_b.reshape(-1)[flat] * c['valid']
        near = (c['d2'] <= 2.5 * s2) & c['valid']
        match = (rv * near).max(-1).values                                          # (K,) 0 = no hot spot at this seed
        T = (rv == match[:, None]) & (match[:, None] > 0) & c['valid']
        m = match > 0
        if m.any():
            Am = A[m].clamp(1e-5, 1 - 1e-5); Tm = T[m].float(); vm_ = c['valid'][m].float()
            bce = -(args.grow_pw * Tm * Am.log() + (1 - Tm) * (1 - Am).log()) * vm_
            grow_l = bce.sum() / vm_.sum()
            with torch.no_grad():
                def iou(R):
                    i = (R & T[m]).sum(-1).float(); u = (R | T[m]).sum(-1).float().clamp(min=1); return (i / u)
                iou_g = iou(A[m] >= 0.5).mean()
                rk2 = (A[m].sum(-1) / math.pi)[:, None]
                iou_d = iou((c['d2'][m] <= rk2) & c['valid'][m]).mean()
                iou_c = iou(c['own'][m]).mean()
                iou_f = [iou((c['d2'][m] <= (r * s) ** 2) & c['valid'][m]).mean() for r in (1.5, 2.5, 3.5, 4.5)]
                # composition of the crystal: grown region vs fixed disk r=2.5, against the true mean over the EDS instance
                Tm_ = T[m].float(); tt = (et[:, m] * Tm_).sum(-1).T / Tm_.sum(-1)[:, None].clamp(min=1)
                mp_ = maps_b.reshape(7, -1)[:, flat][:, m]
                Ag = A[m]; pg = (mp_ * Ag).sum(-1).T / Ag.sum(-1)[:, None].clamp(min=1e-4)
                Wf = ((c['d2'][m] <= 6.25 * s2) & c['valid'][m]).float(); pf = (mp_ * Wf).sum(-1).T / Wf.sum(-1)[:, None].clamp(min=1)
                def cr(x, y):
                    if x.shape[0] < 5: return None
                    x = x - x.mean(0); y = y - y.mean(0); return ((x * y).sum(0) / ((x.pow(2).sum(0) * y.pow(2).sum(0)).sqrt() + 1e-8)).mean()
                comp_r = (cr(pg, tt), cr(pf, tt))
                area_r = cr(Ag.sum(-1)[:, None], Tm_.sum(-1)[:, None])
    if args is not None and args.phase_label == 'ref' and match is not None:
        ctf = ct                                                                     # true log-enrichment at window pixels
        Tf = T.float(); ta = Tf.sum(-1)
        cbT = ((ctf * Tf).sum(-1) / ta.clamp(min=1)).T
        d = ((cbT[:, None, :] - args.proto0.to(cbT.device)[None]) ** 2).sum(-1)
        lbl = d.argmin(-1).masked_fill((match == 0) | (ta < args.min_lbl_area * s2), -1)
    elif args is not None and args.phase_label == 'online':
        cb = cbar.T.detach()                                                         # (K,7) true log-enrichment of the grown crystal
        d = ((cb[:, None, :] - args.proto0.to(cb.device)[None]) ** 2).sum(-1)
        lbl = d.argmin(-1).masked_fill(a.detach() < args.min_lbl_area * s2, -1)
    else:
        lbl = phase_b.reshape(-1)[flat].masked_fill(~c['own'], -1).max(-1).values      # (K,)
    return dict(iou_f=iou_f, comp_r=comp_r, area_r=area_r, grow=grow_l, iou_g=iou_g, iou_d=iou_d, iou_c=iou_c, n_match=int((match > 0).sum()) if match is not None else 0, purity_disk=(purity_disk * a).sum() / a.sum(), rd=rd, purity=(purity * a).sum() / a.sum(), purity0=(purity0 * a).sum() / a.sum(), nll=nll, r=r, r0=r0, lbl=lbl)


def compute(model, b, dev, args, ystats, train=True):
    sem, eds, inst = b['sem'].to(dev), b['eds'].to(dev), b['inst'].to(dev)
    drop, salt, phase = b['drop'].to(dev), b['salt'].to(dev), b['phase'].to(dev)
    with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=bool(args.amp)):
        out = model(sem, inst)
    s = px_scale(sem)
    L, S = {}, {}
    # step 1
    dl = out['drop_logit']
    inter = (out['dp'] * drop).sum((1, 2)); dice = 1 - (2 * inter + 1) / (out['dp'].sum((1, 2)) + drop.sum((1, 2)) + 1)
    L['drop'] = F.binary_cross_entropy_with_logits(dl, drop) + dice.mean()
    # step 3a: salt-crystal (seed) probability from SEM, supervised by the EDS salt hot-spot map inside the droplet
    sl = F.binary_cross_entropy_with_logits(out['seed_logit'], salt, reduction='none', pos_weight=torch.tensor(args.seed_pw, device=dev))
    L['seed'] = (sl * drop).sum() / drop.sum().clamp(min=1) if not args.seed_all else sl.mean()   # seed_all: outside the droplet the target is 0
    # step 2
    p = out['maps'].clamp(min=1e-4)
    corr = masked_pearson(gblur(out['maps'], 2 * s), gblur(eds, 2 * s), drop) if args.map_corr_in else per_image_pearson(gblur(out['maps'], 2 * s), gblur(eds, 2 * s))
    L['map'] = (p - eds * p.log()).mean() + args.corr_w * (1 - corr).mean()
    # step 3
    dmt = (eds * drop[:, None]).sum((2, 3)) / drop.sum((1, 2)).clamp(min=1)[:, None]
    gr = []
    pur, nll, cov, ce, rs, r0s, lbls, preds = [], [], [], [], [], [], [], []
    for i, c in enumerate(out['crystals']):
        if c is None:
            continue
        t = crystal_terms(c, eds[i], out['maps'][i], dmt[i], phase[i], args, b['ref'][i].to(dev))
        if t['grow'] is not None:
            gr.append(t['grow']); S.setdefault('iou', []).append((t['iou_g'].item(), t['iou_d'].item(), t['iou_c'].item(), *[x.item() for x in t['iou_f']]))
            if t['comp_r'][0] is not None: S.setdefault('comp_r', []).append((t['comp_r'][0].item(), t['comp_r'][1].item(), t['area_r'].item()))
        pur.append(t['purity']); nll.append(t['nll']); S.setdefault('purity0', []).append(t['purity0'].item()); S.setdefault('purity_disk', []).append(t['purity_disk'].item())
        if t['rd'] is not None: S.setdefault('rds', []).append(t['rd'].detach())
        if t['r'] is not None: rs.append(t['r'].detach())
        if t['r0'] is not None: r0s.append(t['r0'].detach())
        fg = 1 - c['film_p']
        reach = torch.zeros_like(fg).view(-1).index_fill(0, c['flat'].reshape(-1), 1.0).view_as(fg) * drop[i]
        cov.append((F.binary_cross_entropy(fg.clamp(1e-5, 1 - 1e-5), salt[i], reduction='none') * reach).sum() / reach.sum().clamp(min=1))
        lab = t['lbl']; ok = lab >= 0
        if ok.any():
            ce.append(F.cross_entropy(c['logits'][ok], lab[ok], weight=args.phase_w.to(dev), reduction='sum')); lbls.append(lab[ok].cpu()); preds.append(c['logits'][ok].argmax(-1).cpu())
            S.setdefault('base', []).append(((c['mu'][ok].detach()[:, None, :] - args.proto0.to(dev)[None]) ** 2).sum(-1).argmin(-1).cpu())
            S.setdefault('n_lbl', []).append(int(ok.sum()))
    z = out['conc'].sum() * 0
    L['purity'] = torch.stack(pur).mean() if pur else z
    L['grow'] = torch.stack(gr).mean() if gr else z
    L['comp'] = torch.stack(nll).mean() if nll else z   # (a 0-weighted term on rs crashed when rs was empty)
    L['cov'] = torch.stack(cov).mean() if cov else z
    L['phase'] = torch.stack(ce).sum() / max(1, sum(S.get('n_lbl', [1]))) if ce else z
    # step 4
    y = (b['conc'].to(dev) - ystats[0]) / ystats[1]
    L['conc'] = F.huber_loss(out['conc'], y, delta=1.0) if args.conc_loss == 'huber' else F.mse_loss(out['conc'], y)
    if out.get('salt_logits') is not None:
        sv = b['conc'].to(dev)[:, [0, 1, 6]]                                          # true NaHCO3, CaCl2, MgSO4 (= C, Ca, S)
        idx = (sv[:, :, None] - model.levels[None]).abs().argmin(-1)                  # (B,3) design-level index
        L['conc'] = L['conc'] + args.w_lvl * F.cross_entropy(out['salt_logits'].reshape(-1, model.levels.shape[1]), idx.reshape(-1))
    if READER is not None:   # the predicted maps must be readable by a reader that only ever saw real EDS maps
        L['reader'] = F.huber_loss((read_maps(out['maps']) - b['conc'].to(dev)) / ystats[1], torch.zeros_like(y), delta=1.0)
    tot = (args.w_reader * L['reader'] if READER is not None else 0) + (args.w_seed * L['seed'] + args.w_drop * L['drop'] + args.w_map * L['map'] + args.w_purity * L['purity'] + args.w_comp * L['comp']
           + args.w_cov * L['cov'] + args.w_grow * L['grow'] + args.w_phase * L['phase'] + args.w_conc * L['conc'])
    S.update(rs=rs, r0s=r0s, lbls=lbls, preds=preds)
    return tot, L, S, out


def masked_pearson(pred, target, mask, eps=1e-8):
    """(N,E,H,W) x2, mask (N,H,W) -> (N,E) Pearson over the masked pixels."""
    w = mask[:, None].float(); n = w.sum((2, 3), keepdim=True).clamp(min=1)
    p = pred - (pred * w).sum((2, 3), keepdim=True) / n; t = target - (target * w).sum((2, 3), keepdim=True) / n
    num = (p * t * w).sum((2, 3)); den = ((p * p * w).sum((2, 3)) * (t * t * w).sum((2, 3))).sqrt()
    return torch.where(den > eps, num / (den + eps), torch.zeros_like(num))


def seed_scores(inst, salt, drop):
    """3a: recall of EDS salt hot spots (salt > 0.5, >= 3 px) by seeds (1 px tolerance); precision = seeds on salt > 0.25.
    Size and tolerance are 448-px units (>= 12 px and 2 px at 896)."""
    from scipy import ndimage as ndi
    out = []
    for lab, s, d in zip(inst, salt, drop):
        k = px_scale(s)
        lab = np.where(d > 0, lab, 0)
        ref, _ = ndi.label((s > 0.5) & (d > 0)); sz = np.bincount(ref.ravel()); ref[np.isin(ref, np.where(sz < 3 * k * k)[0])] = 0
        rid = np.unique(ref); rid = rid[rid > 0]; did = np.unique(lab); did = did[did > 0]
        rec = float(ndi.maximum(ndi.binary_dilation(lab > 0, iterations=k), ref, rid).astype(bool).mean()) if len(rid) and len(did) else np.nan
        pre = float(ndi.maximum(ndi.binary_dilation((s > 0.25) & (d > 0), iterations=k), lab, did).astype(bool).mean()) if len(did) else np.nan
        out.append((rec, pre, len(did)))
    return out


def r2(pred, y):
    return 1 - ((pred - y) ** 2).sum(0) / ((y - y.mean(0)) ** 2).sum(0)


@torch.no_grad()
def evaluate(model, loader, dev, args, ystats, save=None, tta=False, examples=True):
    model.eval()
    ious = []; crs = []; bases = []
    agg = {k: [] for k in ('grow', 'seed', 'drop', 'map', 'purity', 'comp', 'cov', 'phase', 'conc')}
    PR = []
    sd = []
    iou, rimg, rs, r0s, pur0, lbls, preds, P, Y, ids = [], {0: [], 2: [], 4: []}, [], [], [], [], [], [], [], []
    keep = []; rds, pdisk = [], []
    rin = {0: [], 2: [], 4: []}                  # inside the reference droplet, same 224 px maps and smoothing as rimg
    for b in loader:
        tot, L, S, out = compute(model, b, dev, args, ystats, train=False)
        if tta:
            cs, ms = [out['conc'].float()], [out['maps']]
            for k in range(4):
                for fl in (False, True):
                    if k == 0 and not fl: continue
                    def g(x):
                        x = torch.rot90(x, k, (-2, -1)); return torch.flip(x, (-1,)) if fl else x
                    def gi(x):
                        x = torch.flip(x, (-1,)) if fl else x; return torch.rot90(x, -k, (-2, -1))
                    with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=bool(args.amp)):
                        o2 = model(g(b['sem'].to(dev)), g(b['inst'].to(dev)))
                    cs.append(o2['conc'].float()); ms.append(gi(o2['maps']))
            out['conc'] = torch.stack(cs).mean(0); out['maps'] = torch.stack(ms).mean(0)
        for k in agg: agg[k].append(L[k].item())
        sd += seed_scores(out['inst'].cpu().numpy() if torch.is_tensor(out['inst']) else b['inst'].numpy(), b['salt'].numpy(), b['drop'].numpy())
        d = (out['dp'] > 0.5).float(); g = b['drop'].to(dev)
        iou += (((d * g).sum((1, 2))) / ((d + g).clamp(max=1).sum((1, 2)) + 1e-6)).tolist()
        f224 = out['maps'].shape[-1] // 224
        pm = F.avg_pool2d(out['maps'], f224); tm = F.avg_pool2d(b['eds'].to(dev), f224)
        g224 = (F.avg_pool2d(g[:, None], f224)[:, 0] > 0.5).float()
        for s in rimg:
            ps, ts = gblur(pm, s), gblur(tm, s)
            rimg[s].append(per_image_pearson(ps, ts).cpu()); rin[s].append(masked_pearson(ps, ts, g224).cpu())
        rds += [x.cpu() for x in S.get('rds', [])]; pdisk += S.get('purity_disk', []); rs += [x.cpu() for x in S['rs']]; r0s += [x.cpu() for x in S['r0s']]; pur0 += S.get('purity0', [])
        lbls += S['lbls']; preds += S['preds']; bases += S.get('base', []); ious += S.get('iou', []); crs += S.get('comp_r', [])
        P.append(out['conc'].float().cpu() * ystats[1].cpu() + ystats[0].cpu()); Y.append(b['conc']); ids += b['sample_id']
        if READER is not None: PR.append(read_maps(out['maps']).float().cpu())
        if save is not None and examples and len(keep) < 6:
            for i in range(min(2, len(b['sample_id']))):
                c = out['crystals'][i]
                gl = torch.zeros(out['maps'].shape[-2] * out['maps'].shape[-1], device=dev)
                if c is not None:
                    best = torch.zeros_like(gl).scatter_reduce(0, c['flat'].reshape(-1), c['A'].reshape(-1), 'amax')
                    win = (c['A'] >= best[c['flat']]) & (c['A'] > c['film_p'].view(-1)[c['flat']])
                    kk = torch.arange(1, c['A'].shape[0] + 1, device=dev)[:, None].expand_as(c['A'])
                    gl[c['flat'][win]] = kk[win].float()
                keep.append(dict(sample_id=b['sample_id'][i], sem=b['sem'][i].numpy(), eds=b['eds'][i].numpy(), maps=out['maps'][i].cpu().numpy(),
                                 dp=out['dp'][i].cpu().numpy(), rmap=out['rmap'][i].cpu().numpy(), drop=b['drop'][i].numpy(),
                                 inst=out['inst'][i].cpu().numpy(), seedp=torch.sigmoid(out['seed_logit'][i]).float().cpu().numpy(), grown=gl.view(out['maps'].shape[-2:]).cpu().numpy(),
                                 phase=out['phase_maps'][i].cpu().numpy(), salt=b['salt'][i].numpy(), conc=b['conc'][i].numpy(),
                                 conc_pred=(out['conc'][i].float() * ystats[1] + ystats[0]).cpu().numpy()))
    P, Y = torch.cat(P).numpy(), torch.cat(Y).numpy()
    R2 = r2(P, Y)
    lb = torch.cat(lbls).numpy() if lbls else np.zeros(0); pr = torch.cat(preds).numpy() if preds else np.zeros(0)
    bacc = float(np.mean([(pr[lb == k] == k).mean() for k in range(3) if (lb == k).any()])) if len(lb) else float('nan')
    bs = torch.cat(bases).numpy() if bases else np.zeros(0)
    bacc_base = float(np.mean([(bs[lb == k] == k).mean() for k in range(3) if (lb == k).any()])) if len(bs) == len(lb) and len(lb) else float('nan')
    conf = [[int(((lb == i) & (pr == j)).sum()) for j in range(3)] for i in range(3)] if len(lb) else None
    m = dict(loss={k: float(np.mean(v)) for k, v in agg.items()},
             drop_iou=float(np.mean(iou)), seed_recall=float(np.nanmean([x[0] for x in sd])), seed_precision=float(np.nanmean([x[1] for x in sd])), n_seeds=float(np.mean([x[2] for x in sd])),
             img_r={f's{s}': float(torch.cat(v).mean()) for s, v in rimg.items()},
             img_r_in4={ELEMENTS[e]: float(torch.cat(rin[4])[:, e].mean()) for e in range(7)}, img_r_in4_mean=float(torch.cat(rin[4]).mean()),
             img_r_in={f's{s}': float(torch.cat(v).mean()) for s, v in rin.items()},
             img_r_el={ELEMENTS[e]: float(torch.cat(rimg[4])[:, e].mean()) for e in range(7)},
             crystal_r_grown=float(torch.stack(rs).mean()) if rs else float('nan'),
             crystal_r_core=float(torch.stack(r0s).mean()) if r0s else float('nan'), crystal_r_disk=float(torch.stack(rds).mean()) if rds else float('nan'), purity_disk=float(np.mean(pdisk)) if pdisk else float('nan'),
             purity_grown=agg['purity'] and float(np.mean(agg['purity'])), purity_core=float(np.mean(pur0)) if pur0 else float('nan'),
             region_comp_r=dict(zip(('grown', 'disk2.5', 'area_r'), np.nanmean(crs, 0).round(4).tolist())) if crs else None,
             region_iou=dict(zip(('grown', 'disk_same_area', 'core', 'r1.5', 'r2.5', 'r3.5', 'r4.5'), np.mean(ious, 0).round(4).tolist())) if ious else None,
             phase_bacc=bacc, phase_bacc_nearest_proto=bacc_base, phase_confusion=conf, n_phase_lbl=int(len(lb)),
             R2=float(R2.mean()), R2_el={ELEMENTS[e]: float(R2[e]) for e in range(7)})
    if PR:   # concentration decoded from the predicted maps alone, and the head/reader average
        PR = torch.cat(PR).numpy(); m['R2_reader'] = float(r2(PR, Y).mean()); m['R2_head_reader_avg'] = float(r2((P + PR) / 2, Y).mean())
    if save is not None:
        np.savez(save, pred=P, target=Y, sample_ids=np.array(ids), **({'pred_reader': PR} if len(PR) else {}))
        if examples:
            torch.save(keep, str(save).replace('.npz', '_examples.pt'))
    return m


def root_path(p):
    """Relative paths of the revision options are taken from the project root."""
    return ROOT / p


def check_split(ck_split, split, what):
    """Abort unless the split file a checkpoint was trained on (ck_split, from its args) is the same split as --split."""
    a, b = root_path(ck_split), Path(split)
    if not a.is_file():
        sys.exit(f'ABORT: {what} was trained on split file {ck_split}, which cannot be read; cannot verify it against --split {split}')
    if not (os.path.samefile(a, b) or json.loads(a.read_text())['folds'] == json.loads(b.read_text())['folds']):
        sys.exit(f'ABORT: {what} was trained on split {ck_split}, but --split is {split}: its training droplets may include test droplets of this run')


def check_init(ck, path, args):
    """The --init checkpoint must come from the same split file, fold and input resolution (leakage guard)."""
    a = ck.get('args') or {}
    if 'split' not in a or 'fold' not in a:
        sys.exit(f'ABORT: --init {path} does not store split and fold in its args; cannot rule out leakage')
    check_split(a['split'], args.split, f'--init {path}')
    if int(a['fold']) != args.fold:
        sys.exit(f"ABORT: --init {path} was trained on fold {a['fold']}, this run is fold {args.fold}")
    res = a.get('image_size', a.get('size', 448))
    if res != args.size:
        sys.exit(f'ABORT: --init {path} was trained at {res} px, this run uses --size {args.size}')


def check_artefact_names(args):
    """Per-fold artefacts named {tag}_fold{k} / {tag}_res{res}_fold{k} must match --split, --fold and --size."""
    tag = SPLIT_TAGS.get(Path(args.split).name)
    for flag, value in (('--proto', args.proto), ('--crystal_dir', args.crystal_dir)):
        v = value.format(fold=args.fold)
        for m in re.finditer(r'(?<![a-z])(recipe|sessiondev|session)(?:_res(\d+))?_fold(\d+)', v):
            if (tag is not None and m.group(1) != tag) or int(m.group(3)) != args.fold:
                sys.exit(f'ABORT: {flag} {v} belongs to {m.group(1)} fold {m.group(3)}, this run is {tag} fold {args.fold}')
            if m.group(2) and int(m.group(2)) != args.size:
                sys.exit(f'ABORT: {flag} {v} was made for {m.group(2)} px, this run uses --size {args.size}')


# arguments that describe how a run is executed, not what the model is; --eval_only takes everything else from the checkpoint
RUNTIME_ARGS = {'out', 'fold', 'eval_only', 'root', 'workers', 'device', 'amp', 'tta', 'batch', 'max_batches', 'examples', 'skip_test', 'init', 'reader', 'save_val'}


def restore_eval_args(args, ck, explicit, log=print):
    """--eval_only: every model / data argument comes from the checkpoint unless it was typed on the command line."""
    a = ck.get('args') or {}
    if 'seeds' not in a and 'seeds' not in explicit:
        sys.exit('ABORT: the checkpoint does not record --seeds; pass --seeds explicitly')
    if 'fold' in a and int(a['fold']) != args.fold:
        sys.exit(f"ABORT: the checkpoint was trained on fold {a['fold']}, --fold is {args.fold}")
    if a.get('skip_test') and 'skip_test' not in explicit:
        sys.exit('ABORT: this is a development checkpoint (--skip_test 1); pass --skip_test 0 explicitly to evaluate its test fold')
    if args.skip_test:
        sys.exit('ABORT: --eval_only evaluates the test fold; it cannot be combined with --skip_test 1')
    if 'split' in a and 'split' in explicit:
        check_split(a['split'], args.split, 'the checkpoint')
    for k, v in a.items():
        if k in RUNTIME_ARGS or not hasattr(args, k):
            continue
        if k not in explicit:
            setattr(args, k, v)
        elif getattr(args, k) != v:
            log(f'WARNING eval_only: --{k} {getattr(args, k)} given on the command line; the checkpoint was trained with {v}')
    return args


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--fold', type=int, required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--root', default='data'); ap.add_argument('--split', default='data/splits/cv5_seed2026.json')
    ap.add_argument('--eds_align', default='data/derived/eds_registration.json')
    ap.add_argument('--init', default='results/cv5/unet_pc448_reg/fold{fold}/best.pt')
    ap.add_argument('--epochs', type=int, default=60); ap.add_argument('--batch', type=int, default=8)
    ap.add_argument('--lr', type=float, default=3e-4); ap.add_argument('--lr_backbone', type=float, default=3e-5)
    ap.add_argument('--freeze_epochs', type=int, default=5)
    ap.add_argument('--corr_w', type=float, default=2.0)
    for k, v in dict(w_drop=0.5, w_map=1.0, w_purity=0.5, w_comp=1.0, w_cov=0.5, w_phase=0.5, w_conc=1.0).items():
        ap.add_argument('--' + k, type=float, default=v)
    ap.add_argument('--R', type=int, default=10); ap.add_argument('--iters', type=int, default=2); ap.add_argument('--emb', type=int, default=8)
    ap.add_argument('--no_crystals', action='store_true')
    ap.add_argument('--seeds', default='given', choices=['given', 'pred']); ap.add_argument('--seed_warm', type=int, default=5)
    ap.add_argument('--seed_thr', type=float, default=0.5); ap.add_argument('--w_seed', type=float, default=1.0); ap.add_argument('--seed_pw', type=float, default=3.0)
    ap.add_argument('--phase_label', default='given', choices=['given', 'online', 'ref']); ap.add_argument('--min_lbl_area', type=float, default=5.0)
    ap.add_argument('--eval_only', action='store_true', help='load <out>/best.pt, evaluate the test fold (TTA) -> metrics_eval.json')
    ap.add_argument('--phase_weights', default='1,3,1', help='CE class weights gypsum,halite,other (EDS-instance labels: other is ~3%%, use e.g. 1,1,10)')
    ap.add_argument('--trainval', type=int, default=0, help='train on train+val recipes for a fixed number of epochs, keep the last weights')
    ap.add_argument('--seed_all', type=int, default=0, help='seed loss over the whole image (salt target is 0 outside the droplet)')
    ap.add_argument('--conc_mode', default='el', choices=['el', 'salt', 'log', 'cls'], help='el: 7 free outputs; salt/log/cls: predict the 3 varied salts (linear / log / design-level softmax), elements by stoichiometry')
    ap.add_argument('--w_lvl', type=float, default=0.5, help='cls: weight of the cross-entropy on the salt design levels')
    ap.add_argument('--map_corr_in', type=int, default=0, help='map correlation loss inside the true droplet only (instead of the whole image)')
    ap.add_argument('--conc_loss', default='huber', choices=['huber', 'mse'])
    ap.add_argument('--reader', default='', help='frozen maps-only reader checkpoint, e.g. results/cv5/step3_oracle_maps/fold{fold}/best.pt')
    ap.add_argument('--w_reader', type=float, default=0.5)
    ap.add_argument('--pool', default='gated', choices=['gated', 'mean'], help='ablation: crystal-token pooling')
    ap.add_argument('--no_concept', type=int, default=0, help='ablation: zero the concept-CNN stream of the head')
    ap.add_argument('--no_radial', type=int, default=0, help='ablation: no radial prior in the phase classifier')
    ap.add_argument('--fixed_disk', type=float, default=0.0, help='ablation: fixed disk regions of this radius (px) instead of learned growth')
    ap.add_argument('--sem_full', type=int, default=0, help='SEM branch on the full 448 px SEM (default: 224 px)')
    ap.add_argument('--map_stats', type=int, default=0); ap.add_argument('--phase_feat', type=int, default=0)
    ap.add_argument('--drop_key', default='drop', choices=['drop', 'drop_hull'])
    ap.add_argument('--wd', type=float, default=1e-4); ap.add_argument('--w_grow', type=float, default=1.0); ap.add_argument('--grow_pw', type=float, default=2.0)
    ap.add_argument('--ema', type=float, default=0.0, help='EMA decay of weights per step (0 = off); EMA weights are evaluated/saved')
    ap.add_argument('--tta', type=int, default=1, help='test: average concentrations / maps over the 8 dihedral transforms')
    ap.add_argument('--head_dropout', type=float, default=0.2); ap.add_argument('--sem_branch', type=int, default=0)
    ap.add_argument('--select', default='R2', choices=['R2', 'combo'])
    ap.add_argument('--amp', type=int, default=1); ap.add_argument('--workers', type=int, default=6); ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--max_batches', type=int, default=0, help='debug: limit batches per epoch')
    # revision options; the defaults keep the old behaviour, except --target_dir (corrected droplet masks)
    ap.add_argument('--proto', default='results/crystal_phases_v2.json', help='phase centroids (gypsum, halite, other); may contain {fold}')
    ap.add_argument('--target_dir', default='../droplet_mask/e2e_targets_v2', help='droplet / salt / phase training targets')
    ap.add_argument('--crystal_dir', default=str(CRYSTAL_CACHE), help='warm-up crystal seed cache; may contain {fold}')
    ap.add_argument('--size', type=int, default=448, choices=[448, 896], help='input / output resolution of model and dataset')
    ap.add_argument('--skip_test', type=int, default=0, help='development runs: never build or evaluate the test set')
    ap.add_argument('--save_val', type=int, default=1, help='accepted for compatibility: pred_val.npz is always written')
    ap.add_argument('--pool_region', type=int, default=0, help='C1: pool both global vectors inside the predicted droplet only')
    ap.add_argument('--substrate_stats', type=int, default=0, help='C2: droplet-to-substrate log ratios of the predicted maps')
    ap.add_argument('--sem_backbone', default='resnet50', help='C4: timm backbone of the SEM branch')
    ap.add_argument('--photo_aug', type=int, default=0, help='C5: stronger photometric augmentation of the SEM (training only)')
    ap.add_argument('--no_global', type=int, default=0, help='no U-Net global vector and no SEM branch in the concentration head')
    ap.add_argument('--detach_concepts', type=int, default=0, help='the concentration loss cannot change the concept-producing parts')
    ap.add_argument('--examples', type=int, default=1, help='write pred_test_examples.pt')
    ap.add_argument('--device', default='cuda')
    argv = sys.argv[1:] if argv is None else argv
    args = ap.parse_args(argv)
    unset = object()                           # which options were typed: argparse leaves pre-filled attributes alone
    seen = ap.parse_args(argv, argparse.Namespace(**{k: unset for k in vars(args)}))
    explicit = {k for k, v in vars(seen).items() if v is not unset}
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    logf = open(out / 'train.log', 'a')
    def log(m):
        print(m, flush=True); logf.write(m + '\n'); logf.flush()
    if args.eval_only:
        eval_ck = torch.load(out / 'best.pt', map_location='cpu', weights_only=False)
        restore_eval_args(args, eval_ck, explicit, log)
        log(f'eval_only: seeds={args.seeds} size={args.size} split={args.split} proto={args.proto} target_dir={args.target_dir}')
    if args.detach_concepts and args.reader:
        sys.exit('ABORT: --reader is a concentration loss on the predicted maps; it contradicts --detach_concepts 1')
    check_artefact_names(args)
    init_ck = None
    if args.init and args.init != 'none' and not args.eval_only:       # eval_only overwrites every weight from best.pt
        init_path = args.init.format(fold=args.fold)
        init_ck = torch.load(init_path, map_location='cpu', weights_only=False)
        check_init(init_ck, init_path, args)
    set_seed(args.fold + 1000 * args.seed)
    dev = torch.device(args.device)
    tr_k, va_k, te_k = load_split(args.split, args.fold)
    if args.trainval:
        tr_k = list(tr_k) + list(va_k)   # no model selection: fixed epochs, final (EMA) weights
    target_dir = root_path(args.target_dir); crystal_dir = root_path(args.crystal_dir.format(fold=args.fold))
    for d in (target_dir, crystal_dir):
        if not d.is_dir():
            sys.exit(f'ABORT: missing directory {d}')
    mk = lambda keys, aug: E2EDataset(args.root, keys, aug, args.eds_align, drop_key=args.drop_key, crystal_dir=crystal_dir,
                                      target_dir=target_dir, size=args.size, photo_aug=bool(args.photo_aug))
    ds_tr, ds_va = mk(tr_k, True), mk(va_k, False)
    ds_te = None if args.skip_test else mk(te_k, False)          # skip_test: no test droplet is ever read
    dl = lambda ds, sh: DataLoader(ds, batch_size=args.batch, shuffle=sh, num_workers=args.workers, collate_fn=collate, drop_last=sh,
                                   persistent_workers=args.workers > 0, pin_memory=dev.type == 'cuda')
    tr, va, te = dl(ds_tr, True), dl(ds_va, False), None if args.skip_test else dl(ds_te, False)
    Ytr = torch.tensor(np.array([s['conc'] for s in ds_tr.base.samples]), dtype=torch.float32)
    ystats = (Ytr.mean(0).to(dev), Ytr.std(0).to(dev))
    proto_file = root_path(args.proto.format(fold=args.fold))
    ph = json.loads(proto_file.read_text())
    assert [n.split()[0] for n in ph['names']] == ['gypsum', 'halite', 'other'], f"{proto_file}: cluster order {ph['names']}"
    proto = np.log(np.array(ph['centroids_enrichment'], np.float32))
    args.phase_w = torch.tensor([float(x) for x in args.phase_weights.split(',')])
    model = E2EModel.from_args(dict(vars(args), seeds='given'), proto).to(dev)
    model.set_conc_stats(*ystats)
    if args.reader:
        global READER
        from cbm.model import ConceptRegressor
        rk = torch.load(args.reader.format(fold=args.fold), map_location='cpu', weights_only=False); assert rk['mode'] == 'oracle_maps'
        READER = ConceptRegressor(use_sem=False, concept_channels=rk['concept_channels'], pretrained=False); READER.load_state_dict(rk['state_dict'])
        READER.eval().to(dev).requires_grad_(False); log(f"reader {args.reader.format(fold=args.fold)} (val R2 on true maps {rk['val']['mean_R2']:.3f})")
    args.proto0 = torch.tensor(proto)
    if init_ck is not None:
        sd = {k[len('unet.'):]: v for k, v in init_ck['state_dict'].items() if k.startswith('unet.')}
        msg = model.unet.load_state_dict(sd, strict=True); log(f"init from {init_path} (split {init_ck['args']['split']}): {msg}")
    log(f"fold {args.fold}: train {len(ds_tr)} val {len(ds_va)} test {'skipped' if ds_te is None else len(ds_te)}; args {vars(args)}")
    log(f"proto {proto_file} (fit_on: {ph.get('fit_on')}) | targets {target_dir} | warm-up seeds {crystal_dir}")
    if args.size != 448:
        k = args.size // 448
        log(f'size {args.size}: pixel parameters x{k}: R={model.R} px, seed window {4 * k + 1} px, seed core {2 * k + 1} px, '
            f'fixed_disk={model.fixed_disk} px, concept pooling {2 * k}, SEM-branch pooling {"none (sem_full)" if args.sem_full else 2 * k}, '
            f'map-loss blur {2 * k} px, purity blur {k} px, seed-instance tolerance and min areas x{k} / x{k * k}')
    glob_art = [f for f, v, d in (('--proto', args.proto, 'results/crystal_phases_v2.json'), ('--crystal_dir', args.crystal_dir, str(CRYSTAL_CACHE))) if v == d]
    if glob_art and Path(args.split).name in SPLIT_TAGS:
        log(f"WARNING: {' and '.join(glob_art)} left at the original default: fitted without regard to this fold's test droplets "
            "(revision runs must pass the per-fold files)")
    if args.trainval:
        log('WARNING: --trainval 1: the validation droplets are trained on, so pred_val.npz is not a held-out prediction')
    if args.skip_test and SPLIT_TAGS.get(Path(args.split).name) == 'sessiondev':
        log('WARNING: the test entries of session_dev5.json are the development evaluation days; with --skip_test 1 no predictions '
            'for them are written (use --skip_test 0 if the development metric is read from pred_test.npz)')
    if args.phase_label == 'given':
        log("WARNING: --phase_label given takes pixel phase labels from the target cache, which were made with the global centroids")
    if args.no_global:
        log('no_global: the U-Net global vector and the SEM branch are not built into the concentration head'
            + (' (phase_feat still feeds pooled decoder features to the crystal tokens)' if args.phase_feat else '')
            + (' (--pool_region has no effect)' if args.pool_region else ''))
    if args.detach_concepts:
        log('detach_concepts: the head receives detached maps, droplet probability, radius map, phase maps, crystal-token inputs, '
            'phase fractions / crystal count, map statistics'
            + ('' if args.no_global else ' and U-Net deepest features (the SEM branch still learns from the concentration loss)')
            + '; the concentration loss trains only concept CNN, token MLP, attention pooling, feature / statistics layers and head; '
            'gradient norms are clipped separately; the best epoch is still chosen by validation concentration R2')
    for p_ in model.backbone_params(): p_.requires_grad = False
    opt = torch.optim.AdamW([{'params': model.head_params(), 'lr': args.lr}, {'params': model.backbone_params(), 'lr': args.lr_backbone}], weight_decay=args.wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs)
    if args.eval_only:
        ck = eval_ck; res = model.load_state_dict(ck['state_dict'], strict=False); model.seeds = args.seeds
        lost = [k for k in res.missing_keys if k != 'kappa' and k in dict(model.named_parameters())]
        if lost or res.unexpected_keys:
            sys.exit(f'ABORT: checkpoint does not match the model: missing parameters {lost[:5]}, unexpected keys {res.unexpected_keys[:5]}')
        if 'kappa' not in ck['state_dict']: model.kappa.data.zero_(); log('old checkpoint: kappa = 0')
        tm = evaluate(model, te, dev, args, ystats, save=out / 'pred_test_eval.npz', tta=bool(args.tta), examples=bool(args.examples)); tm['best_epoch'] = ck['epoch']
        (out / 'metrics_eval.json').write_text(json.dumps(tm, indent=1)); log(f"EVAL R2={tm['R2']:.4f} region_iou={tm['region_iou']} region_comp_r={tm['region_comp_r']}"); return
    best = -1e9
    ema = None
    if args.ema > 0:
        from common.train_utils import EMA
        ema = EMA(model, decay=args.ema)
    emodel = lambda: ema.shadow if ema is not None else model
    for ep in range(1, args.epochs + 1):
        if ep == args.freeze_epochs + 1:
            for p_ in model.backbone_params(): p_.requires_grad = True
        model.seeds = args.seeds if ep > args.seed_warm else 'given'
        model.train(); t0 = time.time(); acc = {}
        for bi, b in enumerate(tr):
            if args.max_batches and bi >= args.max_batches: break
            tot, L, S, _ = compute(model, b, dev, args, ystats)
            opt.zero_grad(set_to_none=True); tot.backward()
            if args.detach_concepts:      # separate norms: otherwise head gradients would rescale the concept-part gradients
                torch.nn.utils.clip_grad_norm_(model.concept_params(), 1.0); torch.nn.utils.clip_grad_norm_(model.conc_params(), 1.0)
            else:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            if ema is not None: ema.update(model)
            for k, v in L.items(): acc.setdefault(k, []).append(v.item())
        sched.step()
        emodel().seeds = model.seeds
        vm = evaluate(emodel(), va, dev, args, ystats)
        score = vm['R2'] if args.select == 'R2' else vm['R2'] + vm['img_r']['s4'] + 0.5 * vm['phase_bacc']
        msg = (f"ep {ep:3d} [{model.seeds}] " + ' '.join(f'{k}={np.mean(v):.3f}' for k, v in acc.items()) +
               f" | val R2={vm['R2']:.3f} " + (f"rdR2={vm['R2_reader']:.3f} " if 'R2_reader' in vm else '') + f"seedR/P={vm['seed_recall']:.2f}/{vm['seed_precision']:.2f} n={vm['n_seeds']:.0f} iou={vm['drop_iou']:.3f} r4={vm['img_r']['s4']:.3f} r0={vm['img_r']['s0']:.3f} "
               f"cr={vm['crystal_r_grown']:.3f}/{vm['crystal_r_disk']:.3f}/{vm['crystal_r_core']:.3f} pur={vm['purity_grown']:.3f}/{vm['purity_disk']:.3f} bacc={vm['phase_bacc']:.3f} iou={vm['region_iou']} {time.time() - t0:.0f}s")
        if args.trainval:
            score = ep          # always keep the latest weights
        if score > best and ep > args.freeze_epochs:
            best = score; torch.save({'state_dict': emodel().state_dict(), 'epoch': ep, 'val': vm, 'args': {k: v for k, v in vars(args).items() if k not in ('phase_w', 'proto0')}, 'ystats': [x.cpu() for x in ystats]}, out / 'best.pt'); msg += ' *'
        log(msg)
    ck = torch.load(out / 'best.pt', map_location=dev, weights_only=False); model.load_state_dict(ck['state_dict'])
    model.seeds = args.seeds
    # validation predictions of the selected checkpoint, evaluated exactly like the test set (same seeds and TTA)
    vs = evaluate(model, va, dev, args, ystats, save=out / 'pred_val.npz', tta=bool(args.tta), examples=False)
    log(f"VAL (selected epoch {ck['epoch']}) R2={vs['R2']:.4f} R2_el={vs['R2_el']}")
    if args.skip_test:
        m = dict(skip_test=1, best_epoch=ck['epoch'], val=ck['val'], val_selected=vs)
        (out / 'metrics.json').write_text(json.dumps(m, indent=1))
        log('DONE (skip_test: no test set)'); return
    tm = evaluate(model, te, dev, args, ystats, save=out / 'pred_test.npz', tta=bool(args.tta), examples=bool(args.examples))
    tm['best_epoch'] = ck['epoch']; tm['val'] = ck['val']; tm['val_selected'] = vs; tm['skip_test'] = 0
    (out / 'metrics.json').write_text(json.dumps(tm, indent=1))
    log(f"TEST seedR/P={tm['seed_recall']:.3f}/{tm['seed_precision']:.3f} n={tm['n_seeds']:.0f} R2={tm['R2']:.4f} iou={tm['drop_iou']:.3f} img_r={tm['img_r']} crystal_r grown/core={tm['crystal_r_grown']:.3f}/{tm['crystal_r_core']:.3f} "
        f"purity grown/core={tm['purity_grown']:.3f}/{tm['purity_core']:.3f} phase_bacc={tm['phase_bacc']:.3f} region_iou={tm['region_iou']} R2_el={tm['R2_el']}")


if __name__ == '__main__':
    main()
