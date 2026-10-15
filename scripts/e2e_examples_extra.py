#!/usr/bin/env python
"""Variant of e2e_infer_all.py for figures: full spatial outputs of the droplets listed in $WANT (comma-separated sample ids),
each from the model of the fold in which it is a test droplet, saved to results/analysis/examples_extra/<sample_id>.npz.
No per-droplet table is written.

Original docstring: Run one end-to-end model per fold on its test droplets and keep what the analyses need.

Per droplet (results/analysis/infer_<run>.npz):
  conc (normal), conc_true_maps (element maps replaced by the smoothed registered EDS maps),
  conc_swap_maps (maps of another test droplet), conc_true_MgS (only Mg and S channels replaced),
  phase area fractions inside the droplet, number of seeds, area-weighted radial position of each phase,
  radial profiles (10 bins) of predicted and true element maps, droplet area.
Full spatial outputs of a few droplets (lowest / median / highest ensemble error per fold) go to
results/analysis/examples/<sample_id>.npz for figures and the animation.
usage: e2e_infer_all.py [RUN=e2e_v10]
"""
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

os.environ.setdefault('HF_HUB_OFFLINE', '1')
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src')); sys.path.insert(0, str(ROOT / 'scripts'))
from data.splits import load_split  # noqa
from e2e.data import E2EDataset, collate  # noqa
from e2e.model import E2EModel  # noqa
from torch.utils.data import DataLoader

RUN = sys.argv[1] if len(sys.argv) > 1 else 'e2e_v10'
ENS = ['e2e_v10', 'e2e_v10_s1', 'e2e_v10_s2', 'e2e_v10tv', 'e2e_v10tv_s1', 'e2e_v10tv_s2', 'e2e_v10tv_s3']
OUT = ROOT / 'results/analysis'; (OUT / 'examples_extra').mkdir(parents=True, exist_ok=True)
WANT = [s for s in os.environ.get('WANT', '').split(',') if s]
MEAN = np.array([0.485, 0.456, 0.406])[:, None, None]; STD = np.array([0.229, 0.224, 0.225])[:, None, None]
NB = 10


def load_model(f, dev):
    ck = torch.load(ROOT / 'results/cv5' / RUN / f'fold{f}' / 'best.pt', map_location='cpu', weights_only=False)
    a = ck['args']
    ph = json.loads((ROOT / 'results/crystal_phases_v2.json').read_text())
    proto = np.log(np.array(ph['centroids_enrichment'], np.float32))
    m = E2EModel(proto, R=a['R'], iters=a['iters'], emb=a['emb'], use_crystals=not a['no_crystals'], seeds='pred', seed_thr=a['seed_thr'],
                 head_dropout=a['head_dropout'], sem_branch=bool(a['sem_branch']), map_stats=bool(a['map_stats']), phase_feat=bool(a['phase_feat']),
                 conc_mode=a.get('conc_mode', 'el'), no_radial=bool(a.get('no_radial', 0)), fixed_disk=a.get('fixed_disk', 0.0), pretrained=False)
    m.load_state_dict(ck['state_dict'], strict=False); m.eval().to(dev)
    ys = [torch.as_tensor(x).to(dev) for x in ck['ystats']]
    return m, a, ys


def ens_err():
    """ensemble |error| (mean over 7 standardised elements) per droplet, to pick examples."""
    E = {}
    for f in range(5):
        P = []
        for r in ENS:
            z = np.load(ROOT / 'results/cv5' / r / f'fold{f}' / 'pred_test.npz'); o = np.argsort(z['sample_ids'])
            P.append(z['pred'][o]); ids = z['sample_ids'][o]; Y = z['target'][o]
        P = np.mean(P, 0); e = (np.abs(P - Y) / Y.std(0)).mean(1)
        E[f] = dict(zip(ids, e)); E[f]['_pred'] = dict(zip(ids, P))
    return E


def blur(x, s=2.0):
    return np.stack([cv2.GaussianBlur(c.astype(np.float32), (0, 0), s) for c in x])


@torch.no_grad()
def main():
    dev = os.environ.get('DEV', 'cuda'); E = ens_err(); rec = {k: [] for k in ['sample_id', 'fold', 'conc', 'conc_true_maps', 'conc_swap_maps', 'conc_true_MgS', 'target',
                                                     'phase_frac', 'n_seeds', 'phase_r', 'prof_pred', 'prof_true', 'drop_area', 'att_phase']}
    for f in range(5):
        m, a, ys = load_model(f, dev)
        _, _, te = load_split(str(ROOT / 'data/splits/cv5_seed2026.json'), f)
        ds = E2EDataset(str(ROOT / 'data'), te, False, str(ROOT / 'data/derived/eds_registration.json'), drop_key=a['drop_key'])
        dl = DataLoader(ds, batch_size=int(os.environ.get('BS', 8)), shuffle=False, num_workers=4, collate_fn=collate)
        errs = {k: v for k, v in E[f].items() if not k.startswith('_')}
        shp = json.loads((ROOT / 'results/analysis/droplet_shape.json').read_text()) if (ROOT / 'results/analysis/droplet_shape.json').exists() else {}
        rnd = {k: v for k, v in errs.items() if shp.get(k, {}).get('round', True)}      # show round droplets only (user request)
        if len(rnd) >= 3: errs = rnd
        order = sorted(errs, key=errs.get)
        want = {s: 'extra' for s in WANT if s in errs or s in E[f]}
        if not want: continue
        for b in dl:
            sem, inst = b['sem'].to(dev), b['inst'].to(dev)
            with torch.autocast(dev if dev != 'cpu' else 'cpu', dtype=torch.bfloat16, enabled=dev != 'cpu'):
                feats = m.unet.encoder(sem); dec = m.unet.decoder(feats)
                maps = torch.sigmoid(m.unet.segmentation_head(dec)).float(); aux = m.aux(dec).float()
            deep, decf = feats[-1].float(), dec.float() if m.phase_feat else None
            run = lambda mp: m._rest(mp, aux, deep, sem, inst, decf)
            out = run(maps)
            eds = torch.from_numpy(blur(b['eds'].numpy().reshape(-1, *b['eds'].shape[-2:])).reshape(b['eds'].shape)).to(dev).clamp(0, 1)
            o_true = run(eds)
            o_swap = run(maps.roll(1, 0))
            mg = maps.clone(); mg[:, [3, 6]] = eds[:, [3, 6]]; o_mgs = run(mg)
            un = lambda o: (o['conc'].float() * ys[1] + ys[0]).cpu().numpy()
            C, Ct, Cs, Cm = un(out), un(o_true), un(o_swap), un(o_mgs)
            dp = out['dp'].float(); rmap = out['rmap'].float(); inside = (dp > 0.5).float()
            for i, sid in enumerate(b['sample_id']):
                c = out['crystals'][i]; area = inside[i].sum().clamp(min=1)
                pm = out['phase_maps'][i].float()
                frac = ((pm * inside[i]).sum((1, 2)) / area).cpu().numpy()
                pr = ((pm * inside[i] * rmap[i]).sum((1, 2)) / (pm * inside[i]).sum((1, 2)).clamp(min=1e-6)).cpu().numpy()
                bins = (rmap[i].clamp(0, 0.999) * NB).long()
                def prof(x):
                    w = inside[i].flatten(); bi = bins.flatten()
                    s = torch.zeros(7, NB, device=dev).index_add(1, bi, x.flatten(1) * w); n = torch.zeros(NB, device=dev).index_add(0, bi, w)
                    return (s / n.clamp(min=1)).cpu().numpy()
                att_ph = np.full(3, np.nan)
                if c is not None and 'att' in c:
                    att_ph = (c['att'][:, None] * c['pi']).sum(0).float().cpu().numpy()
                for k, v in [('sample_id', sid), ('fold', f), ('conc', C[i]), ('conc_true_maps', Ct[i]), ('conc_swap_maps', Cs[i]), ('conc_true_MgS', Cm[i]),
                             ('target', b['conc'][i].numpy()), ('phase_frac', frac), ('n_seeds', 0 if c is None else int(c['ids'].numel())), ('phase_r', pr),
                             ('prof_pred', prof(out['maps'][i].float())), ('prof_true', prof(eds[i])), ('drop_area', float(area)), ('att_phase', att_ph)]:
                    rec[k].append(v)
                if sid in want:
                    H, W = maps.shape[-2:]; gl = torch.zeros(H * W, device=dev); gph = -torch.ones(H * W, device=dev)
                    if c is not None:
                        best = torch.zeros_like(gl).scatter_reduce(0, c['flat'].reshape(-1), c['A'].reshape(-1), 'amax')
                        win = (c['A'] >= best[c['flat']]) & (c['A'] > c['film_p'].view(-1)[c['flat']])
                        kk = torch.arange(1, c['A'].shape[0] + 1, device=dev)[:, None].expand_as(c['A'])
                        gl[c['flat'][win]] = kk[win].float(); gph[c['flat'][win]] = c['pi'].argmax(-1)[:, None].expand_as(c['A'])[win].float()
                    np.savez_compressed(OUT / 'examples_extra' / f'{sid}.npz', kind=want[sid], fold=f,
                                        sem=(b['sem'][i].numpy() * STD + MEAN).clip(0, 1).transpose(1, 2, 0).mean(-1).astype(np.float32),
                                        eds=b['eds'][i].numpy().astype(np.float16), maps=out['maps'][i].float().cpu().numpy().astype(np.float16),
                                        dp=dp[i].cpu().numpy().astype(np.float16), rmap=rmap[i].cpu().numpy().astype(np.float16),
                                        drop_true=b['drop'][i].numpy().astype(np.uint8),
                                        seedp=torch.sigmoid(out['seed_logit'][i].float()).cpu().numpy().astype(np.float16),
                                        inst=out['inst'][i].cpu().numpy().astype(np.int32), grown=gl.view(H, W).cpu().numpy().astype(np.int32),
                                        gphase=gph.view(H, W).cpu().numpy().astype(np.int8), salt=b['salt'][i].numpy().astype(np.float16),
                                        conc_single=C[i], conc_ens=E[f]['_pred'][sid], target=b['conc'][i].numpy(),
                                        pi=(c['pi'].float().cpu().numpy() if c is not None else np.zeros((0, 3))),
                                        att=(c['att'].float().cpu().numpy() if c is not None and 'att' in c else np.zeros(0)))
        print(f'fold {f} done', flush=True)
    print('saved', sorted(p.name for p in (OUT / 'examples_extra').glob('*.npz')))


if __name__ == '__main__':
    main()
