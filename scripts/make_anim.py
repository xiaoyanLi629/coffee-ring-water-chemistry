#!/usr/bin/env python
"""Animation of the whole pipeline on real test droplets (results/analysis/examples/<sid>.npz from e2e_infer_all.py).

For each droplet: PNG layers (results/analysis/anim/<sid>/) used by the HTML player, and an MP4 that walks through
SEM -> droplet -> element maps -> seeds -> region growth -> phases -> concentrations (results/analysis/anim/<sid>.mp4).
The growth frames show the final soft-competition regions revealed by distance from each seed (an illustration of the
2-round growth; the model's own intermediate round is not stored).
usage: make_anim.py [sid ...]   (default: every example)
"""
import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import cm
from scipy import ndimage as ndi

ROOT = Path(__file__).resolve().parents[1]
EX = ROOT / 'results/analysis/examples'; OUT = ROOT / 'results/analysis/anim'
EL = ['C', 'Ca', 'Cl', 'Mg', 'Na', 'O', 'S']
EL_CMAP = {'C': 'Greys', 'Ca': 'Reds', 'Cl': 'Greens', 'Mg': 'Purples', 'Na': 'Oranges', 'O': 'Blues', 'S': 'YlOrBr'}
PH = ['gypsum', 'halite', 'other']; PH_COL = np.array([[0.90, 0.25, 0.20], [0.20, 0.55, 0.90], [0.95, 0.80, 0.15]])
SALTS = ['NaHCO3', 'CaCl2', 'MgSO4']


def to_salts(y):
    c, ca, cl, mg, na, o, s = y
    return np.array([(c + na) / 2, (ca + (cl - 0.5) / 2) / 2, (s + mg - 0.25) / 2])


def save(path, img):
    cv2.imwrite(str(path), cv2.cvtColor((np.clip(img, 0, 1) * 255).astype(np.uint8), cv2.COLOR_RGB2BGR))


def element_rgb(x, el, mask):
    x = cv2.GaussianBlur(x.astype(np.float32), (0, 0), 2.0)
    hi = np.percentile(x[mask > 0], 99.5) if (mask > 0).any() else x.max()
    rgb = matplotlib.colormaps.get_cmap(EL_CMAP[el])(np.clip(x / max(hi, 1e-6), 0, 1))[..., :3]
    return np.where(mask[..., None] > 0, rgb, 1.0)


def layers(sid):
    z = np.load(EX / f'{sid}.npz'); d = OUT / sid; d.mkdir(parents=True, exist_ok=True)
    sem = z['sem'].astype(np.float32); g = np.repeat(sem[..., None], 3, -1)
    dp = z['dp'].astype(np.float32); drop = (dp > 0.5).astype(np.uint8); rmap = z['rmap'].astype(np.float32)
    save(d / 'sem.png', g)
    # droplet: tinted mask, contour, radial rings
    img = g * 0.65 + 0.35 * np.where(drop[..., None] > 0, np.array([0.15, 0.6, 0.55]), 0.0)
    for r in (0.5, 0.85):
        ring = (np.abs(rmap - r) < 0.006) & (drop > 0); img[ring] = [1, 1, 1]
    cnt, _ = cv2.findContours(drop, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE); u8 = (img * 255).astype(np.uint8).copy()
    cv2.drawContours(u8, cnt, -1, (20, 160, 140), 2); save(d / 'drop.png', u8 / 255.0)
    for i, el in enumerate(EL):
        save(d / f'map_pred_{el}.png', element_rgb(z['maps'][i], el, drop))
        save(d / f'map_true_{el}.png', element_rgb(z['eds'][i].astype(np.float32), el, z['drop_true']))
    # seeds
    inst = z['inst']; ids = np.unique(inst); ids = ids[ids > 0]
    cen = np.array(ndi.center_of_mass(np.ones_like(inst), inst, ids)) if len(ids) else np.zeros((0, 2))
    u8 = (g * 255).astype(np.uint8).copy()
    for y, x in cen: cv2.circle(u8, (int(x), int(y)), 2, (255, 210, 0), -1)
    save(d / 'seeds.png', u8 / 255.0)
    # growth frames: final regions revealed by distance from their seed centre
    grown = z['grown']; gph = z['gphase']
    rng = np.random.default_rng(0); col = rng.uniform(0.25, 1.0, (grown.max() + 1, 3)); col[0] = 0
    yy, xx = np.mgrid[:grown.shape[0], :grown.shape[1]]
    cy = np.zeros(grown.max() + 1); cx = np.zeros(grown.max() + 1)
    if len(ids):
        cy[ids] = cen[:, 0]; cx[ids] = cen[:, 1]
    dist = np.hypot(yy - cy[grown], xx - cx[grown])
    nf = 0
    for t in np.linspace(0, 10, 11):
        m = (grown > 0) & (dist <= t + 0.5)
        img = g * 0.55 + 0.45 * np.where(m[..., None], col[grown], 0.0); img[m] = 0.35 * g[m] + 0.65 * col[grown][m]
        save(d / f'grow_{nf:02d}.png', img); nf += 1
    m = gph >= 0; img = g.copy(); img[m] = 0.3 * g[m] + 0.7 * PH_COL[gph[m]]
    save(d / 'phase.png', img)
    pred, true = to_salts(z['conc_ens']), to_salts(z['target'])
    frac = [float(((gph == k) & (drop > 0)).sum() / max(drop.sum(), 1)) for k in range(3)]
    info = dict(sid=sid, kind=str(z['kind']), fold=int(z['fold']), n_seeds=int(len(ids)), n_grow_frames=nf, elements=EL, salts=SALTS,
                salt_pred=pred.round(3).tolist(), salt_true=true.round(3).tolist(), el_pred=np.round(z['conc_ens'], 3).tolist(),
                el_true=np.round(z['target'], 3).tolist(), phase_frac=frac, phases=PH)
    (d / 'info.json').write_text(json.dumps(info, indent=1))
    return z, info


def video(sid, z, info):
    """Fixed 3-panel canvas (13.5 x 5 in, 1350x500 px) for every frame; crystal steps add a zoomed crop."""
    d = OUT / sid; fr = d / 'frames'; fr.mkdir(exist_ok=True); n = 0
    W = 112; dens = ndi.uniform_filter((z['grown'] > 0).astype(np.float32), W)
    dens[:W // 2] = dens[-W // 2:] = 0; dens[:, :W // 2] = dens[:, -W // 2:] = 0
    cy, cx = np.unravel_index(dens.argmax(), dens.shape); y0, x0 = cy - W // 2, cx - W // 2
    def frame(panels, caption, hold=12, bars=None):
        """panels: list of (png name, title, zoom?) up to 3; bars replaces the last panel."""
        nonlocal n
        fig, ax = plt.subplots(1, 3, figsize=(13.5, 5), dpi=100)
        for a in ax: a.axis('off')
        for a, (im, t, zoom) in zip(ax, panels):
            img = plt.imread(d / im)
            if zoom:
                img = img[y0:y0 + W, x0:x0 + W]; t += ' (zoom)'
            a.imshow(img, interpolation='nearest' if zoom else 'antialiased'); a.set_title(t, fontsize=12)
        if bars is not None:
            a = ax[2]; a.axis('on'); x = np.arange(3)
            a.bar(x - 0.2, info['salt_true'], 0.4, label='true', color='#9aa5ab'); a.bar(x + 0.2, bars, 0.4, label='predicted', color='#0e7c74')
            a.set_xticks(x); a.set_xticklabels(['NaHCO$_3$', 'CaCl$_2$', 'MgSO$_4$']); a.set_ylim(0, 2.4); a.set_ylabel('mM'); a.legend(fontsize=9, frameon=False)
            a.set_title('Step 4 concentration', fontsize=12); a.spines[['top', 'right']].set_visible(False)
        fig.suptitle(caption, fontsize=14); fig.subplots_adjust(left=0.03, right=0.97, top=0.82, bottom=0.08, wspace=0.12)
        p = fr / f'{n:04d}.png'; fig.savefig(p); plt.close(fig)
        for _ in range(hold - 1):
            n += 1; (fr / f'{n:04d}.png').write_bytes(p.read_bytes())
        n += 1
    sem_box = (np.repeat(z['sem'].astype(np.float32)[..., None], 3, -1) * 255).astype(np.uint8).copy()
    cv2.rectangle(sem_box, (x0, y0), (x0 + W, y0 + W), (255, 200, 0), 3); save(d / 'sem_box.png', sem_box / 255.0)
    frame([('sem.png', 'Input: SEM image', False)], 'Input: SEM image of a dried droplet (test set, never seen in training)', 24)
    frame([('sem.png', 'SEM', False), ('drop.png', 'Step 1: droplet + radial zones', False)], 'Step 1: droplet mask and radial coordinate', 24)
    for el in ['Ca', 'S', 'Cl', 'Na', 'Mg']:
        frame([('drop.png', 'Step 1 droplet', False), (f'map_pred_{el}.png', f'Step 2: predicted {el}', False), (f'map_true_{el}.png', f'EDS {el} (reference)', False)],
              f'Step 2: element map {el}, predicted from SEM vs measured EDS', 20)
    frame([('sem_box.png', 'SEM (box = zoom area)', False), ('seeds.png', f'Step 3a: seeds (n={info["n_seeds"]})', False), ('seeds.png', 'Step 3a: seeds', True)],
          'Step 3a: crystal seeds predicted from SEM', 24)
    for k in range(info['n_grow_frames']):
        frame([('sem_box.png', 'SEM (box = zoom area)', False), ('seeds.png', 'Step 3a: seeds', True), (f'grow_{k:02d}.png', 'Step 3b: region growth', True)],
              'Step 3b: crystal regions grow from the seeds', 5)
    frame([('grow_10.png', 'Step 3b: regions', True), ('phase.png', 'Step 3c: phase', True), ('phase.png', 'Step 3c: phase (whole droplet)', False)],
          'Step 3c: phase of every crystal (red gypsum, blue halite, yellow other)', 30)
    for t in np.linspace(0, 1, 15):
        frame([('drop.png', 'Step 1-2 concepts', False), ('phase.png', 'Step 3 crystals', False)], 'Step 4: concentrations from element maps, crystals and SEM features', 2,
              bars=np.array(info['salt_pred']) * t)
    frame([('drop.png', 'Step 1-2 concepts', False), ('phase.png', 'Step 3 crystals', False)], 'Step 4: predicted (teal) vs true (grey) salt concentrations', 48,
          bars=np.array(info['salt_pred']))
    subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-framerate', '12', '-i', str(fr / '%04d.png'), '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '20',
                    str(OUT / f'{sid}.mp4')], check=True)
    for p in fr.glob('*.png'): p.unlink()
    fr.rmdir()


def main():
    sids = sys.argv[1:] or sorted(p.stem for p in EX.glob('*.npz'))   # droplets named on the command line always get a video
    old = json.loads((OUT / 'index.json').read_text()) if (OUT / 'index.json').exists() else []
    index = {i.get('sid', str(n)): i for n, i in enumerate(old)}
    for sid in sids:
        z, info = layers(sid); index[info.get('sid', sid)] = info
        if sys.argv[1:] or (info['kind'] in ('good', 'typical') and info['fold'] in (0, 3)):
            video(sid, z, info)
        print(sid, info['kind'], 'ok', flush=True)
    (OUT / 'index.json').write_text(json.dumps(list(index.values()), indent=1))


if __name__ == '__main__':
    main()
