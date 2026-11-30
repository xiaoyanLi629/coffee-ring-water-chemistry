#!/usr/bin/env python
"""Revised image figures: fig_data, fig_intro, fig_zoom, fig_gallery_steps (adapted copies of make_figures_extra.py and
make_figures.py of the first submission; same style, revision runs and revision targets).

Inputs   img_data/selection.json, img_data/droplets/<sid>.npz (img_select.py, img_infer.py);
         results/rev_extra/main_recipe_s*/fold*/identity.npz (all 625 droplets, as manuscript_numbers.py reads them),
         results/rev_eval_extra/crystal_strata.json, results/cv5/main_recipe_s*/fold*/pred_test.npz,
         droplet_mask/e2e_targets_v2, data/ (SEM and registered EDS)
Outputs  revision/manuscript_rev/figures/fig_{data,intro,zoom,gallery_steps}.{pdf,png};
         every plotted number in img_data/plotted_<figure>.json (compared with the result files by img_check.py)

usage    python img_figs.py [data intro zoom gallery] [--intro SID --intro-name NAME]
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Patch, Rectangle, Circle
from matplotlib.lines import Line2D
from scipy import ndimage as ndi

import img_common as C
from img_common import RC, MM, EL, SALTS, SK, LEVELS, PH, PH_COL, EL_DARK, C_OURS, C_TRAIN, C_SALT, C_EDS, GREY, TEAL

sys.path.insert(0, str(C.WORK / 'src'))
LEVEL_CM = matplotlib.colormaps.get_cmap('viridis')
N_BOOT = 1000


def dump(name, obj):
    C.DATA.mkdir(parents=True, exist_ok=True)
    (C.DATA / f'plotted_{name}.json').write_text(json.dumps(obj, indent=1, default=lambda x: x.tolist() if hasattr(x, 'tolist') else str(x)))


def selection():
    return json.loads((C.DATA / 'selection.json').read_text())


# ----------------------------------------------------------------------------------------------------------------- data figure
def raw_droplet(sid):
    """model input SEM resized to the 448 frame (grey 0-1), registered EDS on 448 (7,448,448), droplet and hot-spot targets."""
    from data.dataset import CoffeeRingDataset
    ds = CoffeeRingDataset(str(C.WORK / 'data'), [C.key_of(sid)], (448, 448), augment=False,
                           eds_align=str(C.WORK / 'data/derived/eds_registration.json'))
    assert len(ds.samples) == 1 and ds[0]['sample_id'] == sid
    sem, eds = ds._load_resized(ds.samples[0])
    drop, salt = C.targets(sid)
    return sem.astype(np.float32).mean(-1) / 255.0, np.clip(eds, 0, 1).astype(np.float32).transpose(2, 0, 1), drop, salt


def mg_denoise(x, drop):
    """Mg tile of panel b: Gaussian sigma 2, off-droplet median shown as black (mode 'J' of the first submission)."""
    u = x / np.percentile(x, 99.9)
    y = cv2.GaussianBlur(u, (0, 0), 2).astype(np.float32)
    lo = float(np.median(y[~ndi.binary_dilation(drop > 0, iterations=15)]))
    v = np.clip((y - lo) / max(np.percentile(y[drop > 0], 99.5) - lo, 1e-6), 0, 1) ** 0.8
    return v[..., None] * np.array(matplotlib.colors.to_rgb(EL_DARK['Mg']))


def fig_data():
    sel = selection(); meta = {r['sid']: r for r in C.samples()}
    grid = sel['data_grid']; feat = sel['data_feature']
    nr, nca, ncb = 3, 5, 3
    W_in = 180 * MM; gap, lab, mid, top, bot = 0.035, 0.30, 0.26, 0.30, 0.03
    cell = (W_in - lab - mid - 0.02 - (nca - 1 + ncb - 1) * gap) / (nca + ncb)
    H_in = top + nr * cell + (nr - 1) * gap + bot
    rec = dict(grid=grid, feature=feat, tiles=[])
    with plt.rc_context(RC):
        fig = plt.figure(figsize=(W_in, H_in))
        wa = nca * cell + (nca - 1) * gap; wb = ncb * cell + (ncb - 1) * gap
        x0b = lab + wa + mid
        ga = fig.add_gridspec(nr, nca, left=lab / W_in, right=(lab + wa) / W_in, top=1 - top / H_in, bottom=bot / H_in, wspace=gap / cell, hspace=gap / cell)
        gb = fig.add_gridspec(nr, ncb, left=x0b / W_in, right=(x0b + wb) / W_in, top=1 - top / H_in, bottom=bot / H_in, wspace=gap / cell, hspace=gap / cell)
        for i in range(3):
            for j, sid in enumerate(grid[i]):
                sem, _, drop, _ = raw_droplet(sid); y0, y1, x0, x1 = C.square_box(drop)
                a = fig.add_subplot(ga[i, j]); a.imshow(sem[y0:y1, x0:x1], cmap='gray', vmin=0, vmax=1, interpolation='lanczos'); C.off(a)
                lv = LEVELS[i][j]; r = meta[sid]
                a.text(0.04, 0.96, f'{lv:g} mM', transform=a.transAxes, fontsize=5.6, color='white', va='top', ha='left',
                       bbox=dict(boxstyle='round,pad=0.15', fc=C_SALT[i], ec='none', alpha=0.9))
                a.text(0.97, 0.03, r['sem_signal'], transform=a.transAxes, fontsize=4.6, color='white', va='bottom', ha='right',
                       bbox=dict(boxstyle='round,pad=0.12', fc='black', ec='none', alpha=0.6))
                if j == 0:
                    a.set_ylabel(SALTS[i] + ('$^{\\dagger}$' if i == 0 else ''), fontsize=6.8, labelpad=3, color=C_SALT[i], fontweight='bold')
                    for sp in a.spines.values(): sp.set_visible(False)
                rec['tiles'].append(dict(sid=sid, level=lv, salt=SK[i], recipe=list(r['salts']), detector=r['sem_signal'], date=r['sem_date'], mag=r['sem_mag']))
        sem, eds, drop, salt = raw_droplet(feat); y0, y1, x0, x1 = C.square_box(drop); cr = lambda im: im[y0:y1, x0:x1]
        tiles = [('SEM', np.repeat(sem[..., None], 3, -1))] + [(e, C.eds_dark(eds[k], e, ref_mask=drop)) for k, e in enumerate(EL)] + \
                [('hot spots', np.clip(salt, 0, 1)[..., None] * (drop[..., None] > 0) * np.array([1.0, 0.25, 0.75]))]
        tiles = [(n_, mg_denoise(eds[3], drop) if n_ == 'Mg' else im_) for n_, im_ in tiles]
        for n, (name, im) in enumerate(tiles):
            a = fig.add_subplot(gb[n // 3, n % 3]); a.imshow(np.clip(cr(im), 0, 1), interpolation='lanczos'); C.off(a); C.frame(a, '#444444', 0.4)
            col = EL_DARK[name] if name in EL else ('white' if name == 'SEM' else '#FF66C4')
            a.text(0.04, 0.96, 'EDS hot spots' if name == 'hot spots' else name, transform=a.transAxes, fontsize=5.8 if name in EL else 5.4,
                   va='top', ha='left', color=col, fontweight='bold' if name in EL else 'normal',
                   bbox=dict(boxstyle='round,pad=0.12', fc='black', ec='none', alpha=0.6))
        f_ = meta[feat]['salts']
        fig.text(lab / W_in, 1 - 0.07 / H_in, 'One salt varied, the other two at 1 mM (roundest replicate)', fontsize=6.5, va='top')
        fig.text(x0b / W_in, 1 - 0.07 / H_in, f"Registered EDS maps of one droplet ({f_[0]:g} / {f_[1]:g} / {f_[2]:g} mM)", fontsize=6.5, va='top')
        C.panel(fig, 0.02 / W_in, 1 - 0.04 / H_in, 'a'); C.panel(fig, (x0b - 0.2) / W_in, 1 - 0.04 / H_in, 'b')
        C.save(fig, 'fig_data')
    # numbers behind the Mg sentence of the caption (grey levels of the exported, per-image stretched Mg map)
    mg = eds[3]; out_bg = ~ndi.binary_dilation(drop > 0, iterations=15); inside = drop > 0
    rec['feature_recipe'] = list(f_); rec['feature_meta'] = {k: meta[feat][k] for k in ('sem_signal', 'sem_date', 'sem_mag')}
    rec['mg_inside_mean_over_outside_median'] = float(mg[inside].mean() / np.median(mg[out_bg]))
    rec['mg_inside_mean_over_outside_mean'] = float(mg[inside].mean() / mg[out_bg].mean())
    rec['mg_inside_median_over_outside_median'] = float(np.median(mg[inside]) / np.median(mg[out_bg]))
    dump('data', rec)


# ----------------------------------------------------------------------------------------------------------------- windows
def best_window(score, W, valid=None):
    d = ndi.uniform_filter(score.astype(np.float32), W); h = W // 2
    d[:h] = d[-h:] = 0; d[:, :h] = d[:, -h:] = 0
    if valid is not None: d[~valid] = 0
    cy, cx = np.unravel_index(d.argmax(), d.shape); return int(cy - h), int(cx - h), float(d.max())


def crystal_crop(z, dt, Wc):
    """window with the most grown crystal regions, away from the droplet edge and from oversized regions (by_count=True
    branch of make_figures_extra.crystal_crop)."""
    argm = z['argm']; ids = np.unique(argm); ids = ids[ids > 0]; pts = np.zeros(argm.shape, np.float32)
    for cy, cx in ndi.center_of_mass(np.ones_like(argm), argm, ids): pts[int(cy), int(cx)] = 1
    dens = ndi.uniform_filter(pts, Wc)
    dens[~ndi.binary_erosion(dt > 0, iterations=int(Wc * 0.45))] = 0
    big = np.isin(argm, np.where(np.bincount(argm.ravel()) > 0.05 * Wc * Wc)[0][1:])
    dens[ndi.binary_dilation(big, iterations=Wc // 2)] = 0
    cy, cx = np.unravel_index(dens.argmax(), dens.shape); return int(cy - Wc // 2), int(cx - Wc // 2)


# ----------------------------------------------------------------------------------------------------------------- intro figure
INTRO_SID = 'T4_S16_1_rep'                 # img_select.py: round, ensemble error in the best quarter of its fold, dark ring band and
                                           # interior crystal field (by eye); the first-submission droplet T3_S21_2 is no longer well predicted
INTRO_CROP = {'T3_S21_2_rep': (176, 216),  # first-submission window (88, 108 on 448)
              'T4_S16_1_rep': (545, 360)}  # by eye, as in the first submission: rim edge, dark ring band and interior crystal field


def reference_phase(z, fold):
    """phase label of every EDS reference instance (nearest centroid of the fold's training droplets, mean log-enrichment
    of the registered EDS blurred with sigma 1 px at 448; >= 5 px at 448), as in training but on the whole instance."""
    import torch
    from common.smooth import gblur
    ph = json.loads((C.WORK / f'cache/phases/recipe_fold{fold}.json').read_text())
    proto = np.log(np.array(ph['centroids_enrichment'], np.float32))
    eds = torch.from_numpy(z['eds896'].astype(np.float32)); dt = torch.from_numpy(C.to_size(z['drop448'], 896).astype(np.float32))
    dmean = (eds * dt[None]).sum((1, 2)) / dt.sum()
    ct = ((gblur(eds[None], 2.0)[0] + 1e-3) / (dmean[:, None, None] + 1e-3)).log().numpy()
    ref = z['ref896']; ids = np.unique(ref); ids = ids[ids > 0]
    comp = np.stack([ndi.mean(ct[c], ref, ids) for c in range(7)], 1)
    lab = ((comp[:, None] - proto[None]) ** 2).sum(-1).argmin(1)
    area = np.bincount(ref.ravel())[ids]; lab[area < 20] = -1
    out = -np.ones(ref.shape, np.int64); lut = -np.ones(int(ref.max()) + 1, np.int64); lut[ids] = lab; out[ref > 0] = lut[ref[ref > 0]]
    return out, dict(n_instances=int(len(ids)), n_labelled=int((lab >= 0).sum()), per_phase=[int((lab == k).sum()) for k in range(3)])


def fig_intro(sid=INTRO_SID, name='fig_intro'):
    z = C.droplet(sid); L = C.layers(z); g = L['sem']; fold = int(z['fold'])
    dt = L['dt']; dp = L['dp']
    mm = (dp > 0) | (dt > 0); by0, by1, bx0, bx1 = C.square_box(mm.astype(np.uint8), 0.55); full = C.crop_fn(by0, by1, bx0, bx1)
    Wc = 192
    y0c, x0c = INTRO_CROP[sid] if sid in INTRO_CROP else crystal_crop(z, dt, Wc)
    crop = C.crop_fn(y0c, y0c + Wc, x0c, x0c + Wc)
    d1 = (L['drop'] * 255).astype(np.uint8).copy(); rr = z['rmap'].astype(np.float32)
    for lv in (0.5, 0.85):
        cnt, _ = cv2.findContours(((rr < lv) & (dp > 0)).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE); cv2.drawContours(d1, cnt, -1, (255, 255, 255), 2)
    cy, cx = ndi.center_of_mass(dp); cv2.circle(d1, (int(cx), int(cy)), 6, (255, 255, 255), -1)
    ref_inst = z['ref896']; rng = np.random.default_rng(1)
    col = rng.uniform(0.3, 1, (int(ref_inst.max()) + 1, 3)); ref_reg = 0.6 * g; m_ = ref_inst > 0; ref_reg[m_] = col[ref_inst[m_]]
    ph_t, ph_info = reference_phase(z, fold)
    ref_ph = 0.6 * g; m_ = ph_t >= 0; ref_ph[m_] = PH_COL[ph_t[m_]]
    drop_ref = np.where(dt[..., None] > 0, np.array([0.15, 0.6, 0.55]) * 0.55 + 0.45 * g, g)
    sem_box = (g * 255).astype(np.uint8).copy(); cv2.rectangle(sem_box, (x0c, y0c), (x0c + Wc, y0c + Wc), (255, 200, 0), 6)
    salt896 = np.repeat(np.repeat(z['salt448'], 2, 0), 2, 1)
    salt_im = np.clip(salt896, 0, 1)[..., None] * (dt[..., None] > 0) * np.array([1.0, 0.25, 0.75])
    dp224 = C.to_size(dp, 224); maps = z['maps224'].astype(np.float32)
    eds448 = z['eds448'].astype(np.float32); dt448 = z['drop448']
    full224 = lambda im: full(im)
    W_in, H_in = 180 * MM, 2.42
    with plt.rc_context(RC):
        fig = plt.figure(figsize=(W_in, H_in)); fx = lambda x: x / W_in; fy = lambda y: y / H_in
        ov = fig.add_axes([0, 0, 1, 1]); ov.set_xlim(0, W_in); ov.set_ylim(0, H_in); ov.axis('off')
        def img(x, y, w, im, border=None, lw=0.6, ls='-', z_=1):
            a = fig.add_axes([fx(x), fy(y), fx(w), fy(w)], zorder=z_); a.imshow(np.clip(im, 0, 1), interpolation='lanczos'); C.off(a)
            if border: C.frame(a, border, lw, ls)
            return a
        def arrow(x0, y0, x1, y1, color='#444444', ls='-', lw=0.9, ms=7):
            ov.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle='-|>', mutation_scale=ms, color=color, lw=lw, ls=ls, shrinkA=0, shrinkB=0))
        def fan(x, y, w, ims, labels=None):
            k = len(ims); s = w * 0.62; dx = (w - s) / (k - 1)
            for i, im in enumerate(ims):
                a = img(x + i * dx, y + (k - 1 - i) * dx, s, im, border='#888888', lw=0.4, z_=2 + i)
                if labels: a.text(0.05, 0.93, labels[i], transform=a.transAxes, fontsize=4.6, color=EL_DARK[labels[i]], va='top', fontweight='bold')
        yH = 2.2
        def head(x, t, color='#222222', sub=None):
            ov.text(x, yH, t, ha='center', va='bottom', fontsize=6.8, fontweight='bold', color=color)
            if sub: ov.text(x, yH - 0.02, sub, ha='center', va='top', fontsize=5.5, color='#666666')
        # ---- column 1: sample preparation (schematic, unchanged apart from the concentration ranges)
        rng1 = np.random.default_rng(3)
        vx, vw, vy, vh = 0.08, 0.40, 1.32, 0.56
        water = Rectangle((vx, vy), vw, vh * 0.74, fc='#CFE6F5', ec='none', zorder=2); ov.add_patch(water)
        body = FancyBboxPatch((vx, vy), vw, vh, boxstyle='round,pad=0,rounding_size=0.07', fc='#F7FBFE', ec='#4F7FA8', lw=1.0, zorder=1)
        ov.add_patch(body); water.set_clip_path(body)
        ov.add_patch(FancyBboxPatch((vx, vy), vw, vh, boxstyle='round,pad=0,rounding_size=0.07', fc='none', ec='#4F7FA8', lw=1.0, zorder=4))
        xm = np.linspace(vx, vx + vw, 50); ov.plot(xm, vy + vh * 0.74 + 0.02 * ((xm - vx - vw / 2) / (vw / 2)) ** 4, color='#4F7FA8', lw=0.6, zorder=3)
        ov.plot([vx + 0.04] * 2, [vy + 0.1, vy + vh - 0.06], color='white', lw=1.6, alpha=0.9, solid_capstyle='round', zorder=3)
        ov.add_patch(FancyBboxPatch((vx + 0.04, vy + vh), vw - 0.08, 0.09, boxstyle='round,pad=0,rounding_size=0.015', fc='#3F4A57', ec='none', zorder=4))
        for k in range(7): ov.plot([vx + 0.07 + k * (vw - 0.14) / 6] * 2, [vy + vh + 0.015, vy + vh + 0.075], color='#6B7785', lw=0.5, zorder=5)
        ions = [(0, 1, 6), (0, 0, 6), (1, 1, 4), (1, 0, 8), (2, 1, 4), (2, 0, 4)]
        for si, cat, n in ions:
            for _ in range(n):
                ov.add_patch(Circle((vx + 0.07 + rng1.uniform(0, vw - 0.14), vy + 0.07 + rng1.uniform(0, vh * 0.74 - 0.13)), 0.018,
                                    fc=C_SALT[si] if cat else 'white', ec=C_SALT[si], lw=0.6, zorder=3))
        for k, (nm, ion) in enumerate(zip(SALTS, ['Na$^+$ + HCO$_3^-$', 'Ca$^{2+}$ + 2 Cl$^-$', 'Mg$^{2+}$ + SO$_4^{2-}$'])):
            yy = 1.94 - k * 0.175
            ov.text(vx + vw + 0.07, yy, nm, ha='left', va='center', fontsize=6.0, color=C_SALT[k], fontweight='bold')
            ov.text(vx + vw + 0.07, yy - 0.08, ion, ha='left', va='center', fontsize=4.6, color='#555555')
        ov.text(vx + vw + 0.07, 1.43, '0.25–2 mM (CaCl$_2$\n0.5–2), MgCl$_2$ 0.25', ha='left', va='top', fontsize=4.6, color='#333333', linespacing=1.0)
        head(0.6, 'Water sample', sub='3 salts, 125 recipes')
        x2, R, base, hd = 0.6, 0.5, 0.44, 0.36
        Rs = (R ** 2 + hd ** 2) / (2 * hd); cyc = base + hd - Rs
        xx_ = np.linspace(-R, R, 200); yy_ = cyc + np.sqrt(Rs ** 2 - xx_ ** 2)
        ov.add_patch(Rectangle((x2 - R - 0.1, base - 0.075), 2 * R + 0.2, 0.075, fc='#B9BFC6', ec='#8C949C', lw=0.5, hatch='//////', zorder=1))
        ov.text(x2 + R + 0.09, base - 0.0375, 'Al', ha='right', va='center', fontsize=4.6, color='#333333', zorder=6,
                bbox=dict(boxstyle='round,pad=0.08', fc='#B9BFC6', ec='none'))
        ov.fill_between(x2 + xx_, base, yy_, color='#D3E9F7', ec='#4F7FA8', lw=1.0, zorder=2)
        ov.fill_between(x2 + xx_, base, base + (yy_ - base) * 0.35, color='#BCDDF2', lw=0, zorder=2)
        for _ in range(26):
            u = rng1.uniform(-0.85, 0.85); h = cyc + np.sqrt(Rs ** 2 - (u * R) ** 2) - base
            ov.add_patch(Circle((x2 + u * R, base + rng1.uniform(0.04, 0.8) * h), 0.011, fc=C_SALT[rng1.integers(3)], ec='none', alpha=0.85, zorder=3))
        for sgn in (-1, 1):
            for _ in range(9):
                u = sgn * (1 - abs(rng1.normal(0, 0.035))) * 0.97; ov.add_patch(Circle((x2 + u * R, base + 0.012 + abs(rng1.normal(0, 0.012))), 0.012,
                                                                                    fc=C_SALT[rng1.integers(3)], ec='none', zorder=3))
            ov.add_patch(FancyArrowPatch((x2 + sgn * 0.05, base + 0.15), (x2 + sgn * (R - 0.09), base + 0.035), arrowstyle='-|>', mutation_scale=5,
                                         color='#1F5A85', lw=0.8, connectionstyle=f'arc3,rad={0.25 * sgn}', zorder=4))
            ov.plot(x2 + sgn * R, base, marker='^', ms=3.6, color='#333333', zorder=5)
        ov.text(x2, base + 0.205, 'capillary flow', ha='center', va='center', fontsize=4.6, color='#1F5A85', zorder=5,
                bbox=dict(boxstyle='round,pad=0.08', fc='#D3E9F7', ec='none', alpha=0.9))
        for sv in (-0.93, -0.72, -0.4, 0.0, 0.4, 0.72, 0.93):
            px, py = sv * R, cyc + np.sqrt(Rs ** 2 - (sv * R) ** 2); nx, ny = px / Rs, (py - cyc) / Rs
            Lf = 0.05 * min((1 - sv ** 2 + 0.02) ** -0.5, 3.2)
            ov.add_patch(FancyArrowPatch((x2 + px + 0.02 * nx, py + 0.02 * ny), (x2 + px + (0.02 + Lf) * nx, py + (0.02 + Lf) * ny), arrowstyle='-|>',
                                         mutation_scale=4.5, color='#7FA7C9', lw=0.75, zorder=4))
        ov.text(x2, base + hd + 0.12, 'evaporation (fastest at the edge)', ha='center', va='bottom', fontsize=4.8, color='#4F7FA8')
        arrow(vx + vw / 2, vy - 0.03, vx + vw / 2, base + hd + 0.27, ms=5.5, lw=0.8)
        ov.text(vx + vw / 2 + 0.05, (vy + base + hd + 0.24) / 2, 'drop and dry', ha='left', va='center', fontsize=4.6, color='#444444')
        ov.text(x2, base - 0.11, 'salts form a ring at the pinned\nedge ($\\blacktriangle$, coffee-ring effect);\ndried at 23–26 °C, 45–50% RH', ha='center', va='top',
                fontsize=4.7, color='#555555', linespacing=1.1)
        # ---- column 2: SEM image with the zoom window, and the zoom
        x3, w3 = 1.27, 1.0
        arrow(x2 + R + 0.06, base + 0.2, x3 - 0.04, 1.3)
        img(x3, 1.0, w3, full(sem_box / 255.0), border='#444444')
        img(x3 + 0.12, 0.08, 0.7, crop(g), border='#B58900', lw=0.9)
        ov.text(x3 + 0.12 + 0.72, 0.42, 'zoom\n(box)', ha='left', va='center', fontsize=5.2, color='#8A6A00', linespacing=1.0)
        ov.plot([x3 + 0.45, x3 + 0.47], [1.0, 0.79], color='#B58900', lw=0.6)
        head(x3 + w3 / 2, 'SEM image', sub='the only test-time input')
        # ---- column 3: the network
        x4, w4 = 2.38, 3.5; bw, gp = 0.5, 0.08
        arrow(x3 + w3 + 0.03, 1.44, x4 - 0.03, 1.44)
        ov.add_patch(FancyBboxPatch((x4, 0.04), w4, 2.0, boxstyle='round,pad=0,rounding_size=0.06', fc='#EEF5FB', ec=C_OURS, lw=0.9))
        head(x4 + w4 / 2, 'One network, trained end to end', color=C_OURS, sub='each intermediate output has its own reference and loss')
        yo = 1.2; xs = [x4 + 0.1 + k * (bw + gp) for k in range(5)]
        steps = [('1 Droplet', 'mask, centre,\nradial frame r'), ('2 Element maps', '7 elements\n(C Ca Cl Mg Na O S)'), ('3a Seeds', 'crystal\ncentres'),
                 ('3b Regions', 'differentiable\nregion growth'), ('3c Phases', 'gypsum / halite\n/ other')]
        for k, (xx, (t_, sub)) in enumerate(zip(xs, steps)):
            ov.text(xx + bw / 2, yo + bw + 0.1, t_, ha='center', va='bottom', fontsize=6.0, color=C_OURS, fontweight='bold')
            ov.text(xx + bw / 2, yo - 0.03, sub, ha='center', va='top', fontsize=4.9, color='#444444', linespacing=1.0)
            if k < 4: arrow(xx + bw + 0.012, yo + bw / 2, xx + bw + gp - 0.012, yo + bw / 2, color=C_OURS, lw=0.7, ms=4.5)
        img(xs[0], yo, bw, full(d1 / 255.0), border=C_OURS, lw=0.5)
        fan(xs[1], yo, bw, [full224(C.eds_dark(maps[k], e, s=1.0, ref_mask=dp224)) for k, e in enumerate(EL)])
        for k, key in enumerate(['seeds', 'regions', 'phase']): img(xs[2 + k], yo, bw, crop(L[key]), border='#B58900', lw=0.7)
        # training-only references
        yr, br = 0.3, 0.42
        ov.add_patch(FancyBboxPatch((x4 + 0.06, 0.065), xs[4] + bw - x4 + 0.02, 0.755, boxstyle='round,pad=0,rounding_size=0.04', fc='white', ec=C_TRAIN, lw=0.8, ls=(0, (3, 1.5))))
        ov.text(x4 + 0.12, 0.79, 'Training-only references of the same residue', ha='left', va='top', fontsize=5.4, color=C_TRAIN, fontweight='bold')
        refs = [full(drop_ref), None, crop(salt_im), crop(ref_reg), crop(ref_ph)]
        losses = ['$\\mathcal{L}_{drop}$', '$\\mathcal{L}_{map}$', '$\\mathcal{L}_{seed}$', '$\\mathcal{L}_{grow}$', '$\\mathcal{L}_{phase}$']
        names = ['mask from SEM', 'EDS maps', 'EDS hot spots', 'EDS instances', 'EDS phase labels']
        for k, xx in enumerate(xs):
            xr = xx + (bw - br) / 2
            if refs[k] is None: fan(xr, yr, br, [full(C.eds_dark(eds448[kk], e, ref_mask=dt448)) for kk, e in enumerate(EL)])
            else: img(xr, yr, br, refs[k], border=C_TRAIN, lw=0.6)
            ov.text(xx + bw / 2, yr - 0.03, names[k], ha='center', va='top', fontsize=4.9, color='#555555')
            ov.text(xx + bw / 2, 0.14, losses[k], ha='center', va='center', fontsize=6.2, color=C_TRAIN)
            arrow(xx + bw / 2, yr + br + 0.08, xx + bw / 2, yo - 0.22, color=C_TRAIN, ls=(0, (2, 1.2)), lw=0.7, ms=4.5)
        x6 = xs[4] + bw + 0.18; w6 = x4 + w4 - x6 - 0.1
        arrow(xs[4] + bw + 0.012, yo + bw / 2, x6 - 0.02, yo + bw / 2, color=C_OURS, lw=0.7, ms=4.5)
        ov.text(x6 + w6 / 2, yo + bw + 0.1, '4 Head', ha='center', va='bottom', fontsize=6.0, color=C_OURS, fontweight='bold')
        att, pi = z['att'], z['pi']; top = np.argsort(att)[::-1][:14]
        a = fig.add_axes([fx(x6), fy(yo + 0.02), fx(w6), fy(bw - 0.04)])
        a.bar(np.arange(len(top)), att[top] / att[top].max(), color=[PH_COL[np.argmax(pi[i])] for i in top], width=0.8)
        a.set_xticks([]); a.set_yticks([]); a.set_ylim(0, 1.05)
        for sp in ['top', 'right']: a.spines[sp].set_visible(False)
        ov.text(x6 + w6 / 2, yo - 0.03, 'gated attention\nover crystals\n+ maps, rings,\nSEM features', ha='center', va='top', fontsize=4.6, color='#444444', linespacing=1.0)
        ov.text(x6 + w6 / 2, 0.47, 'recipe\n(mM)', ha='center', va='center', fontsize=5.2, color='#555555')
        ov.text(x6 + w6 / 2, 0.14, '$\\mathcal{L}_{conc}$', ha='center', va='center', fontsize=6.2, color=C_TRAIN)
        arrow(x6 + w6 / 2, 0.56, x6 + w6 / 2, yo - 0.42, color=C_TRAIN, ls=(0, (2, 1.2)), lw=0.7, ms=4.5)
        for k, nm in enumerate(PH):
            ov.add_patch(Rectangle((xs[2] + k * 0.56, 1.98 - 0.02), 0.07, 0.05, fc=PH_COL[k], ec='none'))
            ov.text(xs[2] + k * 0.56 + 0.09, 1.985, nm, ha='left', va='center', fontsize=5.2, color='#333333')
        # ---- column 4: outputs
        x7 = x4 + w4 + 0.12; w7 = W_in - x7 - 0.04
        arrow(x4 + w4 + 0.02, yo + bw / 2, x7 - 0.02, yo + bw / 2, color=C_OURS)
        pe, te = z['conc_s0'].astype(float), z['target'].astype(float)
        pr, tr = C.to_salts(pe)[0], C.to_salts(te)[0]
        def hbars(y_top, y_bot, names_, cols, p_, t_, xmax, ticks, title):
            a = fig.add_axes([fx(x7 + 0.2), fy(y_bot), fx(w7 - 0.2 - 0.36), fy(y_top - y_bot)])
            n = len(names_); yy = np.arange(n)[::-1]
            a.barh(yy, p_, height=0.62, color=cols, alpha=0.9)
            for y_, t__ in zip(yy, t_): a.plot([t__, t__], [y_ - 0.42, y_ + 0.42], color='#222222', lw=0.8)
            a.set_xlim(0, xmax); a.set_ylim(-0.6, n - 0.4); a.set_yticks(yy); a.set_yticklabels(names_, fontsize=5.2)
            for tl, c in zip(a.get_yticklabels(), cols): tl.set_color(c); tl.set_fontweight('bold')
            a.set_xticks(ticks); a.tick_params(axis='x', labelsize=4.6, length=1.5, pad=1); a.tick_params(axis='y', length=0, pad=1.5)
            for y_, p__, t__ in zip(yy, p_, t_): a.text(xmax * 1.03, y_, f'{p__:.2f} ({t__:g})', va='center', ha='left', fontsize=4.5, color='#333333', clip_on=False)
            ov.text(x7, y_top + 0.03, title, ha='left', va='bottom', fontsize=5.3, color='#222222', fontweight='bold')
        xm_el = max(4.5, 1.08 * max(pe.max(), te.max())); ticks = [0, 2, 4] if xm_el < 6 else [0, 5, 10]
        hbars(2.0, 1.14, EL, ['#8C8C8C' if e == 'C' else matplotlib.colors.to_hex(np.array(matplotlib.colors.to_rgb(EL_DARK[e])) * 0.8) for e in EL], pe, te, xm_el, ticks, 'Elements (mM)')
        hbars(0.88, 0.5, SALTS, C_SALT, pr, tr, 2.2, [0, 1, 2], 'Salts (mM)')
        hd_p, hd_t = (pe[1] + pe[3]) * 100.09, (te[1] + te[3]) * 100.09
        cls = lambda h: 'soft' if h < 60 else 'moderately hard' if h < 120 else 'hard' if h < 180 else 'very hard'
        ov.text(x7, 0.3, 'Hardness', ha='left', va='bottom', fontsize=5.3, color='#222222', fontweight='bold')
        word = cls(hd_p) if cls(hd_p) == cls(hd_t) else f'{cls(hd_p)} (recipe: {cls(hd_t)})'
        ov.text(x7, 0.27, f'{hd_p:.0f} mg/L CaCO$_3$ (recipe {hd_t:.0f})\n{word}', ha='left', va='top', fontsize=4.6, color='#333333', linespacing=1.1)
        ov.text(x7, 0.03, 'bar: predicted, line: recipe', ha='left', va='bottom', fontsize=4.5, color='#666666')
        head(x7 + w7 / 2, 'Outputs')
        C.save(fig, name)
    dump(name.replace('fig_', ''), dict(sid=sid, fold=fold, zoom_window_896=[y0c, x0c, Wc], elements_pred=pe, elements_recipe=te,
                                         salts_pred=pr, salts_recipe=tr, hardness_pred=hd_p, hardness_recipe=hd_t, hardness_class_pred=cls(hd_p),
                                         hardness_class_recipe=cls(hd_t), attention_top14=att[top], attention_top14_phase=pi[top].argmax(1),
                                         n_crystals=int(len(att)), reference_phase=ph_info))


# ----------------------------------------------------------------------------------------------------------------- zoom-in
def seed_match(z):
    """reference instances (training reference on 896) and the ones touched by a seed (definition of the step table)."""
    ref = z['ref896']; dt = C.to_size(z['drop448'], 896) > 0
    seeds = (z['seeds'] > 0) & dt
    hit = set(np.unique(ref[ndi.binary_dilation(seeds, iterations=2)]).tolist()) - {0}
    lab = z['seeds'].astype(np.int64); ids = np.unique(lab); ids = ids[ids > 0]
    cen = np.array(ndi.center_of_mass(np.ones_like(lab), lab, ids)) if len(ids) else np.zeros((0, 2))
    return ref, hit, cen


def identity_all():
    """per-droplet quantities of the five main runs over their test folds (identical definitions to manuscript_numbers.py)."""
    folds = C.split_folds(); meta = {r['sid']: r for r in C.samples()}
    runs = []
    for run in C.SINGLE:
        ids, n, frac, att, pos = [], [], [], [], []
        for f in range(5):
            z = np.load(C.IV / run / f'fold{f}' / 'identity.npz')
            off = z['offsets']; pi_, a_, r_, w_ = (z[k].astype(np.float64) for k in ('pi', 'area', 'r', 'att'))
            sid = [str(i) for i in z['sample_ids']]
            A = np.full((len(sid), 3), np.nan); P = np.full((len(sid), 3), np.nan)
            for i in range(len(sid)):
                s = slice(off[i], off[i + 1])
                if off[i + 1] == off[i]: continue
                A[i] = (w_[s][:, None] * pi_[s]).sum(0)
                den = (a_[s][:, None] * pi_[s]).sum(0)
                P[i] = np.where(den > 1e-6, (a_[s][:, None] * pi_[s] * r_[s][:, None]).sum(0) / np.maximum(den, 1e-6), np.nan)
            ids += sid; n.append(z['n_crystals'].astype(np.float64)); frac.append(z['phase_frac'].astype(np.float64)); att.append(A); pos.append(P)
        o = np.argsort(ids)
        runs.append(dict(ids=np.array(ids)[o], n=np.concatenate(n)[o], frac=np.concatenate(frac)[o], att=np.concatenate(att)[o], pos=np.concatenate(pos)[o]))
    ids = runs[0]['ids']; assert len(ids) == 625 and all((r['ids'] == ids).all() for r in runs)
    Ys = np.array([meta[s]['salts'] for s in ids])
    recipe = np.array(['_'.join(s.split('_')[:2]) for s in ids])
    return runs, ids, Ys, recipe


def level_curve(values, level, recipe, levels):
    """mean per design level of a per-droplet value (already averaged over seeds) with a 95 % bootstrap over recipes."""
    rng = np.random.default_rng(0); mu, lo, hi = [], [], []
    for l in levels:
        m = np.isclose(level, l); v = values[m]; r = recipe[m]; u = np.unique(r)
        sums = np.array([np.nansum(v[r == x]) for x in u]); cnt = np.array([np.isfinite(v[r == x]).sum() for x in u])
        pick = rng.integers(0, len(u), (N_BOOT, len(u)))
        b = sums[pick].sum(1) / cnt[pick].sum(1)
        mu.append(float(np.nanmean(v))); lo.append(float(np.percentile(b, 2.5))); hi.append(float(np.percentile(b, 97.5)))
    return np.array(mu), np.array(lo), np.array(hi)


def fig_zoom():
    sel = selection()
    exs = {s: C.droplet(s) for s in sorted(sel['candidates'])}
    for z in exs.values():
        z['dt'] = C.to_size(z['drop448'], 896)
    W = 192; NUMS = dict(example_droplets=sorted(exs), n_examples=len(exs))
    def pick(phase, zone):
        best = None
        for s, z in exs.items():
            r = z['rmap'].astype(np.float32); sc = (z['gphase'] == phase) & zone(r) & z['droplet']
            y, x, v = best_window(sc, W)
            if best is None or v > best[3]: best = (s, y, x, v)
        return best
    A = pick(0, lambda r: r > 0.8); B = pick(1, lambda r: r < 0.75)
    best = None
    for s, z in exs.items():
        ref, hit, cen = seed_match(z); y, x, v = best_window(ref > 0, 128)
        if best is None or v > best[3]: best = (s, y, x, v)
    Cc = best
    goods = [s for s in exs if sel['candidates'][s]['kind'] == 'good' and sel['candidates'][s]['circ'] >= 0.85 and sel['candidates'][s]['aspect'] >= 0.92]
    Dd = max(goods, key=lambda s: len(exs[s]['ids']))
    NUMS['candidates_e'] = {s: int(len(exs[s]['ids'])) for s in goods}
    runs, ids_all, Ys, recipe = identity_all()
    strata = json.loads((C.EX / 'crystal_strata.json').read_text())['groups']['main']['variants']['z4_min3']
    with plt.rc_context(RC):
        W_in = 180 * MM; H_in = 6.54
        fig = plt.figure(figsize=(W_in, H_in)); fx = lambda x: x / W_in; fy = lambda y: y / H_in
        cell, gp = 1.0, 0.03; xa = 0.05; Y1, Y2 = 5.13, 3.71
        def tile(x, y, im, title=None, border=None):
            a = fig.add_axes([fx(x), fy(y), fx(cell), fy(cell)]); a.imshow(np.clip(im, 0, 1), interpolation='lanczos'); C.off(a)
            if border: C.frame(a, border, 0.6)
            if title: a.set_title(title, fontsize=6.0, pad=2, linespacing=1.0)
            return a
        def group_title(x, y, text, letter):
            fig.text(fx(x), fy(y + cell + 0.25), f'({letter})', fontsize=8, fontweight='bold', va='bottom')
            fig.text(fx(x + 0.24), fy(y + cell + 0.26), text, fontsize=6.8, va='bottom')
        def grey(z): g = C.sem_stretch(z['sem']); return np.repeat(g[..., None], 3, -1)
        def phase_img(z):
            g = grey(z); m = z['gphase'] >= 0; o = g.copy(); o[m] = 0.25 * g[m] + 0.75 * PH_COL[z['gphase'][m]]; return o
        def plot_ax(x, y, w, h, letter, title):
            a = fig.add_axes([fx(x), fy(y), fx(w), fy(h)]); a.set_title(title, fontsize=6.4, pad=3)
            fig.text(fx(x - 0.4), fy(y + h + 0.3), f'({letter})', fontsize=8, fontweight='bold', va='top'); return a
        # ---- row 1: (a) rim gypsum, (b) interior halite
        x = xa
        for letter, (s, y0, x0, v), el, ttl in [('a', A, 6, 'Rim: predicted gypsum, EDS S'), ('b', B, 2, 'Interior: predicted halite, EDS Cl')]:
            z = exs[s]; cr = C.crop_fn(y0, y0 + W, x0, x0 + W); ek = EL[el]
            group_title(x, Y1, ttl, letter)
            tile(x, Y1, cr(grey(z)), 'SEM'); tile(x + cell + gp, Y1, cr(phase_img(z)), 'predicted phase')
            tile(x + 2 * (cell + gp), Y1, cr(C.el_dark(z['eds896'][el].astype(np.float32), ek, np.ones((896, 896)), s=4.0)), f'EDS {ek}')
            gp_px = (cr(z['gphase']) == (0 if letter == 'a' else 1)); e = cr(z['eds896'][el].astype(np.float32)); dm = cr(z['dt']) > 0
            zone = cr((z['rmap'].astype(np.float32) > 0.8) if letter == 'a' else (z['rmap'].astype(np.float32) < 0.75)) & cr(z['droplet'])
            NUMS[letter] = dict(sample=s, window_896=[y0, x0, W], n_phase_px=int(gp_px.sum()), n_phase_px_in_zone=int((gp_px & zone).sum()),
                                window_score=v, enrich_in_phase_over_droplet_px=float(e[gp_px].mean() / max(e[dm].mean(), 1e-6)),
                                enrich_in_phase_over_whole_droplet=float(z['eds896'][el].astype(np.float32)[z['gphase'] == (0 if letter == 'a' else 1)].mean() / max(z['eds896'][el].astype(np.float32)[z['dt'] > 0].mean(), 1e-6)),
                                kind=sel['candidates'][s]['kind'])
            x += 3 * cell + 2 * gp + 0.16
        fig.legend(handles=[Patch(color=PH_COL[k], label=PH[k]) for k in range(3)], loc='center left', bbox_to_anchor=(fx(x - 0.08), fy(Y1 + cell / 2)),
                   ncol=1, frameon=False, fontsize=6, handlelength=1.0, title='predicted\nphase', title_fontsize=6)
        # ---- row 2: (c) seeds vs hot spots, (d) recall by hot-spot size, (e) attention
        s, y0, x0, _ = Cc; z = exs[s]; ref, hit, cen = seed_match(z); Wc = 128; cr = C.crop_fn(y0, y0 + Wc, x0, x0 + Wc)
        g = grey(z); U = 4; ov = cv2.resize((cr(g) * 255).astype(np.uint8), (Wc * U, Wc * U), interpolation=cv2.INTER_CUBIC)
        rc_ = cr(ref)
        for k in np.unique(rc_)[1:]:
            m = cv2.resize((rc_ == k).astype(np.uint8), (Wc * U, Wc * U), interpolation=cv2.INTER_NEAREST); cnt, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            cv2.drawContours(ov, cnt, -1, (30, 200, 80) if int(k) in hit else (235, 30, 30), 3)
        for cy, cx in cen:
            if y0 <= cy < y0 + Wc and x0 <= cx < x0 + Wc: cv2.circle(ov, (int((cx - x0 + 0.5) * U), int((cy - y0 + 0.5) * U)), 6, (255, 210, 0), -1)
        group_title(xa, Y2, 'Seeds vs. EDS hot spots', 'c')
        tile(xa, Y2, cr(g), 'SEM'); tile(xa + cell + gp, Y2, ov / 255.0, 'seeds (yellow); hot spots\nhit (green) / missed (red)')
        ids_w = [int(k) for k in np.unique(rc_) if k > 0]; allk = [int(k) for k in np.unique(ref) if k > 0]
        NUMS['c'] = dict(sample=s, window_896=[y0, x0, Wc], n_ref_window=len(ids_w), n_hit_window=sum(k in hit for k in ids_w),
                         n_ref_droplet=len(allk), droplet_recall=len(hit & set(allk)) / max(len(allk), 1), kind=sel['candidates'][s]['kind'])
        # (d) recall by hot-spot size, all 625 droplets, five seeds (crystal_strata.json)
        bins = [('3-4', '3–4'), ('5-9', '5–9'), ('10-19', '10–19'), ('20-49', '20–49'), ('>=50', '≥50')]
        rec = [strata['pooled'][f'area|{k}']['recall'] for k, _ in bins]; nb = [int(round(strata['pooled'][f'area|{k}']['n_instances'])) for k, _ in bins]
        a = plot_ax(2.58, Y2 + 0.12, 1.25, cell - 0.16, 'd', 'Seed recall by hot-spot size')
        a.bar(range(5), rec, 0.7, color=[LEVEL_CM(0.15 + 0.17 * i) for i in range(5)])
        for i, (r_, n_) in enumerate(zip(rec, nb)):
            pct_ = f'{r_:.1%}' if 0.99 < r_ < 1 else f'{r_:.0%}'          # no bin is shown as 100 % unless every hot spot is hit
            a.text(i, r_ + 0.03, f'{pct_}\n{n_ / 1000:.1f}k', ha='center', va='bottom', fontsize=4.6, linespacing=1.0)
        a.set_xticks(range(5)); a.set_xticklabels([b[1] for b in bins], fontsize=5.2); a.set_xlabel('hot-spot area (px, 448 grid)', labelpad=1)
        a.set_ylim(0, 1.32); a.set_yticks([0, 0.5, 1]); a.set_yticklabels(['0', '50%', '100%']); a.set_ylabel('recall', labelpad=1)
        NUMS['d'] = dict(recall=rec, n=nb, recall_all=strata['pooled']['overall|all']['recall'])
        # (e) attention over regions
        z = exs[Dd]; att = z['att']; sq = np.sqrt(att / max(att.max(), 1e-9)); argm = z['argm'].astype(np.int64); g = grey(z)
        lut = np.zeros(int(max(argm.max(), z['ids'].max())) + 1, np.float32); lut[z['ids'].astype(np.int64)] = sq
        am = lut[argm]; m = argm > 0
        col = matplotlib.colormaps.get_cmap('plasma')(0.12 + 0.88 * am)[..., :3]; ov = 0.25 + 0.55 * g; ov[m] = col[m]
        by0, by1, bx0, bx1 = C.square_box(z['dt'], 0.53)
        y0, x0, _ = best_window(am, W)
        ov_box = (ov * 255).astype(np.uint8).copy(); cv2.rectangle(ov_box, (x0, y0), (x0 + W, y0 + W), (255, 255, 255), 4)
        xe = 4.3; group_title(xe, Y2, 'Where the head looks', 'e')
        tile(xe, Y2, ov_box[by0:by1, bx0:bx1] / 255.0, 'attention (whole droplet)'); tile(xe + cell + gp, Y2, ov[y0:y0 + W, x0:x0 + W], 'attention (box)')
        cax = fig.add_axes([fx(xe + 2 * cell + gp + 0.05), fy(Y2), fx(0.06), fy(cell)])
        cb = fig.colorbar(matplotlib.cm.ScalarMappable(cmap=matplotlib.colors.LinearSegmentedColormap.from_list('pl', matplotlib.colormaps.get_cmap('plasma')(np.linspace(0.12, 1, 64)))), cax=cax)
        cb.set_ticks([0, 1]); cb.set_ticklabels(['0', 'max']); cb.set_label('√ attention', fontsize=5.5, labelpad=-4); cb.ax.tick_params(labelsize=5.5, length=1.5); cb.outline.set_linewidth(0.4)
        rr = z['rmap'].astype(np.float32); row = {int(k): i for i, k in enumerate(z['ids'])}
        rim_ids = np.unique(argm[(argm > 0) & (rr > 0.8)])
        NUMS['e'] = dict(sample=Dd, n_crystals=int(len(att)), att_share_regions_reaching_r08=float(sum(att[row[int(k)]] for k in rim_ids)),
                         att_share_regions_mean_r_above_08=float(att[z['r'] > 0.8].sum()), att_sum=float(att.sum()), window_896=[y0, x0, W])
        # ---- rows 3 and 4: all 625 out-of-fold droplets, five seeds
        hb, wb = 1.02, 1.75; xs = [0.45, 2.78, 5.11]; yb3, yb4 = 2.07, 0.36
        na, ca, mg = Ys[:, 0], Ys[:, 1], Ys[:, 2]
        # (f) radial position of each predicted phase per droplet: quartiles and whiskers per seed, then mean over seeds
        a = plot_ax(xs[0], yb3, wb, hb, 'f', 'Radial position of predicted phases')
        stats = []; NUMS['f'] = {}
        for k in range(3):
            q = []
            for r in runs:
                v = r['pos'][:, k]; v = v[np.isfinite(v)]; q1, md, q3 = np.percentile(v, [25, 50, 75]); iqr = q3 - q1
                q.append([v[v >= q1 - 1.5 * iqr].min(), q1, md, q3, v[v <= q3 + 1.5 * iqr].max()])
            lo, q1, md, q3, hi = np.mean(q, 0)
            stats.append(dict(whislo=lo, q1=q1, med=md, q3=q3, whishi=hi, fliers=[]))
            NUMS['f'][PH[k]] = dict(whislo=lo, q25=q1, median=md, q75=q3, whishi=hi)
        bp = a.bxp(stats, positions=[1, 2, 3], widths=0.55, patch_artist=True, showfliers=False, medianprops=dict(color='black', lw=0.8),
                   whiskerprops=dict(lw=0.6), capprops=dict(lw=0.6), boxprops=dict(lw=0.6))
        for b_, k in zip(bp['boxes'], range(3)): b_.set_facecolor(PH_COL[k])
        a.set_xticks([1, 2, 3]); a.set_xticklabels(PH, fontsize=5.6); a.set_ylabel('mean radial position r', labelpad=1)
        ymin = min(0.3, min(s_['whislo'] for s_ in stats) - 0.03); ymax = max(1.08, max(s_['whishi'] for s_ in stats) + 0.06); a.set_ylim(ymin, ymax)
        a.axhspan(0.85, ymax, color='#EEEEEE', zorder=0); a.text(3.45, ymax - 0.045, 'rim', fontsize=5, color='#777777', ha='right', va='center')
        a.set_yticks([0.4, 0.6, 0.8, 1.0, 1.2][:5 if ymax > 1.22 else 4])
        mean = lambda key, k=None: np.mean([r[key] if k is None else r[key][:, k] for r in runs], 0)
        def curve(a, val, level, levels, color, ls, label, store, mk='o'):
            mu, lo, hi = level_curve(val, level, recipe, levels)
            a.errorbar(levels, mu, yerr=[mu - lo, hi - mu], color=color, ls=ls, marker=mk, ms=2.5, lw=1.1, capsize=1.5, elinewidth=0.7, label=label,
                       mfc='white' if ls != '-' else color)
            store[label] = dict(levels=levels, mean=mu, ci_lo=lo, ci_hi=hi)
        dag = '$^{\\dagger}$'
        # (g) predicted phase area per salt level
        a = plot_ax(xs[1], yb3, wb, hb, 'g', 'Predicted phase area'); NUMS['g'] = {}
        curve(a, 100 * mean('frac', 0), ca, LEVELS[1], C_SALT[1], '-', 'gypsum vs. CaCl$_2$', NUMS['g'])
        curve(a, 100 * mean('frac', 0), mg, LEVELS[2], C_SALT[2], '-', 'gypsum vs. MgSO$_4$', NUMS['g'])
        curve(a, 100 * mean('frac', 0), na, LEVELS[0], C_SALT[0], ':', 'gypsum vs. NaHCO$_3$' + dag, NUMS['g'])
        curve(a, 100 * mean('frac', 1), na, LEVELS[0], C_SALT[0], '--', 'halite vs. NaHCO$_3$' + dag, NUMS['g'], mk='s')
        a.set_xlabel('salt level (mM)', labelpad=1); a.set_ylabel('area (% of droplet)', labelpad=1); a.set_xticks([0.25, 0.5, 0.75, 1, 1.5, 2])
        a.set_xticklabels(['0.25', '0.5', '0.75', '1', '1.5', '2'], fontsize=5.2); a.set_ylim(0, max(7.4, a.get_ylim()[1] * 1.25)); a.set_xlim(0.15, 2.1)
        a.legend(fontsize=4.8, frameon=False, loc='upper left', handlelength=2.0, labelspacing=0.2, ncol=2, columnspacing=0.8)
        # (h) seeds per droplet per salt level
        a = plot_ax(xs[2], yb3, wb, hb, 'h', 'Seeds per droplet'); NUMS['h'] = {}
        for lev, levels, cc, ls, lab_ in [(na, LEVELS[0], C_SALT[0], '--', 'NaHCO$_3$' + dag), (ca, LEVELS[1], C_SALT[1], '-', 'CaCl$_2$'),
                                          (mg, LEVELS[2], C_SALT[2], '-', 'MgSO$_4$')]:
            curve(a, mean('n'), lev, levels, cc, ls, lab_, NUMS['h'])
        a.set_xlabel('salt level (mM)', labelpad=1); a.set_ylabel('seeds per droplet', labelpad=1); a.set_xticks([0.25, 0.5, 0.75, 1, 1.5, 2])
        a.set_xticklabels(['0.25', '0.5', '0.75', '1', '1.5', '2'], fontsize=5.2); a.set_ylim(0, None); a.set_xlim(0.15, 2.1)
        a.legend(fontsize=4.8, frameon=False, loc='lower right', handlelength=2.0, labelspacing=0.2)
        # (i) attention share on gypsum vs. CaCl2 and MgSO4 level
        a = plot_ax(xs[0], yb4, wb, hb, 'i', 'Attention on gypsum regions'); NUMS['i'] = {}
        for lev, levels, cc, lab_ in [(ca, LEVELS[1], C_SALT[1], 'CaCl$_2$'), (mg, LEVELS[2], C_SALT[2], 'MgSO$_4$')]:
            curve(a, mean('att', 0), lev, levels, cc, '-', lab_, NUMS['i'])
        a.set_xlabel('salt level (mM)', labelpad=1); a.set_ylabel('share of attention', labelpad=1); a.set_ylim(0, 1.05); a.set_xlim(0.15, 2.1)
        a.set_xticks([0.25, 0.5, 0.75, 1, 1.5, 2]); a.set_xticklabels(['0.25', '0.5', '0.75', '1', '1.5', '2'], fontsize=5.2)
        a.legend(fontsize=4.8, frameon=False, loc='lower right')
        # (j) mean predicted concentration per design level (single model, mean of five seeds)
        a = plot_ax(xs[1], yb4, wb, hb, 'j', 'Mean prediction per design level'); NUMS['j'] = {}
        P = []
        for run in C.SINGLE:
            got = {}
            for f in range(5):
                ids, p, _ = C.pred_fold(run, f)
                got.update(zip([str(i) for i in ids], C.to_salts(p)))
            P.append(np.stack([got[s] for s in ids_all]))
        P = np.mean(P, 0)
        a.plot([0.2, 2.05], [0.2, 2.05], color='#BBBBBB', lw=0.8, ls=':', label='recipe')
        for j, ls, lab_ in [(0, '--', 'NaHCO$_3$' + dag), (1, '-', 'CaCl$_2$'), (2, '-', 'MgSO$_4$')]:
            curve(a, P[:, j], Ys[:, j], LEVELS[j], C_SALT[j], ls, lab_, NUMS['j'])
        a.set_xlabel('recipe concentration (mM)', labelpad=1); a.set_ylabel('predicted (mM)', labelpad=1); a.set_xlim(0.15, 2.1); a.set_ylim(0.15, 2.1)
        a.set_xticks([0.25, 0.5, 0.75, 1, 1.5, 2]); a.set_xticklabels(['0.25', '0.5', '0.75', '1', '1.5', '2'], fontsize=5.2); a.set_yticks([0.5, 1, 1.5, 2])
        a.legend(fontsize=4.8, frameon=False, loc='upper left', handlelength=2.0, labelspacing=0.2)
        # (k) predicted phase against the EDS-derived label of the matched hot spot (all droplets, counts averaged over seeds)
        conf = np.array(strata['confusion_mean_over_seeds']['phase_window']['overall|all']); rn = conf / conf.sum(1, keepdims=True)
        wk = 1.02; a = fig.add_axes([fx(xs[2] + 0.28), fy(yb4), fx(wk), fy(hb)])
        a.set_title('Phase vs. EDS-derived label', fontsize=6.4, pad=3)
        fig.text(fx(xs[2] - 0.4), fy(yb4 + hb + 0.3), '(k)', fontsize=8, fontweight='bold', va='top')
        a.imshow(rn, cmap='Blues', vmin=0, vmax=1, aspect='auto')
        for i_ in range(3):
            for j_ in range(3):
                a.text(j_, i_, f'{rn[i_, j_]:.0%}', ha='center', va='center', fontsize=5.6, color='white' if rn[i_, j_] > 0.55 else '#222222')
        a.set_xticks(range(3)); a.set_xticklabels(PH, fontsize=5.4); a.set_yticks(range(3))
        a.set_yticklabels([f'{p}\n{conf[i_].sum() / 1000:.1f}k' for i_, p in enumerate(PH)], fontsize=5.2, linespacing=1.0)
        a.tick_params(length=0); a.set_xlabel('predicted phase', labelpad=1); a.set_ylabel('EDS-derived label', labelpad=1)
        for sp in a.spines.values(): sp.set_visible(False)
        NUMS['k'] = dict(counts=conf, row_normalised=rn, balanced_accuracy=float(np.mean(np.diag(rn))))
        fig.text(fx(W_in - 0.05), fy(0.01), '$^{\\dagger}$ NaHCO$_3$ level is confounded with imaging session and detector mode', fontsize=5.2, ha='right', va='bottom', color='#444444')
        C.save(fig, 'fig_zoom')
    dump('zoom', NUMS)


# ----------------------------------------------------------------------------------------------------------------- gallery
def fig_gallery():
    sel = selection(); rows = [(k, sel['gallery'][k]) for k in ('good', 'typical', 'poor')]
    cols = ['SEM', 'Step 1\ndroplet', 'Step 2\nCa predicted', 'Ca\nEDS', 'Step 2\nS predicted', 'S\nEDS',
            'Step 3a\nseeds', 'Salt hot spots\nEDS', 'Step 3b\nregions', 'Step 3c\nphase']
    nr, nc = len(rows), len(cols)
    W_in, cell, gap = 180 / 25.4, 0.52, 0.03
    left, top_pad, bot_pad = 0.30, 0.30, 0.46
    H_in = top_pad + nr * cell + (nr - 1) * gap + bot_pad
    NUMS = {}
    with plt.rc_context(dict(RC, **{'axes.spines.top': True, 'axes.spines.right': True})):
        fig = plt.figure(figsize=(W_in, H_in))
        img_w = nc * cell + (nc - 1) * gap
        g1 = fig.add_gridspec(nr, nc, left=left / W_in, right=(left + img_w) / W_in, top=1 - top_pad / H_in, bottom=bot_pad / H_in,
                              wspace=gap / cell, hspace=gap / cell)
        g2 = fig.add_gridspec(nr, 1, left=(left + img_w + 0.34) / W_in, right=1 - 0.02 / W_in, top=1 - top_pad / H_in, bottom=bot_pad / H_in,
                              hspace=gap / cell * 2.5)
        for r, (kind, sid) in enumerate(rows):
            z = C.droplet(sid); L = C.layers(z)
            Wc = 224; dens = ndi.uniform_filter((z['argm'] > 0).astype(np.float32), Wc); dens[:Wc // 2] = dens[-Wc // 2:] = 0; dens[:, :Wc // 2] = dens[:, -Wc // 2:] = 0
            cy, cx = np.unravel_index(dens.argmax(), dens.shape); y0, x0 = int(cy - Wc // 2), int(cx - Wc // 2)
            crop = C.crop_fn(y0, y0 + Wc, x0, x0 + Wc)
            sem_box = (L['sem'] * 255).astype(np.uint8).copy(); cv2.rectangle(sem_box, (x0, y0), (x0 + Wc, y0 + Wc), (255, 200, 0), 6)
            m = (L['dp'] > 0) | (L['dt'] > 0); ys, xs = np.nonzero(m); H0, W0 = m.shape
            c_y, c_x = (ys.min() + ys.max()) / 2, (xs.min() + xs.max()) / 2; half = 0.55 * max(np.ptp(ys), np.ptp(xs)) + 8
            by0, bx0 = int(max(0, c_y - half)), int(max(0, c_x - half)); by1, bx1 = int(min(H0, c_y + half)), int(min(W0, c_x + half))
            full = C.crop_fn(by0, by1, bx0, bx1)
            dp224 = C.to_size(L['dp'], 224); dt448 = z['drop448']; maps = z['maps224'].astype(np.float32); eds = z['eds448'].astype(np.float32)
            salt896 = np.repeat(np.repeat(z['salt448'], 2, 0), 2, 1)
            ims = [full(sem_box / 255.0), full(L['drop']), full(C.el_dark(maps[1], 'Ca', dp224, s=1.0)), full(C.el_dark(eds[1], 'Ca', dt448)),
                   full(C.el_dark(maps[6], 'S', dp224, s=1.0)), full(C.el_dark(eds[6], 'S', dt448)),
                   crop(L['seeds']), crop(np.clip(salt896, 0, 1)[..., None] * (L['dt'][..., None] > 0) * np.array([1.0, 0.25, 0.75])), crop(L['regions']), crop(L['phase'])]
            for c, im in enumerate(ims):
                a = fig.add_subplot(g1[r, c]); a.imshow(np.clip(im, 0, 1), interpolation='lanczos'); a.set_xticks([]); a.set_yticks([])
                for sp in a.spines.values(): sp.set_visible(c >= 6); sp.set_linewidth(0.5); sp.set_color('#B58900')
                if r == 0: a.set_title(cols[c], fontsize=6.3, pad=3, linespacing=1.0)
                if c == 0: a.set_ylabel(f"{kind}\n{sid.replace('_rep', '').replace('_', ' ')}", fontsize=6.3, labelpad=3, linespacing=1.35)
            a = fig.add_subplot(g2[r]); x = np.arange(3)
            t, pr, pe = C.to_salts(z['target'])[0], C.to_salts(z['conc_s0'])[0], C.to_salts(z['conc_ens'])[0]
            a.bar(x - 0.19, t, 0.36, color=GREY, label='recipe'); a.bar(x + 0.19, pr, 0.36, color=TEAL, label='predicted')
            a.plot(x + 0.19, pe, ls='none', marker='D', ms=2.6, mfc='white', mec='black', mew=0.6, zorder=4)
            a.set_xticks(x); a.set_xticklabels([SALTS[0] + '$^{\\dagger}$'] + SALTS[1:] if r == nr - 1 else [], fontsize=5.4); a.set_ylim(0, 2.3); a.set_yticks([0, 1, 2])
            a.set_ylabel('mM', fontsize=6, labelpad=1); a.tick_params(axis='x', length=0)
            a.grid(axis='y', color='#E3E3E3', lw=0.5); a.set_axisbelow(True)
            for sp in ('top', 'right'): a.spines[sp].set_visible(False)
            if r == 0: a.set_title('Step 4\nconcentration', fontsize=6.3, pad=3, linespacing=1.0)
            NUMS[kind] = dict(sid=sid, fold=int(z['fold']), salts_recipe=t, salts_pred_single_seed0=pr, salts_pred_ensemble=pe,
                              zoom_window_896=[y0, x0, Wc], n_crystals=int(len(z['ids'])))
        hs = [Patch(color=GREY, label='recipe concentration'), Patch(color=TEAL, label='predicted, single model'),
              Line2D([], [], ls='none', marker='D', ms=3.2, mfc='white', mec='black', mew=0.6, label='7-run ensemble (used to pick rows)')]
        hs2 = [Patch(color=PH_COL[k], label=f'predicted phase: {PH[k]}') for k in range(3)] + [Patch(color=(1.0, 0.25, 0.75), label='EDS salt hot spot'),
               Line2D([], [], color='#777777', lw=1.0, label='white outline in Step 1: reference mask')]
        fig.legend(handles=hs, loc='lower center', bbox_to_anchor=(0.5, 0.13 / H_in), ncol=3, frameon=False, fontsize=6, handlelength=1.1,
                   columnspacing=1.2, handletextpad=0.4, borderaxespad=0.1)
        fig.legend(handles=hs2, loc='lower center', bbox_to_anchor=(0.5, 0.0), ncol=5, frameon=False, fontsize=6, handlelength=1.1,
                   columnspacing=1.2, handletextpad=0.4, borderaxespad=0.1)
        fig.savefig(C.OUT / 'fig_gallery_steps.pdf', dpi=300); fig.savefig(C.OUT / 'fig_gallery_steps.png', dpi=300); plt.close(fig); print('wrote fig_gallery_steps', flush=True)
    dump('gallery', NUMS)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('figs', nargs='*'); ap.add_argument('--intro', default=INTRO_SID); ap.add_argument('--intro-name', default='fig_intro')
    a = ap.parse_args()
    figs = a.figs or ['data', 'intro', 'zoom', 'gallery']
    if 'data' in figs: fig_data()
    if 'intro' in figs: fig_intro(a.intro, a.intro_name)
    if 'zoom' in figs: fig_zoom()
    if 'gallery' in figs: fig_gallery()


if __name__ == '__main__':
    main()
