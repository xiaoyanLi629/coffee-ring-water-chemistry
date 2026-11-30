"""Intervention mechanics of protocol section 1 (14th amendment). Nothing in src/ is changed: interventions edit the tensors
passed to E2EModel._rest, wrap the instance's grow() / sem_features() for one call, or act on the concentration-head input.

Where each intervention acts (protocol 1.5):
  D   channel 0 of the aux output (droplet logit) set to +30 inside / -30 outside the mask, then _rest (seeds regenerate)
  S   model.seeds = 'given' and the seed-core label map passed to _rest
  M   the element maps passed to _rest are replaced
  A   grow() is wrapped: it runs unchanged, then the soft assignment A is replaced and area, mu, nu, r, comp_pred, logits
      and pi are recomputed with the formulas of grow()
  pi  the phase probabilities returned by grow() are replaced
  R   the 29-value input of stats_mlp is replaced (direct effect on the concentration head only)
  X-* segments of the concentration-head input are taken from the donor (same dihedral transform)
  X-M the donor's predicted maps (moved onto the recipient droplet, or as they are) are passed to _rest
Reference quantities are built in the identity frame and then transformed like the input; controls derived from the
model's own prediction, and the matching of seeds to reference instances, are computed inside every transform.
"""
import math
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F
from scipy import ndimage as ndi

from iv_common import E2EModel, EPS
from common.smooth import gblur
from e2e.train import crystal_terms

NODE_REST = ['D_ref', 'D_ctl', 'D_destr', 'S_ref', 'S_ctl', 'S_destr', 'A_ref', 'A_ctl', 'A_destr', 'P_ref', 'P_ctl', 'P_destr',
             'M_ref', 'M_refMgS', 'M_ctl', 'M_ctlMgS', 'H', 'REF_ALL', 'CTL_ALL']
NODE_HEAD = ['R_ref', 'R_donor']                     # direct effects, computed on the head input
NODE_ALL = ['orig'] + NODE_REST + NODE_HEAD
COMBINED = ['H', 'REF_ALL', 'CTL_ALL']
# conditions that involve reference seeds, regions or phases: a droplet without any reference instance keeps its original output
NEEDS_REF = {'S_ref', 'S_ctl', 'A_ref', 'A_ctl', 'P_ref', 'P_ctl', 'REF_ALL', 'CTL_ALL'}
HEAD_SEGMENTS = {'X_C': ('cnn', 'tok', 'stats', 'ring'), 'X_B': ('glob', 'sem'), 'X_glob': ('glob',), 'X_sem': ('sem',), 'X_cnn': ('cnn',),
                 'X_tok': ('tok',), 'X_stats': ('stats',), 'X_ring': ('ring',), 'X_full': ('cnn', 'tok', 'glob', 'stats', 'ring', 'sem')}
HEAD_MAIN = ['X_C', 'X_B', 'X_glob', 'X_sem', 'X_cnn', 'X_tok', 'X_stats', 'X_ring', 'X_full']
HEAD_NOGLOBAL = ['X_cnn', 'X_tok', 'X_stats', 'X_ring', 'X_full']      # the concept-path swap equals the full swap
MG_S = [3, 6]                                        # channels of Mg and S in ELEMENTS order
MAX_SEEDS = 800
DROP_LOGIT = 30.0
N_BINS = 10


# ---------------------------------------------------------------- network and _rest
def forward_net(model, sem):
    """U-Net and aux head exactly as in E2EModel.forward() under the bfloat16 autocast of evaluate()."""
    with torch.no_grad(), torch.autocast(sem.device.type, dtype=torch.bfloat16):
        feats = model.unet.encoder(sem)
        dec = model.unet.decoder(feats)
        maps = torch.sigmoid(model.unet.segmentation_head(dec)).float()
        a = model.aux(dec).float()
    return maps, a, feats[-1].float()


def sem_vector(model, sem):
    """output of the SEM backbone; with pool_region = 0 it depends on the SEM image only, so it is the same for every
    intervention of one droplet and transform."""
    if model.sem_branch is None:
        return None
    assert not model.pool_region
    with torch.no_grad(), torch.autocast(sem.device.type, enabled=False):
        return model.sem_features(sem, None)


class Runner:
    """Calls model._rest with optional interventions and records the head input, the stats_mlp input and the crystals."""

    def __init__(self, model):
        self.model = model
        self._z = self._stat = self._ring_input = None
        self.handles = [model.head.register_forward_pre_hook(self._head_hook), model.stats_mlp.register_forward_pre_hook(self._stat_hook)]

    def close(self):
        for h in self.handles:
            h.remove()

    def _head_hook(self, module, inp):
        self._z = inp[0].detach()

    def _stat_hook(self, module, inp):
        if self._ring_input is not None:                     # R intervention: replace the 29-value input
            return (self._ring_input,)
        self._stat = inp[0].detach()

    def rest(self, maps, a, deep, sem, sem_cache=None, seeds=None, edit=None, ring_input=None):
        """one droplet (batch 1). seeds: (H,W) long seed cores used instead of the predicted ones; edit(crystals, ctx) runs
        after grow(); sem_cache: result of sem_vector(). -> conc (7,) standardised, z (D,), stat (29,), c, out"""
        model, box = self.model, {}

        def grow(lab, comp, emb, film, maps_, rmap, sl=None, feat=None):
            c = E2EModel.grow(model, lab, comp, emb, film, maps_, rmap, sl, feat)
            if c is not None and edit is not None:
                c = edit(c, SimpleNamespace(comp=comp, emb=emb, maps=maps_, rmap=rmap))
            box['c'] = c
            return c

        prev = model.seeds
        model.__dict__['grow'] = grow
        if sem_cache is not None and model.sem_branch is not None:
            model.__dict__['sem_features'] = lambda s, dp: sem_cache
        inst = None
        if seeds is not None:
            model.seeds = 'given'; inst = seeds[None]
        self._z = self._stat = None
        self._ring_input = ring_input
        try:
            with torch.no_grad(), torch.autocast(maps.device.type, enabled=False):
                out = model._rest(maps, a, deep, sem, inst, None)
        finally:
            model.seeds = prev
            model.__dict__.pop('grow', None); model.__dict__.pop('sem_features', None)
            self._ring_input = None
        c = box.get('c')
        return SimpleNamespace(conc=out['conc'][0].float(), z=self._z[0].clone(), stat=None if self._stat is None else self._stat[0].clone(), c=c, out=out,
                               n_seeds=0 if c is None else int(c['ids'].numel()))


def head_forward(model, z):
    """(N,D) head inputs -> (N,7) standardised concentrations."""
    with torch.no_grad(), torch.autocast(z.device.type, enabled=False):
        return model.decode_conc(model.head(z).float())[0]


def stats_forward(model, x):
    with torch.no_grad(), torch.autocast(x.device.type, enabled=False):
        return model.stats_mlp(x)


def swap_segments(seg, z_r, z_d, cond):
    """recipient head inputs with the segments of `cond` taken from the donor (both (N,D), same transforms)."""
    z = z_r.clone()
    for name in HEAD_SEGMENTS[cond]:
        if name in seg:
            a, b = seg[name]
            z[..., a:b] = z_d[..., a:b]
    return z


# ---------------------------------------------------------------- reference instances, regions and phases
def match_reference(c, ref, s):
    """the matching rule of crystal_terms(): per seed the largest reference-instance id among the window pixels within
    d^2 <= 2.5 s^2 of the seed centre (0 = none) and the target region T = that instance inside the valid window."""
    rv = ref.reshape(-1)[c['flat']] * c['valid']
    near = (c['d2'] <= 2.5 * s * s) & c['valid']
    match = (rv * near).max(-1).values
    T = (rv == match[:, None]) & (match[:, None] > 0) & c['valid']
    return match, T


class RefMatch:
    """matching and reference phase labels of one droplet and transform, per seed set ('pred', 'ref', 'ctl'). Labels come
    from crystal_terms(phase_label='ref'); the matching copied above is checked against its count."""

    def __init__(self, targs, eds, drop, ref, s):
        self.targs, self.eds, self.ref, self.s = targs, eds, ref, s
        self.drop = drop
        self.dmean = (eds * drop[None]).sum((1, 2)) / drop.sum().clamp(min=1)
        self.cache = {}

    def get(self, c, key):
        if key not in self.cache:
            match, T = match_reference(c, self.ref, self.s)
            t = crystal_terms(c, self.eds, self.eds, self.dmean, torch.zeros_like(self.ref), self.targs, self.ref)
            n = int((match > 0).sum())
            assert n == t['n_match'], f'matching differs from crystal_terms: {n} != {t["n_match"]}'
            lbl = t['lbl']
            assert bool((lbl[match == 0] < 0).all())
            self.cache[key] = SimpleNamespace(match=match, T=T, lbl=lbl, flat=c['flat'], n_match=n, n_lbl=int((lbl >= 0).sum()))
        m = self.cache[key]
        assert torch.equal(m.flat, c['flat']), f'seed set {key}: the crystals differ from the ones the matching was computed on'
        return m


def exclusive_nearest(T, flat, d2, npix):
    """T (M,O) bool: pixels wanted by M seeds; every pixel goes to the nearest of the seeds that want it (ties: first seed)."""
    ki, oi = T.nonzero(as_tuple=True)
    out = torch.zeros_like(T)
    if not len(ki):
        return out
    px, d = flat[ki, oi], d2[ki, oi]
    dmin = torch.full((npix,), float('inf'), dtype=d.dtype, device=d.device).scatter_reduce(0, px, d, 'amin', include_self=True)
    cand = d == dmin[px]
    kmin = torch.full((npix,), float(T.shape[0]), dtype=torch.float64, device=d.device).scatter_reduce(0, px[cand], ki[cand].double(), 'amin', include_self=True)
    win = cand & (ki.double() == kmin[px])
    out[ki[win], oi[win]] = True
    return out


def own_core(c):
    """(K,O) bool: the seed's own core. c['own'] of grow() is also True at window positions outside the image (their clamped
    pixel index falls on a core at the border), where grow() itself gives A = 0, so the window mask is applied."""
    return c['own'] & c['valid']


def hard_regions(c, npix):
    """(K,O) bool: pixels where A_k is the largest soft assignment of all seeds and larger than the film probability, plus
    the own core."""
    flat, A = c['flat'], c['A']
    best = torch.zeros(npix, dtype=A.dtype, device=A.device).scatter_reduce(0, flat.reshape(-1), A.reshape(-1), 'amax', include_self=True)
    return ((A >= best[flat]) & (A > c['film_p'].reshape(-1)[flat])) | own_core(c)


def _unmatched_rule(c, newA, matched, covered_px, s, npix):
    """unmatched seeds keep the predicted A, zero where covered by the new regions of matched seeds; if less than s^2 pixels
    (sum of A) remain, the seed's own core."""
    flat = c['flat']
    covered = torch.zeros(npix, dtype=torch.bool, device=flat.device)
    covered[covered_px] = True
    un = ~matched
    newA[un] = c['A'][un] * (~covered[flat[un]]).to(newA.dtype)
    small = un & (newA.sum(-1) < s * s)
    newA[small] = own_core(c)[small].to(newA.dtype)
    return newA


def region_reference(c, m, s, npix):
    """matched seeds: A_k = T_k (pixels claimed by several seeds go to the nearest); others see _unmatched_rule.
    -> (A, number of matched seeds left without any pixel, which keep their own core instead)"""
    matched = m.match > 0
    newA = c['A'].clone()
    newA[matched] = exclusive_nearest(m.T[matched], c['flat'][matched], c['d2'][matched], npix).to(newA.dtype)
    newA = _unmatched_rule(c, newA, matched, c['flat'][m.T], s, npix)
    empty = matched & (newA.sum(-1) == 0)
    newA[empty] = own_core(c)[empty].to(newA.dtype)
    return newA, int(empty.sum())


def region_control(c, m, s, npix):
    """same form as region_reference, with the predicted hard region instead of the reference one for the matched seeds."""
    matched = m.match > 0
    hard = hard_regions(c, npix)
    newA = c['A'].clone()
    newA[matched] = hard[matched].to(newA.dtype)
    return _unmatched_rule(c, newA, matched, c['flat'][matched][hard[matched]], s, npix)


def recompute_regions(model, c, A, x):
    """new crystals dict for the soft assignment A, with the formulas of grow() (area >= 1e-4)."""
    flat = c['flat']
    cf = x.comp.reshape(7, -1)[:, flat]
    ef = x.emb.reshape(model.emb, -1)[:, flat]
    rf = x.rmap.reshape(-1)[flat]
    mp = x.maps.reshape(7, -1)[:, flat]
    a = A.sum(-1).clamp(min=1e-4)
    mu = (cf * A).sum(-1).T / a[:, None]
    nu = (ef * A).sum(-1).T / a[:, None]
    r_k = (rf * A).sum(-1) / a
    comp_pred = (mp * A).sum(-1).T / a[:, None]
    logits = model.phase_logits(mu, nu, r_k, a, c['ff'])
    new = dict(c)
    new.update(A=A, area=a, mu=mu, nu=nu, r=r_k, comp_pred=comp_pred, logits=logits, pi=torch.softmax(logits, -1))
    return new


def one_hot(idx, ref):
    return F.one_hot(idx, ref.shape[1]).to(ref.dtype)


def region_edit(model, mode, npix, match=None, key=None, info=None):
    """mode: 'ref' | 'ctl' (need match, key) | 'core' | 'hard'"""
    def edit(c, x):
        s = model.scale
        if mode == 'core':
            A = own_core(c).to(c['A'].dtype)
        elif mode == 'hard':
            A = hard_regions(c, npix).to(c['A'].dtype)
        else:
            m = match.get(c, key)
            if info is not None:
                info.update(matched=m.n_match, labelled=m.n_lbl)
            if mode == 'ref':
                A, empty = region_reference(c, m, s, npix)
                if info is not None:
                    info['zero_fallback'] = empty
            else:
                A = region_control(c, m, s, npix)
        return recompute_regions(model, c, A, x)
    return edit


def phase_edit(mode, match=None, key=None, info=None):
    """mode: 'ref' | 'ctl' (labelled seeds only) | 'swap' (gypsum <-> halite, all) | 'hard' (argmax one-hot, all)"""
    def edit(c, x):
        pi = c['pi']
        if mode == 'swap':
            new = pi[:, [1, 0, 2]]
        elif mode == 'hard':
            new = one_hot(pi.argmax(-1), pi)
        else:
            m = match.get(c, key)
            if info is not None:
                info.update(matched=m.n_match, labelled=m.n_lbl)
            ok = m.lbl >= 0
            new = pi.clone()
            new[ok] = one_hot(m.lbl[ok] if mode == 'ref' else pi[ok].argmax(-1), pi)
        c = dict(c); c['pi'] = new
        return c
    return edit


def chain(*edits):
    def edit(c, x):
        for e in edits:
            c = e(c, x)
        return c
    return edit


# ---------------------------------------------------------------- seeds
def ref_seed_map(ref, salt, s, max_seeds=MAX_SEEDS):
    """identity frame, numpy. One core per reference instance: its pixel of largest salt value (ties: nearest to the
    instance centroid, then row, then column); core = (2s+1)^2 neighbourhood inside the instance; placed from the highest
    peak down without overwriting; at most max_seeds. -> (label map, number of cores)"""
    ref, salt = np.asarray(ref), np.asarray(salt)
    H, W = ref.shape
    lab = np.zeros((H, W), np.int32)
    boxes = ndi.find_objects(ref.astype(np.int32))
    peaks = []
    for i, box in enumerate(boxes, 1):
        if box is None:
            continue
        ys, xs = np.nonzero(ref[box] == i)
        ys, xs = ys + box[0].start, xs + box[1].start
        v = salt[ys, xs]
        top = np.flatnonzero(v == v.max())
        d = np.round((ys[top] - ys.mean()) ** 2 + (xs[top] - xs.mean()) ** 2, 6)
        j = top[np.lexsort((xs[top], ys[top], d))[0]]
        peaks.append((float(v.max()), i, int(ys[j]), int(xs[j])))
    peaks.sort(key=lambda p: (-p[0], p[1]))
    k = 0
    for _, i, y, x in peaks[:max_seeds]:
        win = (slice(max(0, y - s), min(H, y + s + 1)), slice(max(0, x - s), min(W, x + s + 1)))
        w = (ref[win] == i) & (lab[win] == 0)
        if w.any():
            k += 1
            lab[win][w] = k
    return lab, k


def ctl_seed_map(seed_logit, drop_logit, n, s):
    """same form as ref_seed_map from the prediction of this transform: p = seed probability inside the predicted droplet;
    local maxima ((4s+1)^2 window) taken from the highest p, core = (2s+1)^2 neighbourhood where p > min(0.25, peak / 2),
    without overwriting; a maximum already inside an earlier core (plateau of equal values) is not a further seed; stops at
    n seeds. -> (label map (H,W) long on the same device, number placed)"""
    p = torch.sigmoid(seed_logit) * (torch.sigmoid(drop_logit) > 0.5)
    pk = (p == F.max_pool2d(p[None, None], 4 * s + 1, 1, 2 * s)[0, 0]) & (p > 0)
    ys, xs = torch.nonzero(pk, as_tuple=True)
    v = p[ys, xs].cpu().numpy(); ys, xs = ys.cpu().numpy(), xs.cpu().numpy(); q = p.cpu().numpy()
    H, W = q.shape
    lab = np.zeros((H, W), np.int64)
    k = 0
    for j in np.argsort(-v, kind='stable'):                  # ties keep row-major order
        if k >= n:
            break
        y, x = int(ys[j]), int(xs[j])
        if lab[y, x]:
            continue
        win = (slice(max(0, y - s), min(H, y + s + 1)), slice(max(0, x - s), min(W, x + s + 1)))
        w = (q[win] > min(0.25, 0.5 * float(v[j]))) & (lab[win] == 0)
        k += 1
        lab[win][w] = k
    return torch.from_numpy(lab).to(seed_logit.device), k


def random_seed_map(mask, n, rng, s):
    """identity frame, numpy: n full (2s+1)^2 cores with random centres inside `mask`, centres at least 2s+1 pixels apart
    in the maximum norm (so also in Euclidean distance; cores never overlap). -> (label map, number placed)"""
    mask = np.asarray(mask, bool)
    H, W = mask.shape
    lab = np.zeros((H, W), np.int32)
    blocked = np.zeros((H, W), bool)
    pix = np.flatnonzero(mask)
    k = 0
    if n > 0 and len(pix):
        for j in rng.permutation(len(pix)):
            y, x = divmod(int(pix[j]), W)
            if blocked[y, x]:
                continue
            k += 1
            lab[max(0, y - s):y + s + 1, max(0, x - s):x + s + 1] = k
            blocked[max(0, y - 2 * s):y + 2 * s + 1, max(0, x - 2 * s):x + 2 * s + 1] = True
            if k == n:
                break
    return lab, k


# ---------------------------------------------------------------- droplet, maps, ring statistics
def set_droplet(a, mask):
    """aux output with channel 0 set to +30 inside the mask (H,W) and -30 outside."""
    a = a.clone()
    a[:, 0] = torch.where(mask[None], a.new_tensor(DROP_LOGIT), a.new_tensor(-DROP_LOGIT))
    return a


def shrink_mask(mask, factor=1 / math.sqrt(2)):
    """binary mask scaled about its centroid by `factor` (area x factor^2), nearest neighbour."""
    if not mask.any():
        return mask.clone()
    H, W = mask.shape
    ys, xs = torch.nonzero(mask, as_tuple=True)
    cy, cx = ys.double().mean(), xs.double().mean()
    sy = torch.round(cy + (torch.arange(H, device=mask.device, dtype=torch.float64) - cy) / factor).long()
    sx = torch.round(cx + (torch.arange(W, device=mask.device, dtype=torch.float64) - cx) / factor).long()
    oky, okx = (sy >= 0) & (sy < H), (sx >= 0) & (sx < W)
    return mask[sy.clamp(0, H - 1)][:, sx.clamp(0, W - 1)] & oky[:, None] & okx[None, :]


def smooth01(x, s):
    """Gaussian blur sigma = 2 s pixels, clipped to [0, 1] (reference maps and their same-form control)."""
    return gblur(x, 2.0 * s).clamp(0, 1)


def replace_channels(maps, new, channels):
    out = maps.clone()
    out[:, channels] = new[:, channels]
    return out


def ref_ring_stat(model, dp, rmap, eds, stat_orig):
    """29-value ring statistics: 28 zone log means of the (unsmoothed) reference maps with the model's droplet and radial
    zones, and the model's own log droplet area (the 29th value). dp, rmap (1,H,W); eds (1,7,H,W); stat_orig (29,)."""
    assert model.map_stats and not model.substrate_stats
    ws = [dp, dp * (rmap < 0.5), dp * (rmap >= 0.5) * (rmap < 0.85), dp * (rmap >= 0.85)]
    zone = [(eds * w[:, None]).sum((2, 3)) / w.sum((1, 2)).clamp(min=1)[:, None] for w in ws]
    return torch.cat([(z + EPS).log() for z in zone] + [stat_orig[None, 28:29]], 1)


# ---------------------------------------------------------------- aligned donor maps (X-M)
def droplet_geom(drop_logit):
    """(area, row centroid, column centroid) of the predicted droplet (probability > 0.5) of one transform."""
    m = torch.sigmoid(drop_logit) > 0.5
    n = int(m.sum())
    if n == 0:
        return (0.0, 0.0, 0.0)
    ys, xs = torch.nonzero(m, as_tuple=True)
    return (float(n), float(ys.double().mean()), float(xs.double().mean()))


def align_maps(donor_maps, geom_donor, geom_recipient):
    """x_d = c_d + (x - c_r) R_d / R_r, bilinear sampling, border values outside. -> (maps (1,7,H,W), True if one of the
    droplets is empty and the maps are returned unmoved)"""
    (ad, cyd, cxd), (ar, cyr, cxr) = geom_donor, geom_recipient
    if ad == 0 or ar == 0:
        return donor_maps, True
    H, W = donor_maps.shape[-2:]
    k = math.sqrt(ad / ar)                                                    # ratio of the equivalent radii
    y = torch.arange(H, device=donor_maps.device, dtype=torch.float64)
    x = torch.arange(W, device=donor_maps.device, dtype=torch.float64)
    sy = cyd + (y - cyr) * k; sx = cxd + (x - cxr) * k
    gy = (2 * sy / (H - 1) - 1).float(); gx = (2 * sx / (W - 1) - 1).float()
    grid = torch.stack([gx[None, :].expand(H, W), gy[:, None].expand(H, W)], -1)[None]
    return F.grid_sample(donor_maps, grid, mode='bilinear', padding_mode='border', align_corners=True), False


def pack(x):
    """bfloat16 copy if it is lossless (outputs of the autocast network are), else the tensor itself."""
    y = x.to(torch.bfloat16)
    return y if torch.equal(y.float(), x) else x.clone()


# ---------------------------------------------------------------- node-level conditions of one droplet and transform
def node_conditions(M, runner, d, orig, conditions):
    """d: namespace of one droplet in one transform: sem (1,3,H,W), eds (7,H,W), eds_identity (7,H,W), tf (the transform),
    drop (H,W), refseed (H,W) long, n_ref, randseed (H,W) long or None, maps, a, deep, sem_cache, match (RefMatch).
    -> {condition: dict(pred (7,), n_seeds[, matched, labelled, zero_fallback, ctl_seeds])} for the _rest conditions and
    R_ref (R_donor needs the donor and is added by the caller)."""
    model = M.model
    s = model.scale
    H, W = d.maps.shape[-2:]
    npix = H * W
    maps, a = d.maps, d.a
    dp_bin = torch.sigmoid(a[0, 0]) > 0.5
    memo = {}

    def run(maps_=None, a_=None, seeds=None, edit=None):
        return runner.rest(maps if maps_ is None else maps_, a if a_ is None else a_, d.deep, d.sem, d.sem_cache, seeds=seeds, edit=edit)

    def ctl_seeds():
        if 'ctl' not in memo:
            memo['ctl'] = ctl_seed_map(a[0, 2], a[0, 0], d.n_ref, s)
        return memo['ctl']

    def ref_maps():
        if 'ref_maps' not in memo:                          # smoothed in the identity frame, then transformed
            memo['ref_maps'] = d.tf(smooth01(d.eds_identity, s))[None]
        return memo['ref_maps']

    out = {}
    for cond in conditions:
        if cond == 'R_donor':
            continue
        info = {}
        if cond in NEEDS_REF and d.n_ref == 0:
            out[cond] = dict(pred=orig.conc, n_seeds=orig.n_seeds)
            continue
        if cond == 'D_ref':
            r = run(a_=set_droplet(a, d.drop > 0.5))
        elif cond == 'D_ctl':
            r = run(a_=set_droplet(a, dp_bin))
        elif cond == 'D_destr':
            r = run(a_=set_droplet(a, shrink_mask(dp_bin)))
        elif cond == 'S_ref':
            r = run(seeds=d.refseed)
        elif cond == 'S_ctl':
            lab, n = ctl_seeds(); r = run(seeds=lab); info['ctl_seeds'] = n
        elif cond == 'S_destr':
            r = run(seeds=d.randseed)
        elif cond in ('A_ref', 'A_ctl'):
            r = run(edit=region_edit(model, cond[2:], npix, d.match, 'pred', info))
        elif cond == 'A_destr':
            r = run(edit=region_edit(model, 'core', npix))
        elif cond in ('P_ref', 'P_ctl'):
            r = run(edit=phase_edit(cond[2:], d.match, 'pred', info))
        elif cond == 'P_destr':
            r = run(edit=phase_edit('swap'))
        elif cond == 'M_ref':
            r = run(maps_=ref_maps())
        elif cond == 'M_refMgS':
            r = run(maps_=replace_channels(maps, ref_maps(), MG_S))
        elif cond == 'M_ctl':
            r = run(maps_=smooth01(maps, s))
        elif cond == 'M_ctlMgS':
            r = run(maps_=replace_channels(maps, smooth01(maps, s), MG_S))
        elif cond == 'H':
            r = run(a_=set_droplet(a, dp_bin), edit=chain(region_edit(model, 'hard', npix), phase_edit('hard')))
        elif cond == 'REF_ALL':
            r = run(maps_=ref_maps(), a_=set_droplet(a, d.drop > 0.5), seeds=d.refseed,
                    edit=chain(region_edit(model, 'ref', npix, d.match, 'ref', info), phase_edit('ref', d.match, 'ref')))
        elif cond == 'CTL_ALL':
            lab, n = ctl_seeds(); info['ctl_seeds'] = n
            r = run(maps_=smooth01(maps, s), a_=set_droplet(a, dp_bin), seeds=lab,
                    edit=chain(region_edit(model, 'ctl', npix, d.match, 'ctl', info), phase_edit('ctl', d.match, 'ctl')))
        elif cond == 'R_ref':
            dp = torch.sigmoid(a[:, 0])
            x = ref_ring_stat(model, dp, model.radial_map(dp), d.eds[None], orig.stat)
            z = orig.z.clone()[None]
            lo, hi = M.seg['ring']
            z[:, lo:hi] = stats_forward(model, x)
            out[cond] = dict(pred=head_forward(model, z)[0], n_seeds=orig.n_seeds)
            continue
        else:
            raise ValueError(cond)
        out[cond] = dict(pred=r.conc, n_seeds=r.n_seeds, **info)
    return out


# ---------------------------------------------------------------- identity-frame intermediate outputs
def _label_map(ki, px, ids, npix):
    """pixel -> seed id of the first (lowest k) seed among the (k, pixel) entries."""
    K = len(ids)
    k = torch.full((npix,), float(K), dtype=torch.float64, device=px.device).scatter_reduce(0, px, ki.double(), 'amin', include_self=True).long()
    lut = torch.cat([ids, ids.new_zeros(1)])
    return lut[k]


def identity_outputs(model, res, eds, drop, n_bins=N_BINS):
    """intermediate outputs of the unmodified identity forward pass `res` (Runner.rest result) of one droplet."""
    out, c = res.out, res.c
    seeds, dp, rmap, maps = out['inst'][0], out['dp'][0], out['rmap'][0], out['maps'][0]
    H, W = dp.shape
    npix = H * W
    inside = (dp > 0.5)
    g = (drop > 0.5)
    iou = float((inside & g).sum()) / (float((inside | g).sum()) + 1e-6)
    if c is None:
        half = argm = torch.zeros(npix, dtype=torch.long, device=dp.device)
        ids = torch.zeros(0, dtype=torch.long); K = 0
        per = {k: np.zeros(sh, np.float32) for k, sh in (('pi', (0, 3)), ('r', (0,)), ('area', (0,)), ('att', (0,)), ('mu', (0, 7)), ('comp_pred', (0, 7)))}
        frac = np.zeros(3, np.float32)
    else:
        flat, A, ids = c['flat'], c['A'], c['ids']
        K = int(ids.numel())
        ki, oi = torch.nonzero(A >= 0.5, as_tuple=True)
        half = _label_map(ki, flat[ki, oi], ids, npix)
        best = torch.zeros(npix, dtype=A.dtype, device=A.device).scatter_reduce(0, flat.reshape(-1), A.reshape(-1), 'amax', include_self=True)
        ki, oi = torch.nonzero((A >= best[flat]) & (A > c['film_p'].reshape(-1)[flat]), as_tuple=True)
        argm = _label_map(ki, flat[ki, oi], ids, npix)
        per = {k: c[k].float().cpu().numpy() for k in ('pi', 'r', 'area', 'att', 'mu', 'comp_pred')}
        frac = ((c['area'][:, None] * c['pi']).sum(0) / dp.sum().clamp(min=1)).float().cpu().numpy()
    bins = (rmap.clamp(0, 0.999) * n_bins).long().flatten()
    w = inside.flatten().float()
    n = torch.zeros(n_bins, device=dp.device).index_add(0, bins, w).clamp(min=1)
    prof = lambda x: (torch.zeros(7, n_bins, device=dp.device).index_add(1, bins, x.flatten(1) * w) / n).float().cpu().numpy()
    i16 = lambda x: x.reshape(H, W).cpu().numpy().astype(np.int16)
    return dict(seeds=i16(seeds), region_half=i16(half), region_argmax=i16(argm), droplet=inside.cpu().numpy(), ids=ids.cpu().numpy().astype(np.int32),
                n_crystals=K, drop_iou=iou, drop_area=float(inside.sum()), phase_frac=frac, prof_pred=prof(maps), prof_ref=prof(smooth01(eds, model.scale)), **per)
