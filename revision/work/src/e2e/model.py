"""End-to-end concentration model with interpretable intermediate outputs.

  SEM (448, or 896 with size=896) -> U-Net ResNet-34 (initialised from the Step 2 model)
    Step 1  droplet head: droplet probability; soft centroid + equivalent radius -> radial coordinate map
    Step 2  element maps (7, sigmoid), as in Step 2
    Step 3  differentiable phase-prototype region competition ("soft region competition"):
              seeds  = SEM-only crystal instances (crystal_ds3 lab448, cores are fixed)
              every pixel within R px of a seed is softly assigned to one seed or to the film:
                logit_k(p) = -d^2 / 2s^2 - |c(p) - mu_k|^2 / tc - |e(p) - nu_k|^2 - g * sum_j pi_kj |c(p) - P_j|^2 / tc
                logit_0(p) = film logit (learned head)
              c = predicted log-enrichment composition, e = learned embedding, mu/nu = region means,
              P_j = learnable phase prototypes (initialised from the EDS phase centroids: gypsum, halite, other),
              pi_k = phase probabilities  (prototype distance + radial prior + small residual MLP);
              2 rounds (grow -> update region means and phases -> grow)
    Step 4  concentration head: concept CNN on [maps, droplet, radial, phase maps] + gated-attention pooling
            over crystal tokens + global SEM feature -> 7 standardised concentrations

Revision options (all off by default; the default model has the same parameters as before):
  size=896         every pixel-based parameter is given in 448-px units and scaled by size // 448: window radius R,
                   fixed_disk radius, seed local-maximum window (5x5 -> 9x9) and seed core (3x3 -> 5x5), concept-CNN
                   pooling (2 -> 4), SEM-branch pooling (2 -> 4, so the branch still sees 224 px unless sem_full), and
                   crystal / droplet areas enter the log-area features divided by (size // 448)^2.
  pool_region      both global vectors are averaged only inside the predicted droplet probability (detached weights).
  substrate_stats  map statistics also get, per element, log(mean inside zone / mean outside droplet) for the whole
                   droplet, centre, middle and rim zones (plus log droplet area if map_stats is off).
  sem_backbone     timm backbone of the SEM branch.
  no_global        neither global vector (U-Net deepest features, SEM branch) reaches the concentration head.
  detach_concepts  the concentration head receives detached concept inputs, so the concentration loss cannot change
                   the concept-producing parts (U-Net, aux head, region growth and phase parameters).
"""
import math
import re

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import segmentation_models_pytorch as smp

EPS = 1e-3
# design levels (mM) of the varied salts, full factorial 5 x 5 x 5: NaHCO3, CaCl2, MgSO4
SALT_LEVELS = [[0.25, 0.5, 0.75, 1.0, 2.0], [0.5, 0.75, 1.0, 1.5, 2.0], [0.25, 0.5, 0.75, 1.0, 2.0]]
MGCL2 = 0.25
# SEM-branch names without a weight tag -> the tag of the weights used by this project's baselines (timm's own default differs)
SEM_TAGS = {'swin_tiny_patch4_window7_224': 'swin_tiny_patch4_window7_224.ms_in22k_ft_in1k',
            'convnext_tiny': 'convnext_tiny.fb_in22k_ft_in1k', 'convnext_small': 'convnext_small.fb_in22k_ft_in1k'}
# modules that belong to the concentration head; every other parameter produces concepts
CONC_MODULES = ('concept_cnn', 'stats_mlp', 'tok', 'pool', 'glob', 'sem_branch', 'sem_proj', 'head')
MIN_REGION_COVER = 0.01   # pool_region: below this mean predicted droplet probability the mask counts as empty


def region_weights(dp, hw, min_cover=MIN_REGION_COVER):
    """Predicted droplet probability (B,H,W) -> detached pooling weights (B,1,h,w) on the feature grid hw (area average).
    Where the predicted droplet is (nearly) empty the weights are uniform, i.e. plain global average pooling."""
    w = F.adaptive_avg_pool2d(dp.detach()[:, None].float(), tuple(hw))
    empty = w.mean((1, 2, 3), keepdim=True) < min_cover
    return torch.where(empty, torch.ones_like(w), w)


def region_pool(x, dp):
    """x (B,C,h,w) -> (B,C,1,1): average of x weighted by the predicted droplet probability."""
    w = region_weights(dp, x.shape[-2:])
    return (x * w).sum((2, 3), keepdim=True) / w.sum((2, 3), keepdim=True)


def salts_to_elements(s):
    """s (B,3) mM NaHCO3, CaCl2, MgSO4 -> (B,7) mM in ELEMENTS order C, Ca, Cl, Mg, Na, O, S."""
    na, ca, mg = s[:, 0], s[:, 1], s[:, 2]
    return torch.stack([na, ca, 2 * MGCL2 + 2 * ca, MGCL2 + mg, na, 3 * na + 4 * mg, mg], 1)


class GatedAttention(nn.Module):
    def __init__(self, d, h=64):
        super().__init__()
        self.V = nn.Linear(d, h); self.U = nn.Linear(d, h); self.w = nn.Linear(h, 1)

    def forward(self, x):                          # x (K, d) -> (d,), weights (K,)
        a = self.w(torch.tanh(self.V(x)) * torch.sigmoid(self.U(x))).squeeze(-1)
        a = torch.softmax(a, 0)
        return (a[:, None] * x).sum(0), a


class E2EModel(nn.Module):
    def __init__(self, proto_init, n_phase=3, emb=8, R=10, iters=2, pretrained=True, use_crystals=True, seeds='given', seed_thr=0.5, max_seeds=800, head_dropout=0.2, sem_branch=False, map_stats=False, phase_feat=False, conc_mode='el', sem_full=False, no_radial=False, fixed_disk=0.0, pool='gated', no_concept=False,
                 size=448, pool_region=False, substrate_stats=False, sem_backbone='resnet50', no_global=False, detach_concepts=False):
        super().__init__()
        assert size in (448, 896), size
        self.size, self.scale = size, size // 448      # pixel-based parameters below are given in 448-px units
        R, fixed_disk = R * self.scale, fixed_disk * self.scale
        self.pool_region, self.substrate_stats, self.no_global, self.detach_concepts = pool_region, substrate_stats, no_global, detach_concepts
        self.unet = smp.Unet('resnet34', encoder_weights='imagenet' if pretrained else None, in_channels=3, classes=7, activation=None)
        self.aux = nn.Sequential(nn.Conv2d(16, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.Conv2d(32, 3 + emb, 1))
        self.seeds, self.seed_thr, self.max_seeds = seeds, seed_thr, max_seeds
        self.emb, self.R, self.iters, self.n_phase, self.use_crystals = emb, R, iters, n_phase, use_crystals
        dy, dx = np.mgrid[-R:R + 1, -R:R + 1]
        keep = dy ** 2 + dx ** 2 <= R * R
        self.register_buffer('off', torch.tensor(np.stack([dy[keep], dx[keep]], 1), dtype=torch.long))
        self.log_s = nn.Parameter(torch.tensor(math.log(R / 2.5)))
        self.log_tc = nn.Parameter(torch.tensor(0.0))
        self.g = nn.Parameter(torch.tensor(0.3))
        self.kappa = nn.Parameter(torch.tensor(1.0))      # weight of the predicted salt-crystal logit in the growth cost
        self.proto = nn.Parameter(torch.as_tensor(proto_init, dtype=torch.float32).clone())    # (P, 7) log-enrichment
        self.log_tp = nn.Parameter(torch.tensor(0.0))
        self.radial = nn.Sequential(nn.Linear(1, 16), nn.GELU(), nn.Linear(16, n_phase))
        self.map_stats, self.phase_feat = map_stats, phase_feat
        fd = 16 if phase_feat else 0
        self.phase_res = nn.Sequential(nn.Linear(7 + emb + 2 + fd, 32), nn.GELU(), nn.Linear(32, n_phase))
        nn.init.zeros_(self.phase_res[-1].weight); nn.init.zeros_(self.phase_res[-1].bias)
        cin = 7 + 2 + n_phase
        self.concept_cnn = nn.Sequential(
            nn.Conv2d(cin, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.AdaptiveAvgPool2d(8),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.AdaptiveAvgPool2d(4), nn.Flatten())
        dt = 7 + n_phase + 2 + 7 + fd
        if map_stats or substrate_stats:
            n_stat = (7 * 4 + 1 if map_stats else 0) + (7 * 4 + (0 if map_stats else 1) if substrate_stats else 0)
            self.stats_mlp = nn.Sequential(nn.Linear(n_stat, 64), nn.GELU())
        self.tok = nn.Sequential(nn.Linear(dt, 64), nn.GELU(), nn.Linear(64, 64), nn.GELU())
        self.pool = GatedAttention(64)
        if not no_global:
            self.glob = nn.Sequential(nn.Linear(512, 128), nn.GELU())
        self.sem_branch = None
        self.pool_mode, self.no_concept = pool, no_concept   # ablations: mean pooling instead of gated attention; zero the concept-CNN stream
        self.no_radial = no_radial           # ablation: phase classifier without the radial prior / radial position input
        self.fixed_disk = fixed_disk         # ablation: >0 replaces learned growth by a fixed disk of this radius (px) around each seed
        self.sem_full = sem_full             # True: the SEM branch sees the 448 px SEM instead of the 2x average-pooled 224 px one
        if sem_branch and not no_global:     # separate ImageNet backbone (ResNet-50 by default) on the 224 SEM
            import timm
            name = SEM_TAGS.get(sem_backbone, sem_backbone)
            kw = {}
            if re.search(r'swin|vit|deit|beit|eva', name):       # transformers need the actual input size (224 unless sem_full)
                kw['img_size'] = size if sem_full else size // (2 * self.scale)
            if re.match(r'vit_|deit', name):      # plain ViT: keep the checkpoint's final norm and average the patch tokens
                kw['fc_norm'] = False
            self.sem_branch = timm.create_model(name, pretrained=pretrained, num_classes=0, global_pool='avg', **kw)
            dim = getattr(self.sem_branch, 'head_hidden_size', None) or self.sem_branch.num_features
            self.sem_proj = nn.Sequential(nn.Linear(dim, 256), nn.GELU())
        self.head = nn.Sequential(nn.Linear(1024 + 64 + (0 if no_global else 128) + n_phase + 1 + (256 if self.sem_branch is not None else 0) + (64 if map_stats or substrate_stats else 0), 256), nn.LayerNorm(256), nn.GELU(), nn.Dropout(head_dropout),
                                  nn.Linear(256, {'el': 7, 'salt': 3, 'log': 3, 'cls': 3 * len(SALT_LEVELS[0])}[conc_mode]))
        self.conc_mode = conc_mode
        # conc_mode != 'el': the head predicts the three varied salts (NaHCO3, CaCl2, MgSO4; MgCl2 is fixed at 0.25 mM in every recipe)
        # and the 7 element concentrations follow exactly from the stoichiometry (salts_to_elements). Stats are set by set_conc_stats().
        self.register_buffer('y_mean', torch.zeros(7)); self.register_buffer('y_std', torch.ones(7))
        self.register_buffer('s_mean', torch.zeros(3)); self.register_buffer('s_std', torch.ones(3))
        self.register_buffer('levels', torch.tensor(SALT_LEVELS, dtype=torch.float32))      # (3, L)

    def set_conc_stats(self, y_mean, y_std):
        self.y_mean.copy_(y_mean); self.y_std.copy_(y_std)
        sm, ss = torch.stack([y_mean[0], y_mean[1], y_mean[6]]), torch.stack([y_std[0], y_std[1], y_std[6]])
        if self.conc_mode == 'log':        # log-salt stats from the level grid (balanced design)
            lv = self.levels.log(); sm, ss = lv.mean(1), lv.std(1)
        self.s_mean.copy_(sm); self.s_std.copy_(ss)

    def decode_conc(self, raw):
        """head output -> standardised 7-element concentrations (same scale as the 'el' head), plus level logits for 'cls'."""
        if self.conc_mode == 'el':
            return raw, None
        lg = None
        if self.conc_mode == 'salt':
            s = raw * self.s_std + self.s_mean
        elif self.conc_mode == 'log':
            s = (raw * self.s_std + self.s_mean).exp()
        else:
            lg = raw.view(-1, 3, self.levels.shape[1])
            s = (lg.softmax(-1) * self.levels[None]).sum(-1)
        return (salts_to_elements(s) - self.y_mean) / self.y_std, lg

    @classmethod
    def from_args(cls, a, proto, pretrained=True):
        """Model of a run from its argument dict (vars(train.py args) or checkpoint['args']); missing keys mean the old behaviour."""
        g = a.get
        return cls(proto, R=a['R'], iters=a['iters'], emb=a['emb'], use_crystals=not g('no_crystals', False), seeds=g('seeds', 'given'),
                   seed_thr=a['seed_thr'], head_dropout=a['head_dropout'], sem_branch=bool(g('sem_branch', 0)), map_stats=bool(g('map_stats', 0)),
                   phase_feat=bool(g('phase_feat', 0)), conc_mode=g('conc_mode', 'el'), sem_full=bool(g('sem_full', 0)),
                   no_radial=bool(g('no_radial', 0)), fixed_disk=g('fixed_disk', 0.0), pool=g('pool', 'gated'), no_concept=bool(g('no_concept', 0)),
                   size=g('size', 448), pool_region=bool(g('pool_region', 0)), substrate_stats=bool(g('substrate_stats', 0)),
                   sem_backbone=g('sem_backbone', 'resnet50'), no_global=bool(g('no_global', 0)), detach_concepts=bool(g('detach_concepts', 0)),
                   pretrained=pretrained)

    # ------------------------------------------------------------------ helpers
    def conc_params(self):
        """Parameters of the concentration head (including its own token / pooling / feature layers)."""
        return [p for n, p in self.named_parameters() if n.split('.')[0] in CONC_MODULES]

    def concept_params(self):
        """Parameters that produce the intermediate outputs (U-Net, aux head, region growth, phase classifier)."""
        return [p for n, p in self.named_parameters() if n.split('.')[0] not in CONC_MODULES]

    def backbone_params(self):
        return list(self.unet.parameters())

    def head_params(self):
        ids = {id(p) for p in self.backbone_params()}
        return [p for p in self.parameters() if id(p) not in ids]

    @staticmethod
    def radial_map(dp):
        B, H, W = dp.shape
        yy = torch.arange(H, device=dp.device, dtype=dp.dtype)[None, :, None]
        xx = torch.arange(W, device=dp.device, dtype=dp.dtype)[None, None, :]
        m = dp.sum((1, 2)).clamp(min=1.0)
        cy = (dp * yy).sum((1, 2)) / m; cx = (dp * xx).sum((1, 2)) / m
        rad = (m / math.pi).sqrt()
        return ((yy - cy[:, None, None]) ** 2 + (xx - cx[:, None, None]) ** 2).sqrt() / rad[:, None, None]

    def phase_logits(self, mu, nu, r, area, ff=None):
        area = area / self.scale ** 2                                               # pixel area -> 448-px units
        d = ((mu[:, None, :] - self.proto[None]) ** 2).mean(-1)                    # (K, P)
        if self.no_radial:
            r = torch.zeros_like(r)
            return -d / self.log_tp.exp() + self.phase_res(torch.cat([mu, nu, r[:, None], area.clamp(min=1).log()[:, None]] + ([ff] if ff is not None else []), 1))
        return -d / self.log_tp.exp() + self.radial(r[:, None]) + self.phase_res(torch.cat([mu, nu, r[:, None], area.clamp(min=1).log()[:, None]] + ([ff] if ff is not None else []), 1))

    def grow(self, lab, comp, emb, film, maps, rmap, sl=None, feat=None):
        """One image. lab (H,W) long seed cores; comp (7,H,W); emb (D,H,W); film (H,W) logit; maps (7,H,W); rmap (H,W)."""
        H, W = lab.shape
        dev = comp.device
        M = int(lab.max().item()) + 1
        lf = lab.reshape(-1)
        cnt = torch.bincount(lf, minlength=M).float()
        ids = torch.nonzero(cnt[1:] > 0).squeeze(1) + 1
        K = ids.numel()
        if K == 0:
            return None
        yy, xx = torch.meshgrid(torch.arange(H, device=dev), torch.arange(W, device=dev), indexing='ij')
        sy = torch.zeros(M, device=dev).index_add_(0, lf, yy.reshape(-1).float())[ids] / cnt[ids]
        sx = torch.zeros(M, device=dev).index_add_(0, lf, xx.reshape(-1).float())[ids] / cnt[ids]
        py = sy.round().long()[:, None] + self.off[None, :, 0]
        px = sx.round().long()[:, None] + self.off[None, :, 1]
        valid = (py >= 0) & (py < H) & (px >= 0) & (px < W)
        flat = (py.clamp(0, H - 1) * W + px.clamp(0, W - 1))                         # (K, O)
        d2 = (py.float() - sy[:, None]) ** 2 + (px.float() - sx[:, None]) ** 2
        lab_at = lf[flat]
        own = lab_at == ids[:, None]
        other = (lab_at > 0) & ~own
        valid = valid & ~other
        cf = comp.reshape(7, -1)[:, flat]                                           # (7, K, O)
        ef = emb.reshape(self.emb, -1)[:, flat]
        f0 = film.reshape(-1)
        # region means initialised on the seed cores
        w = own.float()
        mu = (cf * w).sum(-1).T / w.sum(-1, keepdim=True).clamp(min=1)              # (K, 7)
        nu = (ef * w).sum(-1).T / w.sum(-1, keepdim=True).clamp(min=1)
        s2 = (2 * self.log_s).exp(); tc = self.log_tc.exp()
        rf = rmap.reshape(-1)[flat]
        ff_all = feat.reshape(feat.shape[0], -1)[:, flat] if feat is not None else None
        ff = None
        sf = sl.reshape(-1)[flat] if sl is not None else 0.0
        pi = None
        if self.fixed_disk > 0:              # ablation: fixed disk regions, no learned growth
            A = ((d2 <= self.fixed_disk ** 2) & valid).float()
            a = A.sum(-1).clamp(min=1e-4)
            mu = (cf * A).sum(-1).T / a[:, None]; nu = (ef * A).sum(-1).T / a[:, None]; r_k = (rf * A).sum(-1) / a
            if ff_all is not None: ff = (ff_all * A).sum(-1).T / a[:, None]
            cover = torch.zeros(H * W, device=dev).scatter_reduce(0, flat.reshape(-1), A.reshape(-1), 'amax', include_self=True)
            p0 = (1 - cover).view(H, W) * 0.98 + 0.01 + 0 * f0.view(H, W)
            mp = maps.reshape(7, -1)[:, flat]; comp_pred = (mp * A).sum(-1).T / a[:, None]
            logits = self.phase_logits(mu, nu, r_k, a, ff)
            return dict(ids=ids, flat=flat, A=A, area=a, mu=mu, nu=nu, r=r_k, comp_pred=comp_pred, logits=logits,
                        ff=ff, pi=torch.softmax(logits, -1), film_p=p0, own=own, d2=d2, valid=valid)
        for t in range(self.iters):
            l = -d2 / (2 * s2) - ((cf - mu.T[:, :, None]) ** 2).mean(0) / tc - ((ef - nu.T[:, :, None]) ** 2).mean(0)
            l = l + self.kappa * sf
            if pi is not None:
                dp_ = ((cf[:, :, :, None] - self.proto.T[:, None, None, :]) ** 2).mean(0)   # (K, O, P)
                l = l - self.g * (dp_ * pi[:, None, :]).sum(-1) / tc
            l = torch.where(own, l.clamp(min=8.0), l)
            l = torch.where(valid, l, torch.full_like(l, -1e4))
            m = f0.detach().clone().scatter_reduce(0, flat.reshape(-1), l.detach().reshape(-1), 'amax', include_self=True)
            e = (l - m[flat]).exp() * valid
            Z = (f0 - m).exp().index_add(0, flat.reshape(-1), e.reshape(-1))
            A = e / Z[flat]                                                           # (K, O)
            a = A.sum(-1).clamp(min=1e-4)
            mu = (cf * A).sum(-1).T / a[:, None]
            nu = (ef * A).sum(-1).T / a[:, None]
            r_k = (rf * A).sum(-1) / a
            if ff_all is not None: ff = (ff_all * A).sum(-1).T / a[:, None]
            pi = torch.softmax(self.phase_logits(mu, nu, r_k, a, ff), -1)
        p0 = (f0 - m).exp() / Z                                                        # film probability (all pixels)
        mp = maps.reshape(7, -1)[:, flat]
        comp_pred = (mp * A).sum(-1).T / a[:, None]                                    # (K, 7) predicted crystal mean map value
        logits = self.phase_logits(mu, nu, r_k, a, ff)
        return dict(ids=ids, flat=flat, A=A, area=a, mu=mu, nu=nu, r=r_k, comp_pred=comp_pred, logits=logits,
                    ff=ff, pi=torch.softmax(logits, -1), film_p=p0.view(H, W), own=own, d2=d2, valid=valid)

    @torch.no_grad()
    def seed_instances(self, p):
        """p (B,H,W) salt-crystal probability -> seed cores (B,H,W) long: local maxima (5x5) above seed_thr,
        core = 3x3 neighbourhood of the peak where p > seed_thr / 2; at most max_seeds per image (highest p).
        At size 896 the windows are 9x9 and 5x5 (same physical size)."""
        B, H, W = p.shape
        s = self.scale
        pk = (p == F.max_pool2d(p[:, None], 4 * s + 1, 1, 2 * s)[:, 0]) & (p > self.seed_thr)
        offs = [0] + [d for r in range(1, s + 1) for d in (-r, r)]
        lab = torch.zeros(B, H, W, dtype=torch.long, device=p.device)
        for b in range(B):
            ys, xs = torch.nonzero(pk[b], as_tuple=True)
            if ys.numel() > self.max_seeds:
                o = p[b, ys, xs].argsort(descending=True)[:self.max_seeds]; ys, xs = ys[o], xs[o]
            ids = torch.arange(1, ys.numel() + 1, device=p.device)
            for dy in offs:
                for dx in offs:
                    y, x = (ys + dy).clamp(0, H - 1), (xs + dx).clamp(0, W - 1)
                    ok = (lab[b, y, x] == 0) & (p[b, y, x] > self.seed_thr / 2)
                    lab[b, y[ok], x[ok]] = ids[ok]
        return lab

    # ------------------------------------------------------------------ forward
    def _concept(self, x):
        """A concept tensor on its way into the concentration head."""
        return x.detach() if self.detach_concepts else x

    def sem_features(self, sem, dp):
        """SEM-branch vector (B, C); with pool_region its spatial feature grid / token grid is pooled inside the predicted droplet."""
        x = sem if self.sem_full else F.avg_pool2d(sem, 2 * self.scale)
        m = self.sem_branch
        if not self.pool_region:
            return m(x)
        f = m.forward_features(x)
        C = m.num_features
        if f.dim() == 4 and f.shape[1] == C:                      # (B,C,h,w): convolutional backbones
            f = region_pool(f, dp)
        elif f.dim() == 4 and f.shape[-1] == C:                   # (B,h,w,C): Swin
            f = region_pool(f.permute(0, 3, 1, 2), dp).permute(0, 2, 3, 1)
        elif f.dim() == 3 and f.shape[-1] == C:                   # (B,prefix+h*w,C): ViT; class / register tokens are kept
            n = m.num_prefix_tokens
            ph, pw = m.patch_embed.patch_size
            tok = f[:, n:].transpose(1, 2).reshape(f.shape[0], C, x.shape[-2] // ph, x.shape[-1] // pw)
            f = torch.cat([f[:, :n], region_pool(tok, dp).flatten(2).transpose(1, 2)], 1)
        else:
            raise ValueError(f'pool_region: unsupported feature shape {tuple(f.shape)}')
        return m.forward_head(f)                                  # average over one position, then the backbone's own norm

    def forward(self, sem, inst):
        feats = self.unet.encoder(sem)
        dec = self.unet.decoder(feats)
        maps = torch.sigmoid(self.unet.segmentation_head(dec)).float()
        a = self.aux(dec).float()
        with torch.autocast(maps.device.type, enabled=False):
            return self._rest(maps, a, feats[-1].float(), sem, inst, dec.float() if self.phase_feat else None)

    def _rest(self, maps, a, deep, sem, inst, dec=None):
        drop_logit, film_logit, seed_logit, emb = a[:, 0], a[:, 1], a[:, 2], a[:, 3:]
        if self.seeds == 'pred':
            inst = self.seed_instances(torch.sigmoid(seed_logit.detach()) * (torch.sigmoid(drop_logit.detach()) > 0.5))
        dp = torch.sigmoid(drop_logit)
        rmap = self.radial_map(dp)
        dmean = (maps * dp[:, None]).sum((2, 3)) / dp.sum((1, 2)).clamp(min=1)[:, None]
        comp = ((maps + EPS) / (dmean[:, :, None, None] + EPS)).log()
        B, _, H, W = maps.shape
        crystals, phase_maps, toks, stats = [], [], [], []
        for b in range(B):
            c = self.grow(inst[b], comp[b], emb[b], film_logit[b], maps[b], rmap[b], seed_logit[b], dec[b] if dec is not None else None) if self.use_crystals else None
            crystals.append(c)
            pm = torch.zeros(self.n_phase, H * W, device=sem.device)
            if c is None:
                phase_maps.append(pm.view(-1, H, W)); toks.append(torch.zeros(64, device=sem.device))
                stats.append(torch.zeros(self.n_phase + 1, device=sem.device)); continue
            contrib = c['A'][:, :, None] * c['pi'][:, None, :]                      # (K, O, P)
            pm = pm.index_add(1, c['flat'].reshape(-1), contrib.reshape(-1, self.n_phase).T)
            phase_maps.append(pm.view(-1, H, W))
            tok_in = torch.cat([c['mu'], c['pi'], (c['area'] / self.scale ** 2).log()[:, None], c['r'][:, None], (c['comp_pred'] + EPS).log()] + ([c['ff']] if c['ff'] is not None else []), 1)
            tok_in = self._concept(tok_in)
            if self.pool_mode == 'mean':
                h = self.tok(tok_in); pooled = h.mean(0); att = torch.full((h.shape[0],), 1.0 / h.shape[0], device=h.device)
            else:
                pooled, att = self.pool(self.tok(tok_in))
            c['att'] = att
            toks.append(pooled)
            frac = (c['area'][:, None] * c['pi']).sum(0) / dp[b].sum().clamp(min=1)
            stats.append(self._concept(torch.cat([frac * 100, torch.log(torch.tensor([float(c['ids'].numel())], device=sem.device))])))
        phase_maps = torch.stack(phase_maps)
        # concept inputs of the concentration head (detached copies when detach_concepts)
        maps_h, dp_h, rmap_h = self._concept(maps), self._concept(dp), self._concept(rmap)
        concept = torch.cat([maps_h, dp_h[:, None], self._concept(rmap * dp)[:, None], self._concept(phase_maps)], 1)
        concept = F.avg_pool2d(concept, 2 * self.scale)
        zs = [self.concept_cnn(concept) * (0.0 if self.no_concept else 1.0), torch.stack(toks)]
        if not self.no_global:                # U-Net deepest features: the encoder produces concepts, so they are detached too
            deep_h = self._concept(deep)
            pooled = region_pool(deep_h, dp) if self.pool_region else F.adaptive_avg_pool2d(deep_h, 1)
            zs.append(self.glob(pooled.flatten(1)))
        zs.append(torch.stack(stats))
        if self.map_stats or self.substrate_stats:
            ws = [dp_h, dp_h * (rmap_h < 0.5), dp_h * (rmap_h >= 0.5) * (rmap_h < 0.85), dp_h * (rmap_h >= 0.85)]
            zone = [(maps_h * w[:, None]).sum((2, 3)) / w.sum((1, 2)).clamp(min=1)[:, None] for w in ws]
            log_area = (dp_h.sum((1, 2)) / self.scale ** 2).clamp(min=1).log()[:, None] - 10
            st = []
            if self.map_stats:
                st += [(x + EPS).log() for x in zone] + [log_area]
            if self.substrate_stats:          # relative to everything outside the predicted droplet (the aluminium substrate)
                wo = 1 - dp_h
                bg = (maps_h * wo[:, None]).sum((2, 3)) / wo.sum((1, 2)).clamp(min=1)[:, None]
                st += [(x + EPS).log() - (bg + EPS).log() for x in zone] + ([] if self.map_stats else [log_area])
            zs.append(self.stats_mlp(torch.cat(st, 1)))
        if self.sem_branch is not None:
            zs.append(self.sem_proj(self.sem_features(sem, dp)))
        z = torch.cat(zs, 1)
        raw = self.head(z).float()
        conc, salt_logits = self.decode_conc(raw)
        return dict(salt_logits=salt_logits, seed_logit=seed_logit, inst=inst, maps=maps, drop_logit=drop_logit, dp=dp, rmap=rmap, film_logit=film_logit, crystals=crystals,
                    phase_maps=phase_maps, conc=conc, dmean=dmean)
