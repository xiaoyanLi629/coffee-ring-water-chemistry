"""Fold-wise SEM->EDS map model (Step 2 of the staged pipeline; initialises the end-to-end U-Net).

Model: U-Net (segmentation_models_pytorch, ResNet-34 encoder) predicting seven element maps from the SEM image.
Data loss: Poisson NLL (default) or MSE, plus --corr_w * (1 - per-image Pearson of smoothed maps).
The defaults reproduce the run used by the paper (results/cv5/unet_pc448_reg).
Outputs (in --out): best.pt, metrics.json, train.log; cached maps in --cache_dir/<name>/fold<k>.
--skip_test 1 (revision development stage) never evaluates or caches the test split.
"""
import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

os.environ.setdefault('NO_ALBUMENTATIONS_UPDATE', '1')

from data.dataset import CoffeeRingDataset, collate
from data.splits import load_split, build_loaders
from common.train_utils import set_seed, build_optimizer, build_scheduler, EarlyStopper
from common.eval_step2 import score_step2
from common.smooth import gblur, per_image_pearson, image_r_summary
from utils.unified_metrics import count_parameters
from baselines.models.unet_baseline import UNetBaseline


class Step2Runner:
    def __init__(self, args):
        self.a = args
        self.out = Path(args.out)
        self.out.mkdir(parents=True, exist_ok=True)
        self.device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
        set_seed(args.fold + 1000 * args.seed)
        self.log_f = open(self.out / 'train.log', 'a')
        assert args.image_size % args.eval_down == 0, 'image_size must be a multiple of eval_down'
        self.tr, self.va, self.te = build_loaders(args.root, args.split, args.fold, args.batch, num_workers=args.workers,
                                                  image_size=(args.image_size, args.image_size), crop=args.crop,
                                                  aug_extra=args.aug_extra, target_smooth=args.target_smooth, target_npz=args.target_npz, sem_destripe=args.sem_destripe, sem_streak_p=args.sem_streak_p, eds_align=args.eds_align)
        self.net = UNetBaseline(pretrained=True, encoder=args.encoder, in_channels=3).to(self.device)
        self.log(f'[{args.model} fold{args.fold}] params={count_parameters(self.net):,} '
                 f'train={len(self.tr.dataset)} val={len(self.va.dataset)} test={len(self.te.dataset)} '
                 f'step1=no physics=None')
        if args.skip_test:
            self.te = None

    def log(self, msg):
        print(msg, flush=True)
        self.log_f.write(msg + '\n')
        self.log_f.flush()

    # ---------------- training ----------------
    def train_epoch(self, opt):
        self.net.train()
        tot, n, agg = 0.0, 0, {}
        for batch in self.tr:
            sem = batch['sem'].to(self.device, non_blocking=True)
            eds = batch['eds'].to(self.device, non_blocking=True)
            pred = forward_maps(self.net, sem)
            loss, logs = self.map_loss(pred, eds)
            if not torch.isfinite(loss):
                self.log('  non-finite loss, batch skipped')
                opt.zero_grad()
                continue
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.net.parameters(), 1.0)
            opt.step()
            tot += loss.item() * sem.shape[0]
            n += sem.shape[0]
            for k, v in logs.items():
                agg[k] = agg.get(k, 0.0) + float(v) * sem.shape[0]
        return tot / max(n, 1), {k: v / max(n, 1) for k, v in agg.items()}

    def map_loss(self, pred, eds):
        """--loss: poisson (Poisson NLL, pred = rate, raw map = noisy count) or mse;
        plus --corr_w * (1 - per-image Pearson of gblur(pred), gblur(target), sigma=--corr_sigma)"""
        a = self.a
        if a.loss == 'mse':
            l = F.mse_loss(pred, eds) * a.loss_scale
        else:
            p = pred.clamp(min=1e-4)
            l = (p - eds * p.log()).mean() * a.loss_scale
        logs = {'data': l.detach()}
        if a.corr_w > 0:
            r = per_image_pearson(gblur(pred, a.corr_sigma), gblur(eds, a.corr_sigma))
            lc = (1 - r).mean()
            l = l + a.corr_w * lc
            logs['corr'] = lc.detach()
        return l, logs

    # ---------------- inference ----------------
    @torch.no_grad()
    def _down(self, x):
        """Average-pool a (..., H, W) tensor from image_size to eval_down."""
        f = self.a.image_size // self.a.eval_down
        if f <= 1 or x is None:
            return x
        shp = x.shape
        y = F.avg_pool2d(x.reshape(-1, 1, shp[-2], shp[-1]), f)
        return y.reshape(*shp[:-2], shp[-2] // f, shp[-1] // f)

    @torch.no_grad()
    def predict_loader(self, loader):
        """Returns (mean, maps uint8 (N,1,7,H,W), target, ids, conc), all at eval_down resolution."""
        self.net.eval()
        means, samples, targets, ids, concs = [], [], [], [], []
        for batch in loader:
            sem = batch['sem'].to(self.device)
            mean = self._down(forward_maps(self.net, sem).clamp(0, 1))
            samples.append((mean[:, None].cpu() * 255).round().clamp(max=255).to(torch.uint8))
            means.append(mean.cpu())
            targets.append(self._down(batch['eds']))
            ids += batch['sample_id']
            concs.append(batch['conc'])
        return torch.cat(means), torch.cat(samples), torch.cat(targets), ids, torch.cat(concs)

    def validate(self):
        mean, _, tgt, _, _ = self.predict_loader(self.va)
        out = score_step2(mean, tgt)
        out['img_r'] = float(per_image_pearson(gblur(mean, self.a.eval_sigma), gblur(tgt, self.a.eval_sigma)).mean())
        return out

    # ---------------- main ----------------
    def run(self):
        a = self.a
        if a.cache_only:
            self.log('cache_only: loading best.pt, re-evaluating and re-caching')
            self.finish(best_epoch=-1)
            return
        opt = build_optimizer(self.net.parameters(), a.lr)
        sched = build_scheduler(opt, a.epochs)
        stopper = EarlyStopper(a.patience)
        best_epoch = 0
        for epoch in range(1, a.epochs + 1):
            t0 = time.time()
            tl, logs = self.train_epoch(opt)
            sched.step()
            msg = f'epoch {epoch:3d} train={tl:.4f} ' + ' '.join(f'{k}={v:.3f}' for k, v in logs.items())
            vm = self.validate()
            crit = -vm['img_r'] if a.select == 'img_r' else -vm['mean_pearson']
            msg += f" | val mIoU={vm['mIoU']:.4f} F1={vm['mean_F1']:.4f} r={vm['mean_pearson']:.4f} img_r(s{a.eval_sigma:g})={vm['img_r']:.4f}"
            if stopper.step(crit):
                best_epoch = epoch
                torch.save({'model': a.model, 'state_dict': self.net.state_dict(), 'epoch': epoch, 'val': vm,
                            'args': vars(a)}, self.out / 'best.pt')
                msg += ' *'
            self.log(msg + f' {time.time() - t0:.0f}s')
            if stopper.should_stop:
                self.log(f'early stop at epoch {epoch}')
                break
        self.finish(best_epoch)

    def finish(self, best_epoch):
        a = self.a
        ck = torch.load(self.out / 'best.pt', map_location=self.device, weights_only=False)
        self.net.load_state_dict(ck['state_dict'])
        best_epoch = ck.get('epoch', best_epoch)
        if a.skip_test:
            metrics = {'model': a.model, 'fold': a.fold, 'best_epoch': best_epoch, 'n_params': count_parameters(self.net),
                       'skip_test': 1, 'val': ck['val'], 'args': vars(a)}
            (self.out / 'metrics.json').write_text(json.dumps(metrics, indent=2))
            self.log(f"[{a.model} fold{a.fold}] test split skipped; best epoch {best_epoch} val img_r={ck['val']['img_r']:.4f}")
            if not a.no_cache:
                self.cache_maps()
            return
        mean, _, tgt, ids, conc = self.predict_loader(self.te)
        metrics = score_step2(mean, tgt)
        metrics.update(image_r_summary(mean, tgt))
        metrics.update({'model': a.model, 'fold': a.fold, 'best_epoch': best_epoch,
                        'n_params': count_parameters(self.net), 'K': 1, 'steps': 0, 'args': vars(a)})
        (self.out / 'metrics.json').write_text(json.dumps(metrics, indent=2))
        self.log(f"[{a.model} fold{a.fold}] TEST mIoU={metrics['mIoU']:.4f} F1={metrics['mean_F1']:.4f} "
                 f"r={metrics['mean_pearson']:.4f} img_r s0/s2/s4={metrics['img_r_s0']:.3f}/{metrics['img_r_s2']:.3f}/{metrics['img_r_s4']:.3f} min_el(s4)={metrics['img_r_s4_min_element']:.3f}")
        if not a.no_cache:
            self.cache_maps()

    def cache_maps(self):
        a = self.a
        cache = Path(a.cache_dir) / a.name / f'fold{a.fold}'
        cache.mkdir(parents=True, exist_ok=True)
        tr_keys, va_keys, te_keys = load_split(a.split, a.fold)
        for split, keys in (('train', tr_keys), ('val', va_keys), ('test', te_keys)):
            if split == 'test' and a.skip_test:
                continue
            ds = CoffeeRingDataset(a.root, keys, image_size=(a.image_size, a.image_size), augment=False, sem_destripe=a.sem_destripe, eds_align=a.eds_align)
            loader = torch.utils.data.DataLoader(ds, batch_size=a.batch, shuffle=False, num_workers=a.workers, collate_fn=collate)
            _, samp, _, ids, conc = self.predict_loader(loader)
            np.savez(cache / f'maps_{split}.npz', samples=samp.numpy(), sample_ids=np.array(ids),
                     conc=conc.numpy(), poisson_c=np.float32(0.0))
            self.log(f'cached {split}: {tuple(samp.shape)} -> {cache / f"maps_{split}.npz"}')


def forward_maps(model, sem):
    out = model(sem)
    return out['element_maps'] if isinstance(out, dict) else out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', default='unet', choices=['unet'])
    ap.add_argument('--name', default='unet_pc448_reg', help='results/cache name')
    ap.add_argument('--fold', type=int, required=True)
    ap.add_argument('--root', default='data')
    ap.add_argument('--split', default='data/splits/cv5_seed2026.json')
    ap.add_argument('--out', default=None)
    ap.add_argument('--cache_dir', default=str(Path(os.environ.get('COFFEE_CACHE') or Path(os.environ.get('COFFEE_ROOT') or Path(__file__).resolve().parents[4]) / 'cache')))
    ap.add_argument('--epochs', type=int, default=300)
    ap.add_argument('--batch', type=int, default=8)
    ap.add_argument('--lr', type=float, default=1e-4)
    ap.add_argument('--patience', type=int, default=40)
    ap.add_argument('--no_cache', action='store_true')
    ap.add_argument('--cache_only', action='store_true', help='skip training: load best.pt, evaluate, cache maps')
    ap.add_argument('--workers', type=int, default=6)
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--image_size', type=int, default=448, help='resize SEM+EDS to this size (model input at inference)')
    ap.add_argument('--crop', type=int, default=0, help='training: random crop of this size after resizing (0 = no crop)')
    ap.add_argument('--eval_down', type=int, default=224, help='average-pool predictions/targets to this size for metrics and cache')
    ap.add_argument('--aug_extra', default='none', choices=['none', 'elastic'], help='extra joint geometric augmentation')
    ap.add_argument('--target_smooth', type=float, default=0.0, help='training: Gaussian sigma (px) on the EDS target')
    ap.add_argument('--seed', type=int, default=0, help='seed offset: seed = fold + 1000*seed')
    ap.add_argument('--encoder', default='resnet34', help='U-Net encoder (segmentation_models_pytorch name)')
    ap.add_argument('--loss', default='poisson', choices=['poisson', 'mse'], help='data loss')
    ap.add_argument('--loss_scale', type=float, default=1.0, help='multiplier of the mse/poisson data loss')
    ap.add_argument('--corr_w', type=float, default=2.0, help='weight of (1 - per-image Pearson of smoothed maps)')
    ap.add_argument('--corr_sigma', type=float, default=2.0)
    ap.add_argument('--eval_sigma', type=float, default=4.0, help='smoothing for the img_r validation metric')
    ap.add_argument('--select', default='img_r', choices=['pearson', 'img_r'], help='model-selection criterion')
    ap.add_argument('--eds_align', default='data/derived/eds_registration.json', help='warp EDS targets into the SEM frame')
    ap.add_argument('--sem_streak_p', type=float, default=0.0, help='training: probability of synthetic charging streaks on SEM')
    ap.add_argument('--sem_destripe', type=int, default=0, help='vertical median window on SEM against horizontal charging streaks (0 = off)')
    ap.add_argument('--target_npz', default=None, help='training: replace the EDS target by maps from this npz')
    ap.add_argument('--skip_test', type=int, default=0, choices=[0, 1], help='1: never evaluate or cache the test split; metrics.json holds validation numbers only')
    args = ap.parse_args()
    args.out = args.out or f'results/cv5/{args.name}/fold{args.fold}'
    Step2Runner(args).run()


if __name__ == '__main__':
    main()
