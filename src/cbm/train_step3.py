"""Fold-wise Step 3 training: concept-bottleneck concentration regression.

Modes: sem_only | cfm | unet | oracle | maps_only  (see cbm/data.py).
Outputs: best.pt, metrics.json (step3_metrics on test + coverage90), pred_test.npz.
"""
import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

os.environ.setdefault('NO_ALBUMENTATIONS_UPDATE', '1')

from data.splits import load_split
from data.dataset import collate
from common.train_utils import set_seed, build_optimizer, build_scheduler, EarlyStopper
from utils.unified_metrics import step3_metrics
from cbm.model import ConceptRegressor
from cbm.data import ConceptDataset, load_maps, load_phase_maps


def mean_concept(concepts):
    """(K, 14, H, W) -> (1, 14, H, W): K-sample mean map + std map (the training input)."""
    return torch.cat([concepts[:, :7].mean(0), concepts[0, 7:]], 0)[None]


@torch.no_grad()
def predict_all(model, ds, device, batch=16):
    """Returns pred_samples (N, K, 7)  [one prediction per cached sample, for intervals],
               pred_point   (N, 7)     [prediction on the mean-map concept, the point estimate],
               target (N, 7), ids."""
    model.eval()
    preds, points, tgts, ids = [], [], [], []
    for i in range(len(ds)):
        item, concepts = ds.concept_all(i)
        sem1 = item['sem'][None].to(device)
        a1 = ds.aux_vec(item['sample_id'])
        a1 = None if a1 is None else a1[None].to(device)
        points.append(model(sem1, mean_concept(concepts).to(device), a1).cpu()[0])
        sem = sem1.expand(concepts.shape[0], -1, -1, -1)
        out = []
        for j in range(0, concepts.shape[0], batch):
            cb = concepts[j:j + batch]
            out.append(model(sem[j:j + batch], cb.to(device), None if a1 is None else a1.expand(cb.shape[0], -1)).cpu())
        preds.append(torch.cat(out))
        tgts.append(item['conc'])
        ids.append(item['sample_id'])
    return torch.stack(preds), torch.stack(points), torch.stack(tgts), ids


def coverage90(pred, target):
    if pred.shape[1] < 2:
        return float('nan')
    lo, hi = np.percentile(pred, 5, axis=1), np.percentile(pred, 95, axis=1)
    return float(((target >= lo) & (target <= hi)).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', required=True, choices=['sem_only', 'cfm', 'unet', 'oracle', 'maps_only', 'oracle_maps'])
    ap.add_argument('--maps_dir', default=None, help='dir with maps_{train,val,test}.npz')
    ap.add_argument('--fold', type=int, required=True)
    ap.add_argument('--root', default='data')
    ap.add_argument('--split', default='data/splits/cv5_seed2026.json')
    ap.add_argument('--out', default=None)
    ap.add_argument('--epochs', type=int, default=200)
    ap.add_argument('--batch', type=int, default=32)
    ap.add_argument('--lr', type=float, default=1e-4)
    ap.add_argument('--patience', type=int, default=30)
    ap.add_argument('--freeze_epochs', type=int, default=30)
    ap.add_argument('--min_epochs', type=int, default=35, help='no model selection / early stopping before this epoch (backbone unfreezes at freeze_epochs+1)')
    ap.add_argument('--train_concept', default='mean', choices=['mean', 'sample'],
                    help="training input: K-sample mean map (+std) or a random single sample (+std)")
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--image_size', type=int, default=224, help='SEM input size of the Step 3 backbone')
    ap.add_argument('--seed', type=int, default=0, help='seed offset (ensembles)')
    ap.add_argument('--phase_stats', default=None, help='npz from scripts/phase_stats.py: per-droplet crystal phase statistics (numeric branch)')
    ap.add_argument('--phase_maps', default=None, help='npz from scripts/phase_maps.py: crystal phase maps as extra concept channels')
    args = ap.parse_args()
    name = f'step3_{args.mode}'
    out = Path(args.out or f'results/cv5/{name}/fold{args.fold}')
    out.mkdir(parents=True, exist_ok=True)
    set_seed(args.fold + 1000 * args.seed)
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    log_f = open(out / 'train.log', 'a')
    isz = (args.image_size, args.image_size)

    def log(m):
        print(m, flush=True)
        log_f.write(m + '\n')
        log_f.flush()

    tr_k, va_k, te_k = load_split(args.split, args.fold)
    need_maps = args.mode in ('cfm', 'unet', 'maps_only')
    maps = {s: load_maps(Path(args.maps_dir) / f'maps_{s}.npz') for s in ('train', 'val', 'test')} if need_maps else {s: None for s in ('train', 'val', 'test')}
    phase = load_phase_maps(args.phase_maps) if args.phase_maps else None
    n_phase = 0 if phase is None else int(phase['maps'].shape[1])
    aux = None
    if args.phase_stats:
        zs = np.load(args.phase_stats); ids_s = [str(s) for s in zs['sample_ids']]; V = zs['stats'].astype(np.float32)
        tr_ids = set(f'T{t}_S{s}_' for t, s in tr_k)
        trm = np.array([any(i.startswith(p) for p in tr_ids) for i in ids_s])
        mu, sd = V[trm].mean(0), V[trm].std(0) + 1e-6          # standardise on training droplets only
        aux = {i: (v - mu) / sd for i, v in zip(ids_s, V)}
    aux_dim = 0 if aux is None else len(next(iter(aux.values())))
    ds_tr = ConceptDataset(args.root, tr_k, args.mode, maps['train'], augment=True, train_concept=args.train_concept, image_size=isz, phase=phase, aux=aux)
    ds_va = ConceptDataset(args.root, va_k, args.mode, maps['val'], augment=False, image_size=isz, phase=phase, aux=aux)
    ds_te = ConceptDataset(args.root, te_k, args.mode, maps['test'], augment=False, image_size=isz, phase=phase, aux=aux)
    tr = DataLoader(ds_tr, batch_size=args.batch, shuffle=True, num_workers=args.workers, collate_fn=collate, drop_last=True)
    log(f'[{name} fold{args.fold}] train={len(ds_tr)} val={len(ds_va)} test={len(ds_te)} K={ds_tr.K}')

    use_sem = args.mode not in ('maps_only', 'oracle_maps')
    model = ConceptRegressor(use_sem=use_sem, concept_channels=14 + n_phase, aux_dim=aux_dim).to(device)
    for p in model.get_backbone_params():
        p.requires_grad = False
    opt = build_optimizer(model.get_head_params(), args.lr)
    sched = build_scheduler(opt, args.epochs)
    crit = nn.HuberLoss(delta=1.0)
    stopper = EarlyStopper(args.patience)
    unfrozen = False
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        if use_sem and epoch == args.freeze_epochs + 1 and not unfrozen:
            for p in model.get_backbone_params():
                p.requires_grad = True
            opt = build_optimizer(model.parameters(), args.lr)
            sched = build_scheduler(opt, args.epochs)
            unfrozen = True
            log(f'  epoch {epoch}: SEM backbone unfrozen')
        model.train()
        tl, n = 0.0, 0
        for b in tr:
            sem, concept, y = b['sem'].to(device), b['concept'].to(device), b['conc'].to(device)
            ax = b['aux'].to(device) if 'aux' in b else None
            loss = crit(model(sem if use_sem else None, concept, ax), y)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tl += loss.item() * y.shape[0]
            n += y.shape[0]
        sched.step()
        vp, vpoint, vt, _ = predict_all(model, ds_va, device)
        vmean = vpoint.numpy()
        val_mse = float(((vmean - vt.numpy()) ** 2).mean())
        vm = step3_metrics(vmean, vt.numpy())
        msg = f"epoch {epoch:3d} train={tl / n:.4f} val_mse={val_mse:.4f} val_R2={vm['mean_R2']:.4f} {time.time() - t0:.0f}s"
        if epoch < args.min_epochs:
            log(msg + ' (warm-up, not eligible)')
            continue
        if stopper.step(val_mse):
            torch.save({'mode': args.mode, 'use_sem': use_sem, 'concept_channels': 14 + n_phase, 'state_dict': model.state_dict(),
                        'epoch': epoch, 'val_mse': val_mse, 'val': vm, 'args': vars(args)}, out / 'best.pt')
            msg += ' *'
        log(msg)
        if stopper.should_stop:
            log(f'early stop at epoch {epoch}')
            break
    ck = torch.load(out / 'best.pt', map_location=device, weights_only=False)
    model.load_state_dict(ck['state_dict'])
    tp, tpoint, tt, ids = predict_all(model, ds_te, device)
    tp_np, tpoint_np, tt_np = tp.numpy(), tpoint.numpy(), tt.numpy()
    metrics = step3_metrics(tpoint_np, tt_np)                       # point estimate = prediction on the mean map
    m_samp = step3_metrics(tp_np.mean(1), tt_np)                    # mean of per-sample predictions (for reference)
    metrics.update({'mode': args.mode, 'fold': args.fold, 'K': int(tp.shape[1]), 'best_epoch': ck['epoch'],
                    'sample_mean_R2': m_samp['mean_R2'],
                    'coverage90': coverage90(tp_np, tt_np),
                    'mean_interval_width': float((np.percentile(tp_np, 95, 1) - np.percentile(tp_np, 5, 1)).mean()) if tp.shape[1] > 1 else 0.0,
                    'args': vars(args)})
    (out / 'metrics.json').write_text(json.dumps(metrics, indent=2))
    np.savez(out / 'pred_test.npz', pred=tp_np, pred_point=tpoint_np, target=tt_np, sample_ids=np.array(ids))
    log(f"[{name} fold{args.fold}] TEST R2={metrics['mean_R2']:.4f} MAE={metrics['mean_MAE']:.4f} "
        f"hardness={metrics.get('hardness_acc', float('nan')):.3f} cov90={metrics['coverage90']:.3f}")


if __name__ == '__main__':
    main()
