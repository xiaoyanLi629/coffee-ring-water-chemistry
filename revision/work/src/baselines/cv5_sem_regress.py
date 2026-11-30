#!/usr/bin/env python
"""SEM-only concentration baselines under the same protocol as the end-to-end model.

Same split (recipe-grouped 5-fold CV), same SEM frames (--size 448 or 896) and augmentation (E2EDataset), same loss
on standardised concentrations (Huber), same EMA, model selection on validation R2 (one forward pass per droplet),
and the same pred_test.npz format, so the analysis scripts (compare_runs.py, abl_pool.py) read these runs like any
e2e run. The selected checkpoint is then scored on the validation set (pred_val.npz, always) and on the test set
(pred_test.npz, never built with --skip_test 1); with --tta 1 (default) both average the 8 dihedral transforms of
src/e2e/train.py.

usage: cv5_sem_regress.py --backbone resnet50.a1_in1k --fold 0 --out results/cv5/base_resnet50/fold0 [--seed 0]
       [--size 896] [--tta 1] [--photo_aug 0] [--skip_test 0] [--target_dir ../droplet_mask/e2e_targets_v2]
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import timm
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))
from data.splits import load_split  # noqa: E402
from e2e.data import E2EDataset, collate  # noqa: E402
from common.train_utils import EMA  # noqa: E402
from baselines.tta import predict  # noqa: E402

ELEMENTS = ['C', 'Ca', 'Cl', 'Mg', 'Na', 'O', 'S']


def r2(p, y):
    return 1 - ((p - y) ** 2).sum(0) / ((y - y.mean(0)) ** 2).sum(0)


def overlaps(a, b):
    """True if two key lists share a droplet; a key is (Table, Sample) = all replicates, or (Table, Sample, replicate)."""
    return any(x[:2] == y[:2] and (len(x) == 2 or len(y) == 2 or x[2] == y[2]) for x in a for y in b)


def evaluate(model, loader, dev, ystats, tta=False):
    model.eval(); P, Y, ids = [], [], []
    with torch.no_grad(), torch.autocast(dev.split(':')[0], dtype=torch.bfloat16):
        for b in loader:
            out = predict(model, b['sem'].to(dev, non_blocking=True), tta)[1]
            P.append((out * ystats[1] + ystats[0]).cpu()); Y.append(b['conc']); ids += b['sample_id']
    P, Y = torch.cat(P), torch.cat(Y)
    return r2(P, Y), P.numpy(), Y.numpy(), ids


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--backbone', required=True); ap.add_argument('--fold', type=int, required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--root', default='data'); ap.add_argument('--split', default='data/splits/cv5_seed2026.json')
    ap.add_argument('--eds_align', default='data/derived/eds_registration.json')
    ap.add_argument('--size', type=int, default=448, choices=[448, 896], help='SEM input resolution in pixels'); ap.add_argument('--epochs', type=int, default=60); ap.add_argument('--batch', type=int, default=16)
    ap.add_argument('--lr', type=float, default=2e-4); ap.add_argument('--wd', type=float, default=0.05); ap.add_argument('--ema', type=float, default=0.99)
    ap.add_argument('--seed', type=int, default=0); ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--trainval', type=int, default=0, help='train on train+val recipes for a fixed number of epochs, keep the last EMA weights (as e2e --trainval)')
    ap.add_argument('--max_steps', type=int, default=0, help='smoke test: stop each epoch after this many batches')
    ap.add_argument('--tta', type=int, default=1, choices=[0, 1], help='pred_val / pred_test: average the 8 dihedral transforms (epoch selection never does)')
    ap.add_argument('--photo_aug', type=int, default=0, choices=[0, 1], help='training only: src/common/photo_aug.py instead of the mild brightness / contrast jitter (rot90 / flips unchanged)')
    ap.add_argument('--skip_test', type=int, default=0, choices=[0, 1], help='development runs: never build or evaluate the test set')
    ap.add_argument('--target_dir', default='../droplet_mask/e2e_targets_v2', help='E2EDataset targets (read by the dataset, not used by this loss)')
    ap.add_argument('--device', default='cuda', help='cpu only for smoke tests')
    args = ap.parse_args()
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    logf = open(out / 'train.log', 'a')
    def log(s):
        print(s, flush=True); logf.write(s + '\n'); logf.flush()
    dev = args.device
    tr_k, va_k, te_k = load_split(args.split, args.fold)
    if args.trainval: tr_k = list(tr_k) + list(va_k)
    assert not overlaps(tr_k, te_k) and not overlaps(va_k, te_k) and (args.trainval or not overlaps(tr_k, va_k)), f'split {args.split} fold {args.fold}: train / val / test share droplets'
    mk = lambda keys, aug: E2EDataset(args.root, keys, aug, args.eds_align, drop_key='drop_hull', size=args.size, target_dir=args.target_dir,
                                      photo_aug=bool(aug and args.photo_aug))
    dl = lambda ds, sh: DataLoader(ds, batch_size=args.batch, shuffle=sh, num_workers=args.workers, collate_fn=collate, drop_last=sh, persistent_workers=args.workers > 0, pin_memory=dev != 'cpu')
    trs = mk(tr_k, True); tr, va = dl(trs, True), dl(mk(va_k, False), False)
    te = None if args.skip_test else dl(mk(te_k, False), False)
    Ytr = torch.tensor(np.array([s['conc'] for s in trs.base.samples]), dtype=torch.float32)
    ystats = (Ytr.mean(0).to(dev), Ytr.std(0).to(dev))
    patched = 'vit' in args.backbone or 'swin' in args.backbone
    kw = dict(img_size=args.size) if patched else {}
    model = timm.create_model(args.backbone, pretrained=True, num_classes=7, drop_rate=0.2, **kw).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    steps = args.epochs * len(tr); sched = torch.optim.lr_scheduler.OneCycleLR(opt, args.lr, total_steps=steps, pct_start=0.05)
    ema = EMA(model, decay=args.ema); best = -1e9
    log(f'{args.backbone} fold {args.fold} seed {args.seed}: train {len(tr_k)} val {len(va_k)} test {len(te_k)}')
    log(f'args {vars(args)}')
    if args.skip_test and Path(args.split).name == 'session_dev5.json':
        log('WARNING: the test entries of session_dev5.json are the development evaluation days; with --skip_test 1 no predictions for them are written '
            '(use --skip_test 0, as the development metric is read from pred_test.npz)')
    if patched:
        win = [s.blocks[0].window_size for s in model.layers] if 'swin' in args.backbone else None
        log(f'img_size {args.size}: patch {model.patch_embed.patch_size} grid {model.patch_embed.grid_size}' + (f' window per stage {win}' if win else ''))
    for ep in range(1, args.epochs + 1):
        model.train(); t0 = time.time(); tl = 0
        for i, b in enumerate(tr):
            x = b['sem'].to(dev, non_blocking=True)            # already ImageNet-normalised by CoffeeRingDataset
            if ep == 1 and i == 0:
                log(f'input tensor shape {tuple(x.shape)}'); assert tuple(x.shape[-2:]) == (args.size, args.size), 'input resolution differs from --size'
            y = (b['conc'].to(dev) - ystats[0]) / ystats[1]
            with torch.autocast(dev.split(':')[0], dtype=torch.bfloat16):
                loss = F.huber_loss(model(x).float(), y, delta=1.0)
            opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step(); ema.update(model)
            tl += loss.item()
            if args.max_steps and i + 1 >= args.max_steps: break
        vr2, *_ = evaluate(ema.shadow, va, dev, ystats); v = float(vr2.mean())
        msg = f'ep {ep:3d} loss={tl / len(tr):.3f} val R2={v:.3f} {time.time() - t0:.0f}s'
        if v > best or args.trainval:
            best = v; torch.save({'state_dict': ema.shadow.state_dict(), 'epoch': ep, 'ystats': [s.cpu() for s in ystats]}, out / 'best.pt'); msg += ' *'
        log(msg)
    ema.shadow.load_state_dict(torch.load(out / 'best.pt', map_location=dev, weights_only=False)['state_dict'])
    vr2, P, Y, ids = evaluate(ema.shadow, va, dev, ystats, tta=bool(args.tta))
    np.savez(out / 'pred_val.npz', pred=P, target=Y, sample_ids=np.array(ids))
    log(f'VAL (selected checkpoint, tta={args.tta}{", validation droplets were trained on" if args.trainval else ""}) R2={float(vr2.mean()):.4f}')
    m = dict(best_val=best, backbone=args.backbone, seed=args.seed)
    if args.skip_test:
        (out / 'metrics.json').write_text(json.dumps(m, indent=1)); log('DONE (--skip_test 1: test set not built, not evaluated)')
        return
    tr2, P, Y, ids = evaluate(ema.shadow, te, dev, ystats, tta=bool(args.tta))
    np.savez(out / 'pred_test.npz', pred=P, target=Y, sample_ids=np.array(ids))
    m = dict(R2=float(tr2.mean()), R2_el={ELEMENTS[e]: float(tr2[e]) for e in range(7)}, **m)
    (out / 'metrics.json').write_text(json.dumps(m, indent=1)); log(f'TEST R2={m["R2"]:.4f} {m["R2_el"]}')


if __name__ == '__main__':
    main()
