#!/usr/bin/env python
"""SEM-only concentration baselines under the same protocol as the end-to-end model.

Same split (recipe-grouped 5-fold CV), same 448 px SEM frames and augmentation (E2EDataset), same loss on
standardised concentrations (Huber), same EMA, model selection on validation R2, and the same pred_test.npz
format, so the analysis scripts (compare_runs.py, abl_pool.py) read these runs like any e2e run.

usage: cv5_sem_regress.py --backbone resnet50.a1_in1k --fold 0 --out results/cv5/base_resnet50/fold0 [--seed 0]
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

ELEMENTS = ['C', 'Ca', 'Cl', 'Mg', 'Na', 'O', 'S']


def r2(p, y):
    return 1 - ((p - y) ** 2).sum(0) / ((y - y.mean(0)) ** 2).sum(0)


def evaluate(model, loader, dev, ystats):
    model.eval(); P, Y, ids = [], [], []
    with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
        for b in loader:
            out = model(b['sem'].to(dev, non_blocking=True)).float()
            P.append((out * ystats[1] + ystats[0]).cpu()); Y.append(b['conc']); ids += b['sample_id']
    P, Y = torch.cat(P), torch.cat(Y)
    return r2(P, Y), P.numpy(), Y.numpy(), ids


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--backbone', required=True); ap.add_argument('--fold', type=int, required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--root', default='data'); ap.add_argument('--split', default='data/splits/cv5_seed2026.json')
    ap.add_argument('--eds_align', default='data/derived/eds_registration.json')
    ap.add_argument('--size', type=int, default=448); ap.add_argument('--epochs', type=int, default=60); ap.add_argument('--batch', type=int, default=16)
    ap.add_argument('--lr', type=float, default=2e-4); ap.add_argument('--wd', type=float, default=0.05); ap.add_argument('--ema', type=float, default=0.99)
    ap.add_argument('--seed', type=int, default=0); ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--trainval', type=int, default=0, help='train on train+val recipes for a fixed number of epochs, keep the last EMA weights (as e2e --trainval)')
    ap.add_argument('--max_steps', type=int, default=0, help='smoke test: stop each epoch after this many batches')
    args = ap.parse_args()
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    logf = open(out / 'train.log', 'a')
    def log(s):
        print(s, flush=True); logf.write(s + '\n'); logf.flush()
    dev = 'cuda'
    tr_k, va_k, te_k = load_split(args.split, args.fold)
    if args.trainval: tr_k = list(tr_k) + list(va_k)
    mk = lambda keys, aug: E2EDataset(args.root, keys, aug, args.eds_align, drop_key='drop_hull')
    dl = lambda ds, sh: DataLoader(ds, batch_size=args.batch, shuffle=sh, num_workers=args.workers, collate_fn=collate, drop_last=sh, persistent_workers=True, pin_memory=True)
    trs = mk(tr_k, True); tr, va, te = dl(trs, True), dl(mk(va_k, False), False), dl(mk(te_k, False), False)
    Ytr = torch.stack([torch.as_tensor(trs.base[i]['conc']) for i in range(len(trs))]).float()
    ystats = (Ytr.mean(0).to(dev), Ytr.std(0).to(dev))
    kw = dict(img_size=args.size) if 'vit' in args.backbone or 'swin' in args.backbone else {}
    model = timm.create_model(args.backbone, pretrained=True, num_classes=7, drop_rate=0.2, **kw).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    steps = args.epochs * len(tr); sched = torch.optim.lr_scheduler.OneCycleLR(opt, args.lr, total_steps=steps, pct_start=0.05)
    ema = EMA(model, decay=args.ema); best = -1e9
    log(f'{args.backbone} fold {args.fold} seed {args.seed}: train {len(tr_k)} val {len(va_k)} test {len(te_k)}')
    for ep in range(1, args.epochs + 1):
        model.train(); t0 = time.time(); tl = 0
        for i, b in enumerate(tr):
            x = b['sem'].to(dev, non_blocking=True)            # already ImageNet-normalised by CoffeeRingDataset
            y = (b['conc'].to(dev) - ystats[0]) / ystats[1]
            with torch.autocast('cuda', dtype=torch.bfloat16):
                loss = F.huber_loss(model(x).float(), y, delta=1.0)
            opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step(); ema.update(model)
            tl += loss.item()
            if args.max_steps and i + 1 >= args.max_steps: break
        vr2, *_ = evaluate(ema.shadow, va, dev, ystats); v = float(vr2.mean())
        msg = f'ep {ep:3d} loss={tl / len(tr):.3f} val R2={v:.3f} {time.time() - t0:.0f}s'
        if v > best or args.trainval:
            best = v; torch.save({'state_dict': ema.shadow.state_dict(), 'epoch': ep, 'ystats': [s.cpu() for s in ystats]}, out / 'best.pt'); msg += ' *'
        log(msg)
    ema.shadow.load_state_dict(torch.load(out / 'best.pt', weights_only=False)['state_dict'])
    tr2, P, Y, ids = evaluate(ema.shadow, te, dev, ystats)
    np.savez(out / 'pred_test.npz', pred=P, target=Y, sample_ids=np.array(ids))
    m = dict(R2=float(tr2.mean()), R2_el={ELEMENTS[e]: float(tr2[e]) for e in range(7)}, best_val=best, backbone=args.backbone, seed=args.seed)
    (out / 'metrics.json').write_text(json.dumps(m, indent=1)); log(f'TEST R2={m["R2"]:.4f} {m["R2_el"]}')


if __name__ == '__main__':
    main()
