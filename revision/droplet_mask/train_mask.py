#!/usr/bin/env python
"""Droplet masks from the SEM image (replaces the truncated EDS-derived droplet masks).

Why: the paper's droplet targets come from an Otsu threshold of the EDS total signal (and its convex hull). On salt-poor
droplets the threshold keeps only part of the droplet.

How: a U-Net (ResNet-34, ImageNet weights) maps the 448x448 SEM image to the droplet mask. It is trained on the old hulls of
the droplets whose hull is trustworthy, with 5-fold cross-validation (the recipe-grouped folds of the paper), so every droplet
is predicted by models that never saw it. Round 1 trains on all candidates; training labels that disagree with the
out-of-fold prediction are dropped and round 2 trains again on the cleaned set. Two seeds per fold measure uncertainty.
The final mask is the convex hull of the largest component of the mean probability > 0.5 (same definition as the paper).

Run from the project root:   train_mask.py            (writes revision/droplet_mask/{prob,masks,qc.json,log})
Nothing in data/, results/ or the training cache is modified.
"""
import os
import json
import re
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(".").resolve()
OUT = ROOT / "revision/droplet_mask"
TGT = Path(os.environ.get('COFFEE_CACHE') or Path(os.environ.get('COFFEE_ROOT') or Path(__file__).resolve().parents[2]) / 'cache') / 'e2e_targets'
S = 448
BATCH, EPOCHS, SEEDS = 12, 30, (0, 1)
cv2.setNumThreads(4)


def name_of(sid):
    t, s, r = re.match(r"T(\d)_S(\d+)_(\d)_rep", sid).groups()
    return f"Table_{t}__Sample_{s}__{r}_rep", (int(t), int(s))


def load_all():
    inf = np.load(ROOT / "results/analysis/infer_e2e_v10.npz", allow_pickle=True)
    ids = [str(x) for x in inf["sample_id"]]
    fold = {str(s): int(f) for s, f in zip(inf["sample_id"], inf["fold"])}
    area_model = {str(s): float(a) / (S * S) for s, a in zip(inf["sample_id"], inf["drop_area"])}
    X = np.zeros((len(ids), S, S), np.uint8)
    Y = np.zeros((len(ids), S, S), np.uint8)
    for i, sid in enumerate(ids):
        n, _ = name_of(sid)
        rep = n.replace("__", "/")
        g = cv2.imread(str(ROOT / "data" / rep / "sem.jpg"), 0)
        X[i] = cv2.resize(g, (S, S), interpolation=cv2.INTER_AREA)
        Y[i] = np.load(TGT / f"{n}.npz")["drop_hull"]
    return ids, fold, area_model, X, Y


def normalize(x):
    x = x.float()
    lo = torch.quantile(x.flatten(1)[:, ::7], 0.01, dim=1).view(-1, 1, 1)
    hi = torch.quantile(x.flatten(1)[:, ::7], 0.99, dim=1).view(-1, 1, 1)
    return ((x - lo) / (hi - lo + 1)).clamp(0, 1)


def to3(x):
    """3 channels: normalised image, local contrast, local texture energy (both help where the film looks like substrate)."""
    k = 15
    x1 = x[:, None]
    mu = F.avg_pool2d(F.pad(x1, [k // 2] * 4, mode="reflect"), k, 1)
    var = F.avg_pool2d(F.pad((x1 - mu) ** 2, [k // 2] * 4, mode="reflect"), k, 1)
    return torch.cat([x1 - 0.5, (x1 - mu) * 2, var.sqrt() * 3 - 0.5], 1)


def augment(x, y, gen):
    b = x.shape[0]
    dev = x.device
    ang = (torch.rand(b, generator=gen, device=dev) * 2 - 1) * np.pi
    sc = torch.exp((torch.rand(b, generator=gen, device=dev) * 2 - 1) * 0.25)
    sx = sc * torch.exp((torch.rand(b, generator=gen, device=dev) * 2 - 1) * 0.12)
    tx = (torch.rand(b, generator=gen, device=dev) * 2 - 1) * 0.2
    ty = (torch.rand(b, generator=gen, device=dev) * 2 - 1) * 0.2
    fl = (torch.rand(b, generator=gen, device=dev) < 0.5).float() * -2 + 1
    th = torch.zeros(b, 2, 3, device=dev)
    th[:, 0, 0] = torch.cos(ang) / sx * fl
    th[:, 0, 1] = -torch.sin(ang) / sc
    th[:, 1, 0] = torch.sin(ang) / sx * fl
    th[:, 1, 1] = torch.cos(ang) / sc
    th[:, 0, 2] = tx
    th[:, 1, 2] = ty
    grid = F.affine_grid(th, (b, 1, S, S), align_corners=False)
    x = F.grid_sample(x[:, None], grid, mode="bilinear", padding_mode="reflection", align_corners=False)[:, 0]
    y = F.grid_sample(y[:, None], grid, mode="nearest", padding_mode="zeros", align_corners=False)[:, 0]
    g = torch.exp((torch.rand(b, 1, 1, generator=gen, device=dev) * 2 - 1) * 0.35)
    c = 1 + (torch.rand(b, 1, 1, generator=gen, device=dev) * 2 - 1) * 0.25
    o = (torch.rand(b, 1, 1, generator=gen, device=dev) * 2 - 1) * 0.12
    x = (x.clamp(0, 1) ** g - 0.5) * c + 0.5 + o
    x = x + torch.randn(x.shape, generator=gen, device=dev) * 0.02
    return x, y


def train_fold(X, Y, tr, seed, dev):
    import segmentation_models_pytorch as smp
    torch.manual_seed(seed)
    net = smp.Unet("resnet34", encoder_weights="imagenet", in_channels=3, classes=1).to(dev).train()
    opt = torch.optim.AdamW(net.parameters(), lr=3e-4, weight_decay=1e-4)
    steps = EPOCHS * (len(tr) // BATCH)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-4, total_steps=steps, pct_start=0.1)
    gen = torch.Generator(device=dev).manual_seed(seed)
    rng = np.random.default_rng(seed)
    for ep in range(EPOCHS):
        order = rng.permutation(tr)
        for k in range(len(tr) // BATCH):
            idx = order[k * BATCH:(k + 1) * BATCH]
            x = normalize(torch.from_numpy(X[idx]).to(dev))
            y = torch.from_numpy(Y[idx]).to(dev).float()
            x, y = augment(x, y, gen)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logit = net(to3(x))[:, 0]
            logit = logit.float()
            p = torch.sigmoid(logit)
            dice = 1 - (2 * (p * y).sum((1, 2)) + 1) / (p.sum((1, 2)) + y.sum((1, 2)) + 1)
            loss = F.binary_cross_entropy_with_logits(logit, y) + dice.mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sch.step()
    return net.eval(), float(loss.item())


@torch.no_grad()
def predict(net, X, idx, dev):
    out = []
    for k in range(0, len(idx), BATCH):
        x = to3(normalize(torch.from_numpy(X[idx[k:k + BATCH]]).to(dev)))
        acc = 0
        for rot, fl in ((0, False), (1, False), (2, False), (3, False), (0, True), (2, True)):
            a = torch.rot90(x, rot, (-2, -1))
            a = a.flip(-1) if fl else a
            with torch.autocast("cuda", dtype=torch.bfloat16):
                p = torch.sigmoid(net(a)[:, 0].float())
            p = p.flip(-1) if fl else p
            acc = acc + torch.rot90(p, -rot, (-2, -1))
        out.append((acc / 6).cpu().numpy())
    return np.concatenate(out)


def hull_of(p):
    m = (p > 0.5).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, 8)
    if n <= 1:
        return np.zeros_like(m), 0.0
    m = (lab == 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))).astype(np.uint8)
    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    h = cv2.convexHull(max(cs, key=cv2.contourArea))
    out = np.zeros_like(m)
    cv2.fillConvexPoly(out, h, 1)
    return out, float(m.sum() / max(out.sum(), 1))


def iou(a, b):
    a, b = a > 0, b > 0
    return float((a & b).sum() / max((a | b).sum(), 1))


def run_round(ids, fold, X, Y, train_ok, dev, tag):
    prob = np.zeros((len(SEEDS), len(ids), S, S), np.float32)
    f_arr = np.array([fold[s] for s in ids])
    for f in range(5):
        te = np.flatnonzero(f_arr == f)
        tr = np.flatnonzero((f_arr != f) & train_ok)
        for k, seed in enumerate(SEEDS):
            net, loss = train_fold(X, Y, tr, 100 * seed + f, dev)
            prob[k, te] = predict(net, X, te, dev)
            if tag == "r2":
                torch.save(net.state_dict(), OUT / f"model_fold{f}_seed{seed}.pt")
            v = te[train_ok[te]]
            ious = [iou(prob[k, i] > 0.5, Y[i]) for i in v]
            print(f"{tag} fold {f} seed {seed}: train {len(tr)} loss {loss:.4f} | held-out trusted droplets n={len(v)} "
                  f"IoU median {np.median(ious):.4f} p5 {np.percentile(ious, 5):.4f}", flush=True)
            del net
            torch.cuda.empty_cache()
    return prob


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    dev = "cuda"
    ids, fold, area_model, X, Y = load_all()
    N = len(ids)
    ratio = np.array([area_model[s] / max(Y[i].mean(), 1e-6) for i, s in enumerate(ids)])
    bad_csv = ROOT / "annotation/panel2/hull_bad_list.csv"
    listed = {l.split(",")[0] for l in bad_csv.read_text(encoding="utf-8-sig").splitlines()[1:]}
    train_ok = np.array([(s not in listed) and 0.9 <= ratio[i] <= 1.1 for i, s in enumerate(ids)])
    print(f"droplets {N}, trusted for round 1: {train_ok.sum()} (excluded: {len(listed)} listed as truncated, "
          f"plus area mismatch with the paper model)", flush=True)
    p1 = run_round(ids, fold, X, Y, train_ok, dev, "r1").mean(0)
    iou1 = np.array([iou(hull_of(p1[i])[0], Y[i]) for i in range(N)])
    ok2 = train_ok & (iou1 >= 0.93)
    print(f"round 2 training labels: {ok2.sum()} (dropped {int((train_ok & ~ok2).sum())} that disagreed with round 1)", flush=True)
    p2 = run_round(ids, fold, X, Y, ok2, dev, "r2")
    prob = p2.mean(0)
    (OUT / "masks").mkdir(exist_ok=True)
    np.savez_compressed(OUT / "prob_r2.npz", ids=np.array(ids), prob=(prob * 255).round().astype(np.uint8))
    qc = {}
    for i, s in enumerate(ids):
        m, solid = hull_of(prob[i])
        seeds = [hull_of(p2[k, i])[0] for k in range(len(SEEDS))]
        cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        ell = 0.0
        if cs and len(cs[0]) >= 5:
            e = np.zeros_like(m)
            cv2.ellipse(e, cv2.fitEllipse(max(cs, key=cv2.contourArea)), 1, -1)
            ell = iou(e, m)
        n, _ = name_of(s)
        np.savez_compressed(OUT / "masks" / f"{n}.npz", drop_hull=m)
        qc[s] = dict(iou_old=round(iou(m, Y[i]), 4), area_new=float(m.mean()), area_old=float(Y[i].mean()),
                     area_model=area_model[s], solidity=round(solid, 4), ellipse_iou=round(ell, 4),
                     seed_iou=round(iou(seeds[0], seeds[1]), 4), uncertain=round(float(((prob[i] > 0.2) & (prob[i] < 0.8)).sum() / max(m.sum(), 1)), 4),
                     border=bool(m[0].any() or m[-1].any() or m[:, 0].any() or m[:, -1].any()),
                     trusted_label=bool(ok2[i]))
    (OUT / "qc.json").write_text(json.dumps(qc, indent=0))
    q = list(qc.values())
    t = [v["iou_old"] for v in q if v["trusted_label"]]
    print(f"trusted droplets: IoU new vs old median {np.median(t):.4f} p5 {np.percentile(t, 5):.4f} min {min(t):.4f}")
    print(f"changed (IoU with old < 0.9): {sum(v['iou_old'] < 0.9 for v in q)}  seed disagreement (IoU < 0.97): {sum(v['seed_iou'] < 0.97 for v in q)}"
          f"  odd shape (ellipse IoU < 0.93): {sum(v['ellipse_iou'] < 0.93 for v in q)}")
    print("DONE")


if __name__ == "__main__":
    main()
