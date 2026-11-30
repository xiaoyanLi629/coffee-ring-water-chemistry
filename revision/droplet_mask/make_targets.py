#!/usr/bin/env python
"""Step 2 (run only after the new masks are approved): build a new training-target cache that uses the corrected droplet masks.

For every droplet:
  drop      = new mask (SEM-derived, 448x448, SEM frame)          was: Otsu mask of the EDS total signal
  drop_hull = new mask                                             was: convex hull of that Otsu mask
  salt      = salt hot-spot map recomputed inside the new mask     was: computed inside the Otsu mask
              (same function and constants as scripts/e2e_targets.py)
  phase     = unchanged (from the crystal_ds3 labels, whose mask comes from the predicted element maps)
Writes <out>/<droplet>.npz; the original cache is only read. Also writes report.json comparing old and new targets.
usage (project root):  make_targets.py [--out revision/droplet_mask/e2e_targets_v2]
"""
import os
import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from scipy import ndimage as ndi

ROOT = Path(".").resolve()
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import crystal_unit_test as CU  # noqa: E402
import e2e_targets as ET  # noqa: E402

OLD = Path(os.environ.get('COFFEE_CACHE') or Path(os.environ.get('COFFEE_ROOT') or Path(__file__).resolve().parents[2]) / 'cache') / 'e2e_targets'
S = 448


def one(job):
    name, mdir, out = job
    old = np.load(OLD / f"{name}.npz")
    new = np.load(mdir / f"{name}.npz")["drop_hull"].astype(np.uint8)
    eds = CU.eds_grid(name.replace("__", "/"), True)
    m = cv2.resize(new, (CU.W, CU.H), interpolation=cv2.INTER_NEAREST) > 0
    Z = ET.zmax(eds, m)
    salt = cv2.resize(np.clip((Z - 2) / 4, 0, 1).astype(np.float32), (S, S), interpolation=cv2.INTER_AREA)
    salt = (salt * 255).round().astype(np.uint8)
    np.savez_compressed(out / f"{name}.npz", drop=new, drop_hull=new, salt=salt, phase=old["phase"])

    def ncry(s, d):
        lab, _ = ndi.label((s > 127) & (d > 0))
        sz = np.bincount(lab.ravel())[1:]
        return int((sz >= 3).sum())

    a, b = old["drop_hull"] > 0, new > 0
    return name, dict(iou_drop=float((a & b).sum() / max((a | b).sum(), 1)), salt_px_old=int((old["salt"] > 127).sum()),
                      salt_px_new=int((salt > 127).sum()), crystals_old=ncry(old["salt"], old["drop_hull"]), crystals_new=ncry(salt, new))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--masks", default="revision/droplet_mask/masks")
    ap.add_argument("--out", default="revision/droplet_mask/e2e_targets_v2")
    a = ap.parse_args()
    out = ROOT / a.out
    out.mkdir(parents=True, exist_ok=True)
    names = sorted(p.stem for p in (ROOT / a.masks).glob("*.npz"))
    assert len(names) == 625, len(names)
    with ProcessPoolExecutor(20) as ex:
        rep = dict(ex.map(one, [(n, ROOT / a.masks, out) for n in names]))
    (out / "report.json").write_text(json.dumps(rep))
    v = list(rep.values())
    ch = [x for x in v if x["iou_drop"] < 0.9]
    for tag, g in (("changed droplets", ch), ("unchanged droplets", [x for x in v if x["iou_drop"] >= 0.9])):
        med = lambda k: float(np.median([x[k] for x in g]))
        print(f"{tag}: n={len(g)}  salt pixels median {med('salt_px_old'):.0f} -> {med('salt_px_new'):.0f}   "
              f"reference crystals median {med('crystals_old'):.0f} -> {med('crystals_new'):.0f}")
    print("total reference crystals", sum(x["crystals_old"] for x in v), "->", sum(x["crystals_new"] for x in v))


if __name__ == "__main__":
    main()
