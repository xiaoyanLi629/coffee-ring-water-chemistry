#!/usr/bin/env python
"""Fill the resized-image cache (see CoffeeRingDataset._load_resized) for the given sizes, in parallel."""
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from data.dataset import CoffeeRingDataset, load_recipes  # noqa: E402


def work(args):
    size, lo, hi = args
    df = load_recipes(ROOT / 'data')
    keys = [(int(r.Table), int(r.Sample_ID)) for r in df.itertuples()]
    ds = CoffeeRingDataset(ROOT / 'data', keys, image_size=(size, size), augment=False)
    for i in range(lo, min(hi, len(ds))):
        ds._load_resized(ds.samples[i])
    return hi - lo


if __name__ == '__main__':
    sizes = [int(x) for x in sys.argv[1:]] or [224, 448]
    jobs = [(sz, lo, lo + 10) for sz in sizes for lo in range(0, 630, 10)]
    with ProcessPoolExecutor(48) as ex:
        print(sum(ex.map(work, jobs)), 'items')
