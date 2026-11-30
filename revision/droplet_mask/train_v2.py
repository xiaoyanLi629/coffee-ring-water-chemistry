#!/usr/bin/env python
"""Run the original src/e2e/train.py with the corrected training targets (droplet mask v2) without modifying the original code.
usage (project root):  train_v2.py <same arguments as src/e2e/train.py>"""
import runpy, sys
from pathlib import Path
ROOT = Path.cwd()
sys.path.insert(0, str(ROOT / "src"))
import e2e.data as D  # noqa: E402
NEW = (ROOT / "revision/droplet_mask/e2e_targets_v2").resolve()
assert len(list(NEW.glob("*.npz"))) == 625, NEW
d = list(D.E2EDataset.__init__.__defaults__)       # (crystal_dir, target_dir, size, drop_key)
assert str(d[1]).endswith("e2e_targets"), d
d[1] = NEW
D.E2EDataset.__init__.__defaults__ = tuple(d)
print("training targets:", NEW, flush=True)
sys.argv[0] = str(ROOT / "src/e2e/train.py")
runpy.run_path(sys.argv[0], run_name="__main__")
