#!/usr/bin/env python
"""Large overlays for chosen droplets (2 x 2 per image, 640x480 each). Run from the project root.
usage: zoom_masks.py OUT.png N [N ...]      N = droplet number as printed on the review sheets (#N); at most 4 per image
Red = new mask, thin yellow = old EDS hull."""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

R = Path("revision/droplet_mask/review")
idx = {d["n"]: d for d in json.loads((R / "index.json").read_text())}
tiles = []
for n in [int(x) for x in sys.argv[2:6]]:
    d = idx[n]
    t = cv2.imread(str(R / "thumbs" / f"{d['sid']}.jpg"))
    if d["old"]:
        cv2.polylines(t, [np.array(d["old"])], True, (0, 255, 255), 1, cv2.LINE_AA)
    if d["new"]:
        cv2.polylines(t, [np.array(d["new"])], True, (0, 0, 255), 1, cv2.LINE_AA)
    cv2.putText(t, f"#{n} {d['sid'][:-4]}", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2, cv2.LINE_AA)
    tiles.append(np.pad(t, ((2, 2), (2, 2), (0, 0)), constant_values=220))
while len(tiles) % 2:
    tiles.append(np.zeros_like(tiles[0]))
cv2.imwrite(sys.argv[1], np.vstack([np.hstack(tiles[i:i + 2]) for i in range(0, len(tiles), 2)]))
print(sys.argv[1])
