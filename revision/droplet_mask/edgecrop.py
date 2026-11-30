"""full-resolution crops of the left / right / top / bottom extremes of the new mask for chosen droplet numbers"""
import sys, json, re, numpy as np, cv2
from pathlib import Path
R = Path("revision/droplet_mask/review")
idx = {d["n"]: d for d in json.loads((R / "index.json").read_text())}
rows = []
for n in [int(x) for x in sys.argv[2:]]:
    sid = idx[n]["sid"]; t, s, r = re.match(r"T(\d)_S(\d+)_(\d)_rep", sid).groups()
    g = cv2.imread(f"data/Table_{t}/Sample_{s}/{r}_rep/sem.jpg", 0)
    m = np.load(f"revision/droplet_mask/masks/Table_{t}__Sample_{s}__{r}_rep.npz")["drop_hull"]
    m = cv2.resize(m, (2560, 1920), interpolation=cv2.INTER_NEAREST)
    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE); c = max(cs, key=cv2.contourArea)
    P = c[:, 0, :]
    pts = [P[P[:, 0].argmin()], P[P[:, 0].argmax()], P[P[:, 1].argmin()], P[P[:, 1].argmax()]]
    tiles = []
    sid_ = sid
    for name, (x, y) in zip(("left", "right", "top", "bottom"), pts):
        x0, y0 = int(np.clip(x - 150, 0, 2560 - 300)), int(np.clip(y - 150, 0, 1920 - 300))
        crop = g[y0:y0 + 300, x0:x0 + 300].astype(np.float32)
        lo, hi = np.percentile(crop, (1, 99)); crop = np.clip((crop - lo) * 255 / max(hi - lo, 1), 0, 255).astype(np.uint8)
        v = cv2.cvtColor(crop, cv2.COLOR_GRAY2BGR)
        cv2.polylines(v, [c - np.array([x0, y0])], True, (0, 255, 255), 1)
        m2 = cv2.resize(np.load(f"revision/droplet_mask/masks_v2/Table_{t}__Sample_{s}__{r}_rep.npz")["drop_hull"], (2560, 1920), interpolation=cv2.INTER_NEAREST)
        c2s, _ = cv2.findContours(m2, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.polylines(v, [max(c2s, key=cv2.contourArea) - np.array([x0, y0])], True, (0, 0, 255), 1)
        v = cv2.resize(v, (450, 450), interpolation=cv2.INTER_NEAREST)
        cv2.putText(v, f"#{n} {name}", (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)
        tiles.append(np.pad(v, ((2, 2), (2, 2), (0, 0)), constant_values=200))
    rows.append(np.hstack(tiles))
cv2.imwrite(sys.argv[1], np.vstack(rows))
