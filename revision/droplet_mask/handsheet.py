import sys, json, re, numpy as np, cv2
from pathlib import Path
D = Path("revision/droplet_mask"); R = D / "review"
idx = {d["n"]: d for d in json.loads((R / "index.json").read_text())}
ns = [int(x) for x in sys.argv[2:]]
tiles = []
for n in ns:
    sid = idx[n]["sid"]; t_, s, r = re.match(r"T(\d)_S(\d+)_(\d)_rep", sid).groups()
    t = cv2.imread(str(R / "thumbs" / f"{sid}.jpg"))
    for x in range(50, 640, 50):
        for y in range(0, 480, 9): cv2.line(t, (x, y), (x, y + 1), (255, 170, 90), 1)
        if x % 100 == 0: cv2.putText(t, str(x), (x + 1, 476), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 255, 255), 1)
    for y in range(50, 480, 50):
        for x in range(0, 640, 9): cv2.line(t, (x, y), (x + 1, y), (255, 170, 90), 1)
        if y % 100 == 0: cv2.putText(t, str(y), (1, y - 1), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 255, 255), 1)
    m = np.load(D / "masks_v2" / f"Table_{t_}__Sample_{s}__{r}_rep.npz")["drop_hull"]
    m = cv2.resize(m, (640, 480), interpolation=cv2.INTER_NEAREST)
    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(t, cs, -1, (0, 0, 255), 1)
    cv2.putText(t, f"#{n} {sid[:-4]}", (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)
    tiles.append(np.pad(t, ((2, 2), (2, 2), (0, 0)), constant_values=220))
while len(tiles) % 2: tiles.append(np.zeros_like(tiles[0]))
cv2.imwrite(sys.argv[1], np.vstack([np.hstack(tiles[i:i + 2]) for i in range(0, len(tiles), 2)]))
