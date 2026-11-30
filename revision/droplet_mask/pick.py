import json, numpy as np
q = json.load(open("revision/droplet_mask/qc_v2.json")); idx = {d["sid"]: d["n"] for d in json.load(open("revision/droplet_mask/review/index.json"))}
sp = sorted(q, key=lambda s: -q[s]["spread"])
dx = sorted(q, key=lambda s: -q[s]["dx"])
print("largest spread", [(idx[s], s, round(q[s]["spread"]), round(q[s]["dx"])) for s in sp[:10]])
print("largest shift", [(idx[s], s, round(q[s]["dx"]), round(q[s]["dy"])) for s in dx[:8]])
print("smallest shift", [(idx[s], s, round(q[s]["dx"]), round(q[s]["dy"])) for s in dx[-8:]])
