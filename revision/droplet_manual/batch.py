# main session: boxes read by eye from contact sheets of the SEM images; SAM traces, the model is loaded once
import json, sys, warnings; warnings.filterwarnings('ignore')
import cv2, numpy as np, torch
from pathlib import Path
from transformers import SamModel, SamProcessor
import drop
W = Path(__file__).resolve().parent
B = json.loads(sys.argv[1])
dev = 'mps'
model = SamModel.from_pretrained(drop.WEIGHTS).eval().to(dev); proc = SamProcessor.from_pretrained(drop.WEIGHTS)
for i, box in B.items():
    rgb = np.repeat(drop.img(i)[:, :, None], 3, 2)
    inp = proc(images=rgb, input_boxes=[[box]], return_tensors='pt')
    with torch.no_grad():
        out = model(**{k: (v.float() if v.dtype == torch.float64 else v).to(dev) for k, v in inp.items() if k not in ('original_sizes', 'reshaped_input_sizes')}, multimask_output=False)
    m = proc.image_processor.post_process_masks(out.pred_masks.cpu(), inp['original_sizes'], inp['reshaped_input_sizes'])[0][0, 0].numpy().astype(np.uint8)
    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    c = cv2.approxPolyDP(max(cs, key=cv2.contourArea), 1.0, True)[:, 0, :]
    poly = [[float(x), float(y)] for x, y in c]
    (W / 'anns' / f'{i}.json').write_text(json.dumps(dict(id=i, poly=poly, source=f'sam box={box} (main session)')))
    print(i, drop.describe(poly), 'score', round(float(out.iou_scores[0, 0, 0]), 3), flush=True)
