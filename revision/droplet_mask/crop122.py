import cv2, numpy as np
g = cv2.imread("data/Table_5/Sample_5/2_rep/sem.jpg", 0)
big = cv2.resize(g, (1280, 960), interpolation=cv2.INTER_AREA)
big = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4)).apply(big)
v = cv2.cvtColor(big, cv2.COLOR_GRAY2BGR)
for x in range(0, 1280, 40):
    for y in range(0, 960, 12): cv2.line(v, (x, y), (x, y + 1), (255, 170, 90), 1)
    cv2.putText(v, str(x // 2), (x + 1, 952), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 255, 255), 1)
for y in range(0, 960, 40):
    for x in range(0, 1280, 12): cv2.line(v, (x, y), (x + 1, y), (255, 170, 90), 1)
    cv2.putText(v, str(y // 2), (1, y - 1), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 255, 255), 1)
cv2.imwrite("revision/droplet_mask/review/zoom/c122.png", v)
