"""파일럿: 기준선 분류기의 epoch 수를 검증 AUC로 정한다 (테스트셋은 보지 않는다)."""
import json, numpy as np, torch
from common import *
torch.set_num_threads(4)
xtr, ytr = load_split("train"); xva, yva = load_split("val")
Xva = to_tensor(xva)
res = {}
for n in [100, 300, 1000, 4708]:
    curves = []
    for s in [0, 1, 2]:
        idx = stratified_subset(ytr, n, seed=s)
        _, c = train_classifier(to_tensor(xtr[idx]), ytr[idx], seed=s, epochs=150, x_val=Xva, y_val=yva)
        curves.append(c)
    m = np.mean(curves, 0)
    res[n] = m.tolist()
    print(f"N={n:5d} 평균 검증AUC 최대 {m.max():.3f} @epoch {m.argmax()+1} | ep30 {m[29]:.3f} ep60 {m[59]:.3f} ep100 {m[99]:.3f} ep150 {m[149]:.3f}", flush=True)
json.dump(res, open("results/pilot_epochs.json", "w"))
