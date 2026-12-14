"""1단계 기준선: 실제 데이터만(R)으로 학습한 분류기를 N별·시드별로 평가."""
import json, sys, time
import numpy as np
import torch
from common import *

torch.set_num_threads(4)
NS = [100, 300, 1000, 4708]
SEEDS = [0, 1, 2, 3, 4]
EPOCHS = 60  # 파일럿(pilot_epochs.py)에서 검증 AUC가 평탄해지는 구간

xtr, ytr = load_split("train"); xva, yva = load_split("val"); xte, yte = load_split("test")
Xva, Xte = to_tensor(xva), to_tensor(xte)

rows = []
for n in NS:
    for s in SEEDS:
        t0 = time.time()
        idx = stratified_subset(ytr, n, seed=s)
        model, curve = train_classifier(to_tensor(xtr[idx]), ytr[idx], seed=s, epochs=EPOCHS, x_val=Xva, y_val=yva)
        m = metrics(yte, predict_prob(model, Xte))
        rows.append({"N": n, "seed": s, "n_pos": int(ytr[idx].sum()), "val_auc_curve": curve,
                     "test": m, "sec": round(time.time() - t0, 1)})
        print(f"N={n:5d} seed={s} pos={ytr[idx].sum():4d} test_auc={m['auc']:.3f} bal_acc={m['bal_acc']:.3f} "
              f"sens={m['sens']:.3f} spec={m['spec']:.3f} ({rows[-1]['sec']}s)", flush=True)
json.dump(rows, open("results/baseline.json", "w"))
