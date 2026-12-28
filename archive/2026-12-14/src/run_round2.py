"""2차 실험(탐색): GAN 합성을 '쓸모있게' 만드는 변형들을 같은 프로토콜로 비교.
사용: python run_round2.py <출력폴더> <스레드수> <시드...>   (결과: <출력폴더>/N{n}_s{s}.json)

각 변형은 '같은 개수의 고전 증강을 넣은 짝 대조군'과 비교한다.
  A      R + 고전×3 + GAN×3          대조군 C6: R + 고전×6
  A_DA   R + 고전×3 + GAN(DiffAug)×3  대조군 C6
  PF     합성×3으로 사전학습 -> R+고전×3으로 미세조정   대조군 R+C3 (1차 결과 재사용 또는 재계산)
  F      분류기 확신도로 걸러낸 합성×3 + R              대조군 R+C3
  DA     R + GAN(DiffAug)×3                           대조군 R+C3
  Bg     R + 합성 정상 영상(클래스 균형까지만)         대조군 Bc: R + 고전 증강 정상 영상(같은 수)
"""
import json, os, sys, time
import numpy as np, torch
from common import *
from gan import train_gan, sample
from augment import classical_copies, random_affine

OUT, THREADS, SEEDS = sys.argv[1], int(sys.argv[2]), [int(v) for v in sys.argv[3:]]
torch.set_num_threads(THREADS)
NS = [100, 300, 1000]
GAN_ITERS, EPOCHS = int(os.environ.get("GAN_ITERS", 4000)), int(os.environ.get("EPOCHS", 60))

xtr, ytr = load_split("train"); xva, yva = load_split("val"); xte, yte = load_split("test")
Xte = to_tensor(xte)


def fit(xs, ys, seed, epochs=EPOCHS, init=None):
    model, _ = train_classifier(xs, ys.numpy(), seed=seed, epochs=epochs, init_model=init)
    return model


def ev(model):
    return metrics(yte, predict_prob(model, Xte))


def labels_for(Y, k):
    return torch.cat([torch.full((k * int((Y == c).sum()),), c) for c in (0, 1)])


def run_one(n, s):
    t0 = time.time()
    idx = stratified_subset(ytr, n, seed=s)
    X, Y = to_tensor(xtr[idx]), torch.from_numpy(ytr[idx])
    cat = torch.cat
    res = {}
    xc3, yc3 = classical_copies(X, Y, 3, seed=1000 + s)       # 1차 실험과 동일한 고전 증강
    xc6, yc6 = classical_copies(X, Y, 6, seed=1000 + s)
    res["R+C_k3"] = ev(fit(cat([X, xc3]), cat([Y, yc3]), s))
    res["R+C_k6"] = ev(fit(cat([X, xc6]), cat([Y, yc6]), s))
    f_R = fit(X, Y, s)                                          # 필터용 분류기: 실제 N장만으로 학습

    # 일반 GAN (1차와 같은 설정/시드 -> 1차 R+G_k3를 재현해야 한다)
    G, _, _ = train_gan(X, Y, seed=s, iters=GAN_ITERS)
    lab3 = labels_for(Y, 3)
    xg3 = sample(G, lab3, seed=2000 + s)
    res["R+G_k3_repro"] = ev(fit(cat([X, xg3]), cat([Y, lab3]), s))
    res["A"] = ev(fit(cat([X, xc3, xg3]), cat([Y, yc3, lab3]), s))
    # PF: 합성으로 사전학습 후 R+C3로 미세조정
    pre = fit(xg3, lab3, s, epochs=30)
    res["PF"] = ev(fit(cat([X, xc3]), cat([Y, yc3]), s, init=pre))
    # F: 6배 풀에서 실제 N장으로 학습한 분류기가 정답 라벨에 확신하는 순으로 3배만 남김
    lab6 = labels_for(Y, 6); xg6 = sample(G, lab6, seed=3000 + s)
    p1 = torch.from_numpy(predict_prob(f_R, xg6)); pc = torch.where(lab6 == 1, p1, 1 - p1)
    keep = []
    for c in (0, 1):
        ids = torch.nonzero(lab6 == c).squeeze(1)
        keep.append(ids[torch.argsort(pc[ids], descending=True)[: 3 * int((Y == c).sum())]])
    keep = cat(keep)
    res["F"] = ev(fit(cat([X, xg6[keep]]), cat([Y, lab6[keep]]), s))
    # B: 클래스 균형까지만 정상 영상 추가 (합성 vs 고전 증강 대조)
    n_need = int((Y == 1).sum() - (Y == 0).sum())
    if n_need > 0:
        xn = X[Y == 0]; xn_rep = xn.repeat(n_need // len(xn) + 1, 1, 1, 1)[:n_need]
        xbc = random_affine(xn_rep, 4000 + s)
        xbg = sample(G, torch.zeros(n_need, dtype=torch.long), seed=5000 + s)
        yb = torch.zeros(n_need, dtype=torch.long)
        res["Bc"] = ev(fit(cat([X, xbc]), cat([Y, yb]), s))
        res["Bg"] = ev(fit(cat([X, xbg]), cat([Y, yb]), s))
    # DiffAugment GAN
    Gd, _, _ = train_gan(X, Y, seed=s, iters=GAN_ITERS, diffaug=True)
    xd3 = sample(Gd, lab3, seed=2000 + s)
    res["DA"] = ev(fit(cat([X, xd3]), cat([Y, lab3]), s))
    res["A_DA"] = ev(fit(cat([X, xc3, xd3]), cat([Y, yc3, lab3]), s))
    return {"N": n, "seed": s, "test": res, "sec": round(time.time() - t0, 1)}


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    for s in SEEDS:
        for n in NS:
            path = f"{OUT}/N{n}_s{s}.json"
            if os.path.exists(path):
                continue
            r = run_one(n, s); json.dump(r, open(path, "w"))
            t = r["test"]
            print(f"N={n} s={s} " + " ".join(f"{k}={v['auc']:.3f}" for k, v in t.items()) + f" ({r['sec']}s)", flush=True)
