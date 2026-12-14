"""3단계 본 실험. (N, 시드)마다 같은 실제 부분집합으로 GAN 1개와 분류기 여러 조건을 학습.
결과는 results/main/N{n}_s{s}.json 에 저장하며, 이미 있으면 건너뛴다(중단 후 재개 가능)."""
import json, os, sys, time
import numpy as np, torch
from common import *
from gan import Generator, train_gan, sample
from augment import classical_copies

torch.set_num_threads(4)
NS = [100, 300, 1000]
SEEDS = list(range(10))
GAN_ITERS, CK = 4000, (2000, 4000)
EPOCHS = 60
KS = (1, 3)

xtr, ytr = load_split("train"); xva, yva = load_split("val"); xte, yte = load_split("test")
Xva, Xte = to_tensor(xva), to_tensor(xte)


def nn_mean(a, b):
    return float(torch.cdist(a.view(len(a), -1), b.view(len(b), -1)).min(1).values.mean())


def synth_labels(y, k):
    return torch.cat([torch.full((k * int((y == c).sum()),), c) for c in (0, 1)])


def evaluate(xs, ys, seed):
    """학습 데이터(xs, ys)로 분류기를 학습하고 테스트셋 지표를 반환."""
    model, _ = train_classifier(xs, ys.numpy(), seed=seed, epochs=EPOCHS)
    return metrics(yte, predict_prob(model, Xte))


def run_one(n, s):
    t0 = time.time()
    idx = stratified_subset(ytr, n, seed=s)
    X, Y = to_tensor(xtr[idx]), torch.from_numpy(ytr[idx])
    out = {"N": n, "seed": s, "n_pos": int(Y.sum()), "test": {}, "check": {}}
    out["test"]["R"] = evaluate(X, Y, s)
    for k in KS:
        xc, yc = classical_copies(X, Y, k, seed=1000 + s)
        out["test"][f"R+C_k{k}"] = evaluate(torch.cat([X, xc]), torch.cat([Y, yc]), s)
    G, log, snaps = train_gan(X, Y, seed=s, iters=GAN_ITERS, checkpoints=CK)
    out["gan_sec"] = log[-1]["sec"] if log else None
    out["gan_log"] = log
    early, final = CK
    Gs = {final: G}
    G2 = Generator(); G2.load_state_dict(snaps[early]); Gs[early] = G2
    for it, Gm in Gs.items():
        for k in KS:
            lab = synth_labels(Y, k)
            xs = sample(Gm, lab, seed=2000 + s)
            if it == final:
                out["test"][f"R+G_k{k}"] = evaluate(torch.cat([X, xs]), torch.cat([Y, lab]), s)
            elif k == 3:
                out["test"]["R+G_k3_it2000"] = evaluate(torch.cat([X, xs]), torch.cat([Y, lab]), s)
            if it == final and k == 3:
                out["test"]["G_only_k3"] = evaluate(xs, lab, s)
                for c in (0, 1):
                    tr_c = X[Y == c]
                    out["check"][f"c{c}"] = {
                        "synth_to_train_nn": nn_mean(xs[lab == c][:200], tr_c),
                        "val_to_train_nn": nn_mean(Xva[torch.from_numpy(yva) == c][:200], tr_c),
                        "synth_pair": float(torch.cdist(xs[lab == c][:200].flatten(1), xs[lab == c][:200].flatten(1)).mean()),
                        "real_pair": float(torch.cdist(tr_c[:200].flatten(1), tr_c[:200].flatten(1)).mean())}
    out["sec"] = round(time.time() - t0, 1)
    return out


if __name__ == "__main__":
    for s in SEEDS:           # 시드 바깥 루프: 어느 시점에 멈춰도 모든 N에 대해 같은 시드 수가 확보됨
        for n in NS:
            path = f"results/main/N{n}_s{s}.json"
            if os.path.exists(path):
                continue
            r = run_one(n, s)
            json.dump(r, open(path, "w"))
            t = r["test"]
            print(f"N={n} s={s} AUC R={t['R']['auc']:.3f} R+C3={t['R+C_k3']['auc']:.3f} "
                  f"R+G3={t['R+G_k3']['auc']:.3f} G={t['G_only_k3']['auc']:.3f} ({r['sec']}s)", flush=True)
