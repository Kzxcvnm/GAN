"""예비 점검. 시드 100, train과 val만 사용한다 (test는 불러오지도 않는다).

python src/pilot.py gan 300   GAN 갱신 횟수별로 생성 영상, 라벨, 암기를 점검
python src/pilot.py clf       분류기 갱신 횟수별 val AUC
"""
import json, sys, time
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from common import *
from gan import train_gan, sample

torch.set_num_threads(1)
SEED = 100
xtr, ytr = load_split("train"); xva, yva = load_split("val")


def nearest(a, b):
    """a의 각 영상과 가장 가까운 b 영상의 거리(픽셀 L2)와 번호."""
    return torch.cdist(a.flatten(1), b.flatten(1)).min(1)


def show(rows, path, titles):
    fig, ax = plt.subplots(len(rows), 1, figsize=(12, 1.35 * len(rows)))
    for a, r, t in zip(ax, rows, titles):
        a.imshow(torch.cat(list(r[:, 0]), 1), cmap="gray", vmin=-1, vmax=1); a.axis("off"); a.set_title(t, fontsize=8)
    plt.tight_layout(); plt.savefig(path, dpi=100); plt.close()


def pilot_gan(n):
    idx = balanced_subset(ytr, n, SEED); x, y = xtr[idx], ytr[idx]
    # 라벨 심판: 학습 데이터 전체로 만든 분류기. 진단에만 쓰고 E 조건의 학습에는 쓰지 않는다.
    judge = train_classifier(xtr, ytr, SEED, aug=True)
    out = {"N": n, "judge_acc_on_val": metrics(yva, predict(judge, xva))["bal_acc"], "steps": {}}
    t0 = time.time()

    def check(step, G):
        s, l = sample(G, 400, seed=SEED)
        r = {"sec": round(time.time() - t0), "label_ok": metrics(l, predict(judge, s))["bal_acc"]}
        for c in (0, 1):
            tr, va, sc = x[y == c], xva[yva == c][:135], s[l == c]
            d, i = nearest(sc, tr)
            r[f"class{c}"] = {"synth_to_train": float(d.mean()), "val_to_train": float(nearest(va, tr)[0].mean()),
                              "synth_pair": float(torch.pdist(sc.flatten(1)).mean()), "real_pair": float(torch.pdist(tr.flatten(1)).mean())}
            show([sc[:12], tr[i[:12]], tr[:12]], f"results/pilot/N{n}_step{step}_class{c}.png",
                 ["generated", "nearest training image", "random training images"])
        sy, sl = sample(G, n, seed=SEED + 1)
        net = train_classifier(torch.cat([x, sy]), torch.cat([y, sl]), SEED, aug=True)
        r["E_val_auc"] = metrics(yva, predict(net, xva))["auc"]
        out["steps"][step] = r
        json.dump(out, open(f"results/pilot/gan_N{n}.json", "w"), indent=1)
        print(n, step, r, flush=True)
    train_gan(x, y, SEED, 6000, checkpoints=(1000, 2000, 4000, 6000), on_checkpoint=check)


def pilot_clf():
    out = {}
    for n in (25, 100, 1000):
        idx = balanced_subset(ytr, n, SEED)
        for name, aug in (("A", False), ("C", True)):
            curve = {}
            train_classifier(xtr[idx], ytr[idx], SEED, aug, steps=4000, checkpoints=(250, 500, 1000, 2000, 3000, 4000),
                             on_checkpoint=lambda k, net: curve.update({k: round(metrics(yva, predict(net, xva))["auc"], 4)}))
            out[f"{name}_N{n}"] = curve; print(name, n, curve, flush=True)
            json.dump(out, open("results/pilot/clf.json", "w"), indent=1)


if __name__ == "__main__":
    pilot_gan(int(sys.argv[2])) if sys.argv[1] == "gan" else pilot_clf()
