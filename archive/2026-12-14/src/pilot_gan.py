"""2단계 파일럿: N별 GAN 시험 학습, 시간 측정, 샘플 그리드, 다양성·복제 점검."""
import json, sys, numpy as np, torch
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from common import *
from gan import *
torch.set_num_threads(4)
ITERS = 4000
CK = (500, 1000, 2000, 4000)
xtr, ytr = load_split("train"); xva, yva = load_split("val")

def nn_dist(a, b):  # a의 각 영상에서 b의 가장 가까운 영상까지 L2 거리 (픽셀 단위 [-1,1])
    a = a.view(len(a), -1); b = b.view(len(b), -1)
    return torch.cdist(a, b).min(1).values

def mean_pair(a):
    a = a.view(len(a), -1); d = torch.cdist(a, a)
    return float(d.sum() / (len(a) * (len(a) - 1)))

report = {}
for n in [int(v) for v in sys.argv[1:]] or [100, 1000]:
    idx = stratified_subset(ytr, n, seed=0)
    X, Y = to_tensor(xtr[idx]), torch.from_numpy(ytr[idx])
    G, log, snaps = train_gan(X, Y, seed=0, iters=ITERS, checkpoints=CK)
    tot = log[-1]["sec"]
    print(f"N={n}: {ITERS} iter {tot}s ({tot/ITERS*1000:.1f} ms/iter)", flush=True)
    Xva = to_tensor(xva); Yva = torch.from_numpy(yva)
    fig, axs = plt.subplots(len(CK) + 1, 2, figsize=(7, 3 * (len(CK) + 1) * 0.6 + 1))
    rows = {}
    for r, ck in enumerate(CK):
        Gc = Generator(); Gc.load_state_dict(snaps[ck])
        for c in (0, 1):
            lab = torch.full((200,), c)
            s = sample(Gc, lab, seed=1)
            real = X[Y == c]
            realva = Xva[Yva == c][:200]
            grid = s[:16].squeeze(1).reshape(2, 8, 28, 28).permute(0, 2, 1, 3).reshape(56, 224)
            axs[r, c].imshow(grid, cmap="gray", vmin=-1, vmax=1); axs[r, c].axis("off")
            axs[r, c].set_title(f"{['normal','pneumonia'][c]} @ iter {ck}", fontsize=8)
            rows[f"{ck}_{c}"] = {
                "synth_mean_pair": mean_pair(s), "real_mean_pair": mean_pair(real[:200]),
                "synth_to_train_nn": float(nn_dist(s, real).mean()),
                "valreal_to_train_nn": float(nn_dist(realva, real).mean()),
                "synth_pix_mean": float(s.mean()), "real_pix_mean": float(real.mean())}
    # 마지막 줄: 실제 영상
    for c in (0, 1):
        real = X[Y == c][:16]
        if len(real) < 16: real = real.repeat(16 // len(real) + 1, 1, 1, 1)[:16]
        grid = real.squeeze(1).reshape(2, 8, 28, 28).permute(0, 2, 1, 3).reshape(56, 224)
        axs[-1, c].imshow(grid, cmap="gray", vmin=-1, vmax=1); axs[-1, c].axis("off")
        axs[-1, c].set_title(f"real (train) {['normal','pneumonia'][c]}", fontsize=8)
    plt.tight_layout(); plt.savefig(f"results/gan_pilot/grid_N{n}.png", dpi=130); plt.close()
    report[n] = {"sec_total": tot, "log": log, "stats": rows}
json.dump(report, open("results/gan_pilot/report_" + "_".join(map(str, report)) + ".json", "w"), indent=1)
for n, r in report.items():
    print(f"--- N={n}")
    for k, v in r["stats"].items():
        print(f"  {k:8s} 합성쌍거리 {v['synth_mean_pair']:.1f} / 실제쌍거리 {v['real_mean_pair']:.1f} | 합성→학습 최근접 {v['synth_to_train_nn']:.1f} / 검증실제→학습 최근접 {v['valreal_to_train_nn']:.1f}")
