"""본 실험 분석: 사전 확정한 주 분석(k=3, R+G − R+C, N별 짝지은 AUC 차이)과 보조 분석."""
import glob, json
import numpy as np
from scipy import stats
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

runs = [json.load(open(f)) for f in sorted(glob.glob("results/main/N*_s*.json"))]
NS = sorted({r["N"] for r in runs})
conds = ["R", "R+C_k1", "R+G_k1", "R+C_k3", "R+G_k3", "R+G_k3_it2000", "G_only_k3"]


def col(n, cond, key="auc"):
    rs = sorted([r for r in runs if r["N"] == n], key=lambda r: r["seed"])
    return np.array([r["test"][cond][key] for r in rs]), [r["seed"] for r in rs]


def paired(a, b, rng=np.random.default_rng(0)):
    d = a - b; m = len(d)
    if m < 2:
        return d.mean(), (np.nan, np.nan), (np.nan, np.nan), int((d > 0).sum())
    se = d.std(ddof=1) / np.sqrt(m)
    t = stats.t.ppf(0.975, m - 1)
    boot = np.array([rng.choice(d, m).mean() for _ in range(10000)])
    return d.mean(), (d.mean() - t * se, d.mean() + t * se), tuple(np.percentile(boot, [2.5, 97.5])), (d > 0).sum()


L = []
L.append(f"시드 수: N별 { {n: len(col(n,'R')[0]) for n in NS} }\n")
L.append("## 조건별 테스트 AUC (평균 ± 표준편차)\n")
L.append("| N | " + " | ".join(conds) + " |"); L.append("|---|" + "---|" * len(conds))
for n in NS:
    L.append(f"| {n} | " + " | ".join(f"{col(n,c)[0].mean():.3f} ± {col(n,c)[0].std(ddof=1):.3f}" for c in conds) + " |")
L.append("\n## 짝지은 AUC 차이 (같은 시드끼리, 평균 [t 95% CI] {부트스트랩 95% CI}, 양수인 시드 수)\n")
comps = [("[주] R+G − R+C, k=3", "R+G_k3", "R+C_k3"), ("R+G − R+C, k=1", "R+G_k1", "R+C_k1"),
         ("R+G − R, k=3", "R+G_k3", "R"), ("R+C − R, k=3", "R+C_k3", "R"),
         ("R+G(4000) − R+G(2000), k=3", "R+G_k3", "R+G_k3_it2000"), ("G_only − R, k=3", "G_only_k3", "R")]
for name, a, b in comps:
    L.append(f"**{name}**\n")
    for n in NS:
        m, ci, bci, pos = paired(col(n, a)[0], col(n, b)[0])
        sig = "0 제외" if (ci[0] > 0 or ci[1] < 0) else "0 포함"
        L.append(f"- N={n}: {m:+.4f} [{ci[0]:+.4f}, {ci[1]:+.4f}] {{{bci[0]:+.4f}, {bci[1]:+.4f}}}  ({sig}, 양수 {pos}/{len(col(n,a)[0])})")
    L.append("")
L.append("## 다른 지표 (k=3, 평균)\n")
L.append("| N | 조건 | 균형 정확도 | 민감도 | 특이도 |\n|---|---|---|---|---|")
for n in NS:
    for c in ["R", "R+C_k3", "R+G_k3", "G_only_k3"]:
        L.append(f"| {n} | {c} | " + " | ".join(f"{col(n,c,k)[0].mean():.3f}" for k in ("bal_acc", "sens", "spec")) + " |")
L.append("\n## 합성 영상 점검 (k=3, 시드 평균; 픽셀 L2 거리)\n")
L.append("| N | 클래스 | 합성→학습 최근접 | 검증 실제→학습 최근접 | 합성끼리 평균거리 | 학습 실제끼리 평균거리 |\n|---|---|---|---|---|---|")
for n in NS:
    for c in (0, 1):
        rs = [r["check"][f"c{c}"] for r in runs if r["N"] == n]
        L.append(f"| {n} | {['정상','폐렴'][c]} | " + " | ".join(f"{np.mean([x[k] for x in rs]):.2f}" for k in ("synth_to_train_nn", "val_to_train_nn", "synth_pair", "real_pair")) + " |")
L.append(f"\nGAN 학습 시간: 평균 {np.mean([r['gan_sec'] for r in runs]):.0f}초")
open("results/analysis.md", "w").write("\n".join(L) + "\n")
print("\n".join(L))

# 그림: N별 조건 비교 (점 = 시드, 막대 = 평균)
fig, axs = plt.subplots(1, len(NS), figsize=(4.2 * len(NS), 3.8), sharey=True)
axs = np.atleast_1d(axs)
show = ["R", "R+C_k3", "R+G_k3"]
labels = ["real only", "+classical x3", "+GAN x3"]
for ax, n in zip(axs, NS):
    for i, c in enumerate(show):
        v = col(n, c)[0]
        ax.bar(i, v.mean(), color="#cbd5e1", width=0.6)
        ax.scatter(np.full(len(v), i) + np.random.default_rng(i).uniform(-.12, .12, len(v)), v, s=14, color="#1e3a8a", zorder=3)
    ax.set_xticks(range(3)); ax.set_xticklabels(labels, fontsize=8); ax.set_title(f"N={n}")
    ax.set_ylim(0.8, 0.97)
axs[0].set_ylabel("test AUC")
plt.tight_layout(); plt.savefig("results/main_auc.png", dpi=140)
