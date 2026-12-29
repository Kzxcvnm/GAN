"""공유 실험 분석. 판정 기준은 docs/plan_share.md 4절.

만드는 파일: results/share_metrics.csv, results/share_analysis.md, results/{share_auc,share_diff}.png
"""
import csv
import numpy as np
from analyze import auc_rows, n_eq, paired_ci
from common import load_split, metrics

SEEDS, NBS, CURVE = range(30, 50), (25, 50, 100), {0: "C50", 50: "R50", 100: "R100", 200: "R200", 400: "R400", 1000: "U50"}
NAMES = ("auc", "acc", "bal_acc", "sens", "spec")
BLUE, ORANGE, AQUA, INK, MUTED = "#257de0", "#f47230", "#00b894", "#191919", "#666666"


def share_eq(auc, v):
    """E50과 같은 AUC를 내려면 A의 원본이 몇 장 필요한가. log 눈금을 쓰려고 B의 50장을 더해 계산한 뒤 뺀다."""
    return n_eq([50 + k for k in CURVE], auc, v) - 50


def main():
    yte, ytr = load_split("test")[1].numpy(), load_split("train")[1].numpy()
    F = [np.load(f"results/share/s{s}.npz") for s in SEEDS]
    conds = ["A_only", "S", *[f"{c}{n}" for n in NBS for c in "CEU"], "O50", *[f"R{k}" for k in (50, 100, 200, 400)]]
    M = {c: [metrics(yte, f[c]) for f in F] for c in conds}
    H = {c: [metrics(ytr[f["rest"]], f["rest_" + c]) for f in F] for c in conds}
    col = lambda c, m="auc", T=M: np.array([q[m] for q in T[c]])
    with open("results/share_metrics.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["condition", "seed", *NAMES, "holdout_auc"])
        for c in conds:
            for i, s in enumerate(SEEDS):
                w.writerow([c, s, *[round(M[c][i][k], 5) for k in NAMES], round(H[c][i]["auc"], 5)])

    rng, P = np.random.default_rng(0), {c: np.stack([f[c] for f in F]) for c in conds}
    pos, neg, boot = np.flatnonzero(yte == 1), np.flatnonzero(yte == 0), []
    for _ in range(2000):
        s = rng.integers(0, len(F), len(F)); t = np.concatenate([rng.choice(neg, len(neg)), rng.choice(pos, len(pos))])
        a = {c: auc_rows(yte[t], P[c][s][:, t]).mean() for c in {*[f"{c}{n}" for n in NBS for c in "CEU"], *CURVE.values()}}
        boot.append([*[(a[f"E{n}"] - a[f"C{n}"]) / (a[f"U{n}"] - a[f"C{n}"]) for n in NBS], *[a[f"E{n}"] - a[f"C{n}"] for n in NBS],
                     share_eq([a[c] for c in CURVE.values()], a["E50"])])
    lo, hi = np.percentile(boot, [2.5, 97.5], axis=0)

    f3 = lambda v: f"{v.mean():.4f} ± {v.std(ddof=1):.4f}"
    diff = lambda a, b, lv, T=M: "{:+.4f} | [{:+.4f}, {:+.4f}]".format(*paired_ci(col(a, T=T) - col(b, T=T), lv)) + f" | {(col(a, T=T) > col(b, T=T)).sum()}/{len(F)}"
    L = ["# 공유 실험 분석 (src/analyze_share.py가 만든 표)", "", f"시드 {len(F)}개. AUC의 시드 평균 ± 표준편차.", "",
         "| 조건 | 시험 AUC | 남은 학습 영상 AUC |", "|---|---|---|"]
    L += [f"| {c} | {f3(col(c))} | {f3(col(c, T=H))} |" for c in conds]
    L += ["", "## 가설 1: E − C (시험 AUC)", "", "| B | 평균 | 98.3% 구간 | 오른 시드 | 시드+시험영상 부트스트랩 95% |", "|---|---|---|---|---|"]
    L += [f"| {n} | {diff(f'E{n}', f'C{n}', 1 - .05 / 3)} | [{lo[3 + i]:+.4f}, {hi[3 + i]:+.4f}] |" for i, n in enumerate(NBS)]
    L += ["", "## 원본 대비 비율 (E − C) / (U − C)", "", "| B | U − C 평균 | 98.3% 구간 | 오른 시드 | 비율 | 95% 구간 |", "|---|---|---|---|---|---|"]
    for i, n in enumerate(NBS):
        r = (col(f"E{n}") - col(f"C{n}")).mean() / (col(f"U{n}") - col(f"C{n}")).mean()
        L.append(f"| {n} | {diff(f'U{n}', f'C{n}', 1 - .05 / 3)} | {r:.0%} | [{lo[i]:.0%}, {hi[i]:.0%}] |")
    q = share_eq([col(c).mean() for c in CURVE.values()], col("E50").mean())
    L += ["", f"환산 장수(B=50): 합성 1000장 = A의 원본 {q:.0f}장, 95% 구간 [{lo[-1]:.0f}, {hi[-1]:.0f}] (잴 수 있는 범위 0~1000)"]
    L += ["", "## 가설 2와 나머지 비교 (95% 구간, 가설 2 외에는 참고)", "", "| 비교 | 평균 | 95% 구간 | 앞쪽이 높은 시드 |", "|---|---|---|---|"]
    for a, b, t in (("E50", "O50", "**가설 2: A의 GAN − B 자신의 GAN**"), ("O50", "C50", "B 자신의 GAN − 받은 것 없음"), ("S", "A_only", "합성만 − A의 원본만"),
                    *[("A_only", f"E{n}", f"A의 분류기 − E (B={n})") for n in NBS], *[(f"E{n}", "S", f"E (B={n}) − 합성만") for n in NBS]):
        L.append(f"| {t} | {diff(a, b, .95)} |")
    L += ["", "## 두 번째 시험 세트(남은 학습 영상 3,608장)에서 E − C", "", "| B | 평균 | 98.3% 구간 | 오른 시드 |", "|---|---|---|---|"]
    L += [f"| {n} | {diff(f'E{n}', f'C{n}', 1 - .05 / 3, H)} |" for n in NBS]
    L += [f"| 가설 2 (E50 − O50, 95% 구간) | {diff('E50', 'O50', .95, H)} |"]
    L += ["", "## 다른 지표 (시험, 시드 평균)", "", "| 조건 | 정확도 | 균형 정확도 | 민감도 | 특이도 |", "|---|---|---|---|---|"]
    L += [f"| {c} | " + " | ".join(f"{col(c, k).mean():.3f}" for k in NAMES[1:]) + " |" for c in conds if c[0] != "R"]
    mem, tr = np.array([f["mem"] for f in F]), lambda k: [len(f[k]) for f in F]
    L += ["", "## GAN 점검", "", f"- A의 GAN: 첫 학습에 통과 {tr('ok_a').count(1)}/{len(F)}, 최종 라벨 일치율 최솟값 {min(f['ok_a'][-1] for f in F):.2f}",
          f"- B의 GAN: 첫 학습에 통과 {tr('ok_b').count(1)}/{len(F)}, 최종 라벨 일치율 최솟값 {min(f['ok_b'][-1] for f in F):.2f}"]
    for c, t in enumerate(("정상", "폐렴")):
        m, a, b = paired_ci(mem[:, c], .95); L.append(f"- 학습 영상 가려내기 AUC ({t}): {m:.3f} [{a:.3f}, {b:.3f}] (0.5 = 전혀 못 가림)")
    open("results/share_analysis.md", "w").write("\n".join(L) + "\n"); print("\n".join(L))
    draw(col, paired_ci)


def draw(col, ci):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    def clean(ax):
        for s in ("top", "right", "left"): ax.spines[s].set_visible(False)
        ax.spines["bottom"].set_color("#c3c2b7"); ax.tick_params(colors=MUTED, length=0); ax.set_axisbelow(True)
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    for c, color, mk, t in (("U", AQUA, "s", "U: + 1000 real images from A"), ("E", ORANGE, "D", "E: + 1000 GAN images from A"), ("C", BLUE, "o", "C: B's own images only")):
        q = np.array([ci(col(f"{c}{n}"), .95) for n in NBS]); xs = np.arange(3) + {"U": .05, "E": 0, "C": -.05}[c]
        ax.errorbar(xs, q[:, 0], [q[:, 0] - q[:, 1], q[:, 2] - q[:, 0]], color=color, lw=2, marker=mk, ms=8, mec="white", mew=1.5, label=t)
    ax.set_xticks(range(3), [f"{n}" for n in NBS]); ax.set_xlim(-.3, 2.3); ax.grid(axis="y", color="#e1e0d9", lw=.8)
    ax.set_xlabel("Real images owned by hospital B", color=MUTED); ax.set_ylabel("Test AUC (mean of 20 seeds, 95% CI)", color=MUTED)
    ax.legend(frameon=False, loc="lower right", labelcolor=INK); clean(ax)
    plt.tight_layout(); plt.savefig("results/share_auc.png", dpi=200); plt.close()

    rows = [*[(f"E - C, B = {n}", col(f"E{n}") - col(f"C{n}"), 1 - .05 / 3) for n in NBS], ("Own GAN - C, B = 50", col("O50") - col("C50"), .95)]
    fig, ax = plt.subplots(figsize=(7.5, 4)); ax.axvline(0, color=MUTED, lw=1)
    for i, (t, d, lv) in enumerate(rows):
        m, a, b = ci(d, lv)
        ax.scatter(d, np.full(len(d), i + .25), s=30, color=BLUE, alpha=.5, lw=0, label="one seed" if i == 0 else None)
        ax.plot([a, b], [i, i], color=ORANGE, lw=2, label="CI of the mean (98.3%; last row 95%)" if i == 0 else None); ax.plot(m, i, "D", color=ORANGE, ms=8)
        ax.annotate(f"{m:+.4f}", (m, i), (0, 8), textcoords="offset points", ha="center", color=INK, fontsize=9)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows]); ax.set_ylim(len(rows) - .5, -.5); ax.grid(axis="x", color="#e1e0d9", lw=.8)
    ax.set_xlabel("Test AUC difference (right of 0 = GAN images helped)", color=MUTED); clean(ax)
    ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(0, 1), ncol=2)
    plt.tight_layout(); plt.savefig("results/share_diff.png", dpi=200); plt.close()


if __name__ == "__main__":
    main()
