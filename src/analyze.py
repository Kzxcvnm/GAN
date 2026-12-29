"""본 실험 분석. 판정 기준은 docs/plan.md 5절에 실험 전에 적어 둔 것이다.

만드는 파일: results/metrics.csv, results/diff.csv, results/analysis.md, results/{curve,diff,samples}.png
"""
import csv
import numpy as np
import torch
from scipy import stats
from sklearn.isotonic import IsotonicRegression
from common import load_split, metrics, predict, train_classifier

NS, RS = (100, 300, 1000), (0.5, 1, 2)
CURVE_NS = (25, 50, 100, 200, 300, 500, 1000, 2000)
SEEDS = range(20, 30)
BOOT = 2000


def n_eq(ns, curve, v):
    """C 곡선에서 성능 v에 해당하는 실제 영상 수. 곡선 밖이면 끝값을 돌려준다(외삽하지 않음)."""
    x = np.log2(ns)
    iso = IsotonicRegression().fit_transform(x, curve) + 1e-9 * np.arange(len(x))   # 평평한 구간에서도 역함수가 있게
    return float(2 ** np.interp(v, iso, x))


def auc_rows(y, p):
    """p의 행마다 AUC. 순위합 공식이며 동점은 평균 순위로 처리한다."""
    r = stats.rankdata(p, axis=1)
    n1 = int((y == 1).sum()); n0 = len(y) - n1
    return (r[:, y == 1].sum(1) - n1 * (n1 + 1) / 2) / (n1 * n0)


def paired_ci(d, level):
    h = stats.t.ppf((1 + level) / 2, len(d) - 1) * d.std(ddof=1) / len(d) ** .5
    return d.mean(), d.mean() - h, d.mean() + h


def main():
    yte = load_split("test")[1].numpy()
    prob = {}                                                       # (조건, N) -> 시드 x test영상 확률
    for n in CURVE_NS:
        fs = [np.load(f"results/main/s{s}_N{n}.npz") for s in SEEDS]
        for c in ("C", "A", *[f"E_r{r}" for r in RS], "C_4k", "E_r1_4k"):
            if c in fs[0]:
                prob[c, n] = np.stack([f[c] for f in fs])
    M = {k: [metrics(yte, p) for p in v] for k, v in prob.items()}
    col = lambda c, n, m="auc": np.array([q[m] for q in M[c, n]])
    names = ("auc", "acc", "bal_acc", "sens", "spec")
    with open("results/metrics.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["condition", "N", "seed", *names])
        for (c, n), q in M.items():
            for s, m in zip(SEEDS, q):
                w.writerow([c, n, s, *[round(m[k], 5) for k in names]])
    with open("results/diff.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["N", "r", "seed", *[f"E-C_{k}" for k in names]])
        for n in NS:
            for r in RS:
                for i, s in enumerate(SEEDS):
                    w.writerow([n, r, s, *[round(M[f"E_r{r}", n][i][k] - M["C", n][i][k], 5) for k in names]])

    # 환산 가치의 부트스트랩: 시드와 test 영상을 함께 재추출하고 곡선까지 매번 다시 만든다
    rng = np.random.default_rng(0)
    boot = {(n, r): [] for n in NS for r in RS}
    pos, neg = np.flatnonzero(yte == 1), np.flatnonzero(yte == 0)
    for _ in range(BOOT):
        s = rng.integers(0, len(SEEDS), len(SEEDS))
        t = np.concatenate([rng.choice(neg, len(neg)), rng.choice(pos, len(pos))])
        a = lambda c, n: auc_rows(yte[t], prob[c, n][s][:, t]).mean()
        cur = [a("C", n) for n in CURVE_NS]
        for n, r in boot:
            boot[n, r].append((n_eq(CURVE_NS, cur, a(f"E_r{r}", n)) - n) / (r * n))
    curve = [col("C", n).mean() for n in CURVE_NS]

    L = ["# 본 실험 분석 (src/analyze.py가 만든 표)", "", f"시드 {len(SEEDS)}개. 값은 test AUC의 시드 평균 ± 표준편차.", "",
         "| N | A 증강 없음 | C 증강 | " + " | ".join(f"E r={r}" for r in RS) + " |", "|---|---|---|---|---|---|"]
    f3 = lambda v: f"{v.mean():.4f} ± {v.std(ddof=1):.4f}"
    L += [f"| {n} | " + " | ".join(f3(col(c, n)) for c in ("A", "C", *[f"E_r{r}" for r in RS])) + " |" for n in NS]
    L += ["", "## 환산 곡선 (C)", "", "| N | AUC |", "|---|---|"] + [f"| {n} | {f3(col('C', n))} |" for n in CURVE_NS]
    L += ["", "## E − C, 시드별 짝지은 AUC 차이", "", "주 분석은 r=1의 98.3% 구간이다.", "",
          "| N | r | 평균 차이 | 95% 구간 | 98.3% 구간 | E가 높은 시드 |", "|---|---|---|---|---|---|"]
    for n in NS:
        for r in RS:
            d = col(f"E_r{r}", n) - col("C", n)
            m, a, b = paired_ci(d, .95); _, a2, b2 = paired_ci(d, 1 - .05 / 3)
            L.append(f"| {n} | {r}{' (주)' if r == 1 else ''} | {m:+.4f} | [{a:+.4f}, {b:+.4f}] | [{a2:+.4f}, {b2:+.4f}] | {(d > 0).sum()}/{len(d)} |")
    L += ["", "## 환산 가치 (합성 1장 = 실제 몇 장)", "",
          "| N | r | N_eq | 가치 | 95% 구간 | 계산 가능한 최솟값, 최댓값 |", "|---|---|---|---|---|---|"]
    val = {}
    for n, r in boot:
        q = n_eq(CURVE_NS, curve, col(f"E_r{r}", n).mean())
        ends = [(e - n) / (r * n) for e in (CURVE_NS[0], CURVE_NS[-1])]
        lo, hi = np.percentile(boot[n, r], [2.5, 97.5]); val[n, r] = (q - n) / (r * n), lo, hi
        mark = " 이하" if q <= CURVE_NS[0] + 1e-6 else " 이상" if q >= CURVE_NS[-1] - 1e-6 else ""
        L.append(f"| {n} | {r}{' (주)' if r == 1 else ''} | {q:.0f}{mark} | {val[n, r][0]:+.2f} | [{lo:+.2f}, {hi:+.2f}] | {ends[0]:+.2f}, {ends[1]:+.2f} |")
    L += ["", "## 다른 지표 (r=1, 시드 평균)", "", "| N | 조건 | 정확도 | 균형 정확도 | 민감도 | 특이도 |", "|---|---|---|---|---|---|"]
    L += [f"| {n} | {c[0]} | " + " | ".join(f"{col(c, n, k).mean():.3f}" for k in names[1:]) + " |" for n in NS for c in ("A", "C", "E_r1")]
    L += ["", "## 민감도: 분류기를 4000회까지 학습하면 (r=1, AUC 차이)", "",
          "| N | 비교 | 평균 차이 | 95% 구간 | E가 높은 시드 |", "|---|---|---|---|---|"]
    for n in NS:
        for name, c in (("E 4000회 − C 2000회 (실제 영상을 본 횟수가 같음)", "C"), ("E 4000회 − C 4000회", "C_4k")):
            d = col("E_r1_4k", n) - col(c, n); m, a, b = paired_ci(d, .95)
            L.append(f"| {n} | {name} | {m:+.4f} | [{a:+.4f}, {b:+.4f}] | {(d > 0).sum()}/{len(d)} |")
    L += ["", "## 실제 영상을 더 모았을 때의 이득 (C끼리 비교, 계획에 없던 분석)", "", "| 비교 | 평균 차이 | 95% 구간 | 오른 시드 |", "|---|---|---|---|"]
    for a_, b_ in ((50, 100), (100, 200), (300, 500), (500, 1000), (1000, 2000)):
        d = col("C", b_) - col("C", a_); m, a, b = paired_ci(d, .95)
        L.append(f"| {a_}장 → {b_}장 | {m:+.4f} | [{a:+.4f}, {b:+.4f}] | {(d > 0).sum()}/{len(d)} |")
    L += ["", "## 기존 증강의 이득 (C − A)", "", "| N | 평균 차이 | 95% 구간 | 오른 시드 |", "|---|---|---|---|"]
    for n in NS:
        d = col("C", n) - col("A", n); m, a, b = paired_ci(d, .95)
        L.append(f"| {n} | {m:+.4f} | [{a:+.4f}, {b:+.4f}] | {(d > 0).sum()}/{len(d)} |")
    L += ["", "## 학습에 실패한 GAN(시드 26)을 빼면 (r=1, 결과를 본 뒤의 분석)", "", "| N | E − C 평균 | 98.3% 구간 | E가 높은 시드 |", "|---|---|---|---|"]
    ok = np.array([s != 26 for s in SEEDS])
    for n in NS:
        d = (col("E_r1", n) - col("C", n))[ok]; m, a, b = paired_ci(d, 1 - .05 / 3)
        L.append(f"| {n} | {m:+.4f} | [{a:+.4f}, {b:+.4f}] | {(d > 0).sum()}/{len(d)} |")
    L += check_samples()
    open("results/analysis.md", "w").write("\n".join(L) + "\n"); print("\n".join(L))
    draw(col, curve); draw_diff(col); draw_samples()


def check_samples():
    """본 실험 GAN이 만든 영상 점검: 라벨이 맞는가, 학습 영상을 베꼈는가, 한 모양만 나오는가."""
    xtr, ytr = load_split("train"); xva, yva = load_split("val")
    judge = train_classifier(xtr, ytr, 100, aug=True)          # 예비 점검과 같은 라벨 심판
    L = ["", "## 본 실험 합성 영상 점검 (시드 평균, 괄호는 시드 중 최솟값)", "",
         "거리 비율: 합성→학습 최근접 거리 ÷ val→학습 최근접 거리. 다양성: 합성끼리의 평균 거리 ÷ 실제끼리의 평균 거리.", "",
         "| N | 라벨 일치율 | 거리 비율 정상 | 거리 비율 폐렴 | 다양성 정상 | 다양성 폐렴 |", "|---|---|---|---|---|---|"]
    for n in NS:
        rows = []
        for s in SEEDS:
            f = np.load(f"results/main/s{s}_N{n}.npz")
            xs = torch.from_numpy(f["samples"].astype(np.float32)); ys = torch.arange(len(xs)) // (len(xs) // 2)
            x, y = xtr[f["idx"]], ytr[f["idx"]]
            near, div = [], []
            for c in (0, 1):
                a, b, v = (t.flatten(1) for t in (xs[ys == c], x[y == c], xva[yva == c]))
                near.append((torch.cdist(a, b).min(1)[0].mean() / torch.cdist(v, b).min(1)[0].mean()).item())
                div.append((torch.pdist(a).mean() / torch.pdist(b).mean()).item())
            rows.append([metrics(ys, predict(judge, xs))["acc"], *near, *div])
        r = np.array(rows)
        L.append(f"| {n} | " + " | ".join(f"{m:.2f} ({k:.2f})" for m, k in zip(r.mean(0), r.min(0))) + " |")
    return L


def draw(col, curve):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    blue, orange, ink, muted = "#257de0", "#f47230", "#191919", "#666666"
    fig, ax = plt.subplots(figsize=(7.5, 4.8), facecolor="#ffffff"); ax.set_facecolor("#ffffff")
    se = np.array([stats.sem(col("C", n)) * stats.t.ppf(.975, len(SEEDS) - 1) for n in CURVE_NS])
    ax.fill_between(CURVE_NS, curve - se, curve + se, color=blue, alpha=.15, lw=0)
    ax.plot(CURVE_NS, curve, color=blue, lw=2, marker="o", ms=7, mec="#ffffff", mew=1.5, label="C: real + augmentation")
    for off, n in enumerate(NS):
        d = col("E_r1", n); m = d.mean(); e = stats.sem(d) * stats.t.ppf(.975, len(d) - 1)
        ax.errorbar(n, m, e, color=orange, lw=2, marker="D", ms=8, mec="#ffffff", mew=1.5, capsize=0,
                    label="E: real + augmentation + GAN (1x)" if off == 0 else None)
    ax.set_xscale("log"); ax.set_xticks(CURVE_NS, [str(n) for n in CURVE_NS]); ax.minorticks_off()
    ax.set_xlabel("Number of real training images (N)", color=muted); ax.set_ylabel("Test AUC (mean of 10 seeds, 95% CI)", color=muted)
    ax.grid(axis="y", color="#e1e0d9", lw=.8); ax.set_axisbelow(True); ax.tick_params(colors=muted, length=0)
    for s in ("top", "right", "left"): ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color("#c3c2b7"); ax.legend(frameon=False, loc="lower right", labelcolor=ink)
    plt.tight_layout(); plt.savefig("results/curve.png", dpi=200); plt.close()


def draw_diff(col):
    """주 분석 그림: 시드마다 E − C, 굵은 선은 평균의 98.3% 구간."""
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    ax.axvline(0, color="#666666", lw=1)
    for i, n in enumerate(NS):
        d = col("E_r1", n) - col("C", n); m, a, b = paired_ci(d, 1 - .05 / 3)
        ax.scatter(d, np.full(len(d), i + .22), s=36, color="#257de0", alpha=.55, lw=0, label="one seed" if i == 0 else None)
        ax.plot([a, b], [i, i], color="#f47230", lw=2, label="98.3% CI of the mean" if i == 0 else None)
        ax.plot(m, i, "D", color="#f47230", ms=8)
        ax.text(b + .0008, i, f"{m:+.4f}", va="center", color="#191919", fontsize=9)
    ax.set_yticks(range(len(NS)), [f"N = {n}" for n in NS]); ax.invert_yaxis()
    ax.set_xlabel("Test AUC difference, E - C  (right of 0 = GAN images helped)", color="#666666")
    ax.grid(axis="x", color="#e1e0d9", lw=.8); ax.set_axisbelow(True); ax.tick_params(colors="#666666", length=0)
    for sp in ax.spines.values(): sp.set_visible(False)
    ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(0, 1), ncol=2)
    plt.tight_layout(); plt.savefig("results/diff.png", dpi=200); plt.close()


def draw_samples():
    """합성 영상(왼쪽 6장 정상, 오른쪽 6장 폐렴)과 각각의 최근접 학습 영상. 골라내지 않고 앞에서부터 싣는다."""
    import matplotlib.pyplot as plt
    xtr, ytr = load_split("train"); rows, names = [], []
    for s, n in ((20, 100), (20, 1000), (26, 100)):
        f = np.load(f"results/main/s{s}_N{n}.npz"); xs = torch.from_numpy(f["samples"].astype(np.float32))
        xs = xs[[*range(6), *range(100, 106)]]; x, y = xtr[f["idx"]], ytr[f["idx"]]
        near = torch.cat([x[y == c][torch.cdist(q.flatten(1), x[y == c].flatten(1)).argmin(1)] for c, q in ((0, xs[:6]), (1, xs[6:]))])
        rows += [xs, near]; names += [f"N={n}, seed {s}" + (" (failed GAN)" if s == 26 else "") + ": generated", "nearest training image"]
    fig, ax = plt.subplots(len(rows), 1, figsize=(9, 6.6))
    for a, r, t in zip(ax, rows, names):
        a.imshow(torch.cat(list(r[:, 0]), 1), cmap="gray", vmin=-1, vmax=1); a.axis("off"); a.set_title(t, fontsize=9, loc="left", color="#191919")
        a.axvline(6 * 28 - .5, color="white", lw=3)
    plt.tight_layout(); plt.savefig("results/samples.png", dpi=150); plt.close()


if __name__ == "__main__":
    main()
