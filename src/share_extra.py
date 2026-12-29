"""공유 실험의 추가 확인. 주 결과를 본 뒤에 정한 분석이라 판정에는 쓰지 않는다. 결과: results/share_extra.md

AUC는 src/analyze.py와 별개로 sklearn으로 다시 계산한다.
"""
import numpy as np
from scipy import stats
from sklearn.metrics import roc_auc_score
from analyze import paired_ci
from analyze_share import CURVE, NBS, SEEDS, share_eq
from common import load_split

yte, ytr = load_split("test")[1].numpy(), load_split("train")[1].numpy()
F = [np.load(f"results/share/s{s}.npz") for s in SEEDS]
conds = [k[5:] for k in F[0].files if k.startswith("rest_")]
T = {"공식 시험": {c: np.array([roc_auc_score(yte, f[c]) for f in F]) for c in conds},
     "남은 학습 영상": {c: np.array([roc_auc_score(ytr[f["rest"]], f["rest_" + c]) for f in F]) for c in conds}}
ci = lambda d, lv=.95: "{:+.4f} | [{:+.4f}, {:+.4f}]".format(*paired_ci(d, lv))
rng = np.random.default_rng(0)
pick = rng.integers(0, len(F), (2000, len(F)))

L = ["# 공유 실험 추가 확인 (src/share_extra.py, 결과를 본 뒤에 정한 분석)", "",
     "## 시험 세트에 따라 달라지는 크기 (구간은 시드만 재추출)", "", "| 시험 세트 | 값 | 추정 | 95% 구간 |", "|---|---|---|---|"]
for name, Q in T.items():
    for n in NBS:
        e, u = Q[f"E{n}"] - Q[f"C{n}"], Q[f"U{n}"] - Q[f"C{n}"]
        lo, hi = np.percentile(e[pick].mean(1) / u[pick].mean(1), [2.5, 97.5])
        L.append(f"| {name} | 원본 대비 비율, B={n} | {e.mean() / u.mean():.0%} | [{lo:.0%}, {hi:.0%}] |")
    eq = lambda i: share_eq([Q[c][i].mean() for c in CURVE.values()], Q["E50"][i].mean())
    lo, hi = np.percentile([eq(i) for i in pick], [2.5, 97.5])
    L.append(f"| {name} | 합성 1000장 = 원본 몇 장, B=50 | {eq(np.arange(len(F))):.0f} | [{lo:.0f}, {hi:.0f}] |")
L += ["", "## 큰 차이가 난 시드에 끌려간 결과인가 (공식 시험)", "",
      "| 비교 | 중앙값 | 윌콕슨 p | 뺀 시드(차이가 가장 큰 것) | 뺀 뒤 평균 | 구간 |", "|---|---|---|---|---|---|"]
Q = T["공식 시험"]
for a, b, k, lv in (("E25", "C25", 2, 1 - .05 / 3), ("E50", "C50", 2, 1 - .05 / 3), ("E100", "C100", 2, 1 - .05 / 3), ("E50", "O50", 1, .95)):
    d = Q[a] - Q[b]; top = np.argsort(-d)[:k]
    L.append(f"| {a} − {b} | {np.median(d):+.4f} | {stats.wilcoxon(d).pvalue:.4f} | {', '.join(str(SEEDS[i]) for i in top)} | {ci(np.delete(d, top), lv)} |")
L += ["", "## 그 밖의 비교 (95% 구간)", "", "| 시험 세트 | 비교 | 평균 | 구간 |", "|---|---|---|---|"]
for name, Q in T.items():
    for a, b in (*[("S", f"C{n}") for n in NBS], ("O50", "C50"), ("A_only", "E50"), ("U50", "A_only")):
        L.append(f"| {name} | {a} − {b} | {ci(Q[a] - Q[b])} |")
open("results/share_extra.md", "w").write("\n".join(L) + "\n"); print("\n".join(L))
