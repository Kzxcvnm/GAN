"""2차(탐색) 분석. 선정 규칙(사전 고정): 변형−짝 대조군 AUC 차이를 N·시드 전체에서 평균해 가장 큰 변형 1개를 고른다."""
import glob, json, sys
import numpy as np
d = sys.argv[1] if len(sys.argv) > 1 else "results/round2"
runs = {(r["N"], r["seed"]): r["test"] for r in map(lambda f: json.load(open(f)), glob.glob(f"{d}/N*_s*.json"))}
main = {(r["N"], r["seed"]): r["test"] for r in map(lambda f: json.load(open(f)), glob.glob("results/main/N*_s*.json"))}
seeds = sorted({s for _, s in runs}); NS = sorted({n for n, _ in runs})
pairs = [("A", "R+C_k6"), ("A_DA", "R+C_k6"), ("PF", "R+C_k3"), ("F", "R+C_k3"), ("DA", "R+C_k3"), ("Bg", "Bc")]
L = [f"시드 {seeds}, N {NS}\n"]
# 재현 점검: 1차 결과와 같은 설정으로 다시 돌린 값
if all(k in main for k in runs):
    for key, name in (("R+G_k3_repro", "R+G_k3"), ("R+C_k3", "R+C_k3")):
        diff = [abs(runs[k][key]["auc"] - main[k][name]["auc"]) for k in runs]
        L.append(f"재현 점검 {key} vs 1차 {name}: 최대 |ΔAUC| = {max(diff):.4f}, 평균 {np.mean(diff):.4f}")
L.append("\n## 조건별 AUC 평균 (시드 평균)\n")
conds = ["R+C_k3", "R+C_k6", "R+G_k3_repro", "A", "A_DA", "PF", "F", "DA", "Bc", "Bg"]
L.append("| N | " + " | ".join(conds) + " |"); L.append("|---|" + "---|" * len(conds))
for n in NS:
    L.append(f"| {n} | " + " | ".join(f"{np.mean([runs[(n,s)][c]['auc'] for s in seeds]):.3f}" for c in conds) + " |")
L.append("\n## 변형 − 짝 대조군 (평균 ΔAUC, 변형이 높은 시드 수 / 전체)\n")
L.append("| 변형 (대조군) | " + " | ".join(f"N={n}" for n in NS) + " | 전체 평균 |"); L.append("|---|" + "---|" * (len(NS) + 1))
score = {}
for v, c in pairs:
    cells, alld = [], []
    for n in NS:
        dd = np.array([runs[(n, s)][v]["auc"] - runs[(n, s)][c]["auc"] for s in seeds])
        cells.append(f"{dd.mean():+.4f} ({(dd>0).sum()}/{len(dd)})"); alld += list(dd)
    score[v] = float(np.mean(alld))
    L.append(f"| {v} ({c}) | " + " | ".join(cells) + f" | {score[v]:+.4f} |")
best = max(score, key=score.get)
L.append(f"\n선정 규칙 결과: 최대 평균 향상 = {best} ({score[best]:+.4f}). " + ("0 이하이므로 확인 실험으로 넘어가지 않는다." if score[best] <= 0 else "0 초과이므로 확인 단계 후보."))
L.append("\n## 참고: 변형 − 실제만 쓴 기준선(1차 R)\n")
for v in ["A", "A_DA", "PF", "F", "DA", "Bg"]:
    if all(k in main for k in runs):
        L.append(f"- {v}: " + ", ".join(f"N={n} {np.mean([runs[(n,s)][v]['auc']-main[(n,s)]['R']['auc'] for s in seeds]):+.4f}" for n in NS))
open(f"{d}/analysis.md", "w").write("\n".join(L) + "\n"); print("\n".join(L))
