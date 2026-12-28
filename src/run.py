"""본 실험. 작업 하나 = (시드, N). 결과가 이미 있으면 건너뛰므로 중단해도 이어서 돌릴 수 있다.

python src/run.py            4개 프로세스로 전체 실행
"""
import json, os, sys, time
from multiprocessing import Pool
from common import *
from gan import train_gan, sample

GAN_STEPS = 4000          # docs/plan.md 4절의 규칙으로 정한 값
NS, RS = (100, 300, 1000), (0.5, 1, 2)
CURVE_NS = (25, 50, 100, 200, 300, 500, 1000, 2000)
SEEDS = range(20, 30)
OUT = "results/main"


def fit_and_test(x, y, seed, aug, xte):
    return predict(train_classifier(x, y, seed, aug), xte)


def job(args):
    seed, n = args
    path = f"{OUT}/s{seed}_N{n}"
    if os.path.exists(path + ".npz"):
        return
    torch.set_num_threads(1)
    t0 = time.time()
    xtr, ytr = load_split("train"); xte, _ = load_split("test")
    idx = balanced_subset(ytr, n, seed)
    x, y = xtr[idx], ytr[idx]
    assert len(set(idx)) == n and y.sum() == n - n // 2
    prob = {"C": fit_and_test(x, y, seed, True, xte)}
    extra = {}
    if n in NS:
        prob["A"] = fit_and_test(x, y, seed, False, xte)
        G, log = train_gan(x, y, seed, GAN_STEPS)          # 분류기와 같은 x, y만 본다
        xs, ys = sample(G, int(max(RS) * n), seed)
        # 클래스별로 앞에서부터 잘라 쓰면 r이 달라도 반반이 유지된다
        c0, c1 = torch.where(ys == 0)[0], torch.where(ys == 1)[0]
        for r in RS:
            m = int(r * n) // 2
            k = torch.cat([c0[:m], c1[:m]])
            xe, ye = torch.cat([x, xs[k]]), torch.cat([y, ys[k]])
            assert len(xe) == n + int(r * n) and ye.float().mean() == 0.5
            prob[f"E_r{r}"] = fit_and_test(xe, ye, seed, True, xte)
        extra = {"samples": torch.cat([xs[c0[:200]], xs[c1[:200]]]).numpy().astype(np.float16), "gan_log": np.array(log)}
    np.savez_compressed(path + ".tmp.npz", idx=idx, **prob, **extra)
    os.replace(path + ".tmp.npz", path + ".npz")           # 쓰다 만 파일이 남지 않게 마지막에 이름을 바꾼다
    print(f"seed={seed} N={n} {time.time() - t0:.0f}초", flush=True)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    jobs = [(s, n) for s in SEEDS for n in sorted(CURVE_NS, key=lambda v: v not in NS)]
    with Pool(4) as p:
        for _ in p.imap_unordered(job, jobs, chunksize=1):
            pass
