"""공유 실험: 병원 A가 원본 대신 GAN 합성 영상만 병원 B에 줄 때의 가치. 계획은 docs/plan_share.md.

작업 하나 = 시드 하나. 결과가 있으면 건너뛰므로 중단해도 이어서 돌릴 수 있다.
    python src/share.py
"""
import os, time
from multiprocessing import Pool
from common import *
from gan import train_gan, sample

GAN_STEPS = 6000
M, K = 1000, 1000                  # A의 실제 영상 수, A가 B에 주는 합성 영상 수
NBS = (25, 50, 100)                # B의 실제 영상 수
CURVE_KS = (50, 100, 200, 400)     # 환산 곡선: B 50장에 A의 실제 영상을 k장 더한다 (0장과 1000장은 C50, U50)
SEEDS = range(30, 50)
OUT = "results/share"


def split_hospitals(y, seed):
    """겹치지 않는 A 1000장과 B 100장을 뽑는다. 둘 다 (정상 번호들, 폐렴 번호들)로 돌려준다."""
    big = balanced_subset(y, M + max(NBS), seed)
    h = len(big) // 2
    c0, c1 = big[:h], big[h:]
    return (c0[:M // 2], c1[:M // 2]), (c0[M // 2:], c1[M // 2:])


def take(pair, n):
    """클래스별로 앞에서부터 잘라 n장. 작은 n은 큰 n에 포함된다."""
    return np.concatenate([pair[0][:n // 2], pair[1][:n - n // 2]])


def checked_gan(x, y, owner_clf, seed):
    """GAN을 가진 쪽이 스스로 하는 품질 검사. 자기 분류기로 봐서 라벨이 80% 이상 맞을 때까지 최대 3번 학습한다.
    받는 쪽 성능이나 시험 데이터는 보지 않는다."""
    oks = []
    for t in range(3):
        G, _ = train_gan(x, y, seed + 1000 * t, GAN_STEPS)
        xs, ys = sample(G, K, seed)
        oks.append(metrics(ys, predict(owner_clf, xs))["acc"])
        if oks[-1] >= .8:
            break
    return xs, ys, oks


def membership_auc(member, other, syn):
    """합성 영상과의 최근접 거리만 보고 'GAN 학습에 쓰인 영상'을 가려내는 정도. 0.5면 전혀 못 가린다."""
    d = [torch.cdist(a.flatten(1), syn.flatten(1)).min(1)[0] for a in (member, other)]
    lab = np.r_[np.ones(len(member)), np.zeros(len(other))]
    return float(roc_auc_score(lab, -torch.cat(d).numpy()))


def job(seed):
    path = f"{OUT}/s{seed}"
    if os.path.exists(path + ".npz"):
        return
    torch.set_num_threads(1); t0 = time.time()
    x, y = load_split("train"); xte, _ = load_split("test")
    A, B = split_hospitals(y, seed)
    ia, ib = take(A, M), take(B, max(NBS))
    assert not set(ia) & set(ib) and len(set(ia)) == M
    rest = np.setdiff1d(np.arange(len(y)), np.r_[ia, ib])      # 이 시드의 어떤 학습에도 쓰지 않은 영상
    P = {}

    def fit(name, xs, ys):
        net = train_classifier(xs, ys, seed, True)
        P[name], P["rest_" + name] = predict(net, xte), predict(net, x[rest])
        return net

    clf_a = fit("A_only", x[ia], y[ia])                        # A가 자기 원본으로 만든 분류기
    xs, ys, ok_a = checked_gan(x[ia], y[ia], clf_a, seed)
    fit("S", xs, ys)                                           # 합성만
    for n in NBS:
        b = take(B, n)
        net = fit(f"C{n}", x[b], y[b])
        fit(f"E{n}", torch.cat([x[b], xs]), torch.cat([y[b], ys]))
        fit(f"U{n}", x[np.r_[b, ia]], y[np.r_[b, ia]])
        if n == 50:
            for k in CURVE_KS:
                j = np.r_[b, take(A, k)]; fit(f"R{k}", x[j], y[j])
            xo, yo, ok_b = checked_gan(x[b], y[b], net, seed)  # B가 자기 50장으로 만든 GAN
            fit("O50", torch.cat([x[b], xo]), torch.cat([y[b], yo]))
    mem = []
    for c in (0, 1):
        oth = rest[y[rest].numpy() == c][:500]
        mem.append(membership_auc(x[A[c]], x[oth], xs[ys == c]))
    s = torch.cat([xs[ys == 0][:100], xs[ys == 1][:100]])
    np.savez_compressed(path + ".tmp.npz", ia=ia, ib=ib, rest=rest, ok_a=ok_a, ok_b=ok_b, mem=mem,
                        samples=((s.numpy() + 1) * 127.5).round().astype(np.uint8),
                        **{k: v.astype(np.float32) for k, v in P.items()})
    os.replace(path + ".tmp.npz", path + ".npz")
    print(f"seed={seed} {time.time() - t0:.0f}초 라벨검사 A={ok_a} B={ok_b}", flush=True)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    with Pool(4) as p:
        for _ in p.imap_unordered(job, SEEDS, chunksize=1):
            pass
