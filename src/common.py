"""데이터 준비, 기존 증강, 분류기, 평가 지표.

영상은 28x28 흑백이고 값의 범위를 [-1, 1]로 바꿔 쓴다. 라벨은 0 = 정상, 1 = 폐렴.
"""
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score

DATA_PATH = "data/pneumoniamnist.npz"
CLF_STEPS = 2000   # 모든 조건에서 같은 분류기 갱신 횟수 (에폭이 아니라 횟수를 맞춘다)
BATCH = 64


def load_split(split):
    d = np.load(DATA_PATH)
    x = torch.from_numpy(d[f"{split}_images"].astype(np.float32) / 127.5 - 1).unsqueeze(1)
    y = torch.from_numpy(d[f"{split}_labels"].ravel().astype(np.int64))
    return x, y


def balanced_subset(y, n, seed):
    """정상 n/2장, 폐렴 n/2장의 인덱스. 같은 시드면 작은 n의 부분집합이 큰 n에 그대로 들어 있다.
    (N-성능 곡선이 매번 다른 영상을 뽑아서 출렁이는 것을 줄인다. n이 홀수면 폐렴을 1장 더 뽑는다.)"""
    rng = np.random.default_rng(seed)
    y = np.asarray(y)
    parts = []
    for c, m in ((0, n // 2), (1, n - n // 2)):
        pool = rng.permutation(np.flatnonzero(y == c))
        assert m <= len(pool), f"클래스 {c}가 {m}장 필요한데 {len(pool)}장뿐"
        parts.append(pool[:m])
    return np.concatenate(parts)


def augment(x, g):
    """기존 증강: 회전 ±10도, 이동 ±2픽셀. 좌우 반전은 심장 위치가 바뀌므로 쓰지 않는다."""
    m = len(x)
    a = (torch.rand(m, generator=g) * 2 - 1) * 10 * math.pi / 180
    t = (torch.rand(m, 2, generator=g) * 2 - 1) * 2 / 14     # 2픽셀 -> [-1,1] 좌표계
    theta = torch.stack([torch.stack([a.cos(), -a.sin(), t[:, 0]], 1),
                         torch.stack([a.sin(), a.cos(), t[:, 1]], 1)], 1)
    return F.grid_sample(x, F.affine_grid(theta, x.shape, align_corners=False),
                         padding_mode="border", align_corners=False)


def make_classifier():
    return nn.Sequential(
        nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),    # 28 -> 14
        nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),   # 14 -> 7
        nn.Flatten(), nn.Dropout(0.3), nn.Linear(32 * 7 * 7, 1))


def train_classifier(x, y, seed, aug, steps=CLF_STEPS, checkpoints=(), on_checkpoint=None):
    """배치를 복원추출로 뽑아 steps번 갱신한다. aug=True면 배치마다 증강을 새로 뽑는다."""
    torch.manual_seed(seed)                      # 초기값과 드롭아웃
    g = torch.Generator().manual_seed(seed)      # 배치와 증강
    net = make_classifier()
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    yf = y.float()
    for step in range(1, steps + 1):
        b = torch.randint(0, len(x), (BATCH,), generator=g)
        xb = augment(x[b], g) if aug else x[b]
        loss = F.binary_cross_entropy_with_logits(net(xb).squeeze(1), yf[b])
        opt.zero_grad(); loss.backward(); opt.step()
        if step in checkpoints:
            on_checkpoint(step, net); net.train()
    return net


@torch.no_grad()
def predict(net, x):
    """폐렴일 확률."""
    net.eval()
    return torch.sigmoid(net(x).squeeze(1)).numpy()


def metrics(y, p):
    y, pred = np.asarray(y), np.asarray(p) >= 0.5
    sens, spec = pred[y == 1].mean(), (~pred[y == 0]).mean()
    return {"auc": float(roc_auc_score(y, p)), "acc": float((pred == y).mean()),
            "bal_acc": float((sens + spec) / 2), "sens": float(sens), "spec": float(spec)}
