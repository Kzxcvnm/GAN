"""PneumoniaMNIST 불러오기, 층화 부분집합 추출, 분류기 학습·평가.

입력 영상: 28x28 흑백, uint8(0~255) -> 모델 입력은 [-1, 1] 실수.
라벨: 0 = 정상, 1 = 폐렴.
"""
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score

DATA_PATH = "data/pneumoniamnist.npz"


def load_split(split, path=DATA_PATH):
    d = np.load(path)
    return d[f"{split}_images"], d[f"{split}_labels"].ravel().astype(np.int64)


def stratified_subset(y, n, seed):
    """전체 라벨 비율을 유지하며 n개 인덱스를 뽑는다. n >= len(y)이면 전체."""
    if n >= len(y):
        return np.arange(len(y))
    rng = np.random.default_rng(seed)
    idx = []
    classes = np.unique(y)
    # 반올림 오차를 마지막 클래스에서 보정해 합이 정확히 n이 되게 한다
    counts = {c: int(round(n * (y == c).mean())) for c in classes}
    counts[classes[-1]] += n - sum(counts.values())
    for c in classes:
        pool = np.flatnonzero(y == c)
        idx.append(rng.choice(pool, size=counts[c], replace=False))
    return np.sort(np.concatenate(idx))


def to_tensor(x):
    return torch.from_numpy(x.astype(np.float32) / 127.5 - 1.0).unsqueeze(1)


class SmallCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),   # 14x14
            nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),  # 7x7
            nn.Flatten(), nn.Dropout(0.3), nn.Linear(32 * 7 * 7, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(1)  # 로짓


def metrics(y_true, prob, thr=0.5):
    pred = (prob >= thr).astype(int)
    tp = int(((pred == 1) & (y_true == 1)).sum()); fn = int(((pred == 0) & (y_true == 1)).sum())
    tn = int(((pred == 0) & (y_true == 0)).sum()); fp = int(((pred == 1) & (y_true == 0)).sum())
    sens = tp / (tp + fn) if tp + fn else float("nan")
    spec = tn / (tn + fp) if tn + fp else float("nan")
    return {"auc": float(roc_auc_score(y_true, prob)),
            "bal_acc": (sens + spec) / 2, "sens": sens, "spec": spec}


@torch.no_grad()
def predict_prob(model, x):
    model.eval()
    return torch.sigmoid(model(x)).numpy()


def train_classifier(x_tr, y_tr, seed, epochs=30, lr=1e-3, batch=64, x_val=None, y_val=None, init_model=None):
    """고정 epoch 학습. x_*는 to_tensor를 거친 텐서, y_*는 numpy 라벨.
    x_val을 주면 epoch마다 검증 AUC를 기록만 하고(모델 선택에는 쓰지 않음) 함께 반환한다."""
    torch.manual_seed(seed)
    model = init_model if init_model is not None else SmallCNN()
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.BCEWithLogitsLoss()
    y_t = torch.from_numpy(y_tr.astype(np.float32))
    g = torch.Generator().manual_seed(seed)
    val_curve = []
    for _ in range(epochs):
        model.train()
        perm = torch.randperm(len(x_tr), generator=g)
        for i in range(0, len(perm), batch):
            b = perm[i:i + batch]
            opt.zero_grad()
            loss_fn(model(x_tr[b]), y_t[b]).backward()
            opt.step()
        if x_val is not None:
            val_curve.append(roc_auc_score(y_val, predict_prob(model, x_val)))
    return model, val_curve
