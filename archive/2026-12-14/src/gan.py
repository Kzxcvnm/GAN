"""조건부 DCGAN (28x28, 라벨 2종). 이미지 값 범위는 [-1, 1].

생성기 G(z, y): 잡음 z(64차원)와 라벨 y(원-핫)를 이어 붙여 7x7 -> 14x14 -> 28x28로 키운다.
판별기 D(x, y): 라벨을 28x28 크기의 채널 2개로 펼쳐 영상에 붙여 입력한다.
손실: 판별기는 BCE, 생성기는 non-saturating 손실 -log D(G(z)).
"""
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ZDIM = 64


class Generator(nn.Module):
    def __init__(self, zdim=ZDIM):
        super().__init__()
        self.fc = nn.Sequential(nn.Linear(zdim + 2, 128 * 7 * 7), nn.BatchNorm1d(128 * 7 * 7), nn.ReLU())
        self.up = nn.Sequential(
            nn.ConvTranspose2d(128, 64, 4, 2, 1), nn.BatchNorm2d(64), nn.ReLU(),   # 14x14
            nn.ConvTranspose2d(64, 1, 4, 2, 1), nn.Tanh(),                          # 28x28
        )

    def forward(self, z, y):
        h = self.fc(torch.cat([z, F.one_hot(y, 2).float()], 1)).view(-1, 128, 7, 7)
        return self.up(h)


class Discriminator(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1 + 2, 64, 4, 2, 1), nn.LeakyReLU(0.2), nn.Dropout(0.3),      # 14x14
            nn.Conv2d(64, 128, 4, 2, 1), nn.LeakyReLU(0.2), nn.Dropout(0.3),         # 7x7
            nn.Flatten(), nn.Linear(128 * 7 * 7, 1),
        )

    def forward(self, x, y):
        lab = F.one_hot(y, 2).float().view(-1, 2, 1, 1).expand(-1, 2, 28, 28)
        return self.net(torch.cat([x, lab], 1)).squeeze(1)  # 로짓


def train_gan(x, y, seed, iters=3000, batch=64, lr=2e-4, checkpoints=(), log_every=500, diffaug=False):
    """x: (N,1,28,28) 텐서, y: (N,) 정수 텐서. 반환: (G, 로그, {iter: G상태 복사본})"""
    torch.manual_seed(seed)
    G, D = Generator(), Discriminator()
    oG = torch.optim.Adam(G.parameters(), lr=lr, betas=(0.5, 0.999))
    oD = torch.optim.Adam(D.parameters(), lr=lr, betas=(0.5, 0.999))
    bce = nn.BCEWithLogitsLoss()
    if diffaug:  # 판별기에 들어가는 실제·가짜 영상 모두에 같은 종류의 미분 가능한 증강을 적용 (DiffAugment 방식)
        from augment import random_affine
        aug = lambda t: random_affine(t, int(torch.randint(0, 2**30, (1,))), max_deg=5.0, max_px=2.0, scale=(0.95, 1.05))
    else:
        aug = lambda t: t
    gen = torch.Generator().manual_seed(seed)
    n = len(x)
    bs = min(batch, n)
    log, snaps, t0 = [], {}, time.time()
    for it in range(1, iters + 1):
        b = torch.randint(0, n, (bs,), generator=gen)
        xr, yr = x[b], y[b]
        z = torch.randn(bs, ZDIM, generator=gen)
        yf = yr  # 가짜 영상의 라벨은 실제 배치와 같은 분포를 따른다
        # 판별기
        G.train(); D.train()
        xf = G(z, yf).detach()
        lossD = bce(D(aug(xr), yr), torch.ones(bs)) + bce(D(aug(xf), yf), torch.zeros(bs))
        oD.zero_grad(); lossD.backward(); oD.step()
        # 생성기
        z = torch.randn(bs, ZDIM, generator=gen)
        lossG = bce(D(aug(G(z, yf)), yf), torch.ones(bs))
        oG.zero_grad(); lossG.backward(); oG.step()
        if it % log_every == 0:
            log.append({"iter": it, "lossD": float(lossD.detach()), "lossG": float(lossG.detach()), "sec": round(time.time() - t0, 1)})
        if it in checkpoints:
            snaps[it] = {k: v.clone() for k, v in G.state_dict().items()}
    return G, log, snaps


@torch.no_grad()
def sample(G, labels, seed):
    """라벨 텐서에 맞는 합성 영상 생성 (BatchNorm은 평가 모드)."""
    G.eval()
    g = torch.Generator().manual_seed(seed)
    z = torch.randn(len(labels), ZDIM, generator=g)
    return G(z, labels)
