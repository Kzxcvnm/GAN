"""조건부 DCGAN. 생성자 하나가 라벨을 받아 정상과 폐렴을 모두 만든다.

손실은 hinge loss, 판별자에는 스펙트럼 정규화, 판별자 입력에는 DiffAugment(이동 + 밝기)를 쓴다.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.parametrizations import spectral_norm as SN

ZDIM = 100


class Generator(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(2, 16)                                                 # 라벨 -> 벡터 16개
        self.fc = nn.Sequential(nn.Linear(ZDIM + 16, 128 * 7 * 7), nn.BatchNorm1d(128 * 7 * 7), nn.ReLU())
        self.up = nn.Sequential(
            nn.ConvTranspose2d(128, 64, 4, 2, 1), nn.BatchNorm2d(64), nn.ReLU(),       # 7 -> 14
            nn.ConvTranspose2d(64, 1, 4, 2, 1), nn.Tanh())                             # 14 -> 28

    def forward(self, z, y):
        return self.up(self.fc(torch.cat([z, self.emb(y)], 1)).view(-1, 128, 7, 7))


class Discriminator(nn.Module):
    """라벨을 28x28 한 장으로 바꿔 영상 옆에 붙인다. 출력은 확률이 아니라 점수 하나다."""
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(2, 28 * 28)
        self.net = nn.Sequential(
            SN(nn.Conv2d(2, 64, 4, 2, 1)), nn.LeakyReLU(0.2),                          # 28 -> 14
            SN(nn.Conv2d(64, 128, 4, 2, 1)), nn.LeakyReLU(0.2),                        # 14 -> 7
            nn.Flatten(), SN(nn.Linear(128 * 7 * 7, 1)))

    def forward(self, x, y):
        return self.net(torch.cat([x, self.emb(y).view(-1, 1, 28, 28)], 1)).squeeze(1)


def diff_augment(x, g):
    """이동 ±3픽셀(빈 곳은 검정) + 밝기 ±0.25. x로 미분할 수 있어 생성자까지 기울기가 흐른다."""
    m, pad = len(x), 3
    x = x + (torch.rand(m, 1, 1, 1, generator=g) - 0.5) * 0.5
    p = F.pad(x, (pad,) * 4, value=-1.0)
    dy, dx = torch.randint(0, 2 * pad + 1, (2, m), generator=g)
    rows = (dy[:, None] + torch.arange(28))[:, :, None]
    cols = (dx[:, None] + torch.arange(28))[:, None, :]
    return p[torch.arange(m)[:, None, None], 0, rows, cols].unsqueeze(1)


def train_gan(x, y, seed, steps, batch=64, lr=2e-4, checkpoints=(), on_checkpoint=None):
    """x, y는 분류기가 쓰는 실제 N장과 같아야 한다. 다른 영상을 넣으면 데이터 누출이다."""
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed)
    G, D = Generator(), Discriminator()
    oG = torch.optim.Adam(G.parameters(), lr=lr, betas=(0.5, 0.999))
    oD = torch.optim.Adam(D.parameters(), lr=lr, betas=(0.5, 0.999))
    log = []
    for step in range(1, steps + 1):
        b = torch.randint(0, len(x), (batch,), generator=g)
        yb = y[b]
        # 판별자: 진짜 점수는 1 이상, 가짜 점수는 -1 이하로 벌린다
        fake = G(torch.randn(batch, ZDIM, generator=g), yb)
        dr, df = D(diff_augment(x[b], g), yb), D(diff_augment(fake.detach(), g), yb)
        lossD = F.relu(1 - dr).mean() + F.relu(1 + df).mean()
        oD.zero_grad(); lossD.backward(); oD.step()
        # 생성자: 가짜의 점수를 올린다
        lossG = -D(diff_augment(G(torch.randn(batch, ZDIM, generator=g), yb), g), yb).mean()
        oG.zero_grad(); lossG.backward(); oG.step()
        if step % 500 == 0:
            log.append([step, round(lossD.item(), 3), round(lossG.item(), 3)])
        if step in checkpoints:
            on_checkpoint(step, G); G.train()
    return G, log


@torch.no_grad()
def sample(G, n, seed):
    """정상과 폐렴을 반반(홀수면 폐렴 1장 더) 생성한다."""
    G.eval()
    y = torch.cat([torch.zeros(n // 2, dtype=torch.long), torch.ones(n - n // 2, dtype=torch.long)])
    return G(torch.randn(n, ZDIM, generator=torch.Generator().manual_seed(seed)), y), y
