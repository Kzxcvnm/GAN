"""고전 증강: 회전 ±10°, 이동 ±2px, 배율 0.9~1.1 을 무작위로 적용 (torchvision 없이 구현).
흉부 X-ray는 좌우 반전 시 심장 위치가 해부학적으로 바뀌므로 반전은 쓰지 않는다."""
import math
import torch
import torch.nn.functional as F


def random_affine(x, seed, max_deg=10.0, max_px=2.0, scale=(0.9, 1.1)):
    g = torch.Generator().manual_seed(seed)
    m = len(x)
    ang = (torch.rand(m, generator=g) * 2 - 1) * max_deg * math.pi / 180
    s = scale[0] + torch.rand(m, generator=g) * (scale[1] - scale[0])
    t = (torch.rand(m, 2, generator=g) * 2 - 1) * max_px / (x.shape[-1] / 2)  # [-1,1] 좌표계로 환산
    theta = torch.zeros(m, 2, 3)
    theta[:, 0, 0] = s * torch.cos(ang); theta[:, 0, 1] = -s * torch.sin(ang)
    theta[:, 1, 0] = s * torch.sin(ang); theta[:, 1, 1] = s * torch.cos(ang)
    theta[:, :, 2] = t
    grid = F.affine_grid(theta, x.shape, align_corners=False)
    return F.grid_sample(x, grid, padding_mode="border", align_corners=False)


def classical_copies(x, y, k, seed):
    """각 실제 영상마다 증강본 k개를 만든다 (총 k*len(x)개)."""
    xr = x.repeat(k, 1, 1, 1)
    yr = y.repeat(k)
    return random_affine(xr, seed), yr
