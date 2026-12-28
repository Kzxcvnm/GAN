import sys, torch
sys.path.insert(0, "src")
from augment import random_affine, classical_copies


def test_identity_when_no_transform():
    x = torch.rand(3, 1, 28, 28) * 2 - 1
    out = random_affine(x, 0, max_deg=0, max_px=0, scale=(1, 1))
    assert torch.allclose(x, out, atol=1e-5)


def test_copies_count_labels_and_range():
    x = torch.rand(5, 1, 28, 28) * 2 - 1
    y = torch.tensor([0, 1, 1, 0, 1])
    xc, yc = classical_copies(x, y, 3, seed=0)
    assert xc.shape == (15, 1, 28, 28) and yc.sum() == 9
    assert xc.min() >= -1 - 1e-5 and xc.max() <= 1 + 1e-5


def test_changes_image_and_is_deterministic():
    x = torch.rand(4, 1, 28, 28)
    a, b = random_affine(x, 1), random_affine(x, 1)
    assert torch.allclose(a, b) and not torch.allclose(a, x)
