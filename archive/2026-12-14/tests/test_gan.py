import sys, torch
sys.path.insert(0, "src")
from gan import Generator, Discriminator, train_gan, sample


def test_shapes_and_range():
    G, D = Generator(), Discriminator()
    y = torch.tensor([0, 1, 1, 0])
    x = G(torch.randn(4, 64), y)
    assert x.shape == (4, 1, 28, 28) and x.min() >= -1 and x.max() <= 1
    assert D(x, y).shape == (4,)


def test_train_runs_and_is_deterministic():
    x = torch.rand(20, 1, 28, 28) * 2 - 1
    y = torch.tensor([0, 1] * 10)
    G1, _, _ = train_gan(x, y, seed=3, iters=5)
    G2, _, _ = train_gan(x, y, seed=3, iters=5)
    lab = torch.tensor([0, 1, 0, 1])
    assert torch.allclose(sample(G1, lab, 0), sample(G2, lab, 0))


def test_label_changes_output():
    G = Generator().eval()
    z = torch.randn(1, 64)
    assert not torch.allclose(G(z, torch.tensor([0])), G(z, torch.tensor([1])))
