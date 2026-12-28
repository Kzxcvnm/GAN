import sys
import numpy as np, torch
sys.path.insert(0, "src")
from common import *
from gan import *

Y = torch.tensor([0] * 300 + [1] * 700)


def test_subset_balanced_nested_reproducible():
    a, b = balanced_subset(Y, 100, 5), balanced_subset(Y, 400, 5)
    assert len(set(a)) == 100 and Y[a].sum() == 50
    assert set(a) <= set(b)
    assert (a == balanced_subset(Y, 100, 5)).all() and set(a) != set(balanced_subset(Y, 100, 6))


def test_augment_moves_but_keeps_shape_and_range():
    x = torch.rand(8, 1, 28, 28) * 2 - 1
    z = augment(x, torch.Generator().manual_seed(0))
    assert z.shape == x.shape and z.abs().max() <= 1.0001 and not torch.allclose(x, z)


def test_diff_augment_shift_is_exact_and_differentiable():
    x = torch.full((64, 1, 28, 28), -1.0); x[:, 0, 14, 14] = 1.0
    x.requires_grad_()
    z = diff_augment(x, torch.Generator().manual_seed(0))
    pos = z.flatten(1).argmax(1)
    r, c = pos // 28, pos % 28
    assert (r - 14).abs().max() == 3 and (c - 14).abs().max() == 3   # 밝은 점이 최대 3픽셀까지 움직인다
    assert len(set(pos.tolist())) > 20                                # 영상마다 다르게 움직인다
    z.sum().backward()
    assert x.grad.abs().sum() > 0


def test_metrics_known_values():
    m = metrics(np.array([0, 0, 1, 1]), np.array([.1, .6, .7, .9]))
    assert m["auc"] == 1 and m["acc"] == .75 and m["sens"] == 1 and m["spec"] == .5 and m["bal_acc"] == .75


def test_classifier_learns_easy_task():
    y = torch.arange(200) % 2
    x = torch.randn(200, 1, 28, 28) * .1 + (y.float() - .5).view(-1, 1, 1, 1)
    assert metrics(y, predict(train_classifier(x, y, 0, True, steps=60), x))["auc"] > .99


def test_gan_shapes_repro_and_label_matters():
    x, y = torch.rand(40, 1, 28, 28) * 2 - 1, torch.arange(40) % 2
    G1, _ = train_gan(x, y, 1, 3); G2, _ = train_gan(x, y, 1, 3)
    s, l = sample(G1, 11, 0)
    assert s.shape == (11, 1, 28, 28) and l.sum() == 6 and s.abs().max() <= 1
    assert torch.equal(s, sample(G2, 11, 0)[0])
    z = torch.randn(4, ZDIM)
    assert not torch.allclose(G1(z, torch.zeros(4).long()), G1(z, torch.ones(4).long()))
