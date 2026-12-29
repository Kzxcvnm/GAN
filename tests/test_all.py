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


def test_n_eq_known_curve():
    from analyze import n_eq
    ns, c = [100, 200, 400], [.80, .85, .90]
    assert abs(n_eq(ns, c, .85) - 200) < 1e-3
    assert abs(n_eq(ns, c, .825) - 2 ** .5 * 100) < 1e-3          # log N 위의 가운데
    assert abs(n_eq(ns, c, .7) - 100) < 1e-3 and abs(n_eq(ns, c, .95) - 400) < 1e-3     # 외삽하지 않고 끝값에서 멈춘다
    assert 100 < n_eq(ns, [.80, .79, .90], .82) < 400             # 곡선이 한 번 꺾여도 계산된다


def test_fast_auc_matches_sklearn():
    from analyze import auc_rows
    from sklearn.metrics import roc_auc_score
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 200); p = rng.random((3, 200)).round(1)   # 동점 포함
    assert np.allclose(auc_rows(y, p), [roc_auc_score(y, q) for q in p])


def test_paired_ci_known_values():
    from analyze import paired_ci
    m, lo, hi = paired_ci(np.array([1., 2., 3.]), .95)
    assert m == 2 and abs(hi - 2 - 4.302653 / 3 ** .5) < 1e-4 and abs(lo + hi - 4) < 1e-9


def test_hospitals_disjoint_balanced_nested():
    from share import split_hospitals, take, M, NBS
    y = torch.tensor([0] * 1214 + [1] * 3494)
    A, B = split_hospitals(y, 3)
    ia, ib = take(A, M), take(B, 100)
    assert not set(ia) & set(ib) and len(set(ia)) == M and len(set(ib)) == 100
    assert y[ia].sum() == 500 and y[ib].sum() == 50 and y[take(B, 25)].sum() == 13
    assert set(take(B, 25)) <= set(take(B, 50)) <= set(ib) and set(take(A, 200)) <= set(ia)


def test_membership_auc_detects_copies_only():
    from share import membership_auc
    g = torch.Generator().manual_seed(0)
    a, b, c = (torch.randn(200, 1, 28, 28, generator=g) for _ in range(3))
    assert membership_auc(a, b, a) == 1.0                  # 학습 영상을 그대로 베끼면 1
    assert abs(membership_auc(a, b, c) - .5) < .12         # 무관한 영상이면 0.5 근처


def test_share_eq_limits_and_middle():
    from analyze_share import share_eq
    c = [.90, .92, .93, .94, .95, .96]                      # A의 원본 0, 50, 100, 200, 400, 1000장일 때
    assert abs(share_eq(c, .93) - 100) < 1e-2 and abs(share_eq(c, .5)) < 1e-2 and abs(share_eq(c, .99) - 1000) < 1e-2
