import sys, numpy as np
sys.path.insert(0, "src")
from common import stratified_subset, metrics, to_tensor


def test_subset_size_and_ratio():
    y = np.array([0] * 300 + [1] * 700)
    for n in (10, 100, 333):
        idx = stratified_subset(y, n, seed=0)
        assert len(idx) == n and len(set(idx)) == n
        assert abs(y[idx].mean() - 0.7) < 0.02


def test_subset_deterministic_and_seed_changes():
    y = np.array([0] * 300 + [1] * 700)
    assert (stratified_subset(y, 100, 1) == stratified_subset(y, 100, 1)).all()
    assert not (stratified_subset(y, 100, 1) == stratified_subset(y, 100, 2)).all()


def test_subset_full():
    y = np.array([0, 1, 1, 0])
    assert (stratified_subset(y, 99, 0) == np.arange(4)).all()


def test_metrics_perfect_and_chance():
    y = np.array([0, 0, 1, 1])
    m = metrics(y, np.array([0.1, 0.2, 0.8, 0.9]))
    assert m["auc"] == 1.0 and m["bal_acc"] == 1.0
    m = metrics(y, np.array([0.9, 0.8, 0.2, 0.1]))
    assert m["auc"] == 0.0


def test_metrics_all_positive_pred():
    y = np.array([0, 0, 1, 1])
    m = metrics(y, np.array([0.9, 0.9, 0.9, 0.9]))
    assert m["sens"] == 1.0 and m["spec"] == 0.0 and m["bal_acc"] == 0.5


def test_to_tensor_range():
    t = to_tensor(np.array([[[0, 255]]], dtype=np.uint8))
    assert t.min() == -1.0 and t.max() == 1.0 and t.shape == (1, 1, 1, 2)
