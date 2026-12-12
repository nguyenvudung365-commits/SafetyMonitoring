"""Bộ phân loại té ngã M2 + features_37."""
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "src"))
from models.fall import (FallClassifier, MockFallClassifier, HeuristicFallClassifier, TCNFallClassifier,
                         load_fall_classifier)
from models.fall_features import features_37


def seqs(w_over_h, T=30):
    h = 0.4
    w = h * w_over_h
    bb = np.tile(np.array([0.3, 0.3, 0.3 + w, 0.3 + h], np.float32), (T, 1))
    return np.zeros((T, 17, 3), np.float32), bb


def test_mock_scalar():
    kp, bb = seqs(0.4)
    assert MockFallClassifier(0.9).predict(kp, bb) == pytest.approx(0.9)


def test_mock_batch_all_keys():
    kp, bb = seqs(0.4)
    r = MockFallClassifier(0.9).predict_batch({1: (kp, bb), 5: (kp, bb)})
    assert set(r) == {1, 5} and all(v == pytest.approx(0.9) for v in r.values())


def test_mock_dict_probs():
    kp, bb = seqs(0.4)
    r = MockFallClassifier({1: 0.8}).predict_batch({1: (kp, bb), 2: (kp, bb)})
    assert r == {1: 0.8, 2: 0.0}


def test_mock_empty_batch():
    assert MockFallClassifier(0.9).predict_batch({}) == {}


def test_heuristic_standing_low():
    kp, bb = seqs(0.4)
    assert HeuristicFallClassifier().predict(kp, bb) < 0.5


def test_heuristic_lying_above_fall_conf():
    fc = yaml.safe_load((ROOT / "configs" / "safety.yaml").read_text(encoding="utf-8"))["thresholds"]["fall_conf"]
    kp, bb = seqs(2.0)
    assert HeuristicFallClassifier().predict(kp, bb) > fc


def test_heuristic_in_unit_range_and_degenerate_bbox():
    kp = np.zeros((30, 17, 3), np.float32)
    for bb in (np.zeros((30, 4), np.float32), np.tile([0.5, 0.5, 0.9, 0.5], (30, 1)),
               np.tile([0.5, 0.5, 0.5, 0.9], (30, 1))):
        p = HeuristicFallClassifier().predict(kp, bb)
        assert 0.0 <= p <= 1.0 and not np.isnan(p)


def test_heuristic_batch():
    kp, bb = seqs(2.0)
    r = HeuristicFallClassifier().predict_batch({7: (kp, bb)})
    assert set(r) == {7} and r[7] > 0.7


def test_base_class_predict_not_implemented():
    with pytest.raises(NotImplementedError):
        FallClassifier().predict(None, None)


# ---- loader
def test_load_off_is_none():
    assert load_fall_classifier("off") is None


def test_load_kinds():
    assert isinstance(load_fall_classifier("mock"), MockFallClassifier)
    assert isinstance(load_fall_classifier("heuristic"), HeuristicFallClassifier)
    assert isinstance(load_fall_classifier("MOCK"), MockFallClassifier)


def test_load_invalid_kind():
    with pytest.raises(ValueError):
        load_fall_classifier("bogus")


def test_tcn_missing_weights_empty_raises_clear():
    with pytest.raises(FileNotFoundError) as e:
        load_fall_classifier("tcn", weights="")
    assert "best_tcn_m2.pt" in str(e.value) or "--m2-weights" in str(e.value)


def test_tcn_missing_weights_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_fall_classifier("tcn", weights=str(tmp_path / "nope.pt"))
    with pytest.raises(FileNotFoundError):
        TCNFallClassifier(str(tmp_path / "nope.pt"))


def test_tcn_missing_scaler_raises(tmp_path):
    pytest.importorskip("torch")
    w = tmp_path / "w.pt"
    w.write_bytes(b"x")
    with pytest.raises(FileNotFoundError) as e:
        TCNFallClassifier(str(w))
    assert "scaler" in str(e.value)


def _real_tcn_weights():
    c = ROOT / "models" / "m2" / "best_tcn_m2.pt"
    return c if c.is_file() and c.with_name("scaler.npz").is_file() else None


def test_tcn_loads_single_conv_weight_norm_checkpoint(tmp_path):
    torch = pytest.importorskip("torch")
    weights = tmp_path / "best_tcn_m2.pt"
    kernel = torch.zeros(1, 37, 1)
    kernel[0, 34, 0] = 1.0  # Feed only the bbox width/height ratio into the classifier.
    torch.save({
        "layers.0.conv.bias": torch.zeros(1),
        "layers.0.conv.parametrizations.weight.original0": torch.ones(1, 1, 1),
        "layers.0.conv.parametrizations.weight.original1": kernel,
        "layers.0.skip.weight": torch.zeros_like(kernel),
        "layers.0.skip.bias": torch.zeros(1),
        "fc.weight": torch.tensor([[1.0], [0.0], [0.0]]),
        "fc.bias": torch.zeros(3),
    }, weights)
    np.savez(weights.with_name("scaler.npz"), mu=np.zeros(37), sd=np.ones(37))
    weights.with_name("m2_config.yaml").write_text(
        "architecture:\n  channels: [1]\n  kernel_size: 1\n  convs_per_layer: 1\n  weight_norm: true\n",
        encoding="utf-8",
    )

    clf = load_fall_classifier("tcn", weights=str(weights), device="cpu")
    assert clf.predict(*seqs(1.5)) == pytest.approx(2 / (np.exp(1.5) + 2))


def test_tcn_real_if_weights_present():
    w = _real_tcn_weights()
    if w is None:
        pytest.skip("không có best_tcn_m2.pt + scaler.npz (chờ Năng giao)")
    pytest.importorskip("torch")
    clf = load_fall_classifier("tcn", weights=str(w))
    kp, bb = seqs(0.4)
    p = clf.predict(kp, bb)
    assert 0.0 <= p <= 1.0
    r = clf.predict_batch({1: (kp, bb), 2: (kp, bb)})
    assert set(r) == {1, 2}


# ---- features_37
def test_features_shape_and_finite():
    rng = np.random.default_rng(0)
    kp = rng.random((30, 17, 3)).astype(np.float32)
    bb = np.tile([0.3, 0.2, 0.6, 0.9], (30, 1)).astype(np.float32)
    f = features_37(kp, bb)
    assert f.shape == (30, 37) and f.dtype == np.float32 and np.isfinite(f).all()


@pytest.mark.parametrize("bbox", [[0.3, 0.3, 0.3, 0.8], [0.3, 0.3, 0.8, 0.3], [0, 0, 0, 0]])
def test_features_degenerate_bbox_no_nan(bbox):
    kp = np.random.default_rng(1).random((30, 17, 3)).astype(np.float32)
    f = features_37(kp, np.tile(bbox, (30, 1)).astype(np.float32))
    assert f.shape == (30, 37) and np.isfinite(f).all()


def test_features_all_zero_keypoints_no_nan():
    f = features_37(np.zeros((30, 17, 3), np.float32), np.tile([0.3, 0.2, 0.6, 0.9], (30, 1)))
    assert f.shape == (30, 37) and np.isfinite(f).all()


def test_features_empty():
    assert features_37(np.zeros((0, 17, 3)), np.zeros((0, 4))).shape == (0, 37)
