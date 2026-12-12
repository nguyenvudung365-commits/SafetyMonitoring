"""Bộ phân loại té ngã M2. KHÔNG import torch ở mức module: torch chỉ nạp bên trong TCNFallClassifier.__init__.

Quy ước dữ liệu (dict/ndarray thuần, không truyền tensor/Results qua ranh giới module):
  kp_seq   (window,17,3): x, y chuẩn hoá theo ẢNH (0-1) + conf
  bbox_seq (window,4)   : xyxy chuẩn hoá theo ảnh
  predict -> P(falling)+P(fallen) trong [0,1]
"""
import math
from pathlib import Path

import numpy as np


class FallClassifier:
    window = 30
    needs_pose = True   # False: chỉ dùng bbox -> runner không cần chạy pose model
    aspect = 1.0        # W/H khung hình gốc; runner gán để khôi phục tỉ lệ pixel (chỉ TCN dùng)

    def predict(self, kp_seq, bbox_seq):
        raise NotImplementedError

    def predict_batch(self, seqs):
        """seqs: {track_id: (kp_seq, bbox_seq)} -> {track_id: prob}."""
        return {tid: float(self.predict(kp, bb)) for tid, (kp, bb) in seqs.items()}


class MockFallClassifier(FallClassifier):
    """Trả xác suất cố định (float cho mọi track, hoặc dict {track_id: p}); để chạy nhánh fall khi chưa có model."""
    needs_pose = False

    def __init__(self, probs=0.0, window=30):
        self.probs, self.window = probs, window

    def _p(self, tid):
        return float(self.probs.get(tid, 0.0)) if isinstance(self.probs, dict) else float(self.probs)

    def predict(self, kp_seq, bbox_seq):
        return 0.0 if isinstance(self.probs, dict) else float(self.probs)

    def predict_batch(self, seqs):
        return {tid: self._p(tid) for tid in seqs}


class HeuristicFallClassifier(FallClassifier):
    """Baseline không cần torch/pose: w/h bbox trung bình 5 frame cuối vượt ngưỡng -> người nằm ngang -> p cao.
    p = sigmoid(slope * (wh - wh_thresh)); với wh_thresh=1.0: w/h 0.4 -> ~0.03, w/h 2.0 -> ~0.997.
    Hạn chế: người ngồi xổm/cúi/bị che hoặc camera nhìn chéo cũng có thể có w/h > ngưỡng."""
    needs_pose = False

    def __init__(self, wh_thresh=1.0, window=30, slope=6.0, last_n=5):
        self.wh_thresh, self.window, self.slope, self.last_n = wh_thresh, window, slope, last_n

    def predict(self, kp_seq, bbox_seq):
        bb = np.asarray(bbox_seq, np.float64)[-self.last_n:]
        w = np.maximum((bb[:, 2] - bb[:, 0]) * self.aspect, 1e-6)
        h = np.maximum(bb[:, 3] - bb[:, 1], 1e-6)
        z = self.slope * (float(np.mean(w / h)) - self.wh_thresh)
        return 1.0 / (1.0 + math.exp(-max(-60.0, min(60.0, z))))


class TCNFallClassifier(FallClassifier):
    """Adapter mỏng quanh TCN của Năng. weights_path = best_tcn_m2.pt; cạnh nó cần scaler.npz (mu, sd shape (37,)),
    m2_config.yaml/json (tuỳ chọn, lấy kiến trúc). Softmax 3 lớp [normal, falling, fallen] -> 1 - p_normal."""

    def __init__(self, weights_path, device="", window=30, scaler_path="", config_path=""):
        if not weights_path or not Path(weights_path).is_file():
            raise FileNotFoundError(
                f"TCN: không thấy file trọng số '{weights_path}'. Đặt m2.tcn.weights trong YAML hoặc --m2-weights "
                "(file best_tcn_m2.pt của Năng).")
        import torch  # lazy: giữ tầng luật + pytest không cần torch
        from models.tcn_net import TCN, WeightNormTCN
        wp = Path(weights_path)
        sp = Path(scaler_path) if scaler_path else wp.with_name("scaler.npz")
        if not sp.is_file():
            raise FileNotFoundError(f"TCN: thiếu scaler '{sp}' (mu/sd z-score; bắt buộc để khớp lúc train).")
        sc = np.load(sp)
        self.mu = sc["mu"].reshape(-1).astype(np.float32)
        self.sd = sc["sd"].reshape(-1).astype(np.float32)
        arch = self._load_arch(wp, config_path)
        self.window = int(window)
        self.torch = torch
        dev = str(device or "")
        if not dev:
            dev = "cuda" if torch.cuda.is_available() else "cpu"
        elif dev.isdigit():
            dev = f"cuda:{dev}"
        self.device = torch.device(dev)
        state = torch.load(str(wp), map_location=self.device, weights_only=True)
        # Nhận diện bản bàn giao mới kể cả khi không có YAML; checkpoint cũ vẫn dùng TCN hai conv.
        model_cls = WeightNormTCN if "layers.0.conv.parametrizations.weight.original0" in state else TCN
        self.model = model_cls(arch["num_inputs"], channels=tuple(arch["channels"]), num_classes=arch["num_classes"],
                               kernel_size=arch["kernel_size"], dropout=arch["dropout"])
        self.model.load_state_dict(state)
        self.model.to(self.device).eval()

    @staticmethod
    def _load_arch(wp, config_path):
        arch = dict(num_inputs=37, channels=[64, 64, 64, 64], kernel_size=3, dropout=0.2, num_classes=3)
        cands = [Path(config_path)] if config_path else [wp.with_name("m2_config.yaml"), wp.with_name("m2_config.json")]
        for c in cands:
            if c.is_file():
                import yaml  # JSON là tập con của YAML
                arch.update((yaml.safe_load(c.read_text(encoding="utf-8")) or {}).get("architecture", {}))
                break
        return arch

    def _prob(self, seqs):
        from models.fall_features import features_37
        feats = np.stack([(features_37(kp, bb, aspect=self.aspect) - self.mu) / self.sd for kp, bb in seqs])
        x = self.torch.as_tensor(feats.astype(np.float32)).to(self.device)
        with self.torch.no_grad():
            p = self.torch.softmax(self.model(x).float(), dim=1).cpu().numpy()
        return np.clip(1.0 - p[:, 0], 0.0, 1.0)

    def predict(self, kp_seq, bbox_seq):
        return float(self._prob([(kp_seq, bbox_seq)])[0])

    def predict_batch(self, seqs):
        if not seqs:
            return {}
        ids = list(seqs)
        probs = self._prob([seqs[i] for i in ids])
        return {tid: float(p) for tid, p in zip(ids, probs)}


def load_fall_classifier(kind, weights="", cfg=None, device=""):
    """kind in {off, mock, heuristic, tcn}; off -> None. cfg = phần `m2:` của YAML."""
    cfg = cfg or {}
    win = int(cfg.get("window_size", 30))
    kind = (kind or "off").lower()
    if kind == "off":
        return None
    if kind == "mock":
        return MockFallClassifier(cfg.get("mock_prob", 0.9), window=win)
    if kind == "heuristic":
        return HeuristicFallClassifier(cfg.get("heuristic_wh", 1.0), window=win)
    if kind == "tcn":
        tcn = cfg.get("tcn") or {}
        return TCNFallClassifier(weights or tcn.get("weights", ""), device=device, window=win,
                                 scaler_path=tcn.get("scaler", ""), config_path=tcn.get("config", ""))
    raise ValueError(f"m2 kind không hợp lệ: {kind!r} (off|mock|heuristic|tcn)")
