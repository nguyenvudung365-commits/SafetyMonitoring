import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]


def test_prepare_m1_writes_portable_dataset_yaml(tmp_path):
    sources = [tmp_path / name for name in ("hardhat", "site")]
    for source in sources:
        source.mkdir()
        (source / "data.yaml").write_text("names: [person]\n", encoding="utf-8")
        (source / f"{source.name}.jpg").write_bytes(source.name.encode())
        (source / f"{source.name}.txt").write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")
    out = tmp_path / "prepared"

    cmd = [sys.executable, "-X", "utf8", str(ROOT / "tools" / "prepare_m1.py"),
           "--src-hardhat", str(sources[0]), "--src-site", str(sources[1]), "--out", str(out)]
    subprocess.run(cmd, check=True, capture_output=True)

    for path in (out / "data.yaml", ROOT / "data" / "m1" / "data.yaml"):
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
        assert "path" not in data
        assert [data[split] for split in ("train", "val", "test")] == [
            "train/images", "val/images", "test/images"
        ]

    assert subprocess.run(cmd, capture_output=True).returncode != 0


def test_weather_augmentation_preserves_labels_and_seed_on_unicode_paths(tmp_path):
    images = tmp_path / "ảnh"
    labels = tmp_path / "nhãn"
    images.mkdir()
    labels.mkdir()
    _, encoded = cv2.imencode(".png", np.full((120, 160, 3), 144, dtype=np.uint8))
    (images / "mẫu.png").write_bytes(encoded.tobytes())
    label = b"0 0.5 0.5 0.2 0.2\n"
    (labels / "mẫu.txt").write_bytes(label)
    cmd = [sys.executable, "-X", "utf8", str(ROOT / "tools" / "augment_weather.py"),
           "--images", str(images), "--labels", str(labels), "--seed", "42", "--num-augmented", "5"]

    subprocess.run(cmd, check=True, capture_output=True)
    first = {p.name: p.read_bytes() for p in images.glob("*_weather-*.png")}
    assert len(first) == 5
    assert all((labels / f"{Path(name).stem}.txt").read_bytes() == label for name in first)

    subprocess.run(cmd, check=True, capture_output=True)
    assert {p.name: p.read_bytes() for p in images.glob("*_weather-*.png")} == first
