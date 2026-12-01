"""tools/bench_fps.py ở chế độ --mock (không model, dets giả)."""
import csv
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest

ROOT = Path(__file__).parent.parent
COLS = ["mode", "frames", "fps", "decode_ms", "infer_ms", "track_ms", "rules_ms", "pose_ms", "m2_ms", "gpu", "commit"]


def run(tmp_path, *extra):
    csv_p, md_p = tmp_path / "b.csv", tmp_path / "b.md"
    r = subprocess.run([sys.executable, "-I", str(ROOT / "tools" / "bench_fps.py"), "--mock", "--n-frames", "40",
                        "--warmup", "5", "--out-csv", str(csv_p), "--out-md", str(md_p), *extra],
                       capture_output=True, text=True, encoding="utf-8", errors="replace", cwd=str(ROOT))
    return r, csv_p, md_p


def test_bench_mock_three_modes_csv_columns(tmp_path):
    r, csv_p, md_p = run(tmp_path, "--modes", "m1,m1_track,full", "--m2", "mock")
    assert r.returncode == 0, r.stdout + r.stderr
    rows = list(csv.DictReader(csv_p.open(encoding="utf-8")))
    assert [x["mode"] for x in rows] == ["m1", "m1_track", "full"]
    for c in COLS:
        assert c in rows[0], c
    for x in rows:
        assert int(x["frames"]) == 40 and float(x["fps"]) > 0
        assert "mock" in x["gpu"]
    assert md_p.read_text(encoding="utf-8").count("\n") > 5


def test_bench_mock_m1_has_no_track_time(tmp_path):
    r, csv_p, _ = run(tmp_path, "--modes", "m1")
    assert r.returncode == 0, r.stdout + r.stderr
    row = list(csv.DictReader(csv_p.open(encoding="utf-8")))[0]
    assert float(row["track_ms"]) == 0 and float(row["m2_ms"]) == 0


def test_bench_mock_full_heuristic(tmp_path):
    r, csv_p, _ = run(tmp_path, "--modes", "full", "--m2", "heuristic")
    assert r.returncode == 0, r.stdout + r.stderr
    row = list(csv.DictReader(csv_p.open(encoding="utf-8")))[0]
    assert row["m2"] == "heuristic"


def test_bench_requires_detector_without_mock():
    r = subprocess.run([sys.executable, "-I", str(ROOT / "tools" / "bench_fps.py")], capture_output=True, text=True,
                       cwd=str(ROOT))
    assert r.returncode != 0


def test_bench_function_invalid_mode():
    sys.path.insert(0, str(ROOT / "tools"))
    sys.path.insert(0, str(ROOT / "src"))
    import bench_fps
    with pytest.raises(ValueError):
        bench_fps.bench(None, None, {}, "bogus")


def test_m1_normalizes_boxes_by_original_frame_dimensions():
    sys.path.insert(0, str(ROOT / "tools"))
    import bench_fps

    frame = np.zeros((360, 640, 3), dtype=np.uint8)
    box = SimpleNamespace(xyxy=np.array([[160, 90, 480, 270]]), cls=[2], conf=[0.75])
    boxes = MagicMock()
    boxes.__iter__.return_value = iter([box])
    boxes.data.cpu.return_value.tolist.return_value = [[160, 90, 480, 270, 0.75, 2]]
    detector = MagicMock(return_value=[SimpleNamespace(boxes=boxes)])

    assert bench_fps._make_detect(detector, 640, "cpu")(frame) == [
        {"cls": 2, "conf": 0.75, "bbox": [0.25, 0.25, 0.75, 0.75]}
    ]
    assert detector.call_args.args[0] is frame


def test_bench_two_streams_mock(tmp_path):
    r, csv_p, _ = run(tmp_path, "--modes", "m1", "--two-streams", "--m2", "mock")
    assert r.returncode == 0, r.stdout + r.stderr
    rows = list(csv.DictReader(csv_p.open(encoding="utf-8")))
    two = [x for x in rows if x["mode"] == "2_streams"]
    assert len(two) == 2 and float(two[0]["fps_total"]) > 0
