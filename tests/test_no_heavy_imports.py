"""Tầng luật/M2 không được kéo torch/ultralytics; ranh giới module không bị vi phạm."""
import ast
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent
SRC = ROOT / "src"


def test_no_torch_or_ultralytics_after_import():
    code = (
        "import sys; sys.path.insert(0, %r)\n"
        "import pipeline.postprocess, pipeline.pose_buffer, models.fall, pipeline.m2_runner\n"
        "bad = [m for m in sys.modules if m.split('.')[0] in ('torch', 'ultralytics')]\n"
        "print('BAD', bad)\n"
        "sys.exit(1 if bad else 0)\n" % str(SRC))
    r = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr


def test_mock_stream_path_does_not_load_heavy_libs():
    code = (
        "import sys; sys.path.insert(0, %r)\n"
        "from models.fall import load_fall_classifier\n"
        "from pipeline.m2_runner import M2Runner\n"
        "c = load_fall_classifier('heuristic'); M2Runner(c, {})\n"
        "bad = [m for m in sys.modules if m.split('.')[0] in ('torch', 'ultralytics')]\n"
        "sys.exit(1 if bad else 0)\n" % str(SRC))
    r = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr


def _imports(path, top_only=False):
    tree = ast.parse(path.read_text(encoding="utf-8"))
    nodes = tree.body if top_only else list(ast.walk(tree))
    out = set()
    for n in nodes:
        if isinstance(n, ast.Import):
            out |= {a.name.split(".")[0] for a in n.names}
        elif isinstance(n, ast.ImportFrom) and n.module and n.level == 0:
            out.add(n.module.split(".")[0])
    return out


def test_architecture_module_boundaries():
    """Module lá không tham chiếu trực tiếp module khác ngoài phụ thuộc cho phép."""
    forbidden = {
        "models": {"pipeline", "api", "storage", "alerts"},
        "rules": {"pipeline", "api", "storage", "models", "alerts"},
        "tracking": {"pipeline", "api", "storage", "models", "alerts", "rules"},
        "storage": {"pipeline", "api", "models", "alerts", "rules", "tracking"},
        "alerts": {"pipeline", "api", "models", "storage", "rules", "tracking"},
        "api": {"pipeline", "models", "alerts", "rules", "tracking"},
    }
    errs = []
    for pkg, bad in forbidden.items():
        for f in (SRC / pkg).glob("*.py"):
            hit = _imports(f) & bad
            if hit:
                errs.append(f"{f.relative_to(ROOT)} -> {sorted(hit)}")
    assert not errs, errs


def test_heavy_libs_not_top_level_in_rule_layer():
    for rel in ("pipeline/postprocess.py", "pipeline/pose_buffer.py", "pipeline/m2_runner.py", "models/fall.py",
                "models/fall_features.py", "rules/safety_rules.py", "tracking/bytetrack.py"):
        assert not ({"torch", "ultralytics"} & _imports(SRC / rel, top_only=True)), rel
