import subprocess
import sys

import numpy as np
from PIL import Image


def test_demo_runs_on_cpu(tmp_path, model_dir):
    img = tmp_path / "img.png"
    Image.fromarray(np.random.default_rng(0).integers(0, 255, (300, 260, 3), dtype=np.uint8)).save(img)
    out = tmp_path / "o.png"
    res = subprocess.run([sys.executable, "scripts/demo.py", "--image", str(img), "--classnames", "cat,dog",
                          "--device", "cpu", "--model-source", str(model_dir), "--out", str(out)],
                         capture_output=True, text=True)
    assert res.returncode == 0, res.stderr[-2000:]
    assert out.exists()
    assert "predicted" in res.stderr


def test_public_api_exports():
    import xvec

    for name in ["load_base", "build_zeroshot_head", "predict_and_explain", "ZeroShotHead",
                 "load_encoder_state", "apply_explainability_vector", "compose_encoder", "task_vector"]:
        assert name in xvec.__all__ and hasattr(xvec, name)
