import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _tracked():
    out = subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True, text=True, check=True).stdout
    return [ROOT / f for f in out.split()]


def test_no_cuda_hardcoding_in_package():
    src = "\n".join(p.read_text() for p in (ROOT / "xvec").glob("*.py"))
    assert ".cuda()" not in src and "DataParallel" not in src


def test_no_secrets_or_private_paths():
    home = "/home/" + "yoshikawa"
    for f in _tracked():
        text = f.read_text(errors="ignore")
        assert home not in text, f
        assert "KAGGLE_" + "KEY" not in text and "KAGGLE_" + "USERNAME" not in text, f


def test_code_is_cc_by_nc_licensed():
    assert "| Code (this repository) | [CC BY-NC 4.0]" in (ROOT / "README.md").read_text()
    assert 'license="CC-BY-NC-4.0"' in (ROOT / "setup.py").read_text()


def test_no_code_copied_from_unlicensed_task_vectors():
    # task_vectors has no license, so nothing may be adapted from it (references to its formats are fine).
    assert not (ROOT / "xvec" / "templates.py").exists()
    for f in _tracked():
        assert "Adapted from the " + "task vectors" not in f.read_text(errors="ignore"), f


def test_package_does_not_pin_exact_versions():
    # Exact pins belong in requirements.txt (reproduction); the package must not replace a user's torch.
    import ast

    tree = ast.parse((ROOT / "setup.py").read_text())
    reqs = next(n.value for n in ast.walk(tree) if isinstance(n, ast.Assign)
                and any(getattr(t, "id", None) == "INSTALL_REQUIRES" for t in n.targets))
    names = [ast.literal_eval(e) for e in reqs.elts]
    assert names and not any("==" in r for r in names), names
    assert {r.split(">")[0].split("<")[0] for r in names} >= {"torch", "open_clip_torch", "safetensors"}
