"""scripts/setup_envs.py — lock ayrıştırma, wheel yeniden paketleme ve lock tutarlılığı."""

from __future__ import annotations

import importlib.util
import json
import zipfile
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
_spec = importlib.util.spec_from_file_location("setup_envs", REPO / "scripts" / "setup_envs.py")
se = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(se)


@pytest.mark.parametrize(
    ("line", "name"),
    [
        ("diffusers==0.33.1", "diffusers"),
        ("llama-cpp-python==0.3.34", "llama-cpp-python"),
        ("Open_Clip.Torch==2.24.0", "open-clip-torch"),
        ("utils3d @ git+https://github.com/x/utils3d@abc", "utils3d"),
        ("en-core-web-sm @ https://example.org/x.whl", "en-core-web-sm"),
        ("torchaudio==2.11.0+cu128", "torchaudio"),
    ],
)
def test_req_name(line, name):
    assert se.req_name(line) == name


def _fake_dist(site: Path) -> Path:
    pkg = site / "demo_ext"
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text("X = 1\n")
    (pkg / "__pycache__").mkdir()
    (pkg / "__pycache__" / "__init__.cpython-310.pyc").write_bytes(b"pyc")
    (site / "_demo_c.cp310-win_amd64.pyd").write_bytes(b"\x00binary")
    di = site / "demo_ext-0.1.dist-info"
    di.mkdir()
    (di / "METADATA").write_text("Metadata-Version: 2.1\nName: demo-ext\nVersion: 0.1\n")
    (di / "WHEEL").write_text(
        "Wheel-Version: 1.0\nRoot-Is-Purelib: false\nTag: cp310-cp310-win_amd64\n"
    )
    (di / "INSTALLER").write_text("uv\n")
    (di / "direct_url.json").write_text('{"url": "file:///C:/build"}')
    rows = [
        "demo_ext/__init__.py,,",
        "demo_ext/__pycache__/__init__.cpython-310.pyc,,",
        "_demo_c.cp310-win_amd64.pyd,,",
        "demo_ext-0.1.dist-info/METADATA,,",
        "demo_ext-0.1.dist-info/WHEEL,,",
        "demo_ext-0.1.dist-info/INSTALLER,,",
        "demo_ext-0.1.dist-info/direct_url.json,,",
        "demo_ext-0.1.dist-info/RECORD,,",
    ]
    (di / "RECORD").write_text("\n".join(rows) + "\n")
    return di


def test_repack_wheel_contents_and_determinism(tmp_path):
    site = tmp_path / "site-packages"
    di = _fake_dist(site)
    whl = se.repack_wheel(site, di, tmp_path / "out")
    assert whl.name == "demo_ext-0.1-cp310-cp310-win_amd64.whl"
    with zipfile.ZipFile(whl) as zf:
        names = set(zf.namelist())
        record = zf.read("demo_ext-0.1.dist-info/RECORD").decode()
    assert names == {
        "demo_ext/__init__.py",
        "_demo_c.cp310-win_amd64.pyd",
        "demo_ext-0.1.dist-info/METADATA",
        "demo_ext-0.1.dist-info/WHEEL",
        "demo_ext-0.1.dist-info/RECORD",
    }
    assert "_demo_c.cp310-win_amd64.pyd,sha256=" in record
    first = whl.read_bytes()
    assert se.repack_wheel(site, di, tmp_path / "out").read_bytes() == first


def test_committed_locks_are_consistent():
    manifest = json.loads((REPO / "worker-envs" / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["system_torch"]
    for env in manifest["envs"]:
        for line in se.read_lock(env):
            name = se.req_name(line)
            assert name not in se.GUARDED, f"{env}: {line} sistem torch'unu gölgeler"
            assert " @ file:" not in line, f"{env}: yerel yol lock'a sızmış: {line}"
            if "==" in line and "+" in line.split("==", 1)[1]:
                assert name in se.SPECIAL_INDEXES, f"{env}: {line} için indeks yok"
        for whl in se.lock_wheels(env):
            with zipfile.ZipFile(whl) as zf:
                assert any(n.endswith(".dist-info/RECORD") for n in zf.namelist())
    assert set(se.SMOKE) <= set(manifest["envs"])
