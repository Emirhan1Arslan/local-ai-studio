"""Worker ortamlarını (~/LocalAIStudio/envs/<tür>) lock dosyalarından kurar / dondurur.

    python scripts/setup_envs.py                   eksik ortamları kur (var olanlara dokunmaz)
    python scripts/setup_envs.py setup --force 3d  3d ortamını silip baştan kur
    python scripts/setup_envs.py check [--smoke]   kurulu ortamlar lock ile birebir mi
    python scripts/setup_envs.py freeze            kurulu ortamlardan lock + wheel üret → commit

Lock'lar `worker-envs/` altında: `locks/<tür>.txt` (tam `uv pip freeze`, --no-deps ile
birebir kurulur), `wheels/<tür>/*.whl` (yerelde derlenmiş CUDA eklentileri — CUDA Toolkit +
MSVC olmadan kurulabilsin diye kurulu hâllerinden yeniden paketlenir), `manifest.json`
(taban Python + beklenen sistem torch'u), `system-python.txt` (yalnızca REFERANS).

Ortamlar `--system-site-packages` ile sistem Python 3.10'un torch 2.11.0+cu128'ini miras
alır. Bu betik sistem Python'una ASLA paket kurmaz (bkz. docs/worker-envs.md). Yalnızca
standart kütüphane kullanır; `uv` PATH'te olmalı.
"""

from __future__ import annotations

import argparse
import base64
import csv
import hashlib
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile
from email.parser import Parser
from pathlib import Path, PurePosixPath

REPO = Path(__file__).resolve().parent.parent
LOCK_ROOT = REPO / "worker-envs"
MANIFEST = LOCK_ROOT / "manifest.json"

# PyPI dışı bir indeksten gelen paketler (lock'ta normal `ad==sürüm` satırı olarak durur,
# kurulumda kendi indeksinden ayrıca çekilir). Yeni bir `+cuXXX` paketi eklenirse buraya yaz.
SPECIAL_INDEXES = {
    "torchaudio": "https://download.pytorch.org/whl/cu128",
    "llama-cpp-python": "https://abetlen.github.io/llama-cpp-python/whl/cu124",
}
# Sistemden miras alınması gereken paketler: ortamın kendi site-packages'ına düşerlerse
# CUDA'lı sistem torch'unu gölgelerler (docs/worker-envs.md "torch'u kazayla ezmek").
GUARDED = {"torch", "torchvision"}

# Kurulumdan sonra (ve `check --smoke` ile) import edilmesi gerekenler.
SMOKE = {
    "image": ["diffusers", "transformers", "torchao", "cv2", "gfpgan"],
    "imagex": ["diffusers", "transformers"],
    "llm": ["llama_cpp"],
    "audio": ["faster_whisper", "kokoro", "TTS", "torchaudio"],
    "3d": [
        "nvdiffrast.torch",
        "custom_rasterizer_kernel",
        "mesh_processor",
        "diff_gaussian_rasterization",
        "texture_baker",
        "uv_unwrapper",
        "spconv.pytorch",
        "utils3d",
        "open_clip",
    ],
}
# Modülü import etmeden önce çalışan hazırlık (adapter'ların çalışma zamanında yaptığının aynısı)
SMOKE_PRELUDE = {
    # adapters/imgtool.py: basicsr, torchvision'dan kaldırılmış functional_tensor'u arıyor
    "gfpgan": (
        "import sys, types, torchvision.transforms.functional as F; "
        "m = types.ModuleType('torchvision.transforms.functional_tensor'); "
        "m.rgb_to_grayscale = F.rgb_to_grayscale; sys.modules[m.__name__] = m"
    ),
}

INCOMPLETE_MARKER = ".studio-setup-incomplete"
# Kurulu bir dağıtımı wheel'e geri paketlerken atılan, kuruluma özgü dist-info dosyaları
DIST_INFO_SKIP = {
    "INSTALLER",
    "REQUESTED",
    "RECORD",
    "direct_url.json",
    "uv_build.json",
    "uv_cache.json",
}
ZIP_EPOCH = (1980, 1, 1, 0, 0, 0)  # deterministik wheel baytları → gereksiz git diff yok


# --------------------------------------------------------------------------- yardımcılar


def log(msg: str = "") -> None:
    print(msg, flush=True)


def fail(msg: str) -> None:
    log(f"HATA: {msg}")
    sys.exit(1)


def canonical(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def default_envs_dir() -> Path:
    data = os.environ.get("STUDIO_DATA_DIR")
    return (Path(data) if data else Path.home() / "LocalAIStudio") / "envs"


def env_python(env_dir: Path) -> Path:
    return env_dir / "Scripts" / "python.exe"


def run(cmd: list[str], **kw) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, check=True, **kw)


def capture(cmd: list[str]) -> str:
    return subprocess.run(cmd, check=True, capture_output=True, text=True).stdout


def uv_freeze(python: Path) -> list[str]:
    out = capture(["uv", "pip", "freeze", "--python", str(python)])
    return [ln.strip() for ln in out.splitlines() if ln.strip()]


def req_name(line: str) -> str:
    return canonical(re.split(r"\s*(?:@|==|===|>=|<=|~=|!=|<|>|\[|;)", line, maxsplit=1)[0])


def read_lock(env: str) -> list[str]:
    path = LOCK_ROOT / "locks" / f"{env}.txt"
    if not path.exists():
        fail(f"lock dosyası yok: {path}")
    lines = path.read_text(encoding="utf-8").splitlines()
    return [ln.strip() for ln in lines if ln.strip() and not ln.lstrip().startswith("#")]


def lock_wheels(env: str) -> list[Path]:
    return sorted((LOCK_ROOT / "wheels" / env).glob("*.whl"))


def wheel_dist_name(whl: Path) -> str:
    return canonical(whl.name.split("-")[0])


def load_manifest() -> dict:
    if not MANIFEST.exists():
        fail(f"{MANIFEST} yok — önce `freeze` çalıştırılmalı")
    return json.loads(MANIFEST.read_text(encoding="utf-8"))


def expand_home(p: str) -> Path:
    return Path.home() / p[2:] if p.startswith("~/") else Path(p)


def shrink_home(p: Path) -> str:
    try:
        return "~/" + p.resolve().relative_to(Path.home().resolve()).as_posix()
    except ValueError:
        return str(p)


def python_version(python: Path) -> str:
    return capture([str(python), "-c", "import platform; print(platform.python_version())"]).strip()


def system_torch(python: Path) -> str | None:
    try:
        out = capture([str(python), "-c", "import torch; print(torch.__version__)"])
    except subprocess.CalledProcessError:
        return None
    return out.strip().splitlines()[-1]


# --------------------------------------------------------------------------- freeze


def _record_hash(data: bytes) -> str:
    digest = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=")
    return "sha256=" + digest.decode()


def _zip_write(zf: zipfile.ZipFile, arcname: str, data: bytes) -> None:
    info = zipfile.ZipInfo(arcname, date_time=ZIP_EPOCH)
    info.compress_type = zipfile.ZIP_DEFLATED
    info.external_attr = 0o644 << 16
    zf.writestr(info, data)


def repack_wheel(site: Path, dist_info: Path, out_dir: Path) -> Path:
    """Kurulu (yerelde derlenmiş) bir dağıtımı RECORD'una göre yeniden .whl yapar."""
    meta = Parser().parsestr((dist_info / "METADATA").read_text(encoding="utf-8"))
    name = re.sub(r"[-_.]+", "_", meta["Name"])
    version = meta["Version"]
    tags = [
        ln.split(":", 1)[1].strip()
        for ln in (dist_info / "WHEEL").read_text(encoding="utf-8").splitlines()
        if ln.startswith("Tag:")
    ]
    if len(tags) != 1:
        fail(f"{dist_info.name}: tek bir wheel etiketi bekleniyordu, bulunan: {tags}")

    files: set[str] = set()
    with (dist_info / "RECORD").open(newline="", encoding="utf-8") as fh:
        for row in csv.reader(fh):
            rel = row[0] if row else ""
            parts = PurePosixPath(rel).parts
            if not rel or "__pycache__" in parts:
                continue
            if rel.startswith("..") or PurePosixPath(rel).is_absolute():
                fail(
                    f"{dist_info.name}: site-packages dışına dosya kuruyor ({rel}) — desteklenmiyor"
                )
            if parts[0] == dist_info.name and parts[-1] in DIST_INFO_SKIP:
                continue
            files.add(rel)

    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"{name}-{version}-{tags[0]}.whl"
    record = io.StringIO()
    writer = csv.writer(record, lineterminator="\n")
    with zipfile.ZipFile(out, "w") as zf:
        for rel in sorted(files):
            data = (site / rel).read_bytes()
            _zip_write(zf, rel, data)
            writer.writerow([rel, _record_hash(data), len(data)])
        record_name = f"{dist_info.name}/RECORD"
        writer.writerow([record_name, "", ""])
        _zip_write(zf, record_name, record.getvalue().encode())
    return out


def cmd_freeze(args) -> None:
    envs_dir: Path = args.envs_dir
    names = args.envs or sorted(
        p.name for p in envs_dir.iterdir() if env_python(p).exists() and p.name != "__pycache__"
    )
    if not names:
        fail(f"{envs_dir} altında ortam bulunamadı")

    homes = set()
    for name in names:
        env_dir = envs_dir / name
        cfg = (env_dir / "pyvenv.cfg").read_text(encoding="utf-8")
        if not re.search(r"include-system-site-packages\s*=\s*true", cfg):
            fail(f"{name}: --system-site-packages ile oluşturulmamış")
        homes.add(re.search(r"^home\s*=\s*(.+)$", cfg, re.M).group(1).strip())

        lock_lines: list[str] = []
        local_dists: list[str] = []
        for line in uv_freeze(env_python(env_dir)):
            pkg = req_name(line)
            if pkg in GUARDED:
                fail(
                    f"{name}: ortamda kendi {pkg} kopyası var (sistem torch'u gölgeleniyor) — "
                    f"önce `uv pip uninstall --python {env_python(env_dir)} {pkg}`"
                )
            if " @ file:" in line:
                local_dists.append(pkg)
                continue
            if "==" in line and "+" in line.split("==", 1)[1] and pkg not in SPECIAL_INDEXES:
                fail(
                    f"{name}: {line} yerel sürüm etiketli ama indeksi bilinmiyor — "
                    "SPECIAL_INDEXES'e ekle"
                )
            lock_lines.append(line)

        lock_path = LOCK_ROOT / "locks" / f"{name}.txt"
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        header = (
            f"# {name} ortamı — `python scripts/setup_envs.py freeze` üretti, elle düzenleme.\n"
            "# --no-deps ile birebir kurulur; torch/torchvision vb. sistem Python'undan gelir.\n"
        )
        lock_path.write_text(header + "\n".join(lock_lines) + "\n", encoding="utf-8")

        wheel_dir = LOCK_ROOT / "wheels" / name
        if wheel_dir.exists():
            shutil.rmtree(wheel_dir)
        site = env_dir / "Lib" / "site-packages"
        for pkg in local_dists:
            matches = [
                d
                for d in site.glob("*.dist-info")
                if canonical(d.name.removesuffix(".dist-info").rsplit("-", 1)[0]) == pkg
            ]
            if len(matches) != 1:
                fail(f"{name}: {pkg} için dist-info bulunamadı/çoklu: {matches}")
            whl = repack_wheel(site, matches[0], wheel_dir)
            log(f"  {name}: wheel → {whl.relative_to(REPO)} ({whl.stat().st_size // 1024} KB)")
        log(f"{name}: {len(lock_lines)} paket kilitlendi, {len(local_dists)} yerel wheel")

    if len(homes) != 1:
        fail(f"ortamlar farklı taban Python'lar kullanıyor: {homes}")
    base = Path(homes.pop()) / "python.exe"
    torch_ver = system_torch(base)
    manifest = {
        "_note": "scripts/setup_envs.py freeze üretti — elle düzenleme",
        "base_python": {"home": shrink_home(base.parent), "version": python_version(base)},
        "system_torch": torch_ver,
        "envs": sorted(set(names) | set(load_manifest()["envs"] if MANIFEST.exists() else [])),
    }
    MANIFEST.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    sys_lines = uv_freeze(base)
    (LOCK_ROOT / "system-python.txt").write_text(
        "# REFERANS — sistem Python'unun paketleri (freeze anında). Bu dosya OTOMATİK\n"
        "# KURULMAZ: sistem Python'una dokunulmaz (bkz. docs/worker-envs.md). Yeni bir\n"
        "# makinede torch vb. elle kurulurken sürüm kaynağı olarak kullan.\n"
        + "\n".join(sys_lines)
        + "\n",
        encoding="utf-8",
    )
    log(f"manifest + system-python.txt yazıldı (taban {base}, torch {torch_ver})")


# --------------------------------------------------------------------------- setup


def resolve_base_python(args, manifest: dict) -> Path:
    want = manifest["base_python"]["version"]
    candidates: list[Path] = []
    if args.base_python:
        candidates.append(Path(args.base_python))
    candidates.append(expand_home(manifest["base_python"]["home"]) / "python.exe")
    try:
        short = ".".join(want.split(".")[:2])
        out = capture(["py", f"-{short}", "-c", "import sys; print(sys.executable)"])
        candidates.append(Path(out.strip()))
    except (OSError, subprocess.CalledProcessError):
        pass
    for cand in candidates:
        if cand.exists():
            got = python_version(cand)
            if got.split(".")[:2] != want.split(".")[:2]:
                log(f"  {cand}: Python {got}, {want} bekleniyordu — atlandı")
                continue
            return cand
    fail(
        f"taban Python {want} bulunamadı (denenen: {[str(c) for c in candidates]}). "
        "--base-python ile yolu ver."
    )
    raise AssertionError  # fail() çıkar


def check_system(base: Path, manifest: dict) -> None:
    want = manifest.get("system_torch")
    got = system_torch(base)
    if got is None:
        fail(
            f"{base} içinde torch yok. Ortamlar sistem torch'unu miras alır; önce sistem "
            f"Python'una torch {want} kurulmalı (bu betik sistem Python'una dokunmaz — "
            "sürümler için worker-envs/system-python.txt)."
        )
    if got != want:
        log(
            f"UYARI: sistem torch {got}, lock'lar {want} ile üretildi — CUDA eklentileri "
            "(3d wheel'leri, torchaudio) uyumsuz olabilir."
        )


def install_env(name: str, python: Path) -> None:
    normal, special = [], []
    for line in read_lock(name):
        (special if req_name(line) in SPECIAL_INDEXES else normal).append(line)
    with tempfile.TemporaryDirectory() as tmp:
        req = Path(tmp) / f"{name}.txt"
        req.write_text("\n".join(normal) + "\n", encoding="utf-8")
        log(f"  {len(normal)} paket (PyPI/git)")
        run(["uv", "pip", "install", "--python", str(python), "--no-deps", "-r", str(req)])
    for line in special:
        index = SPECIAL_INDEXES[req_name(line)]
        log(f"  {line}  ← {index}")
        run(
            [
                "uv",
                "pip",
                "install",
                "--python",
                str(python),
                "--no-deps",
                "--index-url",
                index,
                line,
            ]
        )
    wheels = lock_wheels(name)
    if wheels:
        log(f"  {len(wheels)} yerel wheel (worker-envs/wheels/{name})")
        run(
            [
                "uv",
                "pip",
                "install",
                "--python",
                str(python),
                "--no-deps",
                *[str(w) for w in wheels],
            ]
        )


def verify_env(name: str, env_dir: Path, manifest: dict, smoke: bool) -> list[str]:
    problems = []
    probe = (
        "import json, torch; "
        "print(json.dumps([torch.__version__, torch.__file__, torch.cuda.is_available()]))"
    )
    try:
        ver, path, cuda = json.loads(
            capture([str(env_python(env_dir)), "-c", probe]).splitlines()[-1]
        )
    except subprocess.CalledProcessError:
        return [f"{name}: torch import edilemiyor"]
    if Path(path).resolve().is_relative_to(env_dir.resolve()):
        problems.append(
            f"{name}: torch ortamın KENDİ kopyasından geliyor ({path}) — sistem torch'u gölgelenmiş"
        )
    if ver != manifest.get("system_torch"):
        problems.append(f"{name}: torch {ver} (beklenen {manifest.get('system_torch')})")
    if not cuda:
        problems.append(f"{name}: torch.cuda.is_available() False")
    if smoke:
        for mod in SMOKE.get(name, []):
            code = f"import torch; {SMOKE_PRELUDE.get(mod, 'pass')}; import {mod}"
            res = subprocess.run(
                [str(env_python(env_dir)), "-c", code], capture_output=True, text=True
            )
            if res.returncode != 0:
                tail = (res.stderr.strip().splitlines() or ["?"])[-1]
                problems.append(f"{name}: import {mod} başarısız — {tail}")
    return problems


def cmd_setup(args) -> None:
    manifest = load_manifest()
    names = args.envs or manifest["envs"]
    envs_dir: Path = args.envs_dir
    todo = []
    for name in names:
        if name not in manifest["envs"]:
            fail(f"bilinmeyen ortam: {name} (bilinenler: {manifest['envs']})")
        env_dir = envs_dir / name
        ready = env_python(env_dir).exists() and not (env_dir / INCOMPLETE_MARKER).exists()
        if ready and not args.force:
            continue
        todo.append(name)
    if not todo:
        log(f"worker ortamları hazır ({envs_dir})")
        return

    base = resolve_base_python(args, manifest)
    check_system(base, manifest)
    failed = []
    for name in todo:
        env_dir = envs_dir / name
        log(f"== {name} ortamı kuruluyor → {env_dir}")
        if env_dir.exists():
            shutil.rmtree(env_dir)
        # --no-project: repo kökünden çalışınca workspace'in >=3.11 şartıyla uyarı vermesin
        run(
            [
                "uv",
                "venv",
                "--no-project",
                str(env_dir),
                "--python",
                str(base),
                "--system-site-packages",
            ]
        )
        (env_dir / INCOMPLETE_MARKER).write_text("kurulum bitmedi\n", encoding="utf-8")
        try:
            install_env(name, env_python(env_dir))
        except subprocess.CalledProcessError as exc:
            log(f"HATA: {name} kurulumu başarısız ({exc}) — tekrar çalıştırınca baştan kurulur")
            failed.append(name)
            continue
        problems = verify_env(name, env_dir, manifest, smoke=True)
        for p in problems:
            log(f"  UYARI: {p}")
        (env_dir / INCOMPLETE_MARKER).unlink()
        log(f"== {name} hazır" + (" (uyarılarla)" if problems else ""))
    if failed:
        fail(f"kurulamayan ortamlar: {failed}")


# --------------------------------------------------------------------------- check


def cmd_check(args) -> None:
    manifest = load_manifest()
    names = args.envs or manifest["envs"]
    bad = False
    for name in names:
        env_dir = args.envs_dir / name
        if not env_python(env_dir).exists():
            log(f"{name}: YOK ({env_dir})")
            bad = True
            continue
        expected = {req_name(ln): ln for ln in read_lock(name)}
        expected.update({wheel_dist_name(w): f"{w.name} (yerel wheel)" for w in lock_wheels(name)})
        wheel_names = {wheel_dist_name(w) for w in lock_wheels(name)}
        installed = {req_name(ln): ln for ln in uv_freeze(env_python(env_dir))}
        diffs = []
        for pkg, line in sorted(expected.items()):
            have = installed.get(pkg)
            if have is None:
                diffs.append(f"eksik: {line}")
            elif pkg not in wheel_names and have != line:
                diffs.append(f"farklı: {have}  (lock: {line})")
        diffs += [f"fazla: {installed[p]}" for p in sorted(set(installed) - set(expected))]
        problems = verify_env(name, env_dir, manifest, smoke=args.smoke)
        if diffs or problems:
            bad = True
            log(f"{name}: {len(diffs)} fark, {len(problems)} sorun")
            for d in diffs + problems:
                log(f"  {d}")
        else:
            log(
                f"{name}: lock ile birebir ({len(expected)} paket)"
                + (", smoke import'lar tamam" if args.smoke else "")
            )
    if bad:
        sys.exit(1)


# --------------------------------------------------------------------------- main


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = ap.add_subparsers(dest="cmd")
    for cmd in ("setup", "check", "freeze"):
        p = sub.add_parser(cmd)
        p.add_argument("envs", nargs="*", help="yalnızca bu ortamlar (boş = hepsi)")
        p.add_argument("--envs-dir", type=Path, default=default_envs_dir())
        if cmd == "setup":
            p.add_argument("--force", action="store_true", help="var olan ortamı silip baştan kur")
            p.add_argument(
                "--base-python", help="taban Python 3.10 yolu (torch'lu sistem Python'u)"
            )
        if cmd == "check":
            p.add_argument("--smoke", action="store_true", help="ana modülleri import ederek dene")
    args = ap.parse_args(sys.argv[1:] or ["setup"])
    if shutil.which("uv") is None:
        fail("uv bulunamadı (PATH)")
    {"setup": cmd_setup, "check": cmd_check, "freeze": cmd_freeze}[args.cmd](args)


if __name__ == "__main__":
    main()
