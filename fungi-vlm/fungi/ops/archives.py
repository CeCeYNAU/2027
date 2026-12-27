"""Allow-listed ZIP64 packages with auditable hashes. Exclude caches and private runs."""

from __future__ import annotations

import re
import shutil
import zipfile
from pathlib import Path

from fungi.io import ROOT, check, digest, read, save, sha256, under, verify_index
from fungi.models.download import check_files, files, manifest

WINDOWS = "windows-cu126.zip"
DATA = "fungi-data.zip"
APP = "fungi-vlm.zip"
BASE = "qwen3-vl-{}b.zip"
PYTHON_HASH = "9283876d58c017e0e846f95b490da3bca0fc0a6ee1134b2870677cfb7eec3c67"
FIXED = (
    "requirements.txt",
    "requirements-win-cu126.lock",
    "pyproject.toml",
    ".gitignore",
    ".editorconfig",
    "野生菌分类.code-workspace",
    "README.md",
    "NOTICE.md",
)
AUDIT = (
    "audit_summary.json",
    "image_summary.json",
    "glb_summary.json",
    "glb_validation.json",
    "repaired/glb_validation.json",
    "corner_diagnostic.json",
    "跨组图片复核.html",
    "实拍与三维对照.html",
    "单图归属复核.html",
    "photo_assignment.csv",
    "photo_holds.csv",
    "forest_inventory.csv",
    "glb_catalog.csv",
    "group_links.csv",
    "label_review.csv",
    "near_duplicates.csv",
    "quarantine.csv",
    "render_review.csv",
    "specimens.csv",
)
PROFILES = ("strict", "forest", "mixed")


def code_files():
    sources = {n: ROOT / n for n in FIXED}
    for d, extensions in {
        "fungi": {".py"},
        "configs": {".yaml"},
        "assets": {".json"},
        ".vscode": {".json"},
        "scripts": {".py", ".ps1", ".cmd", ".sh", ".cjs"},
        "tests": {".py"},
        "docs": {".md", ".png"},
        "ui": {".html", ".js"},
    }.items():
        for p in sorted((ROOT / d).rglob("*")):
            if (
                p.is_file()
                and p.suffix in extensions
                and not any(x.startswith("__pycache__") for x in p.parts)
            ):
                key = p.relative_to(ROOT).as_posix()
                sources[key] = under(ROOT, key)
    check(all(p.is_file() for p in sources.values()), "必要的项目文件缺失")
    return sources


def data_files():
    root = ROOT / "artifacts/data"
    verify_index(root)
    names = [*read(root / "SHA256SUMS.json"), "SHA256SUMS.json"]
    sources = {"artifacts/data/" + name: under(root, name) for name in names}
    review = list(AUDIT)
    for profile in PROFILES:
        review.extend(
            profile + "_" + suffix + ".csv"
            for suffix in ("classes", "cross_side_review", "manifest", "corner_predictions")
        )
    for name in review:
        sources["artifacts/audit/" + name] = under(ROOT / "artifacts/audit", name)
    sources["artifacts/三维标本.html"] = ROOT / "artifacts/三维标本.html"
    for key in (
        "repeat",
        "pressure-repeat",
        "laptop-384",
        "viewer",
        "manifest-diff",
        "baseline-diff",
        "rebuild",
        "fallback-320",
        "patch",
        "synthetic",
        "architecture-2b",
        "processor-8b",
    ):
        name = f"artifacts/verification/{key}.json"
        sources[name] = ROOT / name
    for key in (
        "review-b0",
        "strict-0",
        "strict-5",
        "strict-10",
        "strict-cross-review",
        "library-loaded",
    ):
        name = f"artifacts/viewer-tests/{key}.png"
        sources[name] = ROOT / name
    for p in PROFILES:
        for method in ("nearest", "prototype"):
            folder = ROOT / "runs/baseline" / p / method
            for name in (
                "results.md",
                "results.json",
                "photo_per_class.csv",
                "group_per_class.csv",
                "photo_confusion.csv",
                "group_confusion.csv",
                "oof.csv",
            ):
                sources[f"artifacts/reference/{p}/{method}/{name}"] = folder / name
    return sources


def windows_files():
    runtime = ROOT / "runtime/python.3.11.9.nupkg"
    check(sha256(runtime) == PYTHON_HASH, "Python 运行时压缩包校验失败")
    source = {"runtime/" + runtime.name: runtime}
    lock = (ROOT / "requirements-win-cu126.lock").read_text(encoding="utf8")
    required = set(re.findall(r"--hash=sha256:([a-f0-9]{64})", lock))
    check(
        required and len(required) == len([s for s in lock.splitlines() if s and not s.startswith("#")]),
        "依赖锁格式有误",
    )
    for p in sorted((ROOT / "wheelhouse").glob("*.whl")):
        h = sha256(p)
        if h in required:
            required.remove(h)
            source["wheelhouse/" + p.name] = p
    check(not required, f"离线依赖缺失或校验失败，共 {len(required)} 个")
    return source


def base_files(size):
    spec = manifest(size)
    model = spec["id"].split("/")[-1]
    folder = ROOT / "models" / model
    check_files(size, folder)
    return {f"models/{model}/{x['rfilename']}": under(folder, x["rfilename"]) for x in files(spec)}


def identity(mapping):
    return digest({k: sha256(v) for k, v in mapping.items()})


def write_zip(dest, sources):
    """The file list is explicit. Files in the cache cannot silently enter a distribution."""
    check(not dest.exists(), f"压缩包已存在 {dest}")
    tmp = dest.with_suffix(".zip.partial")
    dest.parent.mkdir(parents=True, exist_ok=True)
    check(len(sources) == len({s.casefold() for s in sources}), "压缩包中有大小写冲突")
    print("Archiving", dest.name, len(sources), flush=True)
    with zipfile.ZipFile(tmp, "x", compression=zipfile.ZIP_STORED, allowZip64=True) as z:
        for name, path in sorted(sources.items()):
            check(path.is_file() and not path.is_symlink(), f"打包文件无效 {name}")
            check(
                not Path(name).is_absolute()
                and ".." not in Path(name).parts
                and ":" not in name
                and "\\" not in name,
                "压缩包路径无效",
            )
            mode = (
                zipfile.ZIP_DEFLATED
                if path.suffix in (".py", ".json", ".csv", ".txt", ".md", ".html", ".js")
                else zipfile.ZIP_STORED
            )
            z.write(path, "fungi-vlm/" + name, compress_type=mode)
    with zipfile.ZipFile(tmp, "r") as z:
        check(len(z.infolist()) == len(sources), "压缩包文件数量不匹配")
        for item in z.infolist():
            name = item.filename.removeprefix("fungi-vlm/")
            check(sources[name].stat().st_size == item.file_size, f"压缩包文件字节数错误 {name}")
    tmp.rename(dest)
    return dict(bytes=dest.stat().st_size, sha256=sha256(dest), entries=len(sources))


def verify_zip(path, info, contents=False):
    check(
        path.is_file() and path.stat().st_size == info["bytes"] and sha256(path) == info["sha256"],
        f"交付包校验失败 {path.name}",
    )
    if contents:
        with zipfile.ZipFile(path) as z:
            check(
                z.testzip() is None and len(z.infolist()) == info["entries"], f"ZIP 文件损坏 {path.name}"
            )


def write_index(root, meta, mode):
    for name in ("deploy.ps1", "Setup-Windows.cmd"):
        if name == "Setup-Windows.cmd" and mode == "laptop":
            continue
        shutil.copyfile(ROOT / "scripts" / name, root / name)
    save(root / "packages.json", dict(schema=1, mode=mode, files=meta))
