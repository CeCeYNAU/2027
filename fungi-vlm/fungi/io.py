"""UTF-8, portable paths, deterministic manifests and atomic writes."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import os
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def check(condition, message):
    if not condition:
        raise ValueError(message)


def rootpath(value):
    p = Path(value).expanduser()
    return p.resolve() if p.is_absolute() else (ROOT / p).resolve()


def under(root, relative):
    root = Path(root).resolve()
    p = (root / relative).resolve()
    check(p.is_relative_to(root), f"路径越界 {relative}")
    return p


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def lines(path):
    with Path(path).open(encoding="utf-8-sig") as f:
        return [json.loads(x) for x in f if x.strip()]


def atomic(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        tmp.write(data.encode("utf-8") if isinstance(data, str) else data)
    Path(tmp.name).replace(path)


def save(path, obj):
    atomic(path, json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def savel(path, rows):
    atomic(path, "".join(json.dumps(x, ensure_ascii=False, allow_nan=False) + "\n" for x in rows))


def savecsv(path, rows, cols=None):
    out = io.StringIO(newline="")
    names = cols if cols is not None else list(rows[0].keys()) if rows else []
    writer = csv.DictWriter(out, fieldnames=names, extrasaction="ignore")
    writer.writeheader()
    for r in rows:
        writer.writerow(
            {
                k: "'" + v if isinstance(v, str) and v.startswith(("=", "+", "-", "@")) else v
                for k, v in r.items()
            }
        )
    atomic(path, out.getvalue().encode("utf-8-sig"))


def sha256(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def digest(obj):
    value = json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def file_index(base, names=None):
    base = Path(base)
    if names is None:
        names = sorted(
            p.relative_to(base).as_posix()
            for p in base.rglob("*")
            if p.is_file() and p != base / "SHA256SUMS.json"
        )
    return {name: sha256(under(base, name)) for name in names}


def verify_index(base, filename="SHA256SUMS.json"):
    idx = read(Path(base) / filename)
    check(bool(idx), "校验清单为空")
    for name, val in idx.items():
        p = under(base, name)
        check(p.is_file() and sha256(p) == val, f"文件缺失或校验失败 {name}")
    return len(idx)


def load_config(path):
    import yaml

    cfg = yaml.safe_load(rootpath(path).read_text(encoding="utf-8-sig"))
    cfg["model_path"] = str(
        rootpath(os.getenv("FUNGI_MODEL_" + str(cfg["size"]) + "B", cfg["model_path"]))
    )
    cfg["data_dir"] = str(rootpath(os.getenv("FUNGI_DATA", cfg["data_dir"])))
    cfg["output_dir"] = str(rootpath(os.getenv("FUNGI_RUNS", cfg["output_dir"])))
    check(cfg["size"] in (2, 8) and cfg["pixels"] % 32 == 0, "不支持的模型或像素预算")
    check(cfg["batch_size"] == 1, "动态分辨率路径只支持微批量 1，请修改梯度累积")
    check(cfg["accumulate"] > 0 and cfg["rank"] > 0 and cfg["epochs"] > 0, "无效训练参数")
    return cfg
