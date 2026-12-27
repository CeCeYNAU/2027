"""Build a hash-pinned Windows lock from the tested, single-platform wheel directory."""

from __future__ import annotations

import hashlib
import re
import zipfile
from email.parser import BytesParser
from pathlib import Path

root = Path(__file__).resolve().parents[1]
dest = root / "requirements-win-cu126.lock"
official = {
    "torch": ("2.9.1+cu126", "8afd366413aeb51a4732042719f168fae6f4c72326e59e9bdbe20a5c5be52418"),
    "torchvision": ("0.24.1+cu126", "c855a39415d8a217cf6c488bcd29735ceefe33e49cb8afe6ebda44e6e30c106d"),
}


def build():
    deps = {}
    for file in sorted((root / "wheelhouse").glob("*.whl")):
        with file.open("rb") as f:
            sha = hashlib.file_digest(f, "sha256").hexdigest()
        with zipfile.ZipFile(file) as z:
            (name,) = [
                p for p in z.namelist() if p.count("/") == 1 and p.endswith(".dist-info/METADATA")
            ]
            meta = BytesParser().parsebytes(z.read(name))
        key = re.sub("[-_.]+", "-", meta["Name"]).lower()
        if key in deps:
            raise ValueError(f"Duplicated package {key}")
        deps[key] = (meta["Version"], sha)
    for k, v in official.items():
        if deps.get(k) != v:
            raise ValueError(f"Requires the pinned CUDA 12.6 wheel for {k}")
    for line in (root / "requirements.txt").read_text(encoding="utf-8").splitlines():
        if line and not line.startswith("#"):
            name, version = line.split("==")
            if deps[name.lower()][0] != version:
                raise ValueError(f"Dependency mismatch {line}")
    content = "# Windows x86_64, CPython 3.11, CUDA 12.6. Offline installation only.\n"
    for key, (version, h) in sorted(deps.items()):
        content += f"{key}=={version} --hash=sha256:{h}\n"
    dest.write_text(content, encoding="utf-8", newline="\n")
    print(len(deps), dest)


if __name__ == "__main__":
    build()
