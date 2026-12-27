"""Short-lived subprocess so Windows can release the crypto DLLs after authenticated decryption."""

import json
import sys
from pathlib import Path


def main():
    root, staging = map(Path, sys.argv[1:])
    data = json.loads(Path(__file__).with_name("manifest.json").read_bytes())["data"]
    tag = data["tag"]
    cache = root / ("cache-" + tag)
    if staging.resolve().parent != cache.resolve() or not staging.name.startswith("decrypt-"):
        raise ValueError("Unexpected decryption folder")
    sys.path.insert(0, str(staging))
    from cryptography.exceptions import InvalidTag
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM

    aes = AESGCM((root / (tag + ".key")).read_bytes())
    with (staging / "archive.tmp").open("xb") as dst:
        for num, part in enumerate(data["parts"]):
            name = f"fungi-data-{num:03}.aes"
            if part["name"] != name:
                raise ValueError("Unexpected release part order")
            blob = (cache / "parts" / name).read_bytes()
            aad = (tag + "/" + name).encode("ascii")
            try:
                dst.write(aes.decrypt(blob[:12], blob[12:], aad))
            except InvalidTag:
                raise ValueError(f"Authentication failed for {name}. Check the key file.") from None


if __name__ == "__main__":
    main()
