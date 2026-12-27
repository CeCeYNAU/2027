"""Offline GLB viewer for the bundled specimen or the local catalog."""

from __future__ import annotations

import argparse
import base64
import csv
import json
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from fungi.io import ROOT, atomic, check, under


def build(models, catalog, sample, out):
    with catalog.open(encoding="utf-8-sig", newline="") as f:
        items = {
            r["id"]: {
                k: r[k]
                for k in ("name_cn", "scientific", "n_photos", "relative", "duplicate_of", "sha256")
            }
            for r in csv.DictReader(f)
        }
    paths = {k: under(models, v["relative"]) for k, v in items.items()}
    check(sample in paths, "在修复清单中找不到该标本")
    value = paths[sample].read_bytes()
    ui = ROOT / "ui"
    html = (ui / "viewer.html").read_text(encoding="utf8")
    payload = json.dumps(
        dict(sample=sample, catalog=items, glb=base64.b64encode(value).decode("ascii")),
        ensure_ascii=False,
        separators=(",", ":"),
    ).replace("<", r"\u003c")
    text = html.replace("/*VIEWER_LOGIC*/", (ui / "viewer.js").read_text(encoding="utf8"))
    atomic(out, text.replace("/*SPECIMENS*/", payload))
    print("3D", out, flush=True)
    return paths


def create_server(out, paths):
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            key = self.path.removeprefix("/model/")
            if self.path in ("/", "/index.html"):
                path = out
                mime = "text/html; charset=utf-8"
            elif self.path.startswith("/model/") and key in paths:
                path = paths[key]
                mime = "model/gltf-binary"
            else:
                self.send_error(404)
                return
            if not path.is_file():
                self.send_error(404)
                return
            data = path.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Cross-Origin-Resource-Policy", "same-origin")
            self.end_headers()
            self.wfile.write(data)

    return ThreadingHTTPServer(("127.0.0.1", 0), Handler)


def serve(out, paths):
    with create_server(out, paths) as http:
        url = f"http://127.0.0.1:{http.server_port}/"
        print("本地标本浏览器，关闭请按 Ctrl+C", url, flush=True)
        webbrowser.open(url)
        try:
            http.serve_forever()
        except KeyboardInterrupt:
            pass


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, default=ROOT / "artifacts/models3d")
    parser.add_argument("--catalog", type=Path, default=ROOT / "artifacts/audit/glb_catalog.csv")
    parser.add_argument("--sample", type=int, default=156)
    parser.add_argument("--out", type=Path, default=ROOT / "artifacts/三维标本.html")
    parser.add_argument("--open", action="store_true")
    a = parser.parse_args()
    if not a.models.is_dir() and a.out.is_file() and a.open:
        webbrowser.open(a.out.resolve().as_uri())
        return
    paths = build(a.models, a.catalog, str(a.sample), a.out)
    if a.open:
        serve(a.out, paths)


if __name__ == "__main__":
    main()
