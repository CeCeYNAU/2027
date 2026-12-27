"""Headless, offline checks of the generated candidate comparison pages."""

from __future__ import annotations

import json
from pathlib import Path

from playwright.sync_api import sync_playwright

root = Path(__file__).resolve().parents[1]
folder = root / "artifacts/audit"
outputs = root / "artifacts/viewer-tests"
outputs.mkdir(exist_ok=True)
with sync_playwright() as p:
    browser = p.chromium.launch(channel="msedge", headless=True, args=["--disable-gpu"])
    try:
        tab = browser.new_page(viewport={"width": 1280, "height": 900}, offline=True)
        for name, count in [("跨组图片复核.html", 39), ("全部图片复核.html", 255)]:
            if not (folder / name).is_file():
                continue
            tab.goto((folder / name).as_uri())
            assert tab.locator("article").count() == 16
            tab.locator("#same").check()
            assert tab.locator("article").count() == 6
            tab.locator("#same").uncheck()
            tab.locator("article input").first.check()
            with tab.expect_download() as d:
                tab.locator("#save").click()
            assert json.loads(d.value.path().read_text(encoding="utf8"))["links"] == [[256, 401]]
            tab.locator("article input").first.uncheck()
            tab.locator("#scope").select_option("all")
            assert tab.locator("article").count() == count
            tab.locator("#scope").select_option("strict")
            tab.add_style_tag(
                content="""
              body{padding:8px}h1,p,.bar,small,article label{display:none}
              main{grid-template-columns:repeat(4,1fr);gap:6px}
              article{padding:6px;gap:3px}figcaption{font-size:11px;padding:0}
              .pair{gap:4px}b{font-size:12px}
            """
            )
            tab.locator("img").evaluate_all("els => els.forEach(el=>el.loading='eager')")
            tab.wait_for_function("Array.from(document.images).every(i=>i.complete && i.naturalWidth>0)")
            tab.screenshot(path=str(outputs / "strict-cross-review.png"), full_page=True)
            print(name, count, "filters, photos and review.json passed", flush=True)
    finally:
        browser.close()
