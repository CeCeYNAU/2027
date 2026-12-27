"""Optional offline viewer regression test using a temporary Playwright profile and local browser."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from threading import Thread

from playwright.sync_api import sync_playwright

root = Path(__file__).resolve().parents[1]
models = root / "artifacts/models3d"
page_file = next((root / "artifacts").glob("三维标本.html"))
outputs = root / "artifacts/viewer-tests"
outputs.mkdir(exist_ok=True)
errors = []


def exercise(page):
    page.on("pageerror", lambda error: errors.append(str(error)))
    page.set_default_timeout(18000)
    page.goto(page_file.as_uri())
    print(page.locator("#status").inner_text(), flush=True)
    page.wait_for_selector('canvas[data-ready="156"]')
    assert page.locator("#triangles").inner_text().replace(",", "") == "178051"
    assert "兰茂牛肝菌" in page.locator("#name").inner_text()
    page.screenshot(path=str(outputs / "preview.png"))
    first = page.locator("canvas").screenshot()
    page.mouse.move(260, 210)
    page.mouse.down()
    page.mouse.move(470, 300, steps=4)
    page.mouse.up()
    assert first != page.locator("canvas").screenshot()
    page.locator("#reset").click()
    page.mouse.move(100, 100)
    assert first == page.locator("canvas").screenshot()
    page.locator("#less").click()
    assert first != page.locator("canvas").screenshot()
    page.locator("#show").click()
    assert page.locator("#show").inner_text() == "查看纹理"
    if models.is_dir():
        page.locator("#local").set_input_files(str(models / "51/model_decompressed.glb"))
        page.wait_for_selector('canvas[data-ready="local"]')
        page.set_viewport_size({"width": 390, "height": 844})
        page.screenshot(path=str(outputs / "portrait.png"), full_page=True)
        assert page.locator("#status").get_attribute("data-error") == "false"
    print("Drag, reset, zoom, white model, local file verified", flush=True)


def exercise_catalog(browser):
    sys.path.insert(0, str(root))
    from fungi.ops.preview import create_server

    paths = {p.parent.name: p for p in models.glob("*/model_decompressed.glb")}
    with create_server(page_file, paths) as http:
        server = Thread(target=http.serve_forever, daemon=True)
        server.start()
        try:
            tab = browser.new_page(viewport={"width": 1320, "height": 860})
            tab.on("pageerror", lambda error: errors.append(str(error)))
            tab.goto(f"http://127.0.0.1:{http.server_port}/")
            tab.wait_for_selector('canvas[data-ready="156"]')
            assert tab.locator("#list option").count() == len(paths) + 1
            tab.locator("#filter").fill("金钱菌")
            tab.locator("#list").select_option("51")
            tab.wait_for_selector('canvas[data-ready="51"]')
            assert tab.locator("#photos").inner_text() == "10 张"
            tab.screenshot(path=str(outputs / "catalog.png"))
            tab.locator("#filter").fill("")
            tab.locator("#list").select_option("577")
            tab.wait_for_selector('canvas[data-ready="577"], #status[data-error="true"]')
            assert tab.locator("#status").get_attribute("data-error") == "false", tab.locator(
                "#status"
            ).inner_text()
            assert tab.locator("#triangles").inner_text().replace(",", "") == "999990"
            print("Catalog and large geometry verified", len(paths))
        finally:
            http.shutdown()
            server.join(timeout=10)


with sync_playwright() as pw:
    browser = pw.chromium.launch(
        channel=os.getenv("BROWSER_CHANNEL", "msedge"),
        args=["--enable-unsafe-swiftshader", "--use-angle=swiftshader"],
        headless=True,
    )
    try:
        page = browser.new_page(viewport={"width": 1280, "height": 760}, offline=True)
        exercise(page)
        if models.is_dir():
            exercise_catalog(browser)
        assert not errors, errors
    finally:
        browser.close()
