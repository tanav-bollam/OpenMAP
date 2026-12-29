from playwright.sync_api import sync_playwright
with sync_playwright() as p:
    try:
        b = p.chromium.launch(channel="chrome", headless=True)
    except Exception:
        b = p.chromium.launch(headless=True)
    pg = b.new_page(viewport={"width": 1100, "height": 1000})
    errs = []
    pg.on("pageerror", lambda e: errs.append(str(e)))
    pg.goto("http://127.0.0.1:7863/")
    pg.wait_for_selector("#badge b", timeout=15000)
    print("badge:", pg.inner_text("#badge"))
    pg.set_input_files("#file", "logs/test_clip.mp3")
    pg.wait_for_selector("#result", state="visible", timeout=60000)
    pg.wait_for_timeout(1500)
    print("top:", pg.inner_text("#g1"), pg.inner_text("#p1"), "| bars:", pg.locator(".bar").count())
    pg.set_input_files("#file", "README.md")
    pg.wait_for_timeout(8000)
    print("status:", pg.inner_text("#status")[:120])
    pg.set_input_files("#file", "logs/test_clip.mp3"); pg.wait_for_timeout(8000)
    pg.screenshot(path="logs/ui_shot.png", full_page=True)
    print("js errors:", errs)
    b.close()
