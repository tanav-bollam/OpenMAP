import pandas as pd
from playwright.sync_api import sync_playwright
df = pd.read_csv("data/splits_medium.csv")
tid = int(df[(df.split == "test") & (df.genre == "Hip-Hop")].track_id.min())
path = df[df.track_id == tid].path.iloc[0]
with sync_playwright() as p:
    b = p.chromium.launch(channel="chrome")
    pg = b.new_page(viewport={"width": 920, "height": 1000}, device_scale_factor=2, color_scheme="light")
    pg.goto("http://127.0.0.1:7877/")
    pg.wait_for_selector("#badge b", timeout=60000)
    pg.set_input_files("#file", path)
    pg.wait_for_selector("#result", state="visible", timeout=90000)
    pg.wait_for_timeout(1800)
    pg.screenshot(path="final_report/figures/demo.png", full_page=True)
    print(tid, pg.inner_text("#g1"), pg.inner_text("#p1"))
    b.close()
