"""Take fresh screenshots of every app page (plain and with numbered markers).

    streamlit run app/streamlit_app.py --server.port 8599 --theme.base light   # in one shell
    python deliverables/build/screenshots.py                                  # in another

Needs `playwright` (with its Chromium) and Pillow. Writes PNGs to
deliverables/build/assets/screens/. Markers are placed from each element's real
on-screen box, so they stay correct if the layout changes.
"""
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont
from playwright.sync_api import sync_playwright

URL = sys.argv[1] if len(sys.argv) > 1 else "http://localhost:8599/"
OUT = Path(__file__).resolve().parent / "assets" / "screens"
OUT.mkdir(parents=True, exist_ok=True)
DSF = 2                      # device scale factor: crisp text when printed
W, H = 1280, 3200            # tall viewport: the whole page is on screen at once
MARK = "#d9480f"
FONT = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial Bold.ttf", 15 * DSF)


def box(loc):
    b = loc.bounding_box()
    return (b["x"], b["y"], b["x"] + b["width"], b["y"] + b["height"])


def union(boxes, pad=12, left=46, bottom=24):
    """Crop box around all boxes; extra room on the left for the markers."""
    xs0, ys0, xs1, ys1 = zip(*boxes)
    return (max(0, min(xs0) - left), max(0, min(ys0) - pad), min(W, max(xs1) + pad),
            max(ys1) + bottom)


def save(page, name, region, markers=()):
    """region: list of locators/boxes to crop to; markers: [(locator or box, label)]."""
    full = OUT / "_full.png"
    page.screenshot(path=str(full))
    img = Image.open(full).convert("RGB")
    boxes = [r if isinstance(r, tuple) else box(r) for r in region]
    x0, y0, x1, y1 = union(boxes)
    crop = img.crop(tuple(int(v * DSF) for v in (x0, y0, x1, y1)))
    crop.save(OUT / f"{name}.png")
    if markers:
        d = ImageDraw.Draw(crop)
        r = 14 * DSF
        for target, label in markers:
            bx = target if isinstance(target, tuple) else box(target)
            cx = (bx[0] - x0) * DSF - r - 3 * DSF        # just left of the element
            cy = (bx[1] - y0) * DSF + r                  # level with its first line
            cx, cy = max(cx, r + 2), max(cy, r + 2)
            d.ellipse((cx - r, cy - r, cx + r, cy + r), fill=MARK, outline="white", width=2 * DSF)
            d.text((cx, cy), str(label), fill="white", font=FONT, anchor="mm")
        crop.save(OUT / f"{name}_annotated.png")
    full.unlink()
    print("saved", name)


def main_area(page):
    return page.locator("[data-testid='stMainBlockContainer']")


def wait(page, ms=2500):
    page.wait_for_timeout(ms)


with sync_playwright() as p:
    browser = p.chromium.launch()
    page = browser.new_page(viewport={"width": W, "height": H}, device_scale_factor=DSF,
                            color_scheme="light")

    # ---------------------------------------------------------------- Home
    page.goto(URL)
    page.wait_for_selector("[data-testid='stMetric']", timeout=60000)
    wait(page)
    metrics = page.locator("[data-testid='stMetric']")
    cards = page.get_by_role("button", name="Open")
    side = page.locator("[data-testid='stSidebarNav']")
    content_end = box(cards.nth(3))
    save(page, "home", [side, page.locator("h1").first, (0, 0, W, content_end[3] + 30)],
         [(box(metrics.nth(i)), i + 1) for i in range(4)]
         + [(box(cards.nth(0)), 5), (box(side), 6)])

    # ------------------------------------------------------ Single reading
    page.goto(URL + "single_reading")
    page.wait_for_selector("text=Try an example", timeout=60000)
    wait(page)
    page.get_by_role("button", name="Clear anti-tank").click()
    wait(page)
    alert = page.locator("[data-testid='stAlertContainer']").first
    badge = page.locator(".stMarkdownBadge").first
    charts = page.locator("[data-testid='stVegaLiteChart']")
    exp = page.locator("[data-testid='stExpander']")
    save(page, "single_confident",
         [page.locator("h1").first, exp.nth(1)],
         [(page.get_by_role("button", name="Clear anti-tank"), 1),
          (page.get_by_text("Voltage V (normalised)"), 2),
          (page.get_by_text("Sensor height H (normalised)"), 3),
          (page.get_by_text("Soil type", exact=True), 4),
          (exp.nth(0), 5), (alert, 6), (badge, 7), (charts.nth(0), 8), (exp.nth(1), 9)])

    page.get_by_role("button", name="Uncertain case").click()
    wait(page)
    exp.nth(1).locator("summary").click()          # open Details
    exp.nth(0).locator("summary").click()          # open Advanced
    wait(page, 1500)
    alert = page.locator("[data-testid='stAlertContainer']").first
    badge = page.locator(".stMarkdownBadge").first
    save(page, "single_uncertain_details",
         [alert, exp.nth(1), exp.nth(0)],
         [(alert, 1), (badge, 2), (exp.nth(1), 3), (exp.nth(0), 4)])

    why_h = page.get_by_role("heading", name="Why this prediction?")
    why_cap = page.get_by_text("Each bar is the input's exact Shapley value", exact=False)
    sentence = page.get_by_text("mattered most", exact=False)
    save(page, "single_why", [why_h, why_cap],
         [(charts.nth(1), 1), (sentence, 2), (why_cap, 3)])

    # ------------------------------------------------------------ Minefield
    page.goto(URL + "minefield")
    page.wait_for_selector("text=Live risk map", timeout=60000)
    wait(page, 3000)
    page.locator("[data-testid='stExpander']").first.locator("summary").click()
    wait(page, 1500)
    note = page.get_by_text("Why are there more false alarms", exact=False)
    page.wait_for_timeout(500)
    sweep = page.get_by_role("button", name="▶ Sweep")
    save(page, "minefield_before", [page.locator("h1").first, note],
         [(page.locator("[data-testid='stExpander']").first, 1), (sweep, 2),
          (page.get_by_role("button", name="↺ Replay"), 3),
          (page.get_by_role("button", name="New field"), 4),
          (page.get_by_text("Reveal mines"), 5),
          (page.get_by_text("Live risk map"), 6),
          (page.get_by_text("Soil map", exact=False).first, 7), (note, 8)])
    page.locator("[data-testid='stExpander']").first.locator("summary").click()  # close settings
    sweep.click()
    page.wait_for_function("() => !document.body.innerText.includes('Running')", timeout=60000)
    wait(page, 9000)
    page.get_by_text("Reveal mines").click()
    wait(page, 3000)
    m = page.locator("[data-testid='stMetric']")
    risk = page.locator("[data-testid='stVegaLiteChart']").nth(1)
    save(page, "minefield_after", [page.locator("h1").first, note],
         [(box(m.nth(i)), i + 1) for i in range(4)]
         + [(page.get_by_text("Live risk map"), 5), (page.get_by_text("P(mine)").first, 6)])

    # -------------------------------------------------------------- Results
    page.goto(URL + "results")
    page.wait_for_selector("text=Key takeaways", timeout=60000)
    wait(page, 4000)
    t0 = box(page.get_by_role("heading", name="Key takeaways"))
    t1 = box(page.locator("li").filter(has_text="That is why PI-FT is deployed").first)
    right = box(page.locator("[data-testid='stDataFrame']"))[2]
    save(page, "results_takeaways", [(t0[0] - 18, t0[1] - 14, right, t1[3] + 14)])
    save(page, "results_table", [page.locator("[data-testid='stDataFrame']")])
    rc = page.locator("[data-testid='stVegaLiteChart']")
    save(page, "results_noise", [page.get_by_role("heading", name="Robustness to sensor noise"),
                                 rc.nth(0), rc.nth(1),
                                 page.get_by_text("Notice: as noise grows", exact=False)])
    save(page, "results_coverage", [page.get_by_role("heading", name="Accuracy when uncertain"),
                                    rc.nth(2), page.get_by_text("Notice: moving left", exact=False)])
    save(page, "results_loso", [page.get_by_role("heading", name="Accuracy on a soil never"),
                                rc.nth(3), page.get_by_text("Notice: on an unseen soil", exact=False)])

    # ---------------------------------------------------------------- About
    page.goto(URL + "about")
    page.wait_for_selector("text=Limitations", timeout=60000)
    wait(page, 3000)
    last = page.get_by_text("Speed was measured on a laptop", exact=False)
    save(page, "about", [page.locator("h1").first, last],
         [(page.get_by_role("link", name="GitHub repository"), 1),
          (page.get_by_role("heading", name="Dataset"), 2),
          (page.get_by_role("heading", name="Method in brief"), 3),
          (page.get_by_role("heading", name="Honest comparison", exact=False), 4),
          (page.get_by_role("heading", name="Limitations"), 5)])
    browser.close()
