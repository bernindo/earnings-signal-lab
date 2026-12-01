from pathlib import Path

from playwright.sync_api import sync_playwright


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "outputs" / "verification"
OUTPUT.mkdir(parents=True, exist_ok=True)


def verify_page(page, width: int, height: int) -> None:
    page.set_viewport_size({"width": width, "height": height})
    page.goto("http://127.0.0.1:4189", wait_until="networkidle")
    page.get_by_role("heading", name="Does cautious language in earnings calls precede deeper drawdowns?").wait_for()
    assert "1,078" in page.locator("main").inner_text()
    assert page.locator("svg.chart").count() >= 2
    assert page.locator("#explorer select").count() == 3
    assert page.locator("#data table tbody tr").count() == 25
    overflow = page.evaluate("document.documentElement.scrollWidth > document.documentElement.clientWidth")
    assert not overflow, f"document overflows at {width}px"


with sync_playwright() as playwright:
    browser = playwright.chromium.launch(headless=True)
    page = browser.new_page()
    console_errors = []
    page_errors = []
    page.on("console", lambda message: console_errors.append(message.text) if message.type == "error" else None)
    page.on("pageerror", lambda error: page_errors.append(str(error)))

    for width, height in [(1440, 1000), (1024, 850), (768, 900), (390, 844)]:
        verify_page(page, width, height)
        if width in (1440, 390):
            page.screenshot(path=str(OUTPUT / f"frontend-{width}.png"), full_page=True)

    page.set_viewport_size({"width": 1440, "height": 1000})
    page.goto("http://127.0.0.1:4189", wait_until="networkidle")
    evidence = page.locator("#evidence")
    evidence.locator("select").select_option("XOM")
    assert "25 calls shown" in evidence.inner_text()
    explorer = page.locator("#explorer")
    explorer.locator("select").nth(0).select_option("XOM")
    explorer.locator("select").nth(2).select_option("Q&A")
    assert "q&a / 1,000" in explorer.inner_text().lower()
    assert "Terms contributing to counts" in explorer.inner_text()

    page.add_script_tag(path=str(ROOT / "node_modules" / "axe-core" / "axe.min.js"))
    accessibility = page.evaluate("""async () => await axe.run(document, {
      runOnly: { type: 'tag', values: ['wcag2a', 'wcag2aa', 'wcag21aa'] }
    })""")
    assert not accessibility["violations"], [
        {"id": item["id"], "impact": item["impact"], "nodes": len(item["nodes"])}
        for item in accessibility["violations"]
    ]

    page.emulate_media(reduced_motion="reduce")
    page.reload(wait_until="networkidle")
    assert page.locator(".loader").count() == 0

    error_page = browser.new_page()
    error_page.route("**/outputs/dashboard_data.json", lambda route: route.abort())
    error_page.goto("http://127.0.0.1:4189", wait_until="networkidle")
    error_page.get_by_role("heading", name="Data could not be loaded").wait_for()
    error_page.close()

    assert not console_errors, f"console errors: {console_errors}"
    assert not page_errors, f"page errors: {page_errors}"
    print("Verified desktop, laptop, tablet and mobile layouts; filters, explorer, error state and console.")
    browser.close()
