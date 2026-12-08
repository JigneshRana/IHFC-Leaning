"""Visit each Streamlit Community Cloud app in a real headless browser so it never hibernates.

Streamlit sleeps an app after 12 hours without visitors; a plain HTTP request does not count as a visit, so this
opens the page like a person would. If an app is already asleep, it clicks the "get this app back up" button and
waits until the app is running again. Exits non-zero if any app fails to come up, so the GitHub Action shows red.
"""
import sys
import time

from playwright.sync_api import sync_playwright

APPS = [
    "https://ihfc-capstone1-autodriving.streamlit.app/",
    "https://ihfc-capstone2-heritage.streamlit.app/",
    "https://ihfc-capstone3-sales-forecasting.streamlit.app/",
]
WAKE_BUTTON = "button:has-text('get this app back up')"


def app_is_running(page) -> bool:
    """True once the Streamlit app itself has rendered (it lives in an iframe on *.streamlit.app)."""
    for frame in page.frames:
        try:
            if frame.locator("[data-testid='stApp']").count() and frame.locator("h1").count():
                return True
        except Exception:
            pass
    return False


def visit(page, url: str) -> bool:
    page.goto(url, wait_until="domcontentloaded", timeout=120_000)
    page.wait_for_timeout(10_000)
    if page.locator(WAKE_BUTTON).count():
        print(f"{url}: asleep, waking it up")
        page.locator(WAKE_BUTTON).first.click()
    deadline = time.time() + 600  # a cold start (package install + model load) can take several minutes
    while time.time() < deadline:
        if app_is_running(page):
            page.wait_for_timeout(15_000)  # stay connected for a moment, like a real visitor
            print(f"{url}: running")
            return True
        page.wait_for_timeout(10_000)
    print(f"{url}: NOT running after 10 minutes")
    return False


def main() -> int:
    ok = True
    with sync_playwright() as p:
        browser = p.chromium.launch()
        for url in APPS:
            page = browser.new_page()
            try:
                ok &= visit(page, url)
            except Exception as e:
                print(f"{url}: error {e}")
                ok = False
            finally:
                page.close()
        browser.close()
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
