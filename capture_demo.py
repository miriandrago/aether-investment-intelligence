"""Capture actual browser screenshots of the containerized Streamlit workspace."""
from pathlib import Path
from playwright.sync_api import sync_playwright

def main():
    output=Path("screenshots")
    output.mkdir(exist_ok=True)
    with sync_playwright() as p:
        browser=p.chromium.launch(headless=True)
        page=browser.new_page(viewport={"width":1440,"height":1100},device_scale_factor=1)
        page.goto("http://127.0.0.1:8501",wait_until="domcontentloaded")
        page.get_by_role("button",name="Run research",exact=True).wait_for(timeout=60000)
        page.screenshot(path=str(output/"01-workspace.png"),full_page=True)
        page.get_by_role("button",name="Run research",exact=True).click()
        page.get_by_text("Baseline gross revenue",exact=True).wait_for(timeout=60000)
        page.get_by_text("Human review",exact=True).wait_for(timeout=60000)
        page.screenshot(path=str(output/"02-research-results.png"),full_page=True)
        browser.close()
if __name__=="__main__": main()
